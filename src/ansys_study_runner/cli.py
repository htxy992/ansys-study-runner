"""ansys-study: command line for studies.

  ansys-study check                         Ansys, Fluent, GPU/CUDA, Supabase
  ansys-study geometry out.step --te-mode round --n-points 80 [--span 0.05]
  ansys-study try study.toml [--set k=v ...]   one design, no database (quick test)
  ansys-study init study.toml               create/update the study in Supabase, queue the DOE + refinement
  ansys-study run NAME [--device gpu]       work through the queue (any number of PCs at once)
  ansys-study status NAME                   progress and best designs
  ansys-study enqueue NAME --optimise 20 | --polar 5 | --refine IDX | --doe 30
  ansys-study reference NAME                Richardson/GCI reference from the refinement runs

SM mode (study kind = "sm", e.g. studies/sm_naca2412.toml): brief-conform search for the fixed
mesh settings of the Systems Modelling project; see README "SM mode".
  ansys-study init studies/sm_naca2412.toml    V9 baseline + LHS candidates (+ reference meshes)
  ansys-study try studies/sm_naca2412.toml --set face_size=0.5 [normal_angle_deg=4 ...]
  ansys-study status NAME                      candidates ranked by score
  ansys-study enqueue NAME --optimise 3        Optuna candidates (workers also do this when idle)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

from . import __version__
from .config import DEFAULTS, load_study, study_from_dict
from .fluent import detect_gpu, find_fluent
from .geometry import DomainSpec, build_domain
from .naca import AirfoilSpec
from .sampling import doe, gci, optimise_batch, ranking, refinement
from .store import Supabase, SupabaseError, load_env
from . import sm as smmod

log = logging.getLogger("ansys_study_runner")


def _workdir(args) -> Path:
    return Path(args.workdir or os.environ.get("STUDY_WORKDIR") or (Path.home() / "AnsysStudy")).expanduser()


def _coerce(v: str):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def cmd_check(args) -> int:
    print(f"ansys-study-runner {__version__}, Python {platform.python_version()} on {platform.platform()}")
    try:
        print("Fluent:   ", find_fluent())
    except FileNotFoundError as e:
        print("Fluent:    not found -", e)
    try:
        from ansys_workbench_mcp.install import pick_installation
        inst = pick_installation(None)
        print("Workbench:", getattr(inst, "runwb2", inst))
    except Exception as e:
        print("Workbench: not available -", type(e).__name__, str(e)[:120])
    gpu = detect_gpu()
    if gpu.get("gpus"):
        for g in gpu["gpus"]:
            print(f"GPU:       {g['name']} ({g['memory']}, driver {g['driver']}, compute {g['compute_capability']}), CUDA {gpu.get('cuda')}")
        print('           use mode = "slab" and device = "gpu" (Fluent GPU solver is 3D only)')
    else:
        print("GPU:       no NVIDIA GPU found (nvidia-smi); CPU only")
    try:
        sb = Supabase()
        n = sb.select("studies", select="name")
        print(f"Supabase:  {sb.url} OK, {len(n)} studies")
    except SupabaseError as e:
        print("Supabase: ", e)
    return 0


def cmd_geometry(args) -> int:
    spec = DomainSpec(AirfoilSpec(args.naca, args.n_points, args.spacing, args.te_mode, args.te_cut, args.chord),
                      farfield_radius=args.farfield_radius)
    info = build_domain(spec).write(args.out, Path(args.out).with_suffix(".json"), span=args.span)
    print(json.dumps({k: info[k] for k in ("te_thickness", "airfoil_area", "domain_area")}, indent=2))
    print("edges:", ", ".join(f"{e['name']} ({e['kind']}, {e['length']:.4g} m)" for e in info["edges"]))
    return 0


class _LocalSB:
    """Stand-in for Supabase so `try` runs without a database."""

    def update(self, *a, **k):
        return []

    def durable(self, *a, **k):
        return None


def _sm_try_params(study, sets: list[str]) -> dict:
    cfg = smmod.sm_config(study.raw)
    cand = dict(smmod.V9)
    face_size, level = cfg.levels[0], 0
    for kv in sets:
        k, v = kv.split("=", 1)
        v = _coerce(v)
        if k == "face_size":
            face_size = float(v)
        elif k == "reference":
            level = int(v)
        elif k in smmod.SM_DEFAULTS or k in smmod.V9:
            cand[k] = v
        else:
            raise SystemExit(f"unknown SM parameter {k}")
    if any(kv.startswith("reference=") for kv in sets):
        m = smmod.candidate_mesh(cfg, cand)
        return {**smmod.reference_runs(cfg, m)[0], "level": level, "h1": smmod.LEVELS[level]["h1"]}
    if any(kv.split("=")[0] in ("yplus_design", "stack") for kv in sets):
        cand.pop("h1", None)
        cand.pop("layers", None)
    run = smmod.family_runs(cfg, 0, cand)[0]
    run["face_size"] = face_size
    return run


def cmd_try(args) -> int:
    from .runner import Worker
    study = load_study(args.study)
    values = {}
    if smmod.is_sm(study.raw):
        values = _sm_try_params(study, args.set or [])
    for kv in ([] if smmod.is_sm(study.raw) else (args.set or [])):
        k, v = kv.split("=", 1)
        if k not in DEFAULTS:
            raise SystemExit(f"unknown parameter {k}")
        values[k] = _coerce(v)
    w = Worker.__new__(Worker)
    w.is_sm = smmod.is_sm(study.raw)
    w.study_name, w.study = study.name, study
    w.workdir = _workdir(args) / study.name / "try"
    w.sb, w.mesher, w.name = _LocalSB(), None, "local"
    w.device = args.device or study.solver.device
    w.gpu = detect_gpu()
    run = {"id": "local", "idx": int(time.time()) % 100000, "phase": "polar" if args.polar else "doe", "params": values}
    try:
        res = w.execute(run)
    finally:
        if w.mesher:
            w.mesher.close()
    print(json.dumps(res, indent=2, default=str))
    return 0 if res.get("status") == "done" else 1


def _queue(sb: Supabase, study_id: str, items: list[dict], phase: str, device: str = "any") -> int:
    for attempt in range(6):
        existing = sb.select("runs", study_id=f"eq.{study_id}", select="idx", order="idx.desc", limit="1")
        start = (existing[0]["idx"] + 1) if existing else 0
        rows = [{"study_id": study_id, "idx": start + i, "phase": phase, "params": p, "device": device}
                for i, p in enumerate(items)]
        try:
            for i in range(0, len(rows), 200):
                sb.insert("runs", rows[i:i + 200])
            return len(rows)
        except SupabaseError as e:
            if "HTTP 409" not in str(e) or len(rows) > 200 or attempt == 5:
                raise
            time.sleep(1 + attempt)     # another worker took these numbers; a batch is all or nothing
    return 0


def cmd_init(args) -> int:
    study = load_study(args.study)
    sb = Supabase()
    row = sb.insert("studies", {"name": study.name, "description": study.description, "config": study.raw},
                    upsert_on="name")[0]
    print(f"study '{study.name}' ({row['id']})")
    have = sb.select("runs", study_id=f"eq.{row['id']}", select="idx", limit="1")
    if have and not args.force:
        print("runs already queued; use 'enqueue' to add more (or --force to add the DOE again)")
        return 0
    if smmod.is_sm(study.raw):
        cfg = smmod.sm_config(study.raw)
        n = smmod.queue_candidates(sb, row, cfg, [dict(smmod.V9)], "baseline")
        n += smmod.queue_candidates(sb, row, cfg, smmod.lhs_candidates(cfg, args.doe or cfg.doe_candidates, study.seed), "doe")
        print(f"queued {n} runs (V9 baseline, {args.doe or cfg.doe_candidates} LHS candidates, reference meshes)")
        return 0
    n = 0
    if not args.no_refine:
        base = study.params({})
        n += _queue(sb, row["id"], [{k: v for k, v in p.items() if k in DEFAULTS or k == "refinement_level"}
                                    for p in refinement(base, levels=args.refine_levels)], "refine")
    n += _queue(sb, row["id"], doe(study, args.doe), "doe")
    print(f"queued {n} runs")
    return 0


def _study_and_runs(sb: Supabase, name: str):
    rows = sb.select("studies", name=f"eq.{name}")
    if not rows:
        raise SystemExit(f"no study '{name}'")
    light = {"select": "id,idx,phase,status,params"} if smmod.is_sm(rows[0]["config"]) else {}
    runs = sb.select_all("runs", study_id=f"eq.{rows[0]['id']}", **light)
    return rows[0], runs


def _sm_status(sb, srow, runs, top: int) -> None:
    cfg = smmod.sm_config(srow["config"])
    cands = sb.select_all("candidates", study_id=f"eq.{srow['id']}")
    if not cands:
        print("no candidates yet")
        return
    by = {}
    for c in cands:
        by[c["status"]] = by.get(c["status"], 0) + 1
    print("candidates: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    done = sorted([c for c in cands if c.get("score") is not None], key=lambda c: c["score"])
    base = next((c for c in cands if c["phase"] == "baseline"), None)
    rows = done[:top] + ([base] if base and base not in done[:top] else [])
    if rows:
        print(f"\n{'#':>4} {'score':>7} {'angle':>6} {'minsz':>7} {'grow':>5} {'TE':<21} {'h1um':>5} {'N':>3} {'r':>5}"
              f" {'P4sel':>6} {'cells':>7} {'CDerr%':>7} {'CDfam%':>7} {'nonmono%':>8} {'y+band':>6}")
    for c in rows:
        m, q, mm = c.get("metrics") or {}, c["params"], c["params"]["_mesh"]
        te = mm["ref_key"].replace("superellipse", "se")
        sc = "%.3f" % c["score"] if c.get("score") is not None else c["status"]
        print(f"{c['idx']:>4} {sc:>7} {mm['normal_angle_deg']:>6.2f} {mm['local_min_size'] * 1e3:>6.2f}m {mm['face_growth']:>5.2f}"
              f" {te:<21} {mm['h1'] * 1e6:>5.1f} {mm['layers']:>3} {mm['inflation_growth']:>5.2f}"
              f" {m.get('selected_face_size') or '-':>6} {m.get('cells_sel') or '-':>7}"
              f" {m.get('cd_err_sel_pct', float('nan')):>7.2f} {m.get('cd_err_mean_pct', float('nan')):>7.2f}"
              f" {100 * m.get('cd_nonmono', float('nan')):>8.2f} {m.get('frac_in_band_sel', float('nan')):>6.2f}"
              + ("  <- V9" if c["phase"] == "baseline" else "")
              + ("  [%s]" % "; ".join(m["open_points"]) if m.get("open_points") else ""))
    _sm_winner(sb, srow, cfg, cands)


def _sm_winner(sb, srow, cfg, cands: list[dict]) -> None:
    """The one result of the study: the settings to enter in Workbench."""
    c = smmod.winner(cands)
    if c is None:
        print("\nRESULT: no candidate meets every point of the brief yet")
        return
    m, q = c["metrics"], c["params"]["_mesh"]
    final = any(x["phase"] == "confirm" for x in cands) and not any(x["status"] in ("queued", "waiting_ref") for x in cands)
    lv = cfg.levels.index(m["selected_face_size"]) if m["selected_face_size"] in cfg.levels else 0
    run = [r for r in smmod._family(sb, srow["id"], c["idx"]) if r["params"].get("level") == lv]
    te = {"arc": "semicircle (V9)", "superellipse": "superellipse", "g1": "tangent-continuous Bezier",
          "g2": "curvature-continuous Bezier"}[q["te_closure"]]
    y = m["yplus_sel"]
    print(f"\nRESULT: candidate {c['idx']}" + ("" if final else " (so far; the study is still running)"))
    print(f"  trailing edge       {te}, {q['ref_key']}" + (f"; STEP file: runs/{run[0]['idx']:05d}/domain.step" if run else ""))
    print(f"  Face Sizing         Capture Curvature, Normal Angle {q['normal_angle_deg']:.3g} deg, Local Min Size"
          f" {1e3 * q['local_min_size']:.3g} mm, Growth Rate {q['face_growth']:.3g}")
    print(f"  Inflation           First Layer Height {1e6 * q['h1']:.4g} um, {q['layers']} layers, Growth Rate {q['inflation_growth']:.3g}")
    print("  Design Points (P4)  " + ", ".join("%g" % v for v in cfg.levels) + f" m; selected: {m['selected_face_size']:g} m"
          f" ({m['cells_sel']} cells)")
    print(f"  6 deg               CL {m['cl_sel']:.4f}, CD {m['cd_sel']:.5f}; against the reference mesh CL {m['cl_err_sel_pct']:+.2f} %,"
          f" CD {m['cd_err_sel_pct']:+.2f} %")
    print(f"  y+ in 1..5          upper {100 * y['upper']['frac_in_band']:.0f} %, lower {100 * y['lower']['frac_in_band']:.0f} %,"
          f" max {m['yplus_max_sel']:.2f}")
    print("  Build and solve it again as Workbench Design Points; these numbers are not the Milestone 2 evidence.")


def cmd_status(args) -> int:
    sb = Supabase()
    srow, runs = _study_and_runs(sb, args.name)
    if smmod.is_sm(srow["config"]):
        by = {}
        for r in runs:
            by[r["status"]] = by.get(r["status"], 0) + 1
        print(f"{args.name}: runs " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
        if args.rescore:
            cfg = smmod.sm_config(srow["config"])
            for c in smmod._candidates(sb, srow["id"]):
                smmod.evaluate_candidate(sb, srow["id"], c, cfg)
        _sm_status(sb, srow, runs, args.top)
        return 0
    by = {}
    for r in runs:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print(f"{args.name}: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    workers = sb.select("workers", order="last_seen.desc")
    for w in workers[:6]:
        print(f"  worker {w['name']:<28} {w['device']:<4} last seen {w['last_seen'][:19]}  {w.get('gpu') or ''}")
    ref = (srow["config"].get("reference") or None)
    top = ranking(runs, ref)[: args.top]
    if top:
        print(f"\nbest {len(top)} ({'vs reference' if ref else 'by cell count'}):")
        for r in top:
            p = r["params"]
            print(f"  #{r['idx']:<5} cl={r['cl']:.4f} cd={r['cd']:.5f} cells={r['cells']:>7} y+max={r.get('yplus_max') or 0:.2f} "
                  f"te={p.get('te_mode', '-')} n={p.get('n_points', '-')} {r['duration_s']:.0f}s")
    return 0


def cmd_reference(args) -> int:
    sb = Supabase()
    srow, runs = _study_and_runs(sb, args.name)
    ref_runs = sorted([r for r in runs if r["phase"] == "refine" and r["status"] == "done" and r.get("converged")],
                      key=lambda r: r["cells"])
    if len(ref_runs) < 3:
        raise SystemExit(f"need 3 converged refinement runs, have {len(ref_runs)}")
    cells = [r["cells"] for r in ref_runs]
    out = {}
    for k in ("cl", "cd"):
        g = gci([r[k] for r in ref_runs], cells, dim=3 if srow["config"].get("solver", {}).get("mode") == "slab" else 2)
        out[k] = g["extrapolated"]
        out[k + "_gci_pct"] = g["gci_fine_pct"]
        out[k + "_order"] = g["p"]
        print(f"{k}: extrapolated {g['extrapolated']:.5f}, GCI fine {g['gci_fine_pct']:.2f} %, order {g['p']:.2f}"
              + ("  (oscillatory convergence)" if g["oscillatory"] else ""))
    cfg = dict(srow["config"])
    cfg["reference"] = out
    sb.update("studies", {"id": srow["id"]}, {"config": cfg})
    print("saved as the study reference")
    return 0


def cmd_enqueue(args) -> int:
    sb = Supabase()
    srow, runs = _study_and_runs(sb, args.name)
    study = study_from_dict(srow["config"])
    device = args.device or "any"
    if smmod.is_sm(srow["config"]):
        cfg = smmod.sm_config(srow["config"])
        cands = smmod._candidates(sb, srow["id"])
        if args.optimise:
            new = smmod.optimise_candidates(cfg, cands, args.optimise, seed=len(cands))
            phase = "opt"
        elif args.doe:
            new = smmod.lhs_candidates(cfg, args.doe, seed=int(time.time()) % 100000)
            phase = "doe"
        else:
            raise SystemExit("SM study: use --optimise N or --doe N")
        print(f"queued {smmod.queue_candidates(sb, srow, cfg, new, phase)} runs")
        return 0
    if args.doe:
        n = _queue(sb, srow["id"], doe(study, args.doe, seed=int(time.time())), "doe", device)
    elif args.optimise:
        ref = srow["config"].get("reference")
        if not ref:
            raise SystemExit("no reference yet: run 'ansys-study reference NAME' after the refinement runs")
        done = [r for r in runs if r["status"] in ("done", "failed")]
        n = _queue(sb, srow["id"], optimise_batch(study, done, ref, args.optimise, seed=len(done)), "opt", device)
    elif args.polar:
        top = ranking(runs, srow["config"].get("reference"))[: args.polar]
        n = _queue(sb, srow["id"], [r["params"] for r in top], "polar", device)
    elif args.refine is not None:
        base = next(r for r in runs if r["idx"] == args.refine)
        n = _queue(sb, srow["id"], refinement(study.params(base["params"]), levels=4), "refine", device)
    else:
        raise SystemExit("say what to queue: --doe N, --optimise N, --polar N or --refine IDX")
    print(f"queued {n} runs")
    return 0


def cmd_run(args) -> int:
    from .runner import Worker
    w = Worker(args.name, _workdir(args) / args.name, name=args.worker, device=args.device)
    print(f"worker {w.name} on {w.device}; Ctrl+C to stop after the current run")
    try:
        n = w.loop(exit_when_empty=args.exit_when_empty, max_runs=args.max_runs)
    except KeyboardInterrupt:
        print("stopped")
        return 130
    print(f"finished {n} runs")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ansys-study", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", help="where runs are written (default ~/AnsysStudy or STUDY_WORKDIR)")
    ap.add_argument("--env", help=".env file with SUPABASE_URL and SUPABASE_SECRET_KEY")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check").set_defaults(fn=cmd_check)

    g = sub.add_parser("geometry")
    g.add_argument("out")
    g.add_argument("--naca", default="2412")
    g.add_argument("--n-points", type=int, default=120)
    g.add_argument("--spacing", default="cosine", choices=["cosine", "half_cosine", "uniform"])
    g.add_argument("--te-mode", default="blunt", choices=["sharp", "blunt", "truncated", "round"])
    g.add_argument("--te-cut", type=float, default=0.99)
    g.add_argument("--chord", type=float, default=1.0)
    g.add_argument("--farfield-radius", type=float, default=20.0)
    g.add_argument("--span", type=float, default=None, help="extrude by this many chords (slab for the GPU solver)")
    g.set_defaults(fn=cmd_geometry)

    t = sub.add_parser("try")
    t.add_argument("study")
    t.add_argument("--set", nargs="*", metavar="KEY=VALUE")
    t.add_argument("--polar", action="store_true")
    t.add_argument("--device", choices=["cpu", "gpu"])
    t.set_defaults(fn=cmd_try)

    i = sub.add_parser("init")
    i.add_argument("study")
    i.add_argument("--doe", type=int, default=None)
    i.add_argument("--no-refine", action="store_true")
    i.add_argument("--refine-levels", type=int, default=4)
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=cmd_init)

    r = sub.add_parser("run")
    r.add_argument("name")
    r.add_argument("--worker")
    r.add_argument("--device", choices=["cpu", "gpu"])
    r.add_argument("--exit-when-empty", action="store_true")
    r.add_argument("--max-runs", type=int)
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("status")
    s.add_argument("name")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--rescore", action="store_true", help="SM: re-evaluate every candidate first")
    s.set_defaults(fn=cmd_status)

    e = sub.add_parser("enqueue")
    e.add_argument("name")
    e.add_argument("--doe", type=int)
    e.add_argument("--optimise", "--optimize", type=int)
    e.add_argument("--polar", type=int)
    e.add_argument("--refine", type=int, metavar="IDX")
    e.add_argument("--device", choices=["any", "cpu", "gpu"])
    e.set_defaults(fn=cmd_enqueue)

    ref = sub.add_parser("reference")
    ref.add_argument("name")
    ref.set_defaults(fn=cmd_reference)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    load_env(Path(args.env) if args.env else None)
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
