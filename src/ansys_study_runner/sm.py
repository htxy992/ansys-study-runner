"""SM mode: search for better brief-conform mesh settings for the Systems Modelling NACA 2412 project.

What the brief fixes (Atenea LAB project, Milestones 1-2) and the runner never changes:
  UIUC profile with all file points, C-domain (R 12.5 m about the TE, outlet 12.5 m behind it),
  air and inlet conditions, SST k-omega, the V9 solver setup, Quadrilateral Dominant with All Quad,
  ONE Face Sizing on the whole fluid face with Capture Curvature, Inflation on the airfoil edges,
  no edge/wake/sphere sizing, y+ band 1..5, and the mesh family: only the Face Sizing Element
  Size (P4) varies, everything else is fixed.

What the brief leaves to the team (chosen once, recorded, then fixed) - the search space:
  Curvature Normal Angle and Local Min Size, the sizing growth rate, the trailing-edge closure,
  and the Inflation design (h1 from a design y+, growth rate, stack height).

A candidate is one set of those fixed settings. For each candidate the runner solves the whole
P4 family at 6 deg (one run per P4), applies the team's declared M2 rule (M2_criteria_declared.md)
to select a mesh, and scores the family:
  - how far the selected mesh is from the mesh-converged result of the same geometry
    (a reference mesh with fine biased wall divisions, which is not part of any family),
  - whether drag converges monotonically along the family,
  - how much of the wall lies in the brief's y+ band 1..5,
  - the cell count of the selected mesh.
Agreement with the wind tunnel or XFOIL is deliberately NOT part of the score: tuning the mesh
towards the validation data would make the later comparison meaningless.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import Param
from .msh import read_msh
from .sm_geometry import SMGeometry, build_sm_domain
from .sm_mesh import SM_MESH_SCRIPT, layers_for_stack, stack_height

log = logging.getLogger("ansys_study_runner.sm")

# Project V9 as delivered: the baseline candidate.
V9 = {"normal_angle_deg": 1.0, "local_min_size": 1.0e-3, "face_growth": 1.2, "te_closure": "arc", "te_ext": 1.0,
      "h1": 7.0e-6, "layers": 38, "inflation_growth": 1.2}

SM_DEFAULTS: dict[str, Any] = {
    "normal_angle_deg": 1.0,
    "local_min_size": 1.0e-3,     # m
    "face_growth": 1.2,
    "te_closure": "arc",
    "te_ext": 1.0,                # ellipse/bezier length in half gaps
    "yplus_design": 1.0,          # design y+ at the design wall shear
    "inflation_growth": 1.2,
    "stack": 0.036,               # m, total inflation height to reach (covers delta99 = 28.7 mm, V9 M1)
}

# Team's declared M2 rule (M2_criteria_declared.md, 2026-12-07 03:27), % relative to the finer mesh.
CRITERIA = {"dcl_pct": 0.5, "dcd_pct": 1.0, "dcp_mid": 0.02, "dcp_le": 0.05, "dcpmin_pct": 2.0}
CP_MID = [round(0.05 * i, 2) for i in range(1, 20)]                    # 0.05 ... 0.95
CP_LE = [0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03]


@dataclass
class SMConfig:
    levels: list[float] = field(default_factory=lambda: [0.5, 0.35, 0.25, 0.18, 0.12, 0.09, 0.07, 0.05])
    aoa: float = 6.0
    velocity: float = 43.84
    density: float = 1.225
    viscosity: float = 1.79e-5
    chord: float = 1.0
    turbulent_intensity: float = 0.01
    turbulent_viscosity_ratio: float = 10.0
    tau_design: float = 19.2       # Pa, upper-surface peak wall shear of the V9 pilot (M1)
    global_size: float = 0.5
    defeature: float = 5.0e-4
    min_iterations: int = 1000
    max_iterations: int = 2000
    window: int = 500
    chunk: int = 100
    tol_cl: float = 8.0e-4
    tol_cd: float = 2.7e-5
    tol_monitor: float = 1.0e-3
    tol_mdot: float = 1.0e-4
    processes: int = 4
    timeout_min: float = 90.0
    cell_limit: int = 1_000_000
    doe_candidates: int = 10
    auto_batch: int = 3
    ref: dict = field(default_factory=lambda: {"face_size": [0.06, 0.045], "normal_angle_deg": [0.4, 0.3],
                                               "local_min_size": [1.0e-3, 1.0e-3], "yplus": 0.7,
                                               "inflation_growth": 1.18, "face_growth": 1.1,
                                               "wall_divisions": [0, 0], "bias": 10.0, "te_divisions": 16})
    space: list[Param] = field(default_factory=list)
    weights: dict = field(default_factory=lambda: {"cd": 1.0, "cl": 0.5, "mono": 0.5, "band": 0.05, "cells": 0.01})


def sm_config(raw: dict) -> SMConfig:
    s = dict(raw.get("sm", {}))
    space_raw = s.pop("space", {})
    cfg = SMConfig(**{k: v for k, v in s.items() if k in SMConfig.__dataclass_fields__})
    for name, spec in space_raw.items():
        if name not in SM_DEFAULTS:
            raise ValueError(f"unknown SM parameter in [sm.space]: {name}")
        if isinstance(spec, list):
            cfg.space.append(Param(name, "choice", choices=spec))
        else:
            cfg.space.append(Param(name, spec.get("kind", "float"), spec.get("low"), spec.get("high"), spec.get("choices")))
    return cfg


def is_sm(raw: dict) -> bool:
    return raw.get("study", {}).get("kind") == "sm"


# ---------------------------------------------------------------------------
# parameters of one run


def h1_from_yplus(cfg: SMConfig, yplus: float) -> float:
    """Full first-layer height for a design y+ at the design wall shear (brief Eq. 2.2 / 2.7)."""
    u_tau = math.sqrt(cfg.tau_design / cfg.density)
    y = yplus * (cfg.viscosity / cfg.density) / u_tau
    return 2.0 * y


def candidate_mesh(cfg: SMConfig, c: dict) -> dict:
    """Fixed controls of a candidate (everything except P4)."""
    c = {**SM_DEFAULTS, **c}
    h1 = float(c["h1"]) if c.get("h1") else h1_from_yplus(cfg, float(c["yplus_design"]))
    n = int(c["layers"]) if c.get("layers") else layers_for_stack(h1, float(c["inflation_growth"]), float(c["stack"]))
    if not c.get("layers") and stack_height(h1, float(c["inflation_growth"]), n) < 0.98 * float(c["stack"]):
        raise ValueError("inflation cannot reach the %.1f mm stack within %d layers (h1 %.1f um, rate %.3f)"
                         % (1e3 * float(c["stack"]), n, 1e6 * h1, float(c["inflation_growth"])))
    te_ext = 1.0 if c["te_closure"] == "arc" else float(c["te_ext"])
    return {"normal_angle_deg": float(c["normal_angle_deg"]), "local_min_size": float(c["local_min_size"]),
            "face_growth": float(c["face_growth"]), "te_closure": c["te_closure"], "te_ext": te_ext,
            "h1": h1, "layers": n, "inflation_growth": float(c["inflation_growth"]),
            "stack_m": stack_height(h1, float(c["inflation_growth"]), n)}


def geometry_key(te_closure: str, te_ext: float) -> str:
    return te_closure if te_closure == "arc" else "%s-%g" % (te_closure, round(float(te_ext), 3))


def reference_runs(cfg: SMConfig, te_closure: str, te_ext: float) -> list[dict]:
    """Two reference meshes of a geometry: the same method as the families, but much finer
    (smaller normal angle and local min size, small P4, y+ below 1). Optional hard wall divisions
    (wall_divisions > 0) exist for experiments; the 2026 R1 mesher crashed with them plus inflation."""
    r = cfg.ref
    h1 = h1_from_yplus(cfg, float(r["yplus"]))
    n = layers_for_stack(h1, float(r["inflation_growth"]), 0.04)

    def lv(key, i):
        v = r.get(key, 0)
        return v[i] if isinstance(v, list) else v
    out = []
    for i in range(len(r["face_size"])):
        run = {"kind": "reference", "ref_key": geometry_key(te_closure, te_ext), "level": i,
               "te_closure": te_closure, "te_ext": 1.0 if te_closure == "arc" else float(te_ext),
               "normal_angle_deg": float(lv("normal_angle_deg", i)), "local_min_size": float(lv("local_min_size", i)),
               "face_growth": float(r.get("face_growth", 1.1)), "h1": h1, "layers": n,
               "inflation_growth": float(r["inflation_growth"]), "face_size": float(lv("face_size", i))}
        if lv("wall_divisions", i):
            run.update(ref_wall_divisions=int(lv("wall_divisions", i)), ref_wall_bias=float(r.get("bias", 10.0)),
                       ref_te_divisions=int(r.get("te_divisions", 16)))
        out.append(run)
    return out


def family_runs(cfg: SMConfig, candidate: int, c: dict) -> list[dict]:
    m = candidate_mesh(cfg, c)
    return [{"kind": "family", "candidate": candidate, "level": i, "face_size": float(p4), **m}
            for i, p4 in enumerate(cfg.levels)]


# ---------------------------------------------------------------------------
# wall post-processing


def naca2412_camber(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x < 0.4, 0.02 / 0.16 * (0.8 * x - x**2), 0.02 / 0.36 * (0.2 + 0.8 * x - x**2))


def wall_post(wall: dict[str, list[float]]) -> dict:
    """Cp at the declared stations, suction peak and y+ per surface from the wall export."""
    keys = {k.lower(): k for k in wall}
    x = np.array(wall[keys.get("x-coordinate", "x-coordinate")])
    y = np.array(wall[keys.get("y-coordinate", "y-coordinate")])
    cp = np.array(wall[next(k for k in wall if "pressure-coef" in k.lower())])
    yp = np.array(wall[next(k for k in wall if "y-plus" in k.lower())])
    up = y >= naca2412_camber(x)
    out: dict[str, Any] = {"nodes": int(len(x))}
    for side, m in (("upper", up), ("lower", ~up)):
        inside = m & (x <= 1.0)
        o = np.argsort(x[inside])
        xs, cps = x[inside][o], cp[inside][o]
        out["cp_" + side] = [float(v) for v in np.interp(CP_MID, xs, cps)]
        out["cp_le_" + side] = [float(v) for v in np.interp(CP_LE, xs, cps)]
        out["cpmin_" + side] = float(cps.min())
        band = m & (x > 0.01) & (x < 0.99)
        v = yp[band]
        out["yplus_" + side] = {"min": float(v.min()), "median": float(np.median(v)), "max": float(yp[m].max()),
                                "frac_in_band": float(np.mean((v >= 1.0) & (v <= 5.0))),
                                "frac_below_1": float(np.mean(v < 1.0)), "frac_above_5": float(np.mean(v > 5.0))}
    out["cpmin"] = min(out["cpmin_upper"], out["cpmin_lower"])
    return out


def wall_faces(msh_path: Path) -> int | None:
    """Number of wall faces on the airfoil (= chordwise wall resolution, both sides and TE)."""
    try:
        m = read_msh(msh_path)
        for zid, (_t, name) in m.zone_names.items():
            if name == "airfoil" and zid in m.face_zones:
                return len(m.face_zones[zid].nodes)
    except Exception as e:
        log.warning("wall face count failed: %s", e)
    return None


# ---------------------------------------------------------------------------
# the declared M2 rule and the family score


def pair_check(coarse: dict, fine: dict, crit: dict = CRITERIA) -> dict:
    """Changes from the coarser to the finer mesh, % relative to the finer one."""
    d = {"dcl_pct": 100.0 * (fine["cl"] - coarse["cl"]) / fine["cl"],
         "dcd_pct": 100.0 * (fine["cd"] - coarse["cd"]) / fine["cd"]}
    wc, wf = coarse["wall"], fine["wall"]
    d["dcp_mid"] = max(max(abs(a - b) for a, b in zip(wc["cp_" + s], wf["cp_" + s])) for s in ("upper", "lower"))
    d["dcp_le"] = max(max(abs(a - b) for a, b in zip(wc["cp_le_" + s], wf["cp_le_" + s])) for s in ("upper", "lower"))
    d["dcpmin_pct"] = 100.0 * (wf["cpmin"] - wc["cpmin"]) / abs(wf["cpmin"])
    d["passes"] = (abs(d["dcl_pct"]) <= crit["dcl_pct"] and abs(d["dcd_pct"]) <= crit["dcd_pct"]
                   and d["dcp_mid"] <= crit["dcp_mid"] and d["dcp_le"] <= crit["dcp_le"]
                   and abs(d["dcpmin_pct"]) <= crit["dcpmin_pct"])
    return d


def select_mesh(levels: list[dict], crit: dict = CRITERIA) -> tuple[int | None, list[dict]]:
    """Index (in cell order) of the coarsest mesh of the first three consecutive converged meshes
    whose two adjacent pairs both pass; None if there is no such triple."""
    pairs = [pair_check(levels[i], levels[i + 1], crit) for i in range(len(levels) - 1)]
    for i in range(len(levels) - 2):
        if all(levels[j].get("converged") for j in (i, i + 1, i + 2)) and pairs[i]["passes"] and pairs[i + 1]["passes"]:
            return i, pairs
    return None, pairs


def run_record(r: dict) -> dict | None:
    """Family/reference run row from Supabase -> the fields the scoring needs."""
    if r.get("status") != "done" or r.get("cl") is None:
        return None
    sm = (r.get("info") or {}).get("sm") or {}
    if "wall" not in sm:
        return None
    return {"cl": r["cl"], "cd": r["cd"], "cells": r["cells"], "converged": bool(r.get("converged")),
            "wall": sm["wall"], "face_size": r["params"].get("face_size"), "level": r["params"].get("level"),
            "max_skewness": r.get("max_skewness"), "wall_faces": sm.get("wall_faces")}


def reference_value(runs: list[dict], ref_key: str) -> dict | None:
    recs = [run_record(r) for r in runs if r["params"].get("kind") == "reference" and r["params"].get("ref_key") == ref_key]
    recs = sorted([x for x in recs if x and x["converged"]], key=lambda x: x["cells"])
    if not recs:
        return None
    fin = recs[-1]
    out = {"cl": fin["cl"], "cd": fin["cd"], "cells": fin["cells"], "levels": len(recs)}
    if len(recs) >= 2:
        out["dcl_pct"] = 100.0 * (fin["cl"] - recs[-2]["cl"]) / fin["cl"]
        out["dcd_pct"] = 100.0 * (fin["cd"] - recs[-2]["cd"]) / fin["cd"]
    return out


def family_metrics(levels: list[dict], ref: dict | None, cell_limit: int = 1_000_000) -> dict:
    levels = sorted(levels, key=lambda x: x["cells"])
    m: dict[str, Any] = {"n_levels": len(levels), "cells": [x["cells"] for x in levels],
                         "cl": [x["cl"] for x in levels], "cd": [x["cd"] for x in levels],
                         "wall_faces": [x.get("wall_faces") for x in levels],
                         "all_converged": all(x["converged"] for x in levels)}
    if len(levels) < 3:
        m["selected"] = None
        return m
    sel, pairs = select_mesh(levels)
    m["pairs"] = [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in p.items()} for p in pairs]
    m["selected"] = sel
    cd = np.array(m["cd"])
    dcd = np.diff(cd)
    m["cd_total_variation"] = float(np.abs(dcd).sum() / cd[-1])
    m["cd_nonmono"] = float((np.abs(dcd).sum() - abs(dcd.sum())) / cd[-1])
    m["cd_coarse_fine_pct"] = float(100.0 * (cd[0] - cd[-1]) / cd[-1])
    if sel is not None:
        s = levels[sel]
        m["selected_face_size"] = s["face_size"]
        m["cells_sel"] = s["cells"]
        m["cl_sel"], m["cd_sel"] = s["cl"], s["cd"]
        w = s["wall"]
        m["yplus_sel"] = {k: w["yplus_" + k] for k in ("upper", "lower")}
        m["frac_in_band_sel"] = 0.5 * (w["yplus_upper"]["frac_in_band"] + w["yplus_lower"]["frac_in_band"])
        m["yplus_max_sel"] = max(w["yplus_upper"]["max"], w["yplus_lower"]["max"])
        m["max_skewness_sel"] = s.get("max_skewness")
    fin = levels[-1]
    m["cd_fin"], m["cl_fin"] = fin["cd"], fin["cl"]
    if ref:
        m["ref"] = ref
        m["cd_err_fin_pct"] = 100.0 * (fin["cd"] - ref["cd"]) / ref["cd"]
        m["cl_err_fin_pct"] = 100.0 * (fin["cl"] - ref["cl"]) / ref["cl"]
        if sel is not None:
            m["cd_err_sel_pct"] = 100.0 * (m["cd_sel"] - ref["cd"]) / ref["cd"]
            m["cl_err_sel_pct"] = 100.0 * (m["cl_sel"] - ref["cl"]) / ref["cl"]
    return m


def family_score(m: dict, weights: dict | None = None) -> float:
    """Lower is better. inf when the family has no valid selection or no reference yet."""
    w = {"cd": 1.0, "cl": 0.5, "mono": 0.5, "band": 0.05, "cells": 0.01, **(weights or {})}
    if m.get("selected") is None or "cd_err_sel_pct" not in m or not m.get("all_converged"):
        return float("inf")
    s = w["cd"] * abs(m["cd_err_sel_pct"]) + w["cl"] * abs(m["cl_err_sel_pct"])
    s += w["mono"] * 100.0 * m["cd_nonmono"]
    s += w["band"] * 100.0 * (1.0 - m["frac_in_band_sel"])
    if m["yplus_max_sel"] > 5.0:
        s += 2.0 * (m["yplus_max_sel"] - 5.0)
    s += w["cells"] * 100.0 * math.log10(max(m["cells_sel"], 1) / 1e4)
    skew = m.get("max_skewness_sel") or 0.0
    if skew > 0.9:                       # degenerate cells (Ansys: > 0.95 unacceptable for CFD)
        s += w.get("skew", 50.0) * (skew - 0.9)
    return float(s)


# ---------------------------------------------------------------------------
# pipeline of one run (called by the worker)


def mesh_args(cfg: SMConfig, p: dict, info: dict) -> dict:
    te_len = next(e["length"] for e in info["edges"] if e["name"] == "te")
    a = {"face_size": float(p["face_size"]), "normal_angle_deg": float(p["normal_angle_deg"]),
         "local_min_size": float(p["local_min_size"]), "face_growth": float(p["face_growth"]),
         "global_size": cfg.global_size,
         # Ansys requires defeature <= min size; V9: 0.5 mm with 1 mm min size
         "defeature": min(cfg.defeature, 0.5 * float(p["local_min_size"]), te_len / 8.0),
         "h1": float(p["h1"]), "layers": int(p["layers"]), "inflation_growth": float(p["inflation_growth"]),
         "groups": info["groups"]}
    for k in ("ref_wall_divisions", "ref_wall_bias", "ref_te_divisions"):
        if p.get(k):
            a[k] = p[k]
    return a


def pipeline(worker, run: dict, p: dict, rdir: Path) -> dict:
    from .sm_fluent import run_sm_fluent

    cfg = sm_config(worker.study.raw)
    geo = SMGeometry(te_closure=p["te_closure"], te_ext=float(p.get("te_ext", 1.0)), chord=cfg.chord)
    dom = build_sm_domain(geo)
    info = dom.write(rdir / "domain.step", rdir / "domain.json")
    if worker.mesher is None:
        from .mesh import WorkbenchMesher
        worker.mesher = WorkbenchMesher(worker.workdir / "workbench")
    margs = mesh_args(cfg, p, info)
    t = time.time()
    try:
        stats = worker.mesher.mesh(rdir / "domain.step", info, margs, rdir / "mesh.msh", mode="2d", script=SM_MESH_SCRIPT)
    except Exception:
        # a mesher crash can leave Workbench in a bad state: start a fresh session for the next run
        try:
            worker.mesher.close()
        finally:
            worker.mesher = None
        raise
    cells = int(stats.get("elements") or 0)
    nwall = wall_faces(rdir / "mesh.msh")
    patch: dict[str, Any] = {
        "mesh_s": round(time.time() - t, 1), "cells": cells, "nodes": stats.get("nodes"),
        "max_skewness": (stats.get("skewness") or {}).get("max"),
        "avg_skewness": (stats.get("skewness") or {}).get("avg"),
        "first_layer_height": p["h1"],
        "info": {"sm": {"wall_faces": nwall, "te_tip_x": dom.te_tip_x, "readback": stats.get("readback"), "controls": stats.get("controls"),
                        "set_log": stats.get("set_log"), "mesh_messages": stats.get("messages"),
                        "aspect_ratio": stats.get("aspect_ratio"), "orthogonal": stats.get("orthogonal")}},
    }
    if cells > cfg.cell_limit:
        patch.update(status="skipped", error=f"{cells} cells exceed the cell limit ({cfg.cell_limit})")
        return patch
    fp = {"mode": "2d", "device": "cpu", "processes": cfg.processes, "precision": "double", "aoa": cfg.aoa,
          "chunk": cfg.chunk, "min_iterations": cfg.min_iterations, "max_iterations": cfg.max_iterations,
          "window": cfg.window, "tol_cl": cfg.tol_cl, "tol_cd": cfg.tol_cd, "tol_monitor": cfg.tol_monitor,
          "tol_mdot": cfg.tol_mdot, "chord": cfg.chord, "velocity": cfg.velocity, "density": cfg.density,
          "viscosity": cfg.viscosity, "turbulent_intensity": cfg.turbulent_intensity,
          "turbulent_viscosity_ratio": cfg.turbulent_viscosity_ratio}
    res = run_sm_fluent(rdir / "mesh.msh", rdir / "fluent", fp, timeout_s=cfg.timeout_min * 60)
    patch["solve_s"] = res.get("solve_s") or res.get("wall_s")
    patch["min_orth_quality"] = res.get("min_orth_quality")
    sm = patch["info"]["sm"]
    sm["window"] = res.get("window")
    sm["residuals"] = res.get("residuals")
    sm["fluent_warnings"] = res.get("warnings")
    if res.get("cl") is not None:
        patch.update(cl=res["cl"], cd=res["cd"], converged=bool(res.get("converged")),
                     iterations=res.get("iterations"), yplus_max=res.get("yplus_max"))
    if res.get("wall"):
        try:
            sm["wall"] = wall_post(res["wall"])
            patch["yplus_avg"] = 0.5 * (sm["wall"]["yplus_upper"]["median"] + sm["wall"]["yplus_lower"]["median"])
        except Exception as e:
            sm["wall_error"] = repr(e)[:300]
    if res.get("ok") and "wall" in sm:
        patch["status"] = "done"
    else:
        patch["status"] = "failed"
        patch["error"] = ((res.get("error") or sm.get("wall_error") or "")[-1500:] + "\n"
                          + (res.get("transcript_tail") or "")[-800:])
    return patch


# ---------------------------------------------------------------------------
# candidates in Supabase


def candidate_params_key(c: dict) -> str:
    return hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


def evaluate_candidate(sb, study_id: str, cand: dict, runs: list[dict], cfg: SMConfig) -> dict:
    mine = [r for r in runs if r["params"].get("kind") == "family" and r["params"].get("candidate") == cand["idx"]]
    terminal = all(r["status"] in ("done", "failed", "skipped") for r in mine) and len(mine) > 0
    recs = [x for x in (run_record(r) for r in mine) if x]
    p0 = mine[0]["params"] if mine else {}
    ref = reference_value(runs, geometry_key(p0.get("te_closure", "arc"), p0.get("te_ext", 1.0))) if mine else None
    m = family_metrics(recs, ref, cfg.cell_limit)
    m["failed_levels"] = [r["params"].get("level") for r in mine if r["status"] in ("failed", "skipped")]
    score = family_score(m, cfg.weights) if terminal else None
    status = "queued"
    if terminal:
        status = "done" if score is not None and math.isfinite(score) else ("waiting_ref" if ref is None and recs else "failed")
    patch = {"status": status, "metrics": m, "score": score if score is not None and math.isfinite(score) else None,
             "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    sb.update("candidates", {"study_id": study_id, "idx": cand["idx"]}, patch)
    return {**cand, **patch}


def queue_candidates(sb, study_row: dict, cfg: SMConfig, cands: list[dict], phase: str, runs: list[dict]) -> int:
    """Insert candidates (+ any missing reference runs) and their family runs."""
    from .cli import _queue

    sid = study_row["id"]
    have = sb.select("candidates", study_id=f"eq.{sid}", select="idx", order="idx.desc", limit="1")
    nxt = (have[0]["idx"] + 1) if have else 0
    refs_have = {r["params"].get("ref_key") for r in runs if r["params"].get("kind") == "reference"}
    n = 0
    for c in cands:
        m = candidate_mesh(cfg, c)
        key = geometry_key(m["te_closure"], m["te_ext"])
        try:
            sb.insert("candidates", {"study_id": sid, "idx": nxt, "phase": phase, "params": {**c, "_mesh": m}})
        except Exception as e:  # another worker took this idx first
            log.info("candidate %s not inserted (%s)", nxt, str(e)[:120])
            return n
        if key not in refs_have:
            n += _queue(sb, sid, reference_runs(cfg, m["te_closure"], m["te_ext"]), "reference")
            refs_have.add(key)
        n += _queue(sb, sid, family_runs(cfg, nxt, c), phase)
        nxt += 1
    return n


def lhs_candidates(cfg: SMConfig, n: int, seed: int) -> list[dict]:
    from scipy.stats import qmc

    if not cfg.space or n <= 0:
        return []
    u = qmc.LatinHypercube(d=len(cfg.space), seed=seed, optimization="random-cd").random(n)
    return [{p.name: p.from_unit(float(x)) for p, x in zip(cfg.space, row)} for row in u]


def optimise_candidates(cfg: SMConfig, cands: list[dict], n: int, seed: int) -> list[dict]:
    """Optuna TPE over the scored candidates; queued ones count as pending."""
    import optuna
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dists = {}
    for p in cfg.space:
        if p.kind == "choice":
            dists[p.name] = CategoricalDistribution(p.choices)
        elif p.kind == "int":
            dists[p.name] = IntDistribution(int(p.low), int(p.high))
        else:
            dists[p.name] = FloatDistribution(p.low, p.high, log=p.kind == "log")
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    for c in cands:
        params = {k: c["params"][k] for k in dists if k in c["params"]}
        if len(params) != len(dists):
            continue
        if c["status"] == "done" and c.get("score") is not None:
            val = float(c["score"])
        elif c["status"] == "failed":
            val = 1e3
        else:
            continue
        try:
            st.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=val))
        except ValueError:
            continue
    out = []
    for _ in range(n):
        t = st.ask(dists)
        out.append(dict(t.params))
        st.tell(t, state=optuna.trial.TrialState.FAIL)
    return out


def after_run(worker, run: dict) -> None:
    """Score the candidate when its family is complete; stop a candidate whose mesh fails."""
    p = run["params"]
    sb = worker.sb
    sid = worker.study_row["id"]
    runs = sb.select("runs", study_id=f"eq.{sid}", order="idx.asc", limit="100000")
    cfg = sm_config(worker.study.raw)
    this = next((r for r in runs if r["id"] == run["id"]), None)
    if p.get("kind") == "family" and this and this["status"] in ("failed", "skipped"):
        # a failed level breaks the family: drop the finer levels of this candidate
        for r in runs:
            q = r["params"]
            if (q.get("kind") == "family" and q.get("candidate") == p["candidate"] and r["status"] == "pending"
                    and q.get("level", 0) > p.get("level", 0)):
                sb.update("runs", {"id": r["id"]}, {"status": "skipped", "error": f"level {p.get('level')} failed"})
                r["status"] = "skipped"
    cands = sb.select("candidates", study_id=f"eq.{sid}", order="idx.asc", limit="10000")
    todo = []
    if p.get("kind") == "family":
        todo = [c for c in cands if c["idx"] == p["candidate"]]
    elif p.get("kind") == "reference":
        key = p.get("ref_key")
        todo = [c for c in cands if c["status"] in ("queued", "waiting_ref")
                and geometry_key(c["params"]["_mesh"]["te_closure"], c["params"]["_mesh"]["te_ext"]) == key]
    for c in todo:
        evaluate_candidate(sb, sid, c, runs, cfg)


def refill(worker) -> int:
    """Queue empty: let Optuna propose the next candidates (auto_batch > 0)."""
    cfg = sm_config(worker.study.raw)
    if cfg.auto_batch <= 0 or not cfg.space:
        return 0
    sb = worker.sb
    sid = worker.study_row["id"]
    cands = sb.select("candidates", study_id=f"eq.{sid}", order="idx.asc", limit="10000")
    if any(c["status"] == "queued" for c in cands):
        return 0
    runs = sb.select("runs", study_id=f"eq.{sid}", order="idx.asc", limit="100000")
    new = optimise_candidates(cfg, cands, cfg.auto_batch, seed=len(cands))
    return queue_candidates(sb, worker.study_row, cfg, new, "opt", runs)
