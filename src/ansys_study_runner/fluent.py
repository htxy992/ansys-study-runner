"""Fluent as a separate batch process per run, driven by a Python journal (settings API).

A crash or hang only costs that run: the process tree is killed after a timeout. The journal
writes its results as JSON; the runner never parses the console.

CPU: 2D double precision (2ddp). GPU (CUDA on NVIDIA, e.g. RTX 3060 Mobile): the Fluent GPU
solver is 3D only, so the case is a one-cell-thick slab (mode "slab") launched with -gpu.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger("ansys_study_runner.fluent")

# Runs inside Fluent's own CPython (3.10 in 2026 R1), where `solver` is the session object.
JOURNAL = r'''
import json, math, os, time, traceback
P = json.loads(r"""__PARAMS__""")
res = {"ok": False, "points": [], "warnings": [], "t_start": time.time()}

def save():
    tmp = P["out"] + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, P["out"])

def soft(label, fn):
    try:
        fn()
    except Exception as e:
        res["warnings"].append("%s: %s" % (label, str(e)[:200]))

def first_number(v):
    """report_definitions.compute() returns nested lists/dicts; take the first float."""
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        for x in v.values():
            r = first_number(x)
            if r is not None:
                return r
    if isinstance(v, (list, tuple)):
        for x in v:
            r = first_number(x)
            if r is not None:
                return r
    return None

def compute(names):
    out = {}
    raw = rd.compute(report_defs=list(names))
    for item in raw if isinstance(raw, list) else [raw]:
        if isinstance(item, dict):
            for k, v in item.items():
                out[k] = first_number(v)
    return out

st = solver.settings
try:
    st.file.read_case(file_name=P["mesh"])
    dim3 = P["mode"] == "slab"
    rd = st.solution.report_definitions
    zones = list(st.setup.cell_zone_conditions.fluid.get_object_names())
    rd.volume["oq"] = {"report_type": "volume-min", "field": "orthogonal-quality", "cell_zones": zones}
    rd.volume["vmin"] = {"report_type": "volume-min", "field": "cell-volume", "cell_zones": zones}

    vis = st.setup.models.viscous
    if P["turbulence_model"] == "spalart-allmaras":
        vis.model = "spalart-allmaras"
    else:
        vis.model = "k-omega"
        vis.k_omega_model = "sst"

    air = st.setup.materials.fluid["air"]
    air.density = {"option": "value", "value": P["density"]}
    air.viscosity = {"option": "value", "value": P["viscosity"]}

    inlet = st.setup.boundary_conditions.velocity_inlet["inlet"]
    inlet.momentum.velocity_specification_method = "Components"
    for bc in (inlet, st.setup.boundary_conditions.pressure_outlet["outlet"]):
        soft("turbulence spec", lambda: setattr(bc.turbulence, "turbulence_specification", "Intensity and Viscosity Ratio"))
        soft("intensity", lambda: setattr(bc.turbulence, "turbulent_intensity", P["turbulent_intensity"]))
        soft("viscosity ratio", lambda: setattr(bc.turbulence, "turbulent_viscosity_ratio", P["turbulent_viscosity_ratio"]))

    c, U = P["chord"], P["velocity"]
    ref = st.setup.reference_values
    depth = P.get("span") or 1.0
    ref.area = c * depth
    ref.length = c
    ref.velocity = U
    ref.density = P["density"]
    ref.viscosity = P["viscosity"]
    if dim3:
        soft("depth", lambda: setattr(ref, "depth", depth))

    soft("coupled", lambda: setattr(st.solution.methods.p_v_coupling, "flow_scheme", "Coupled"))

    def vec(x, y):
        return [x, y, 0.0] if dim3 else [x, y]

    rd.lift["cl"] = {"zones": ["airfoil"], "force_vector": vec(0.0, 1.0)}
    rd.drag["cd"] = {"zones": ["airfoil"], "force_vector": vec(1.0, 0.0)}
    rd.moment["cm"] = {"zones": ["airfoil"], "mom_center": [0.25 * c, 0.0, 0.0], "mom_axis": [0.0, 0.0, 1.0]}
    rd.surface["yp_avg"] = {"report_type": "surface-areaavg", "field": "y-plus", "surface_names": ["airfoil"]}
    rd.surface["yp_max"] = {"report_type": "surface-facetmax", "field": "y-plus", "surface_names": ["airfoil"]}
    for name in ("cl", "cd", "cm"):
        soft("coefficient " + name, lambda: setattr(getattr(rd, {"cl": "lift", "cd": "drag", "cm": "moment"}[name])[name],
                                                    "report_output_type", {"cl": "Lift Coefficient", "cd": "Drag Coefficient", "cm": "Moment Coefficient"}[name]))
    # convergence is judged on Cl/Cd below; residual criteria must not stop the iterations early
    eqs = st.solution.monitor.residual.equations
    for eq in list(eqs.get_object_names()):
        soft("residual " + eq, lambda: setattr(eqs[eq], "absolute_criteria", 1e-12))

    initialized = False
    for aoa in P["aoa"]:
        a = math.radians(aoa)
        ux, uy = U * math.cos(a), U * math.sin(a)
        inlet.momentum.velocity_components = [ux, uy, 0.0] if dim3 else [ux, uy]
        rd.lift["cl"].force_vector = vec(-math.sin(a), math.cos(a))
        rd.drag["cd"].force_vector = vec(math.cos(a), math.sin(a))
        if not initialized:
            st.solution.initialization.hybrid_initialize()
            initialized = True
            q = compute(["oq", "vmin"])
            res["min_orth_quality"] = q.get("oq")
            res["min_cell_volume"] = q.get("vmin")
            if q.get("vmin") is not None and q["vmin"] <= 0:
                raise RuntimeError("mesh has cells with non-positive volume (min %g)" % q["vmin"])

        t0 = time.time()
        hist, it, conv = [], 0, False
        while it < P["max_iterations"]:
            st.solution.run_calculation.iterate(iter_count=P["chunk"])
            it += P["chunk"]
            v = compute(["cl", "cd", "cm"])
            if any(x is None or x != x or abs(x) > 1e6 for x in v.values()):
                raise RuntimeError("diverged at iteration %d: %s" % (it, v))
            hist.append(v)
            if len(hist) >= 3:
                ok = True
                for k in ("cl", "cd"):
                    scale = max(abs(hist[-1][k]), 0.01 if k == "cl" else 1e-4)
                    if max(abs(hist[-1][k] - hist[-2][k]), abs(hist[-2][k] - hist[-3][k])) / scale > P["tolerance"]:
                        ok = False
                if ok:
                    conv = True
                    break
        # Not settled (e.g. slight shedding at a blunt TE): report the mean of the last samples and
        # how much they still move, so the study can decide what counts as converged.
        tail = hist[-6:]
        mean = {k: sum(h[k] for h in tail) / len(tail) for k in ("cl", "cd", "cm")}
        amp = {k: (max(h[k] for h in tail) - min(h[k] for h in tail)) / max(abs(mean[k]), 1e-4) for k in ("cl", "cd")}
        final = hist[-1] if conv else mean
        loose = conv or (amp["cl"] < P["loose_tolerance"] and amp["cd"] < P["loose_tolerance"])
        y = compute(["yp_avg", "yp_max"])
        pt = {"aoa": aoa, "cl": final["cl"], "cd": final["cd"], "cm": final["cm"],
              "yplus_avg": y.get("yp_avg"), "yplus_max": y.get("yp_max"), "iterations": it, "converged": conv,
              "converged_loose": loose, "cl_amp": amp["cl"], "cd_amp": amp["cd"],
              "history": hist[-30:], "solve_s": round(time.time() - t0, 1)}
        res["points"].append(pt)
        save()
    res["ok"] = True
except Exception:
    res["error"] = traceback.format_exc()[-3000:]
res["t_end"] = time.time()
save()
for fn in (lambda: solver.exit(), lambda: st.file.stop_journal(), lambda: exit()):
    try:
        fn()
    except BaseException:
        pass
'''


def find_fluent(root: str | None = None) -> str:
    """fluent.exe of the newest local install, or `fluent` on PATH (Linux)."""
    if root:
        return root
    env = os.environ.get("FLUENT_EXE")
    if env:
        return env
    if sys.platform == "win32":
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "ANSYS Inc"
        cands = sorted(base.glob("*/v*/fluent/ntbin/win64/fluent.exe")) + sorted(base.glob("v*/fluent/ntbin/win64/fluent.exe"))
        if cands:
            return str(cands[-1])
    exe = shutil.which("fluent")
    if exe:
        return exe
    for p in sorted(Path("/usr/ansys_inc").glob("v*/fluent/bin/fluent")) + sorted(Path("/ansys_inc").glob("v*/fluent/bin/fluent")):
        return str(p)
    raise FileNotFoundError("Fluent not found; set FLUENT_EXE")


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def launch_args(exe: str, journal: Path, mode: str, device: str, processes: int, precision: str,
                gpu_ids: str | None = None) -> list[str]:
    dim = "3d" if mode == "slab" else "2d"
    version = dim + ("dp" if precision == "double" else "")
    args = [exe, version, "-i", str(journal)]
    if device == "gpu":
        if mode != "slab":
            raise ValueError("The Fluent GPU solver is 3D only; use mode = \"slab\" for device = \"gpu\".")
        args.append("-gpu" if not gpu_ids else "-gpu=%s" % gpu_ids)
        args.append("-t%d" % max(1, processes))
    else:
        args.append("-t%d" % max(1, processes))
    if sys.platform == "win32":
        args += ["-hidden", "-wait"]
    else:
        args += ["-g"]
    return args


def run_fluent(mesh: Path, workdir: Path, params: dict, timeout_s: float = 3600, exe: str | None = None) -> dict:
    """Run one case; returns the journal's result dict plus timing and the transcript tail on failure."""
    return run_journal(mesh, workdir, JOURNAL, params, timeout_s=timeout_s, exe=exe)


def run_journal(mesh: Path, workdir: Path, template: str, params: dict, timeout_s: float = 3600,
                exe: str | None = None) -> dict:
    """Run a journal template (with __PARAMS__) in a separate Fluent process; see run_fluent."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / "fluent_result.json"
    out.unlink(missing_ok=True)
    p = dict(params)
    p["mesh"] = str(Path(mesh).resolve()).replace("\\", "/")
    p["out"] = str(out.resolve()).replace("\\", "/")
    journal = workdir / "run_fluent.py"
    journal.write_text(template.replace("__PARAMS__", json.dumps(p)), encoding="utf-8")
    args = launch_args(find_fluent(exe), journal, p["mode"], p.get("device", "cpu"), p.get("processes", 4),
                       p.get("precision", "double"), p.get("gpu_ids"))
    log.info("Fluent: %s", " ".join(args[1:]))
    kw = {"cwd": str(workdir), "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if sys.platform != "win32":
        kw["start_new_session"] = True
    t0 = time.time()
    proc = subprocess.Popen(args, **kw)
    result: dict | None = None
    finished_at = None
    while True:
        time.sleep(2)
        if out.exists():
            try:
                result = json.loads(out.read_text(encoding="utf-8"))
            except ValueError:
                result = None
            if result and "t_end" in result:
                finished_at = finished_at or time.time()
        if proc.poll() is not None:
            break
        if finished_at and time.time() - finished_at > 30:
            _kill_tree(proc)  # results are in; Fluent did not exit by itself
            break
        if time.time() - t0 > timeout_s:
            _kill_tree(proc)
            result = result or {}
            result["ok"] = False
            result["error"] = "timeout after %d s" % timeout_s
            break
    time.sleep(1)
    for f in workdir.glob("cleanup-fluent-*"):
        f.unlink(missing_ok=True)
    result = result or {"ok": False, "error": "Fluent exited without writing results (exit code %s)" % proc.returncode}
    result["wall_s"] = round(time.time() - t0, 1)
    trn = sorted(workdir.glob("*.trn"), key=lambda f: f.stat().st_mtime)
    if trn and result.get("ok"):
        text = trn[-1].read_text(errors="replace")
        # Fluent echoes the journal into the transcript, so match Fluent's own message formats only.
        for pat in (r"Error at Node \d+: floating point exception", r"WARNING: \d+ cells with non-positive volume",
                    r"Divergence detected in AMG solver"):
            hit = re.search(pat, text)
            if hit:
                result["ok"] = False
                result["error"] = "Fluent reported '%s' (see %s)" % (hit.group(0), trn[-1].name)
                break
    if not result.get("ok"):
        trn = sorted(workdir.glob("*.trn"), key=lambda f: f.stat().st_mtime)
        if trn:
            result["transcript_tail"] = "\n".join(trn[-1].read_text(errors="replace").splitlines()[-40:])
    return result


def detect_gpu() -> dict:
    """NVIDIA GPU and CUDA driver via nvidia-smi (empty dict when there is none)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        q = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version,compute_cap",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        head = subprocess.run([exe], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    gpus = [dict(zip(("name", "memory", "driver", "compute_capability"), [x.strip() for x in line.split(",")]))
            for line in q.stdout.strip().splitlines() if line.strip()]
    cuda = None
    for tok in head.split("CUDA Version:")[1:2]:
        cuda = tok.split()[0]
    return {"gpus": gpus, "cuda": cuda}
