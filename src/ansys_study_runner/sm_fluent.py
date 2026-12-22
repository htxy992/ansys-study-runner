"""Fluent journal for SM runs: the V9 setup of the project, read back from the V9 DP0 case.

Pressure-based coupled with the pseudo-transient (global time step, automatic, conservative)
method; least-squares cell-based gradients; second-order pressure and second-order upwind
momentum, k and omega; SST k-omega with production limiter, transition and energy off.
Air 1.225 kg/m3, 1.79e-5 Pa s; velocity components at the inlet edges, TI 1 %, VR 10; outlet 0 Pa
gauge with backflow TI 1 %, VR 10; reference values 1.225 kg/m3, 43.84 m/s, area 1, length 1.

Monitors as in V9: cl, cd, net mass flow through all boundaries, area-averaged u, v, k, omega at
the outlet, written every iteration to a report file. The run stops as soon as all monitors are
stable over the final `window` iterations (at least `min_iterations`), else after
`max_iterations`. The wall is exported (x, y, Cp, y+, wall shear) for the Cp and y+ checks.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

SM_JOURNAL = r'''
import json, math, os, re, time, traceback
P = json.loads(r"""__PARAMS__""")
res = {"ok": False, "warnings": [], "t_start": time.time()}

def save():
    tmp = P["out"] + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, P["out"])

def soft(label, fn):
    try:
        return fn()
    except Exception as e:
        res["warnings"].append("%s: %s" % (label, str(e)[:200]))

def read_report(path):
    names, rows = None, []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if '"' in s:
                toks = re.findall(r'"([^"]*)"', s)
                if len(toks) > 2:
                    names = toks
                continue
            parts = s.replace("(", " ").replace(")", " ").split()
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    return names, rows

def window_stats(names, rows, w):
    tail = rows[-w:]
    out = {}
    for j, n in enumerate(names):
        if n.lower() in ("iteration", "time-step", "flow-time"):
            continue
        col = [r[j] for r in tail if len(r) > j]
        if not col:
            continue
        m = sum(col) / len(col)
        # least-squares drift over the window
        k = len(col)
        xm = (k - 1) / 2.0
        sxx = sum((i - xm) ** 2 for i in range(k)) or 1.0
        slope = sum((i - xm) * (c - m) for i, c in enumerate(col)) / sxx
        out[n] = {"last": col[-1], "mean": m, "range": max(col) - min(col), "drift": slope * (k - 1)}
    return out

st = solver.settings
try:
    st.file.read_case(file_name=P["mesh"])
    rd = st.solution.report_definitions
    zones = list(st.setup.cell_zone_conditions.fluid.get_object_names())
    rd.volume["oq"] = {"report_type": "volume-min", "field": "orthogonal-quality", "cell_zones": zones}
    rd.volume["vmin"] = {"report_type": "volume-min", "field": "cell-volume", "cell_zones": zones}

    vis = st.setup.models.viscous
    vis.model = "k-omega"
    vis.k_omega_model = "sst"
    soft("production limiter", lambda: setattr(vis.options.production_limiter, "enabled", True))
    soft("transition off", lambda: setattr(vis, "transition_module", "none"))

    air = st.setup.materials.fluid["air"]
    air.density = {"option": "value", "value": P["density"]}
    air.viscosity = {"option": "value", "value": P["viscosity"]}

    inlet = st.setup.boundary_conditions.velocity_inlet["inlet"]
    outlet = st.setup.boundary_conditions.pressure_outlet["outlet"]
    inlet.momentum.velocity_specification_method = "Components"
    soft("outlet p", lambda: setattr(outlet.momentum.gauge_pressure, "value", 0.0))
    inlet.turbulence.turbulence_specification = "Intensity and Viscosity Ratio"
    inlet.turbulence.turbulent_intensity = P["turbulent_intensity"]
    inlet.turbulence.turbulent_viscosity_ratio = P["turbulent_viscosity_ratio"]
    outlet.turbulence.turbulence_specification = "Intensity and Viscosity Ratio"
    soft("backflow ti", lambda: setattr(outlet.turbulence, "backflow_turbulent_intensity", P["turbulent_intensity"]))
    soft("backflow vr", lambda: setattr(outlet.turbulence, "backflow_turbulent_viscosity_ratio", P["turbulent_viscosity_ratio"]))

    ref = st.setup.reference_values
    ref.area = P["chord"]
    ref.length = P["chord"]
    ref.velocity = P["velocity"]
    ref.density = P["density"]
    ref.viscosity = P["viscosity"]
    soft("ref p", lambda: setattr(ref, "pressure", 0.0))

    me = st.solution.methods
    me.p_v_coupling.flow_scheme = "Coupled"
    soft("gradient", lambda: setattr(me.spatial_discretization, "gradient_scheme", "least-square-cell-based"))
    for k, v in (("pressure", "second-order"), ("mom", "second-order-upwind"), ("k", "second-order-upwind"),
                 ("omega", "second-order-upwind")):
        soft("disc " + k, lambda k=k, v=v: me.spatial_discretization.discretization_scheme[k].set_state(v))
    soft("pseudo time", lambda: setattr(me.pseudo_time_method.formulation, "coupled_solver", "global-time-step"))

    a = math.radians(P["aoa"])
    U = P["velocity"]
    inlet.momentum.velocity_components = [U * math.cos(a), U * math.sin(a)]
    rd.lift["cl"] = {"zones": ["airfoil"], "force_vector": [-math.sin(a), math.cos(a)]}
    rd.drag["cd"] = {"zones": ["airfoil"], "force_vector": [math.cos(a), math.sin(a)]}
    soft("cl type", lambda: setattr(rd.lift["cl"], "report_output_type", "Lift Coefficient"))
    soft("cd type", lambda: setattr(rd.drag["cd"], "report_output_type", "Drag Coefficient"))
    rd.flux["mdot"] = {"report_type": "flux-massflow", "boundaries": ["inlet", "outlet"]}
    for name, field in (("vx-out", "x-velocity"), ("vy-out", "y-velocity"), ("k-out", "turb-kinetic-energy"),
                        ("omega-out", "specific-diss-rate")):
        rd.surface[name] = {"report_type": "surface-areaavg", "field": field, "surface_names": ["outlet"]}
    rd.surface["yp_max"] = {"report_type": "surface-facetmax", "field": "y-plus", "surface_names": ["airfoil"]}

    mon = st.solution.monitor
    rfile = P["report_file"]
    mon.report_files["rf"] = {"report_defs": ["cl", "cd", "mdot", "vx-out", "vy-out", "k-out", "omega-out"],
                              "file_name": rfile, "frequency": 1}
    eqs = mon.residual.equations
    for eq in list(eqs.get_object_names()):
        soft("residual " + eq, lambda eq=eq: setattr(eqs[eq], "check_convergence", False))

    st.solution.initialization.hybrid_initialize()
    q = rd.compute(report_defs=["oq", "vmin"])
    flat = {}
    for item in (q if isinstance(q, list) else [q]):
        for k2, v2 in item.items():
            flat[k2] = v2[0] if isinstance(v2, (list, tuple)) else v2
    res["min_orth_quality"] = flat.get("oq")
    res["min_cell_volume"] = flat.get("vmin")
    if flat.get("vmin") is not None and flat["vmin"] <= 0:
        raise RuntimeError("mesh has cells with non-positive volume (min %g)" % flat["vmin"])

    t0 = time.time()
    it, conv, stats = 0, False, {}
    W = P["window"]
    while it < P["max_iterations"]:
        st.solution.run_calculation.iterate(iter_count=P["chunk"])
        it += P["chunk"]
        names, rows = read_report(rfile)
        if not names or not rows:
            continue
        last = rows[-1]
        if any(x != x or abs(x) > 1e8 for x in last[1:]):
            raise RuntimeError("diverged at iteration %d: %s" % (it, last))
        if len(rows) >= max(W, P["min_iterations"]):
            stats = window_stats(names, rows, W)
            ok = (stats["cl"]["range"] <= P["tol_cl"] and stats["cd"]["range"] <= P["tol_cd"]
                  and abs(stats["cl"]["drift"]) <= P["tol_cl"] and abs(stats["cd"]["drift"]) <= P["tol_cd"])
            for n2, s2 in stats.items():
                if n2 in ("cl", "cd"):
                    continue
                scale = abs(s2["mean"]) if n2 != "mdot" else 1.0
                tol = P["tol_monitor"] * (scale if n2 != "mdot" else 1.0) if n2 != "mdot" else P["tol_mdot"]
                if s2["range"] > max(tol, 1e-30):
                    ok = False
            res["window"] = stats
            res["iterations"] = it
            save()
            if ok:
                conv = True
                break
    names, rows = read_report(rfile)
    stats = window_stats(names, rows, W) if rows else stats
    res["window"] = stats
    res["iterations"] = it
    res["converged"] = conv
    res["solve_s"] = round(time.time() - t0, 1)
    res["cl"] = stats.get("cl", {}).get("last")
    res["cd"] = stats.get("cd", {}).get("last")
    yp = rd.compute(report_defs=["yp_max"])
    for item in (yp if isinstance(yp, list) else [yp]):
        for k2, v2 in item.items():
            res["yplus_max"] = v2[0] if isinstance(v2, (list, tuple)) else v2
    st.file.export.ascii(file_name=P["wall_file"], surface_name_list=["airfoil"], delimiter="comma",
                         quantities=["pressure-coefficient", "y-plus", "wall-shear", "skin-friction-coef"],
                         location="node")
    if P.get("save_case"):
        soft("save case", lambda: st.file.write_case_data(file_name=P["save_case"]))
    res["ok"] = True
except Exception:
    res["error"] = traceback.format_exc()[-3000:]
res["t_end"] = time.time()
save()
for fn in (lambda: solver.exit(), lambda: exit()):
    try:
        fn()
    except BaseException:
        pass
'''


def read_wall_csv(path: str | Path) -> dict[str, list[float]]:
    """Fluent ASCII export (nodenumber, x-coordinate, y-coordinate, quantities...)."""
    lines = Path(path).read_text(errors="replace").splitlines()
    head = [h.strip() for h in lines[0].split(",")]
    cols: dict[str, list[float]] = {h: [] for h in head}
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) != len(head):
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            continue
        for h, v in zip(head, vals):
            cols[h].append(v)
    return cols


RESID = re.compile(r"^\s*(\d+)\s+" + r"\s+".join([r"([\d.]+e[+-]\d+)"] * 5) + r"\s", re.M)


def residual_window(transcript: str, window: int) -> dict:
    """Scaled residuals over the final window, from the transcript. drift: decades over the window."""
    rows = [[float(x) for x in m.groups()] for m in RESID.finditer(transcript)][-window:]
    if len(rows) < 10:
        return {}
    a = np.array(rows)
    out = {}
    for j, name in enumerate(("continuity", "x-velocity", "y-velocity", "k", "omega"), 1):
        y = np.log10(np.maximum(a[:, j], 1e-30))
        out[name] = {"last": float(a[-1, j]), "min": float(a[:, j].min()), "max": float(a[:, j].max()),
                     "drift": float(np.polyfit(np.arange(len(y)), y, 1)[0] * (len(y) - 1))}
    return out


def residuals_stable(res: dict) -> bool:
    """Brief: all scaled residuals stable over the final window, so neither rising nor still falling.
    Noise near machine precision does not count."""
    return not any(abs(v["drift"]) > 0.5 and v["max"] > 1e-5 for v in res.values())


def _solve(mesh: Path, workdir: Path, p: dict, timeout_s: float, exe: str | None) -> dict:
    from . import fluent as fl

    for f in (workdir / "rfile.out", workdir / "wall.csv"):
        f.unlink(missing_ok=True)
    res = fl.run_journal(mesh, workdir, SM_JOURNAL, p, timeout_s=timeout_s, exe=exe)
    trn = sorted(workdir.glob("*.trn"), key=lambda f: f.stat().st_mtime)
    if trn:
        res["residuals"] = residual_window(trn[-1].read_text(errors="replace"), int(p["window"]))
    res["residuals_stable"] = residuals_stable(res.get("residuals") or {})
    return res


def run_sm_fluent(mesh: Path, workdir: Path, params: dict, timeout_s: float, exe: str | None = None) -> dict:
    """Run one SM case with the generic process handling of fluent.run_fluent."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    p = dict(params)
    p["report_file"] = str((workdir / "rfile.out").resolve()).replace("\\", "/")
    p["wall_file"] = str((workdir / "wall.csv").resolve()).replace("\\", "/")
    res = _solve(mesh, workdir, p, timeout_s, exe)
    if res.get("converged") and not res["residuals_stable"] and int(p["min_iterations"]) < int(p["max_iterations"]):
        # monitors are stable but a residual still moves: judge it again at the iteration limit
        res = _solve(mesh, workdir, {**p, "min_iterations": p["max_iterations"]}, timeout_s, exe)
    if not res.get("residuals_stable", True):
        res["converged"] = False
    wall = workdir / "wall.csv"
    if res.get("ok") and wall.exists():
        res["wall"] = read_wall_csv(wall)
    return res
