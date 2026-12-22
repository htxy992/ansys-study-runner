"""SM mode: search for better brief-conform mesh settings for the Systems Modelling NACA 2412 project.

What the brief fixes (Atenea LAB project, Milestones 1-2) and the runner never changes:
  UIUC profile with all file points, C-domain (R 12.5 m about the TE, outlet 12.5 m behind it),
  air and inlet conditions, SST k-omega, the V9 solver setup, Quadrilateral Dominant with All Quad,
  ONE Face Sizing on the whole fluid face with Capture Curvature, Inflation on the airfoil edges,
  no edge/wake/sphere sizing, y+ band 1..5, and the mesh family: only the Face Sizing Element
  Size (P4) varies, everything else is fixed.

What the brief leaves to the team (chosen once, recorded, then fixed) - the search space:
  Curvature Normal Angle and Local Min Size, the sizing growth rate, the shape of the
  trailing-edge closure (sm_geometry.py), and the Inflation design (h1 from a design y+, growth).

A candidate is one set of those fixed settings. For each candidate the runner solves the whole
P4 family at 6 deg (one run per P4), applies the team's declared M2 rule (M2_criteria_declared.md)
to select a mesh, and scores the family against the mesh-converged result of the same geometry
(refmesh.py: an independent mesher, never part of a family):
  - error of CD and CL, half for the selected mesh and half averaged over the family. Two meshes
    with the same settings can differ by 3 % in CD (V9 DP0 rebuilt: 7602 instead of 7448 cells),
    so a single good mesh may be luck; a good family is not,
  - whether drag converges monotonically along the family,
  - how much of the wall lies in the brief's y+ band 1..5 (and that 8 deg would not leave it),
  - how many neighbouring meshes pass the declared rule, iterative scatter included, and whether a
    mesh can be selected at all,
  - cells and skewness of the selected mesh, and P4 levels that failed or did not converge.
Agreement with the wind tunnel or XFOIL is deliberately NOT part of the score: tuning the mesh
towards the validation data would make the later comparison meaningless.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import Param
from .msh import read_msh, wall_layers
from .refmesh import LEVELS, build_reference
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
    "te_ext": 1.0,                # reach behind x = 1 in half gaps
    "te_n": 2.0,                  # superellipse exponent
    "te_asym": 0.0,
    "te_tilt": 0.0,
    "yplus_design": 1.0,          # design y+ at the design wall shear
    "inflation_growth": 1.2,
    "stack": 0.036,               # m, total inflation height to reach (covers delta99 = 28.7 mm, V9 M1)
}

# Team's declared M2 rule (M2_criteria_declared.md, 2026-12-07 03:27), % relative to the finer mesh.
CRITERIA = {"dcl_pct": 0.5, "dcd_pct": 1.0, "dcp_mid": 0.02, "dcp_le": 0.05, "dcpmin_pct": 2.0}
CP_MID = [round(0.05 * i, 2) for i in range(1, 20)]                    # 0.05 ... 0.95
MAX_SKEWNESS = 0.98
MAX_TRIANGLES = 0.05                                                   # brief: "usable quadrilateral meshes"
MIN_BAND = 0.70                                                        # wall nodes in 1 <= y+ <= 5, on each surface by itself
YPLUS_8DEG = 1.18                                                      # y+max(8 deg) / y+max(6 deg) on one mesh (V9 sweep: 1.17)
MIN_LEVELS = 5                                                         # brief: at least five meshes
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
    doe_candidates: int = 40
    auto_batch: int = 3
    max_candidates: int = 400      # afterwards the best ones are confirmed with slightly changed settings
    confirm_top: int = 5
    ref: dict = field(default_factory=lambda: {"levels": [1, 2]})
    space: list[Param] = field(default_factory=list)
    weights: dict = field(default_factory=lambda: {"cd": 1.0, "cl": 0.5, "mono": 0.5, "band": 0.02, "cells": 0.01,
                                                   "skew": 50.0, "bad_level": 0.5,
                                                   "pairs": 2.0, "no_selection": 3.0, "outside_brief": 5.0})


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
    te = te_params(c)
    return {"normal_angle_deg": float(c["normal_angle_deg"]), "local_min_size": float(c["local_min_size"]),
            "face_growth": float(c["face_growth"]), **te, "ref_key": geometry_key(te),
            "h1": h1, "layers": n, "inflation_growth": float(c["inflation_growth"]),
            "stack_m": stack_height(h1, float(c["inflation_growth"]), n)}


def te_params(c: dict) -> dict:
    """Closure parameters on a grid (so equal shapes share a reference); unused ones are neutral."""
    c = {**SM_DEFAULTS, **c}
    kind = c["te_closure"]
    out = {"te_closure": kind, "te_ext": 1.0, "te_n": 2.0, "te_asym": 0.0, "te_tilt": 0.0}
    if kind != "arc":
        out["te_ext"] = round(4 * float(c["te_ext"])) / 4
        out["te_asym"] = round(10 * float(c["te_asym"])) / 10 + 0.0
    if kind == "superellipse":
        out["te_n"] = round(4 * float(c["te_n"])) / 4
        out["te_tilt"] = float(c["te_tilt"])
    return out


def geometry_key(te: dict) -> str:
    if te["te_closure"] == "arc":
        return "arc"
    key = "%s-e%g" % (te["te_closure"], te["te_ext"])
    if te["te_closure"] == "superellipse":
        key += "-n%g-t%g" % (te["te_n"], te["te_tilt"])
    return key + "-a%g" % te["te_asym"]


def geometry(p: dict, chord: float = 1.0) -> SMGeometry:
    return SMGeometry(te_closure=p["te_closure"], te_ext=float(p.get("te_ext", 1.0)), te_n=float(p.get("te_n", 2.0)),
                      te_asym=float(p.get("te_asym", 0.0)), te_tilt=float(p.get("te_tilt", 0.0)), chord=chord)


def reference_runs(cfg: SMConfig, c: dict) -> list[dict]:
    """The reference meshes (refmesh.LEVELS) of a geometry; two levels show how converged it is."""
    te = te_params(c)
    return [{"kind": "reference", "ref_key": geometry_key(te), "level": int(lv), "h1": LEVELS[int(lv)]["h1"], **te}
            for lv in cfg.ref["levels"]]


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


def mesh_audit(msh_path: Path, p: dict) -> tuple[dict, str | None]:
    """What the mesh file really holds, and why it is not a usable family mesh (None: it is).

    The controls are read back from Mechanical, but the brief asks to check the generated cell types
    and the layers that were built: Ansys Meshing may drop layers or fill up with triangles silently.
    """
    a = wall_layers(read_msh(msh_path), max_layers=int(p["layers"]) if p.get("layers") else 100)
    if p.get("kind") == "reference":
        return a, None
    if a["triangle_frac"] > MAX_TRIANGLES:
        return a, "%.1f %% triangles, not a quadrilateral mesh" % (100 * a["triangle_frac"])
    if a["layers_median"] < int(p["layers"]) - 1:
        return a, "only %g of %d inflation layers on half of the wall" % (a["layers_median"], int(p["layers"]))
    if abs(a["h1_median"] / float(p["h1"]) - 1.0) > 0.1:
        return a, "first layer %.1f um instead of %.1f um" % (1e6 * a["h1_median"], 1e6 * float(p["h1"]))
    return a, None


# ---------------------------------------------------------------------------
# the declared M2 rule and the family score


def pair_check(coarse: dict, fine: dict, crit: dict = CRITERIA) -> dict:
    """Changes from the coarser to the finer mesh, % relative to the finer one.

    `declared`: the team's declared rule on the changes alone. `passes` also asks that the change plus
    the iterative ranges of both runs (final 500 iterations) stays within the CL and CD tolerance:
    the brief does not accept a difference between meshes that the iterations could have produced.
    `cd_resolved`: the CD change is larger than that range, so it can be attributed to the mesh.
    """
    d = {"dcl_pct": 100.0 * (fine["cl"] - coarse["cl"]) / fine["cl"],
         "dcd_pct": 100.0 * (fine["cd"] - coarse["cd"]) / fine["cd"]}
    wc, wf = coarse["wall"], fine["wall"]
    d["dcp_mid"] = max(max(abs(a - b) for a, b in zip(wc["cp_" + s], wf["cp_" + s])) for s in ("upper", "lower"))
    d["dcp_le"] = max(max(abs(a - b) for a, b in zip(wc["cp_le_" + s], wf["cp_le_" + s])) for s in ("upper", "lower"))
    d["dcpmin_pct"] = 100.0 * (wf["cpmin"] - wc["cpmin"]) / abs(wf["cpmin"])
    d["declared"] = (abs(d["dcl_pct"]) <= crit["dcl_pct"] and abs(d["dcd_pct"]) <= crit["dcd_pct"]
                     and d["dcp_mid"] <= crit["dcp_mid"] and d["dcp_le"] <= crit["dcp_le"]
                     and abs(d["dcpmin_pct"]) <= crit["dcpmin_pct"])
    for q in ("cl", "cd"):
        d["osc_%s_pct" % q] = 100.0 * sum(x.get("range_" + q) or 0.0 for x in (coarse, fine)) / abs(fine[q])
    d["cd_resolved"] = abs(d["dcd_pct"]) > d["osc_cd_pct"]
    d["passes"] = (d["declared"] and abs(d["dcl_pct"]) + d["osc_cl_pct"] <= crit["dcl_pct"]
                   and abs(d["dcd_pct"]) + d["osc_cd_pct"] <= crit["dcd_pct"])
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
    win = sm.get("window") or {}
    return {"cl": r["cl"], "cd": r["cd"], "cells": r["cells"], "converged": bool(r.get("converged")),
            "range_cl": (win.get("cl") or {}).get("range"), "range_cd": (win.get("cd") or {}).get("range"),
            "wall": sm["wall"], "face_size": r["params"].get("face_size"), "level": r["params"].get("level"),
            "max_skewness": r.get("max_skewness"), "wall_faces": sm.get("wall_faces")}


def reference_value(runs: list[dict]) -> dict | None:
    """Finest converged reference of one geometry (runs: its reference rows)."""
    recs = [x for x in (run_record(r) for r in runs) if x and x["converged"]]
    recs.sort(key=lambda x: x["cells"])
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
                         "n_converged": sum(bool(x["converged"]) for x in levels)}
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
    m["pairs_declared_frac"] = sum(p["declared"] for p in pairs) / len(pairs)
    m["pairs_pass_frac"] = sum(p["passes"] for p in pairs) / len(pairs)
    # What the score looks at: the selected mesh, or the finest one when no mesh passes the rule.
    rep = levels[sel] if sel is not None else levels[-1]
    m["rep"] = {"cells": rep["cells"], "max_skewness": rep.get("max_skewness") or 0.0,
                "frac_in_band": 0.5 * sum(rep["wall"]["yplus_" + s]["frac_in_band"] for s in ("upper", "lower")),
                "band_min": min(rep["wall"]["yplus_" + s]["frac_in_band"] for s in ("upper", "lower")),
                "yplus_max": max(rep["wall"]["yplus_" + s]["max"] for s in ("upper", "lower"))}
    m["open_points"] = open_points(m)
    fin = levels[-1]
    m["cd_fin"], m["cl_fin"] = fin["cd"], fin["cl"]
    if ref:
        m["ref"] = ref
        m["cd_err_fin_pct"] = 100.0 * (fin["cd"] - ref["cd"]) / ref["cd"]
        m["cl_err_fin_pct"] = 100.0 * (fin["cl"] - ref["cl"]) / ref["cl"]
        good = [x for x in levels if x["converged"]]
        if good:
            m["cd_err_mean_pct"] = float(np.mean([100.0 * abs(x["cd"] - ref["cd"]) / ref["cd"] for x in good]))
            m["cl_err_mean_pct"] = float(np.mean([100.0 * abs(x["cl"] - ref["cl"]) / abs(ref["cl"]) for x in good]))
        if sel is not None:
            m["cd_err_sel_pct"] = 100.0 * (m["cd_sel"] - ref["cd"]) / ref["cd"]
            m["cl_err_sel_pct"] = 100.0 * (m["cl_sel"] - ref["cl"]) / ref["cl"]
    return m


def open_points(m: dict) -> list[str]:
    """Why a family cannot be handed in as it is. Only a family without open points can win.

    The brief gives the band 1 <= y+ <= 5 for both surfaces but no share of the wall; near the
    stagnation point y+ always drops below 1, so 100 % is impossible. MIN_BAND is our own number.
    """
    r, out = m["rep"], []
    if m["n_converged"] < MIN_LEVELS:
        out.append("only %d converged meshes" % m["n_converged"])
    if m.get("selected") is None:
        out.append("no three consecutive meshes pass the CL, CD and Cp rule")
    if r["band_min"] < MIN_BAND:
        out.append("only %.0f %% of one surface in the y+ band" % (100 * r["band_min"]))
    if YPLUS_8DEG * r["yplus_max"] > 5.0:
        out.append("y+ would exceed 5 at 8 deg")
    return out


def winner(cands: list[dict]) -> dict | None:
    """The one candidate to build: no open points, lowest score. Once the best ones have been solved
    again with slightly changed settings, the mean over those repeats counts, not one lucky family."""
    ok = [c for c in cands if c.get("score") is not None and not (c.get("metrics") or {}).get("open_points", ["not checked"])]
    rep: dict[int, list] = {}
    for c in cands:
        if c["phase"] == "confirm" and c["status"] in ("done", "failed"):
            rep.setdefault(c["params"]["confirms"], []).append(c["score"] if c.get("score") is not None else math.inf)
    if rep:
        mean = {c["idx"]: float(np.mean([c["score"], *rep[c["idx"]]])) for c in ok if c["idx"] in rep}
        mean = {k: v for k, v in mean.items() if math.isfinite(v)}
        if mean:
            best = min(mean, key=mean.get)
            return next(c for c in ok if c["idx"] == best)
    return min((c for c in ok if c["phase"] != "confirm"), key=lambda c: c["score"], default=None)


def family_score(m: dict, weights: dict | None = None) -> float:
    """Lower is better, roughly in per cent. inf: no reference or fewer than five converged meshes.

    A family in which no mesh passes the declared rule still gets a score (family error plus a
    penalty), otherwise the optimiser could not tell a near miss from a hopeless setting.
    """
    w = {**SMConfig().weights, **(weights or {})}
    if "cd_err_mean_pct" not in m or "rep" not in m or m["n_converged"] < MIN_LEVELS:
        return float("inf")
    chosen = m.get("selected") is not None
    cd_sel = abs(m["cd_err_sel_pct"]) if chosen else m["cd_err_mean_pct"]
    cl_sel = abs(m["cl_err_sel_pct"]) if chosen else m["cl_err_mean_pct"]
    s = w["cd"] * 0.5 * (cd_sel + m["cd_err_mean_pct"]) + w["cl"] * 0.5 * (cl_sel + m["cl_err_mean_pct"])
    s += w["pairs"] * (1.0 - m["pairs_pass_frac"]) + (0.0 if chosen else w["no_selection"])
    s += w["bad_level"] * (len(m.get("failed_levels") or []) + m["n_levels"] - m["n_converged"])
    s += w["mono"] * 100.0 * m["cd_nonmono"]
    r = m["rep"]
    s += w["band"] * 100.0 * (1.0 - r["frac_in_band"]) + 2.0 * max(0.0, YPLUS_8DEG * r["yplus_max"] - 5.0)
    # outside the brief's band: pushed behind every candidate that meets it, but still ranked
    s += w["outside_brief"] * (r["band_min"] < MIN_BAND)
    s += w["cells"] * 100.0 * math.log10(max(r["cells"], 1) / 1e4)
    s += w["skew"] * max(0.0, r["max_skewness"] - 0.9)       # Ansys: > 0.95 is unacceptable for CFD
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
    dom = build_sm_domain(geometry(p, cfg.chord))
    info = dom.write(rdir / "domain.step", rdir / "domain.json")
    t = time.time()
    if p.get("kind") == "reference":
        stats = build_reference(dom, int(p["level"]), rdir / "mesh.msh", aoa=cfg.aoa)
    else:
        if worker.mesher is None:
            from .mesh import WorkbenchMesher
            worker.mesher = WorkbenchMesher(worker.workdir / "workbench")
        margs = mesh_args(cfg, p, info)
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
    audit, unusable = mesh_audit(rdir / "mesh.msh", p)
    nwall, in_file = audit["wall_faces"], audit["cells"]
    if in_file != cells or not nwall:
        raise RuntimeError("mesh file does not match: %d cells in the file, %d reported, wall faces %s"
                           % (in_file, cells, nwall))
    patch: dict[str, Any] = {
        "mesh_s": round(time.time() - t, 1), "cells": cells, "nodes": stats.get("nodes"),
        "max_skewness": (stats.get("skewness") or {}).get("max"),
        "avg_skewness": (stats.get("skewness") or {}).get("avg"),
        "first_layer_height": p["h1"],
        "info": {"sm": {"wall_faces": nwall, "audit": audit, "te_tip_x": dom.te_tip_x, "readback": stats.get("readback"), "controls": stats.get("controls"),
                        "set_log": stats.get("set_log"), "mesh_messages": stats.get("messages"),
                        "aspect_ratio": stats.get("aspect_ratio"), "orthogonal": stats.get("orthogonal")}},
    }
    if cells > cfg.cell_limit:
        patch.update(status="skipped", error=f"{cells} cells exceed the cell limit ({cfg.cell_limit})")
        return patch
    skew = patch["max_skewness"] or 0.0
    if skew > MAX_SKEWNESS:
        # Ansys calls > 0.98 degenerate; Fluent 2026 R1 crashed on such trailing-edge cells
        patch.update(status="skipped", error="degenerate cells: max skewness %.4f" % skew)
        return patch
    if unusable:
        patch.update(status="skipped", error="mesh not as the brief asks: " + unusable)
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
    sm["residuals_stable"] = res.get("residuals_stable")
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


def _runs(sb, sid: str, **filters) -> list[dict]:
    return sb.select_all("runs", study_id=f"eq.{sid}", **filters)


def _family(sb, sid: str, idx: int) -> list[dict]:
    return _runs(sb, sid, **{"params->>candidate": f"eq.{idx}"})


def _references(sb, sid: str, key: str) -> list[dict]:
    return _runs(sb, sid, **{"params->>kind": "eq.reference", "params->>ref_key": f"eq.{key}"})


def _candidates(sb, sid: str, **filters) -> list[dict]:
    filters.setdefault("select", "study_id,idx,phase,params,status,score,created_at")
    return sb.select_all("candidates", study_id=f"eq.{sid}", **filters)


TERMINAL = ("done", "failed", "skipped")


def evaluate_candidate(sb, sid: str, cand: dict, cfg: SMConfig) -> dict:
    """Score a candidate from its family and reference runs; called again whenever either changes."""
    mine = _family(sb, sid, cand["idx"])
    refs = _references(sb, sid, cand["params"]["_mesh"]["ref_key"])
    recs = [x for x in (run_record(r) for r in mine) if x]
    ref = reference_value(refs)
    m = family_metrics(recs, ref)
    m["failed_levels"] = [r["params"].get("level") for r in mine if r["status"] in ("failed", "skipped")]
    status, score = "queued", None
    if mine and all(r["status"] in TERMINAL for r in mine):
        if not all(r["status"] in TERMINAL for r in refs) and m["n_converged"] >= MIN_LEVELS:
            status = "waiting_ref"
        else:
            s = family_score(m, cfg.weights)
            status, score = ("done", s) if math.isfinite(s) else ("failed", None)
    patch = {"status": status, "metrics": m, "score": score, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    sb.update("candidates", {"study_id": sid, "idx": cand["idx"]}, patch)
    return {**cand, **patch}


def queue_candidates(sb, study_row: dict, cfg: SMConfig, cands: list[dict], phase: str) -> int:
    """Insert candidates, their family runs and any missing reference runs."""
    sid = study_row["id"]
    have = sb.select("candidates", study_id=f"eq.{sid}", select="idx", order="idx.desc", limit="1")
    nxt = (have[0]["idx"] + 1) if have else 0
    n = 0
    for c in cands:
        try:
            m = candidate_mesh(cfg, c)
            build_sm_domain(geometry(m, cfg.chord))      # shape must be valid
        except ValueError as e:
            log.warning("candidate dropped: %s", e)
            continue
        try:
            sb.insert("candidates", {"study_id": sid, "idx": nxt, "phase": phase, "params": {**c, "_mesh": m}})
        except Exception as e:                            # another worker is refilling at the same time
            log.info("candidate %s not inserted (%s)", nxt, str(e)[:120])
            return n
        n += _queue_runs(sb, sid, cfg, nxt, m, phase)
        nxt += 1
    return n


def _queue_runs(sb, sid: str, cfg: SMConfig, idx: int, m: dict, phase: str) -> int:
    from .cli import _queue

    n = 0
    if not _references(sb, sid, m["ref_key"]):
        n += _queue(sb, sid, reference_runs(cfg, m), "reference")
    return n + _queue(sb, sid, family_runs(cfg, idx, m), phase)


def lhs_candidates(cfg: SMConfig, n: int, seed: int) -> list[dict]:
    from scipy.stats import qmc

    if not cfg.space or n <= 0:
        return []
    u = qmc.LatinHypercube(d=len(cfg.space), seed=seed, optimization="random-cd").random(n)
    return [{p.name: p.from_unit(float(x)) for p, x in zip(cfg.space, row)} for row in u]


def optimise_candidates(cfg: SMConfig, cands: list[dict], n: int, seed: int) -> list[dict]:
    """Optuna TPE over the scored candidates. Unfinished ones count with the median score, so several
    workers do not ask for the same region twice."""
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
    scores = [float(c["score"]) for c in cands if c.get("score") is not None]
    median = float(np.median(scores)) if scores else 10.0
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    for c in cands:
        params = {k: c["params"][k] for k in dists if k in c["params"]}
        if len(params) != len(dists):
            continue
        val = float(c["score"]) if c.get("score") is not None else (1e3 if c["status"] == "failed" else median)
        try:
            st.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=val))
        except ValueError:
            continue
    out = []
    for _ in range(n):
        t = st.ask(dists)
        out.append(dict(t.params))
        st.tell(t, median)
    return out


def confirm_candidates(cands: list[dict], top: int) -> list[dict]:
    """The best candidates again with settings changed by a few per cent: a real optimum survives that."""
    best = sorted([c for c in cands if c.get("score") is not None and c["phase"] not in ("baseline", "confirm")],
                  key=lambda c: (bool((c.get("metrics") or {}).get("open_points")), c["score"]))
    out = []
    for c in best[:top]:
        base = {k: v for k, v in c["params"].items() if k != "_mesh"}
        for fa, fs in ((1.04, 0.97), (0.96, 1.03)):
            out.append({**base, "normal_angle_deg": base["normal_angle_deg"] * fa,
                        "local_min_size": base["local_min_size"] * fs, "confirms": c["idx"]})
    return out


def after_run(worker, run: dict) -> None:
    """Update the candidate(s) a finished run belongs to; drop a family that cannot reach five meshes."""
    p, sb, sid = run["params"], worker.sb, worker.study_row["id"]
    cfg = sm_config(worker.study.raw)
    if p.get("kind") == "family":
        mine = _family(sb, sid, p["candidate"])
        lost = sum(r["status"] in ("failed", "skipped") for r in mine)
        if len(mine) - lost < MIN_LEVELS:
            for r in mine:
                if r["status"] == "pending":
                    sb.update("runs", {"id": r["id"], "status": "pending"},
                              {"status": "skipped", "error": "fewer than five meshes possible"})
        todo = _candidates(sb, sid, idx=f"eq.{p['candidate']}")
    else:
        todo = _candidates(sb, sid, **{"params->_mesh->>ref_key": f"eq.{p['ref_key']}"})
    for c in todo:
        evaluate_candidate(sb, sid, c, cfg)


def sync(worker) -> None:
    """Catch up after network or power loss: candidates without runs, or finished but not scored."""
    sb, sid = worker.sb, worker.study_row["id"]
    cfg = sm_config(worker.study.raw)
    for c in _candidates(sb, sid, status="in.(queued,waiting_ref)"):
        if evaluate_candidate(sb, sid, c, cfg)["metrics"]["n_levels"] == 0 and not _family(sb, sid, c["idx"]):
            log.info("candidate %s had no runs, queueing them", c["idx"])
            _queue_runs(sb, sid, cfg, c["idx"], c["params"]["_mesh"], c["phase"])


def refill(worker) -> int:
    """Queue empty: next candidates from Optuna, after max_candidates the confirmation runs."""
    cfg = sm_config(worker.study.raw)
    if cfg.auto_batch <= 0 or not cfg.space:
        return 0
    sb, sid = worker.sb, worker.study_row["id"]
    sync(worker)
    if sb.select("runs", study_id=f"eq.{sid}", status="eq.pending", select="idx", limit="1"):
        return 1                                           # sync or another worker queued something
    cands = _candidates(sb, sid)
    if len([c for c in cands if c["phase"] != "confirm"]) < cfg.max_candidates:
        return queue_candidates(sb, worker.study_row, cfg,
                                optimise_candidates(cfg, cands, cfg.auto_batch, seed=len(cands)), "opt")
    if any(c["phase"] == "confirm" for c in cands) or any(c["status"] in ("queued", "waiting_ref") for c in cands):
        return 0
    return queue_candidates(sb, worker.study_row, cfg, confirm_candidates(cands, cfg.confirm_top), "confirm")
