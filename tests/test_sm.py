import math
from pathlib import Path

import numpy as np
import pytest

from ansys_study_runner import sm
from ansys_study_runner.config import load_study
from ansys_study_runner.geometry import _sample
from ansys_study_runner.sm_fluent import SM_JOURNAL
from ansys_study_runner.sm_geometry import TE_CLOSURES, SMGeometry, build_sm_domain, load_dat, profile_spline
from ansys_study_runner.sm_mesh import SM_MESH_SCRIPT, layers_for_stack, stack_height

ROOT = Path(__file__).resolve().parents[1]


def cfg():
    return sm.sm_config(load_study(ROOT / "studies/sm_naca2412.toml").raw)


def test_study_loads():
    s = load_study(ROOT / "studies/sm_naca2412.toml")
    assert sm.is_sm(s.raw)
    c = sm.sm_config(s.raw)
    assert c.levels[0] == 0.5 and len(c.levels) == 8
    assert {p.name for p in c.space} <= set(sm.SM_DEFAULTS)


def test_spline_keeps_every_file_point():
    pts = load_dat()
    assert pts.shape == (35, 2)
    spl, s, i_le = profile_spline(pts)
    assert i_le == 17
    assert np.abs(spl(s) - pts).max() < 1e-12


SHAPES = [SMGeometry(), SMGeometry("superellipse", 1, 4, -0.5, 1), SMGeometry("superellipse", 4, 1.5, 0.5, 1),
          SMGeometry("superellipse", 0.5, 2), SMGeometry("g1", 4, te_asym=0.5), SMGeometry("g1", 0.5, te_asym=-0.5),
          SMGeometry("g2", 4, te_asym=-0.5), SMGeometry("g2", 0.5)]


@pytest.mark.parametrize("spec", SHAPES, ids=lambda s: "%s-%g-%g-%g" % (s.te_closure, s.te_ext, s.te_n, s.te_asym))
def test_te_closure_meets_both_surfaces(spec):
    d = build_sm_domain(spec)
    te = next(e for e in d.edges if e.name == "te")
    assert te.start.xy == tuple(d.points[-1]) and te.end.xy == tuple(d.points[0])
    assert d.te_tip_x == pytest.approx(1.0 + 0.0013 * spec.te_ext, abs=2e-5)


def test_superellipse_2_is_an_ellipse_and_1_is_the_arc():
    p = _sample(next(e for e in build_sm_domain(SMGeometry("superellipse", 3, 2)).edges if e.name == "te"), 500)
    assert np.abs(((p[:, 0] - 1) / 0.0039) ** 2 + (p[:, 1] / 0.0013) ** 2 - 1).max() < 5e-3


@pytest.mark.parametrize("kind", ["g1", "g2"])
def test_bezier_continuity(kind):
    d = build_sm_domain(SMGeometry(kind, 3, te_asym=0.3))
    by = {e.name: _sample(e, 200001) for e in d.edges[:3]}
    lo, te, up = by["lower"], by["te"], by["upper"]

    def tangent_curv(p):
        h = 2000
        a, b, c = p[0], p[h], p[2 * h]
        u, v = b - a, c - b
        cr = u[0] * v[1] - u[1] * v[0]
        return np.degrees(np.arctan2(u[1], u[0])), 2 * cr / (np.linalg.norm(u) * np.linalg.norm(v) * np.linalg.norm(c - a))
    a0, k0 = tangent_curv(lo[::-1][:4002])
    a1, k1 = tangent_curv(te)
    assert abs((a0 + 180) % 360 - a1 % 360) < 1.0 or abs(((a0 + 180) - a1 + 180) % 360 - 180) < 1.0
    if kind == "g2":
        assert abs(k1) < 25          # 1/m; a semicircle has 770
    assert up[0] == pytest.approx(te[-1])


def test_h1_matches_v9_redesign():
    # V9: peak shear 19.2 Pa gives h1 = 7.4 um for y+ = 1 (README, M1)
    assert sm.h1_from_yplus(cfg(), 1.0) == pytest.approx(7.4e-6, rel=0.02)


def test_layers_cover_stack():
    n = layers_for_stack(7e-6, 1.2, 0.0355)
    assert n == 38  # V9: 38 layers, stack 35.7 mm
    assert stack_height(7e-6, 1.2, 38) == pytest.approx(0.0357, rel=0.01)


def test_v9_candidate_and_family():
    c = cfg()
    m = sm.candidate_mesh(c, sm.V9)
    assert m["h1"] == 7e-6 and m["layers"] == 38
    fam = sm.family_runs(c, 0, sm.V9)
    assert [f["face_size"] for f in fam] == c.levels
    # only P4 varies within a family
    keys = set(fam[0]) - {"face_size", "level"}
    assert all(all(f[k] == fam[0][k] for k in keys) for f in fam)
    refs = sm.reference_runs(c, m)
    assert [r["level"] for r in refs] == [1, 2] and {r["ref_key"] for r in refs} == {"arc"}


def _wall(cp_shift=0.0, yp=2.0, n=200):
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yu, yl = 0.06 * np.sqrt(x) * (1 - x) + 0.001, -0.04 * np.sqrt(x) * (1 - x) - 0.001
    cpu = -1.2 * np.exp(-30 * x) - 0.5 * (1 - x) + cp_shift
    cpl = 0.3 * (1 - x) + cp_shift
    return {"x-coordinate": list(x) + list(x), "y-coordinate": list(yu) + list(yl),
            "pressure-coefficient": list(cpu) + list(cpl), "y-plus": [yp] * (2 * n)}


def _level(cells, cl, cd, cp_shift=0.0, conv=True):
    return {"cells": cells, "cl": cl, "cd": cd, "converged": conv, "wall": sm.wall_post(_wall(cp_shift)),
            "face_size": 1.0 / cells, "max_skewness": 0.5}


def test_wall_post_sides_and_band():
    w = sm.wall_post(_wall())
    assert len(w["cp_upper"]) == 19 and len(w["cp_le_lower"]) == 8
    assert w["cpmin"] == pytest.approx(w["cpmin_upper"])
    assert w["yplus_upper"]["frac_in_band"] == 1.0


def test_declared_rule_selects_first_qualifying_triple():
    levels = [_level(7000, 0.849, 0.01400), _level(9000, 0.849, 0.01300),   # dCD 7.7 %: fails
              _level(13000, 0.850, 0.01310), _level(21000, 0.850, 0.01305), _level(42000, 0.850, 0.01303)]
    sel, pairs = sm.select_mesh(levels)
    assert [p["passes"] for p in pairs] == [False, True, True, True]
    assert sel == 1


def test_unconverged_mesh_breaks_triple():
    levels = [_level(7000, 0.85, 0.0130), _level(9000, 0.85, 0.0130, conv=False), _level(13000, 0.85, 0.0130),
              _level(21000, 0.85, 0.0130)]
    sel, _ = sm.select_mesh(levels)
    assert sel is None


def test_cp_criterion_is_checked():
    levels = [_level(7000, 0.85, 0.0130, 0.0), _level(9000, 0.85, 0.0130, 0.03), _level(13000, 0.85, 0.0130, 0.03),
              _level(21000, 0.85, 0.0130, 0.03)]
    sel, pairs = sm.select_mesh(levels)
    assert pairs[0]["dcp_mid"] == pytest.approx(0.03) and not pairs[0]["passes"]
    assert sel == 1


def test_score_prefers_closer_and_monotonic():
    ref = {"cl": 0.85, "cd": 0.0130, "cells": 300000}
    mono = [_level(7000 * 2**i, 0.85, 0.0130 + 0.0001 * 0.5**i) for i in range(6)]
    zig = [_level(7000 * 2**i, 0.85, 0.0130 + (0.00012 if i % 2 else -0.00012) * 0.5**i) for i in range(6)]
    mm, mz = sm.family_metrics(mono, ref), sm.family_metrics(zig, ref)
    assert mm["cd_nonmono"] == pytest.approx(0.0, abs=1e-12) and mz["cd_nonmono"] > 0
    assert sm.family_score(mm) < sm.family_score(mz)
    assert math.isinf(sm.family_score(sm.family_metrics(mono, None)))


def test_mesh_script_has_only_brief_controls():
    s = SM_MESH_SCRIPT
    for must in ("SizingType.ElementSize", "CurvatureNormalAngle", "LocalMinimumSize", "FreeFaceMeshType",
                 "InflationOption = 1", '"face proximity"', "VisibleProperties"):
        assert must in s
    # extra sizings exist only behind the reference switch
    assert s.count("AddSizing()") == 3  # face sizing + (reference only) wall and TE
    assert 'if a.get("ref_wall_divisions"):' in s


def test_journal_has_v9_numerics():
    j = SM_JOURNAL
    for must in ('"Coupled"', "least-square-cell-based", "second-order-upwind", "global-time-step",
                 "production_limiter", '"mdot"', "omega-out", "export.ascii"):
        assert must in j
    compile(j.replace("__PARAMS__", "{}"), "journal", "exec")


@pytest.mark.parametrize("closure", [s for s in SHAPES], ids=lambda s: "%s-%g-%g-%g" % (s.te_closure, s.te_ext, s.te_n, s.te_asym))
def test_sm_step_is_valid_c_domain(tmp_path, closure):
    pytest.importorskip("OCP")
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    d = build_sm_domain(closure)
    d.write(tmp_path / "c.step")
    r = STEPControl_Reader()
    assert r.ReadFile(str(tmp_path / "c.step")) == IFSelect_RetDone
    r.TransferRoots()
    shape = r.OneShape()
    assert BRepCheck_Analyzer(shape).IsValid()

    def count(kind):
        e, c = TopExp_Explorer(shape, kind), 0
        while e.More():
            c += 1
            e.Next()
        return c
    assert count(TopAbs_FACE) == 1 and count(TopAbs_EDGE) == 7
    loop = np.vstack([_sample(e)[:-1] for e in (d.edges[2], d.edges[0], d.edges[1])])  # te, upper, lower
    x, y = loop[:, 0], loop[:, 1]
    hole = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    expect = 0.5 * math.pi * 12.5**2 + 25.0 * 12.5 - hole
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    assert props.Mass() / 1e6 == pytest.approx(expect, rel=1e-6)


def test_every_point_of_the_space_reaches_the_stack():
    c = cfg()
    for p in sm.lhs_candidates(c, 200, seed=3):
        m = sm.candidate_mesh(c, p)
        assert m["stack_m"] >= 0.98 * sm.SM_DEFAULTS["stack"] and m["layers"] <= 60
    for y, r in ((1.0, 1.12), (3.0, 1.25)):          # corners
        sm.candidate_mesh(c, {"yplus_design": y, "inflation_growth": r})


def test_whole_space_gives_valid_shapes_and_keys():
    c = cfg()
    kinds = set()
    for p in sm.lhs_candidates(c, 150, seed=5):
        m = sm.candidate_mesh(c, p)
        build_sm_domain(sm.geometry(m))
        assert sm.candidate_mesh(c, m)["ref_key"] == m["ref_key"]
        kinds.add(m["te_closure"])
    assert kinds == set(TE_CLOSURES)


def test_residuals_from_transcript():
    from ansys_study_runner.sm_fluent import residual_window
    line = "  %4d  7.2035e-04  7.5635e-09  1.1054e-08  3.8969e-05  9.8844e-05  0:00:01   31\n"
    r = residual_window("  iter  continuity\n" + "".join(line % i for i in range(1, 600)), 500)
    assert set(r) == {"continuity", "x-velocity", "y-velocity", "k", "omega"}
    assert r["k"]["last"] == pytest.approx(3.8969e-5) and abs(r["k"]["drift"]) < 1e-9


@pytest.mark.parametrize("spec", SHAPES, ids=lambda s: "%s-%g-%g-%g" % (s.te_closure, s.te_ext, s.te_n, s.te_asym))
def test_reference_mesh(tmp_path, spec):
    pytest.importorskip("gmsh")
    from ansys_study_runner.msh import _cell_loops, _normal_points_to_c1, read_msh
    from ansys_study_runner.refmesh import build_reference
    r = build_reference(build_sm_domain(spec), 0, tmp_path / "r.msh")
    assert r["min_area"] > 0 and r["skewness"]["max"] < 0.9
    m = read_msh(tmp_path / "r.msh")
    assert m.n_cells == r["elements"] and _normal_points_to_c1(m, _cell_loops(m))   # as Ansys Meshing writes it


def test_newest_mesh_file_is_taken(tmp_path):
    import os
    from ansys_study_runner.mesh import MSH_PATH_CODE
    d = tmp_path / "p_files/dp0/FFF/MECH"
    d.mkdir(parents=True)
    for name, t in (("FFF.msh", 100), ("FFF.1.msh", 200), ("FFF.mshdb", 300), ("other.msh", 400)):
        (d / name).write_text("x")
        os.utime(d / name, (t, t))

    def find(newer):
        g = {"_mcp_args": {"system": "FFF", "newer_than": newer}, "mcp_get_system": lambda s: type("S", (), {"Name": s}),
             "GetUserFilesDirectory": lambda: str(tmp_path / "p_files/user_files")}
        exec(MSH_PATH_CODE, g)
        return g["_mcp_result"]
    assert find(50)["path"].endswith("FFF.1.msh") and not find(250)["exists"]


def test_family_without_a_passing_mesh_still_gets_a_score():
    ref = {"cl": 0.8591, "cd": 0.01281, "cells": 200000}
    cd = [0.013502, 0.013354, 0.013530, 0.013458, 0.013633, 0.013607, 0.013380, 0.013230]     # V9, 2026-12-22
    v9 = [_level(7600 * 2**i, 0.85, x) for i, x in enumerate(cd)]
    good = [_level(7600 * 2**i, 0.85, 0.0132 - 1e-5 * i) for i in range(8)]
    m = sm.family_metrics(v9, ref)
    assert m["selected"] is None and math.isfinite(sm.family_score(m))
    assert sm.family_score(sm.family_metrics(good, ref)) + 3 < sm.family_score(m)


# --- points from the review against the brief, 2026-12-22 -------------------------------------


def test_iterative_scatter_counts_against_the_tolerance():
    def lv(cells, cd, rng):
        return {**_level(cells, 0.85, cd), "range_cl": 1e-5, "range_cd": rng}
    quiet = sm.pair_check(lv(7000, 0.01300, 2e-6), lv(9000, 0.013105, 2e-6))
    noisy = sm.pair_check(lv(7000, 0.01300, 2e-5), lv(9000, 0.013105, 2e-5))
    assert quiet["declared"] and quiet["passes"] and quiet["cd_resolved"]
    assert noisy["declared"] and not noisy["passes"]                   # 0.80 % + 0.31 % > 1 %
    same = sm.pair_check(lv(7000, 0.01300, 2e-5), lv(9000, 0.01301, 2e-5))
    assert same["passes"] and not same["cd_resolved"]                  # bounded, but not attributable to the mesh


def test_yplus_limit_leaves_room_for_8_degrees():
    ref = {"cl": 0.85, "cd": 0.0130, "cells": 300000}
    lv = [_level(7000 * 2**i, 0.85, 0.0130) for i in range(6)]
    m = sm.family_metrics(lv, ref)
    at = lambda y: sm.family_score({**m, "rep": {**m["rep"], "yplus_max": y}})
    assert at(4.2) == pytest.approx(at(2.0)) and at(4.6) > at(4.2)
    cfg = sm.sm_config(load_study(Path(__file__).parents[1] / "studies" / "sm_naca2412.toml").raw)
    hi = next(q.high for q in cfg.space if q.name == "yplus_design")
    assert hi * sm.YPLUS_8DEG <= 5.0


def _strip_mesh(path, layers=6, h1=1e-3, growth=1.2, nx=5, tri=False):
    """Flat wall with quad layers (and one triangulated row on top) as a Fluent mesh file."""
    y = [0.0]
    for i in range(layers):
        y.append(y[-1] + h1 * growth**i)
    if tri:
        y.append(y[-1] + 0.02)
    xs = [0.01 * i for i in range(nx + 1)]
    node = lambda i, j: j * (nx + 1) + i + 1
    nodes = [(x, v) for v in y for x in xs]
    cells = {}
    n = 0
    for j in range(len(y) - 1):
        for i in range(nx):
            q = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
            for loop in ([q[:3], [q[0], q[2], q[3]]] if tri and j == len(y) - 2 else [q]):
                n += 1
                cells[n] = loop
    edges = {}
    for c, loop in cells.items():
        for a, b in zip(loop, loop[1:] + loop[:1]):
            edges.setdefault(frozenset((a, b)), []).append(((a, b), c))
    inner = [(e[0][0], e[0][1], e[1][1]) for e in edges.values() if len(e) == 2]
    wall = [(e[0][0], e[0][1], 0) for k, e in edges.items() if len(e) == 1 and max(k) <= nx + 1]
    outer = [(e[0][0], e[0][1], 0) for k, e in edges.items() if len(e) == 1 and max(k) > nx + 1]
    out = ["(2 2)", "(10 (0 1 %x 0 2))" % len(nodes), "(10 (1 1 %x 1 2)(" % len(nodes)]
    out += ["%.9e %.9e" % v for v in nodes] + ["))", "(12 (0 1 %x 0))" % n, "(12 (2 1 %x 1 0))" % n]
    out.append("(13 (0 1 %x 0))" % (len(inner) + len(wall) + len(outer)))
    k = 1
    for zid, bc, fs in ((3, 2, inner), (4, 3, wall), (5, 0xa, outer)):
        out.append("(13 (%x %x %x %x 2)(" % (zid, k, k + len(fs) - 1, bc))
        out += ["%x %x %x %x" % (a, b, c0, c1) for (a, b), c0, c1 in fs] + ["))"]
        k += len(fs)
    out += ["(45 (2 fluid fluid)())", "(45 (3 interior int)())", "(45 (4 wall airfoil)())", "(45 (5 velocity-inlet inlet)())"]
    path.write_text("\n".join(out) + "\n")


def test_mesh_audit_sees_layers_first_height_and_triangles(tmp_path):
    f = tmp_path / "m.msh"
    _strip_mesh(f)
    a, why = sm.mesh_audit(f, {"layers": 6, "h1": 1e-3})
    assert why is None and a["layers_median"] == 6 and a["triangles"] == 0 and a["wall_faces"] == 5
    assert a["h1_median"] == pytest.approx(1e-3) and a["stack_median"] == pytest.approx(1e-3 * (1.2**6 - 1) / 0.2)
    assert "of 9 inflation layers" in sm.mesh_audit(f, {"layers": 9, "h1": 1e-3})[1]
    assert "first layer" in sm.mesh_audit(f, {"layers": 6, "h1": 2e-3})[1]
    _strip_mesh(f, tri=True)
    a, why = sm.mesh_audit(f, {"layers": 6, "h1": 1e-3})
    assert a["triangles"] == 10 and "triangles" in why
    assert sm.mesh_audit(f, {"kind": "reference"})[1] is None


def test_residuals_must_be_stable_in_both_directions(monkeypatch, tmp_path):
    from ansys_study_runner import sm_fluent as sf
    flat = {"continuity": {"drift": 0.02, "max": 7e-3}, "k": {"drift": 3.0, "max": 1e-9}}
    falling = {"continuity": {"drift": -0.8, "max": 7e-3}}
    assert sf.residuals_stable(flat) and not sf.residuals_stable(falling)
    seen = []

    def fake(mesh, workdir, p, timeout_s, exe):
        seen.append(p["min_iterations"])
        r = falling if p["min_iterations"] < 2000 else flat
        return {"ok": True, "converged": True, "residuals": r, "residuals_stable": sf.residuals_stable(r)}
    monkeypatch.setattr(sf, "_solve", fake)
    res = sf.run_sm_fluent(tmp_path / "m.msh", tmp_path, {"min_iterations": 1000, "max_iterations": 2000}, 10)
    assert seen == [1000, 2000] and res["converged"]


def _cand(idx, score, phase="opt", yp=2.0, cd=(0.0130,) * 6, **params):
    ref = {"cl": 0.85, "cd": 0.0130, "cells": 300000}
    lv = [{**_level(7000 * 2**i, 0.85, x), "wall": sm.wall_post(_wall(yp=yp))} for i, x in enumerate(cd)]
    return {"idx": idx, "phase": phase, "status": "done", "score": score, "metrics": sm.family_metrics(lv, ref), "params": params}


def test_only_a_family_that_meets_the_brief_can_win():
    below = _cand(1, 0.1, yp=0.6)                                       # most accurate, but y+ under the band
    jumpy = _cand(2, 0.2, cd=[0.0130, 0.0134, 0.0130, 0.0134, 0.0130, 0.0134])
    high = _cand(3, 0.3, yp=4.6)                                        # fine at 6 deg, above 5 at 8 deg
    good = _cand(4, 2.0)
    assert "y+ band" in below["metrics"]["open_points"][0]
    assert "three consecutive" in jumpy["metrics"]["open_points"][0]
    assert "8 deg" in high["metrics"]["open_points"][0]
    assert good["metrics"]["open_points"] == []
    assert sm.winner([below, jumpy, high, good]) is good and sm.winner([below, jumpy, high]) is None
    assert sm.family_score(good["metrics"]) + 5 <= sm.family_score(below["metrics"])
    assert [c["confirms"] for c in sm.confirm_candidates(
        [{**c, "params": {"normal_angle_deg": 1.0, "local_min_size": 1e-3}} for c in (below, good)], 1)] == [4, 4]


def test_winner_must_survive_its_repeats():
    lucky, solid = _cand(1, 1.0), _cand(2, 1.2)
    reps = [_cand(3, 4.0, "confirm", confirms=1), _cand(4, 3.0, "confirm", confirms=1),
            _cand(5, 1.3, "confirm", confirms=2), _cand(6, 1.1, "confirm", confirms=2)]
    assert sm.winner([lucky, solid]) is lucky
    assert sm.winner([lucky, solid, *reps]) is solid
