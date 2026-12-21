import math
from pathlib import Path

import numpy as np
import pytest

from ansys_study_runner import sm
from ansys_study_runner.config import load_study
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


@pytest.mark.parametrize("closure", TE_CLOSURES)
def test_te_closure_meets_both_surfaces(closure):
    d = build_sm_domain(SMGeometry(te_closure=closure, te_ext=2.0))
    te = next(e for e in d.edges if e.name == "te")
    assert te.start.xy == tuple(d.points[-1]) and te.end.xy == tuple(d.points[0])
    assert 1.0 < d.te_tip_x < 1.01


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
    refs = sm.reference_runs(c, "arc", 1.0)
    assert len(refs) == 2 and refs[0]["ref_key"] == "arc" and refs[1]["normal_angle_deg"] == 0.3 and refs[1]["face_size"] == 0.045 and "ref_wall_divisions" not in refs[1]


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


@pytest.mark.parametrize("closure", TE_CLOSURES)
def test_sm_step_is_valid_c_domain(tmp_path, closure):
    pytest.importorskip("OCP")
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from ansys_study_runner.geometry import _sample

    d = build_sm_domain(SMGeometry(te_closure=closure, te_ext=4.0))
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
