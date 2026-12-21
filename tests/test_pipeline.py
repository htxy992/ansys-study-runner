import json
import math
import re
from pathlib import Path

import pytest

from ansys_study_runner.config import DEFAULTS, load_study
from ansys_study_runner.flow import Flow
from ansys_study_runner.fluent import JOURNAL, launch_args
from ansys_study_runner.mesh import MESH_SCRIPT
from ansys_study_runner.sampling import doe, gci, optimise_batch, refinement, score

ROOT = Path(__file__).resolve().parents[1]


def test_example_studies_load():
    s = load_study(ROOT / "studies/naca2412_mesh.toml")
    g = load_study(ROOT / "studies/naca2412_mesh_gpu.toml")
    assert s.solver.mode == "2d" and g.solver.device == "gpu" and g.solver.mode == "slab"
    assert {p.name for p in s.space} <= set(DEFAULTS)


def test_doe_within_bounds():
    s = load_study(ROOT / "studies/naca2412_mesh.toml")
    pts = doe(s, 40)
    assert len(pts) == 40
    for p in s.space:
        vals = [x[p.name] for x in pts]
        if p.kind == "choice":
            assert set(vals) <= set(p.choices) and len(set(vals)) > 1
        else:
            assert min(vals) >= p.low and max(vals) <= p.high


def test_refinement_ratio():
    r = refinement(dict(DEFAULTS), levels=4)
    assert [x["refinement_level"] for x in r] == [0, 1, 2, 3]
    assert r[-1]["surface_divisions"] / r[0]["surface_divisions"] == pytest.approx(2 * math.sqrt(2), rel=0.02)


def test_gci_recovers_exact_value():
    # f = f_exact + C h^2 with h ~ N^-1/2 in 2D
    cells = [10000, 20000, 40000]
    vals = [0.60 + 0.5 * (1 / n) ** (2 / 2) * 1e3 for n in cells]
    g = gci(vals, cells, dim=2)
    assert g["extrapolated"] == pytest.approx(0.60, abs=1e-9)
    assert g["p"] == pytest.approx(2.0, rel=1e-6)


def test_first_layer_height():
    f = Flow(re=1e6)
    assert f.velocity == pytest.approx(14.607, rel=1e-3)
    h = f.first_layer_height(1.0)
    assert 3e-5 < h < 7e-5  # measured y+ = 1.03 on the PC with this value


def test_optimise_batch_returns_points():
    s = load_study(ROOT / "studies/naca2412_mesh.toml")
    done = [{"params": p, "status": "done", "converged": True, "cl": 0.6 + 0.01 * i, "cd": 0.012, "cells": 20000}
            for i, p in enumerate(doe(s, 12))]
    out = optimise_batch(s, done, {"cl": 0.62, "cd": 0.012}, 5)
    assert len(out) == 5 and all(set(o) == {p.name for p in s.space} for o in out)
    assert score(done[2], {"cl": 0.62, "cd": 0.012}) < score(done[10], {"cl": 0.62, "cd": 0.012})


def test_fluent_launch_args():
    a = launch_args("fluent", Path("j.py"), "2d", "cpu", 4, "double")
    assert a[1] == "2ddp" and "-t4" in a
    g = launch_args("fluent", Path("j.py"), "slab", "gpu", 1, "single", "0")
    assert g[1] == "3d" and "-gpu=0" in g
    with pytest.raises(ValueError):
        launch_args("fluent", Path("j.py"), "2d", "gpu", 1, "single")


def test_scripts_compile():
    compile(JOURNAL.replace("__PARAMS__", json.dumps({"x": 1})), "journal", "exec")
    compile(MESH_SCRIPT, "mesh", "exec")
    # the meshing script runs in IronPython 2.7
    assert not re.search(r"\bf\"|\bf'", MESH_SCRIPT)
