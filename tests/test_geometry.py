import numpy as np
import pytest
from scipy.interpolate import BSpline

from ansys_study_runner.geometry import DomainSpec, build_domain, split_bspline, surface_spline
from ansys_study_runner.naca import AirfoilSpec, naca4

MODES = ["sharp", "blunt", "truncated", "round"]


def test_naca2412_reference_values():
    af = naca4(AirfoilSpec("2412", n_points=201, te_mode="blunt"))
    # max thickness 12 % at x ~ 0.3, max camber 2 % at x = 0.4
    t = np.interp(np.linspace(0, 1, 400), af.upper[:, 0], af.upper[:, 1]) - np.interp(np.linspace(0, 1, 400), af.lower[:, 0], af.lower[:, 1])
    assert abs(t.max() - 0.12) < 0.002
    assert abs(af.te_thickness - 0.00252) < 2e-4
    assert naca4(AirfoilSpec("2412", te_mode="sharp")).te_thickness == 0.0
    tr = naca4(AirfoilSpec("2412", te_mode="truncated", te_cut=0.98))
    assert abs(tr.upper[-1, 0] - 0.98) < 0.01 and tr.te_thickness > af.te_thickness


@pytest.mark.parametrize("mode", MODES)
def test_split_is_same_curve(mode):
    af = naca4(AirfoilSpec("2412", n_points=60, te_mode=mode))
    spl, u_le = surface_spline(af)
    a, b = split_bspline(spl, u_le)
    ua = np.linspace(0, u_le, 50); ub = np.linspace(u_le, 1, 50)
    assert np.abs(a(ua) - spl(ua)).max() < 1e-12
    assert np.abs(b(ub) - spl(ub)).max() < 1e-12
    assert np.abs(a(u_le) - [0, 0]).max() < 1e-12
    # spline passes through every input point
    pts = af.loop()
    d = np.sqrt(np.linalg.norm(np.diff(pts, axis=0), axis=1)); u = np.concatenate([[0], np.cumsum(d)]) / d.sum()
    assert np.abs(spl(u) - pts).max() < 1e-12


ocp = pytest.importorskip("OCP")


def _read_step(path):
    from OCP.STEPControl import STEPControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    r = STEPControl_Reader()
    assert r.ReadFile(str(path)) == IFSelect_RetDone
    r.TransferRoots()
    return r.OneShape()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", [30, 150])
def test_step_valid_face(tmp_path, mode, n):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_WIRE

    spec = DomainSpec(AirfoilSpec("2412", n_points=n, te_mode=mode, spacing="cosine"), farfield_radius=15)
    dom = build_domain(spec)
    info = dom.write(tmp_path / "d.step", tmp_path / "d.json")
    shape = _read_step(tmp_path / "d.step")
    assert BRepCheck_Analyzer(shape).IsValid()

    def count(kind):
        e = TopExp_Explorer(shape, kind); c = 0
        while e.More():
            c += 1; e.Next()
        return c
    assert count(TopAbs_FACE) == 1
    assert count(TopAbs_WIRE) == 2
    assert count(TopAbs_EDGE) == (4 if mode == "sharp" else 5) == len(info["edges"])
    props = GProp_GProps(); BRepGProp.SurfaceProperties_s(shape, props)
    area = props.Mass() / 1e6  # OCC reads metres as mm
    assert abs(area - info["domain_area"]) / info["domain_area"] < 1e-5


@pytest.mark.parametrize("mode", MODES)
def test_step_extruded_solid(tmp_path, mode):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID

    dom = build_domain(DomainSpec(AirfoilSpec("2412", n_points=80, te_mode=mode), farfield_radius=15))
    info = dom.write(tmp_path / "s.step", span=0.05)
    shape = _read_step(tmp_path / "s.step")
    assert BRepCheck_Analyzer(shape).IsValid()
    def count(kind):
        e = TopExp_Explorer(shape, kind); c = 0
        while e.More():
            c += 1; e.Next()
        return c
    assert count(TopAbs_SOLID) == 1
    assert count(TopAbs_FACE) == 2 + len(info["edges"])
    props = GProp_GProps(); BRepGProp.VolumeProperties_s(shape, props)
    vol = props.Mass() / 1e9
    assert vol > 0
    assert abs(vol - info["domain_area"] * 0.05) / (info["domain_area"] * 0.05) < 1e-5
