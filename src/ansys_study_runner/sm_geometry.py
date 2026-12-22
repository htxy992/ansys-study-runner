"""Brief-conform geometry for the Systems Modelling NACA 2412 project (SM mode).

Profile    the 35 points of the UIUC file naca2412.dat, kept exactly: one natural cubic spline
           with chord-length parameter from the upper trailing edge around the leading edge to
           the lower trailing edge, split only at the leading-edge point (as in project V9).
TE closure the file's trailing edge is open (y = +-1.3 mm at x = 1). b = 1.3 mm is the half gap,
           te_ext * b is how far the closure reaches behind x = 1. Variants:
             arc           semicircle r = b about (1, 0)                       (V9)
             superellipse  |x/a|^n + |y/b|^n = 1, a = te_ext * b; n = 2 is an ellipse, n > 2
                           is blunter (towards a square base), n < 2 more pointed.
                           te_asym moves the tip up/down by te_asym * b, te_tilt = 1 lets the
                           closure follow the mean of the two surface directions (0: horizontal)
             g1            cubic Bezier, tangent-continuous to both surfaces
             g2            quintic Bezier, tangent- and curvature-continuous to both surfaces
                           te_asym makes the upper/lower Bezier handles unequal
Domain     C-domain of the brief: arc of radius 12.5 m about the trailing edge (1, 0), straight
           top and bottom edges to the outlet 12.5 m downstream (x = 13.5 m).

Edges are named for the mesh script: upper, lower, te, inlet_arc, inlet_top, inlet_bottom, outlet.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.optimize import brentq

from .geometry import _bspline_edge, edge_info, split_bspline
from .step import Edge, Face, StepWriter, Vertex

TE_CLOSURES = ("arc", "superellipse", "g1", "g2")


@dataclass(frozen=True)
class SMGeometry:
    te_closure: str = "arc"
    te_ext: float = 1.0          # reach behind x = 1 in half gaps (1.3 mm)
    te_n: float = 2.0            # superellipse exponent
    te_asym: float = 0.0         # -0.5 .. 0.5
    te_tilt: float = 0.0         # superellipse only, 0 .. 1
    radius: float = 12.5         # C-domain arc radius [m], centred at the trailing edge
    downstream: float = 12.5     # outlet distance behind the trailing edge [m]
    chord: float = 1.0


def load_dat(path: str | Path | None = None) -> np.ndarray:
    """Points of a Selig-format file (upper TE -> LE -> lower TE); the bundled UIUC NACA 2412 by default."""
    if path is None:
        text = resources.files("ansys_study_runner").joinpath("data/naca2412.dat").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2:
            rows.append((float(parts[0]), float(parts[1])))
    return np.array(rows)


def profile_spline(pts: np.ndarray) -> tuple[BSpline, np.ndarray, int]:
    """Natural cubic spline through all points, chord-length parameter (exactly as project V9)."""
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    spl = make_interp_spline(s, pts, k=3, bc_type="natural")
    i_le = int(np.argmin(pts[:, 0]))
    return spl, s, i_le


def _bezier_spline(ctrl: np.ndarray) -> BSpline:
    k = len(ctrl) - 1
    t = np.r_[[0.0] * (k + 1), [1.0] * (k + 1)]
    return BSpline(t, np.asarray(ctrl, float), k)


def _superellipse(spec: SMGeometry, p_lo: np.ndarray, p_up: np.ndarray, direction: np.ndarray) -> BSpline:
    b = 0.5 * float(p_up[1] - p_lo[1])
    mid = 0.5 * (p_up + p_lo)
    y_tip = spec.te_asym * b
    th = np.linspace(0.0, 0.5 * np.pi, 4001)
    q = 2.0 / spec.te_n
    c, s = np.cos(th) ** q, np.sin(th) ** q          # tip (1, 0) -> end (0, 1)
    c[-1], s[0] = 0.0, 0.0
    lower = np.column_stack([c, y_tip - (b + y_tip) * s])[::-1]
    upper = np.column_stack([c, y_tip + (b - y_tip) * s])
    loop = np.vstack([lower, upper[1:]])
    a = spec.te_ext * b
    # shear along the chosen direction, so that both end points stay where they are
    pts = np.column_stack([mid[0] + a * loop[:, 0], mid[1] + loop[:, 1] + a * loop[:, 0] * direction[1] / direction[0]])
    pts[0], pts[-1] = p_lo, p_up
    u = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    v = np.linspace(0.0, u[-1], 121)
    samples = np.column_stack([np.interp(v, u, pts[:, 0]), np.interp(v, u, pts[:, 1])])
    samples[0], samples[-1] = p_lo, p_up
    return make_interp_spline(v / u[-1], samples, k=3)


def _bezier_closure(spec: SMGeometry, p_lo: np.ndarray, p_up: np.ndarray, t_lo: np.ndarray, t_up: np.ndarray,
                    k_lo: float, k_up: float, reach: float) -> BSpline:
    """Bezier from p_lo to p_up whose tip lies `reach` behind the end points."""
    f_lo, f_up = 1.0 - spec.te_asym, 1.0 + spec.te_asym
    n_lo, n_up = np.array([-t_lo[1], t_lo[0]]), np.array([-t_up[1], t_up[0]])

    def curve(h: float) -> BSpline:
        hl, hu = h * f_lo, h * f_up
        if spec.te_closure == "g1":
            ctrl = [p_lo, p_lo + hl * t_lo, p_up + hu * t_up, p_up]
        else:   # curvature at the end of a quintic: k = 0.8 * offset / handle^2
            ctrl = [p_lo, p_lo + hl * t_lo, p_lo + 2 * hl * t_lo + 1.25 * k_lo * hl**2 * n_lo,
                    p_up + 2 * hu * t_up + 1.25 * k_up * hu**2 * n_up, p_up + hu * t_up, p_up]
        return _bezier_spline(np.array(ctrl))

    def tip(h: float) -> float:
        return float(curve(h)(np.linspace(0, 1, 801))[:, 0].max()) - float(max(p_lo[0], p_up[0]))

    return curve(brentq(lambda h: tip(h) - reach, 1e-3 * reach, 5.0 * reach, xtol=1e-10))


def te_closure_curve(spec: SMGeometry, p_up: np.ndarray, p_lo: np.ndarray, t_up: np.ndarray, t_lo: np.ndarray,
                     k_up: float = 0.0, k_lo: float = 0.0) -> tuple[str, dict]:
    """Closure from the lower to the upper trailing-edge point. Returns ("arc", props) or ("bspline", props).

    t_up / t_lo: unit tangents pointing downstream out of the upper / lower surface; k_up / k_lo:
    signed curvatures of the surfaces along these directions (positive: turning left).
    """
    b = 0.5 * float(p_up[1] - p_lo[1])
    centre = 0.5 * (p_up + p_lo)
    if spec.te_closure == "arc":
        return "arc", {"center": (float(centre[0]), float(centre[1])), "radius": b}
    if spec.te_closure == "superellipse":
        mean = t_up + t_lo
        slope = spec.te_tilt * mean[1] / mean[0]
        return "bspline", {"spline": _superellipse(spec, p_lo, p_up, np.array([1.0, slope]))}
    if spec.te_closure in ("g1", "g2"):
        return "bspline", {"spline": _bezier_closure(spec, p_lo, p_up, t_lo, t_up, k_lo, k_up, spec.te_ext * b)}
    raise ValueError(f"unknown te_closure {spec.te_closure!r}; use one of {TE_CLOSURES}")


def check_closure(p: np.ndarray, x_te: float) -> None:
    """The closure must stay behind the trailing-edge points and must not fold back or cross itself."""
    if p[:, 0].min() < x_te - 1e-6:
        raise ValueError("TE closure reaches in front of x = 1")
    i = int(np.argmax(p[:, 0]))
    xs = np.linspace(x_te, p[i, 0], 200)[1:-1]
    lo, up = p[:i + 1], p[i:][::-1]
    # 1 um: ripple of the interpolating spline on an almost straight base
    if any((np.maximum.accumulate(q[:, 0]) - q[:, 0]).max() > 1e-6 for q in (lo, up)):
        raise ValueError("TE closure folds back")
    if np.any(np.interp(xs, up[:, 0], up[:, 1]) - np.interp(xs, lo[:, 0], lo[:, 1]) <= 0):
        raise ValueError("TE closure crosses itself")


@dataclass
class SMDomain:
    spec: SMGeometry
    points: np.ndarray
    face: Face
    edges: list[Edge]
    te_tip_x: float

    def info(self) -> dict:
        return {
            "spec": asdict(self.spec),
            "chord": self.spec.chord,
            "te_gap": float(self.points[0, 1] - self.points[-1, 1]),
            "te_thickness": float(self.points[0, 1] - self.points[-1, 1]),
            "te_tip_x": self.te_tip_x,
            "edges": [edge_info(e) for e in self.edges],
            "groups": {"inlet": ["inlet_arc", "inlet_top", "inlet_bottom"], "outlet": ["outlet"],
                       "airfoil": ["upper", "lower", "te"]},
        }

    def write(self, step_path: str | Path, info_path: str | Path | None = None) -> dict:
        step_path = Path(step_path)
        step_path.parent.mkdir(parents=True, exist_ok=True)
        step_path.write_text(StepWriter().document(self.face, name=step_path.stem), encoding="ascii")
        info = self.info()
        if info_path:
            Path(info_path).write_text(json.dumps(info, indent=2), encoding="utf-8")
        return info


def build_sm_domain(spec: SMGeometry = SMGeometry(), dat: str | Path | None = None) -> SMDomain:
    pts = load_dat(dat) * spec.chord
    spl, s, i_le = profile_spline(pts)
    up_spl, lo_spl = split_bspline(spl, float(s[i_le]))

    v_te_u, v_le, v_te_l = Vertex(tuple(pts[0])), Vertex(tuple(pts[i_le])), Vertex(tuple(pts[-1]))
    upper = _bspline_edge(up_spl, v_te_u, v_le, "upper")
    lower = _bspline_edge(lo_spl, v_le, v_te_l, "lower")

    d1, d2 = spl.derivative(), spl.derivative(2)
    v_up, v_lo = np.asarray(d1(s[0]), float), np.asarray(d1(s[-1]), float)
    a_up, a_lo = np.asarray(d2(s[0]), float), np.asarray(d2(s[-1]), float)

    def curv(v, a):
        return float((v[0] * a[1] - v[1] * a[0]) / np.linalg.norm(v) ** 3)
    # the upper surface runs TE -> LE, so its downstream tangent and curvature change sign
    t_up, t_lo = -v_up / np.linalg.norm(v_up), v_lo / np.linalg.norm(v_lo)
    kind, props = te_closure_curve(spec, pts[0], pts[-1], t_up, t_lo, -curv(v_up, a_up), curv(v_lo, a_lo))
    if kind == "arc":
        te = Edge("arc", v_te_l, v_te_u, "te", center=props["center"], radius=props["radius"])
        tip = props["center"][0] + props["radius"]
    else:
        te = _bspline_edge(props["spline"], v_te_l, v_te_u, "te")
        dense = props["spline"](np.linspace(0, 1, 2001))
        check_closure(dense, float(pts[0, 0]))
        tip = float(dense[:, 0].max())

    xt, yt = float(0.5 * (pts[0, 0] + pts[-1, 0])), float(0.5 * (pts[0, 1] + pts[-1, 1]))
    R, D = spec.radius, spec.downstream
    a_top, a_bot = Vertex((xt, yt + R)), Vertex((xt, yt - R))
    o_top, o_bot = Vertex((xt + D, yt + R)), Vertex((xt + D, yt - R))
    bottom = Edge("line", a_bot, o_bot, "inlet_bottom")
    outlet = Edge("line", o_bot, o_top, "outlet")
    top = Edge("line", o_top, a_top, "inlet_top")
    arc = Edge("arc", a_top, a_bot, "inlet_arc", center=(xt, yt), radius=R)

    face = Face(outer=[(bottom, True), (outlet, True), (top, True), (arc, True)],
                holes=[[(te, False), (lower, False), (upper, False)]])
    return SMDomain(spec, pts, face, [upper, lower, te, arc, top, bottom, outlet], tip)
