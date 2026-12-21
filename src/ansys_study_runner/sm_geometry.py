"""Brief-conform geometry for the Systems Modelling NACA 2412 project (SM mode).

Profile    the 35 points of the UIUC file naca2412.dat, kept exactly: one natural cubic spline
           with chord-length parameter from the upper trailing edge around the leading edge to
           the lower trailing edge, split only at the leading-edge point (as in project V9).
TE closure the file's trailing edge is open (y = +-1.3 mm at x = 1). Variants:
             arc      semicircle r = 1.3 mm about (1, 0)                       (V9)
             ellipse  half ellipse about (1, 0), vertical semi-axis 1.3 mm,
                      horizontal semi-axis te_ext * 1.3 mm
             bezier   cubic Bezier tangent to both surfaces (G1), handle length
                      te_ext * 1.3 mm; it ends about 0.75 * te_ext * 1.3 mm behind x = 1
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

from .geometry import _bspline_edge, edge_info, split_bspline
from .step import Edge, Face, StepWriter, Vertex

TE_CLOSURES = ("arc", "ellipse", "bezier")


@dataclass(frozen=True)
class SMGeometry:
    te_closure: str = "arc"
    te_ext: float = 1.0          # ellipse/bezier length in units of the half gap (1.3 mm)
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


def te_closure_curve(spec: SMGeometry, p_up: np.ndarray, p_lo: np.ndarray, t_up: np.ndarray,
                     t_lo: np.ndarray) -> tuple[str, dict]:
    """Closure from the lower to the upper trailing-edge point. Returns ("arc", props) or ("bspline", props).

    t_up / t_lo: unit tangents pointing downstream out of the upper / lower surface.
    """
    b = 0.5 * float(p_up[1] - p_lo[1])
    centre = 0.5 * (p_up + p_lo)
    if spec.te_closure == "arc":
        return "arc", {"center": (float(centre[0]), float(centre[1])), "radius": b}
    if spec.te_closure == "ellipse":
        a = spec.te_ext * b
        th = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 41)
        pts = np.column_stack([centre[0] + a * np.cos(th), centre[1] + b * np.sin(th)])
        pts[0], pts[-1] = p_lo, p_up
        # end derivatives are vertical-free (horizontal tangent) like the exact ellipse
        u = np.linspace(0.0, 1.0, len(pts))
        spl = make_interp_spline(u, pts, k=3, bc_type=([(1, np.array([a, 0.0]) * np.pi)], [(1, np.array([-a, 0.0]) * np.pi)]))
        return "bspline", {"spline": spl}
    if spec.te_closure == "bezier":
        L = spec.te_ext * b
        ctrl = np.array([p_lo, p_lo + L * t_lo, p_up + L * t_up, p_up])
        return "bspline", {"spline": _bezier_spline(ctrl)}
    raise ValueError(f"unknown te_closure {spec.te_closure!r}; use one of {TE_CLOSURES}")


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

    d = spl.derivative()
    t_up = -np.asarray(d(s[0]), float)          # upper surface runs TE -> LE, so reverse
    t_lo = np.asarray(d(s[-1]), float)
    t_up /= np.linalg.norm(t_up)
    t_lo /= np.linalg.norm(t_lo)
    kind, props = te_closure_curve(spec, pts[0], pts[-1], t_up, t_lo)
    if kind == "arc":
        te = Edge("arc", v_te_l, v_te_u, "te", center=props["center"], radius=props["radius"])
        tip = props["center"][0] + props["radius"]
    else:
        te = _bspline_edge(props["spline"], v_te_l, v_te_u, "te")
        tip = float(props["spline"](np.linspace(0, 1, 201))[:, 0].max())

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
