"""2D CFD domain around an airfoil: airfoil hole in a circular far field, written as STEP.

Edges
    upper, lower  cubic B-spline through the surface points, split at the leading edge
                  (one global spline, so the curve is C2 across the LE)
    te            trailing-edge closure: straight line (blunt/truncated) or arc (round); none for sharp
    inlet         far-field half circle upstream (x < centre)
    outlet        far-field half circle downstream
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

from .naca import Airfoil, AirfoilSpec, naca4
from .step import Edge, Face, SolidStepWriter, StepWriter, Vertex


@dataclass(frozen=True)
class DomainSpec:
    airfoil: AirfoilSpec = AirfoilSpec()
    farfield_radius: float = 20.0   # in chords
    farfield_center_x: float = 0.5  # in chords


# ---------------------------------------------------------------------------
# B-spline helpers


def _insert_knot(t: np.ndarray, c: np.ndarray, k: int, u: float) -> tuple[np.ndarray, np.ndarray]:
    """Boehm's algorithm: insert knot u once."""
    l = int(np.searchsorted(t, u, side="right") - 1)
    new_c = np.empty((len(c) + 1, c.shape[1]))
    new_c[: l - k + 1] = c[: l - k + 1]
    for i in range(l - k + 1, l + 1):
        a = (u - t[i]) / (t[i + k] - t[i])
        new_c[i] = (1 - a) * c[i - 1] + a * c[i]
    new_c[l + 1 :] = c[l:]
    return np.insert(t, l + 1, u), new_c


def split_bspline(spl: BSpline, u: float) -> tuple[BSpline, BSpline]:
    """Split a clamped B-spline at parameter u into two clamped pieces describing the same curve."""
    k = spl.k
    t, c = spl.t.copy(), np.asarray(spl.c, float).copy()
    while np.sum(np.isclose(t, u, rtol=0, atol=1e-14)) < k:
        t, c = _insert_knot(t, c, k, u)
    s = int(np.argmax(np.isclose(t, u, rtol=0, atol=1e-14)))
    t1 = np.append(t[: s + k], u)
    t2 = np.insert(t[s:], 0, u)
    return BSpline(t1, c[:s], k), BSpline(t2, c[s - 1 :], k)


def _knots_mults(t: np.ndarray) -> tuple[np.ndarray, list[int]]:
    knots, mults = [], []
    for v in t:
        if knots and abs(v - knots[-1]) < 1e-14:
            mults[-1] += 1
        else:
            knots.append(float(v))
            mults.append(1)
    return np.array(knots), mults


def _bspline_edge(spl: BSpline, start: Vertex, end: Vertex, name: str) -> Edge:
    knots, mults = _knots_mults(spl.t)
    ctrl = np.asarray(spl.c, float).copy()
    ctrl[0], ctrl[-1] = start.xy, end.xy  # make the vertices and curve ends identical
    return Edge("bspline", start, end, name, degree=spl.k, ctrl=ctrl, knots=knots, mults=mults)


def surface_spline(af: Airfoil) -> tuple[BSpline, float]:
    """Interpolating cubic spline upper TE -> LE -> lower TE, centripetal parameterisation."""
    pts = af.loop()
    d = np.sqrt(np.linalg.norm(np.diff(pts, axis=0), axis=1))
    u = np.concatenate([[0.0], np.cumsum(d)])
    u /= u[-1]
    spl = make_interp_spline(u, pts, k=3)
    u_le = float(u[len(af.upper) - 1])
    return spl, u_le


# ---------------------------------------------------------------------------
# Domain


def _sample(e: Edge, n: int = 400) -> np.ndarray:
    if e.kind == "line":
        return np.linspace(e.start.xy, e.end.xy, n)
    if e.kind == "arc":
        cx, cy = e.center
        a0 = np.arctan2(e.start.xy[1] - cy, e.start.xy[0] - cx)
        a1 = np.arctan2(e.end.xy[1] - cy, e.end.xy[0] - cx)
        while a1 <= a0:
            a1 += 2 * np.pi
        a = np.linspace(a0, a1, n)
        return np.column_stack([cx + e.radius * np.cos(a), cy + e.radius * np.sin(a)])
    full = np.concatenate([[k] * m for k, m in zip(e.knots, e.mults)])
    spl = BSpline(full, e.ctrl, e.degree)
    return spl(np.linspace(full[0], full[-1], n))


def edge_info(e: Edge) -> dict:
    p = _sample(e)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    mid = 0.5 * (p[1:] + p[:-1])
    length = float(seg.sum())
    centroid = (mid * seg[:, None]).sum(axis=0) / length
    return {"name": e.name, "kind": e.kind, "length": length, "centroid": [float(centroid[0]), float(centroid[1])],
            "start": list(map(float, e.start.xy)), "end": list(map(float, e.end.xy))}


@dataclass
class Domain:
    spec: DomainSpec
    airfoil: Airfoil
    face: Face
    edges: list[Edge]

    def info(self) -> dict:
        c = self.spec.airfoil.chord
        r = self.spec.farfield_radius * c
        return {
            "spec": {"farfield_radius": self.spec.farfield_radius, "farfield_center_x": self.spec.farfield_center_x,
                     "airfoil": asdict(self.spec.airfoil)},
            "chord": c,
            "te_thickness": self.airfoil.te_thickness,
            "airfoil_area": self.airfoil.area(),
            "domain_area": float(np.pi * r**2 - self.airfoil.area()),
            "edges": [edge_info(e) for e in self.edges],
        }

    def write(self, step_path: str | Path, info_path: str | Path | None = None, span: float | None = None) -> dict:
        """Write the domain as STEP: a 2D surface body, or with `span` (in chords) a one-cell-thick
        extruded solid for 3D-only solvers (Fluent GPU solver)."""
        step_path = Path(step_path)
        step_path.parent.mkdir(parents=True, exist_ok=True)
        if span:
            dz = span * self.spec.airfoil.chord
            text = SolidStepWriter().solid_document(self.face, dz, name=step_path.stem)
        else:
            text = StepWriter().document(self.face, name=step_path.stem)
        step_path.write_text(text, encoding="ascii")
        info = self.info()
        info["span"] = span * self.spec.airfoil.chord if span else None
        if info_path:
            Path(info_path).write_text(json.dumps(info, indent=2), encoding="utf-8")
        return info


def build_domain(spec: DomainSpec) -> Domain:
    af = naca4(spec.airfoil)
    c = spec.airfoil.chord
    spl, u_le = surface_spline(af)
    up_spl, lo_spl = split_bspline(spl, u_le)

    v_te_u = Vertex(tuple(af.upper[-1]))
    v_le = Vertex((0.0, 0.0))
    v_te_l = v_te_u if af.te_closure == "point" else Vertex(tuple(af.lower[-1]))

    upper = _bspline_edge(up_spl, v_te_u, v_le, "upper")
    lower = _bspline_edge(lo_spl, v_le, v_te_l, "lower")
    edges = [upper, lower]
    hole: list[tuple[Edge, bool]]
    if af.te_closure == "point":
        hole = [(lower, False), (upper, False)]
    else:
        if af.te_closure == "line":
            te = Edge("line", v_te_l, v_te_u, "te")
        else:
            mid = 0.5 * (np.array(v_te_u.xy) + np.array(v_te_l.xy))
            te = Edge("arc", v_te_l, v_te_u, "te", center=(float(mid[0]), float(mid[1])),
                      radius=float(af.te_thickness / 2))
        edges.append(te)
        hole = [(te, False), (lower, False), (upper, False)]

    cx, r = spec.farfield_center_x * c, spec.farfield_radius * c
    if r < 2 * c:
        raise ValueError("farfield_radius must be at least 2 chords")
    v_top, v_bot = Vertex((cx, r)), Vertex((cx, -r))
    outlet = Edge("arc", v_bot, v_top, "outlet", center=(cx, 0.0), radius=r)
    inlet = Edge("arc", v_top, v_bot, "inlet", center=(cx, 0.0), radius=r)
    edges += [inlet, outlet]
    face = Face(outer=[(outlet, True), (inlet, True)], holes=[hole])
    return Domain(spec, af, face, edges)
