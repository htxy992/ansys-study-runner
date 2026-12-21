"""Minimal STEP (AP214) writer for one planar face with curved edges.

Enough for a 2D CFD domain: B-spline curves, lines and circular arcs bounding a face in the
XY plane, written as a surface body that Ansys imports with Analysis Type 2D. No CAD kernel
needed, so it runs on any Python with numpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


def _f(v: float) -> str:
    s = repr(float(v))
    if "e" in s or "E" in s:
        mant, exp = s.lower().split("e")
        if "." not in mant:
            mant += "."
        return f"{mant}E{int(exp)}"
    return s if "." in s else s + "."


def _pt(p) -> str:
    x, y = float(p[0]), float(p[1])
    z = float(p[2]) if len(p) > 2 else 0.0
    return f"({_f(x)},{_f(y)},{_f(z)})"


@dataclass
class Vertex:
    xy: tuple[float, float]


@dataclass
class Edge:
    """Curve between two vertices. kind: 'bspline' | 'line' | 'arc'."""

    kind: str
    start: Vertex
    end: Vertex
    name: str = ""
    degree: int = 3
    ctrl: np.ndarray | None = None        # bspline control points (n, 2)
    knots: np.ndarray | None = None       # bspline distinct knots
    mults: list[int] | None = None        # bspline multiplicities
    center: tuple[float, float] | None = None  # arc centre; arc runs counter-clockwise start -> end
    radius: float | None = None


@dataclass
class Face:
    outer: list[tuple[Edge, bool]]                  # counter-clockwise, (edge, same direction?)
    holes: list[list[tuple[Edge, bool]]] = field(default_factory=list)  # clockwise


class StepWriter:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self._ids: dict[int, int] = {}

    def add(self, text: str) -> int:
        self.lines.append(text)
        return len(self.lines)

    def ref(self, i: int) -> str:
        return f"#{i}"

    # -- geometry -------------------------------------------------------

    def point(self, p) -> int:
        return self.add(f"CARTESIAN_POINT('',{_pt(p)})")

    def direction(self, d) -> int:
        return self.add(f"DIRECTION('',{_pt(d)})")

    def axis(self, origin, z=(0, 0, 1), x=(1, 0, 0)) -> int:
        o = self.point(origin)
        a = self.direction(z)
        r = self.direction(x)
        return self.add(f"AXIS2_PLACEMENT_3D('',#{o},#{a},#{r})")

    def vertex(self, v: Vertex) -> int:
        key = id(v)
        if key not in self._ids:
            self._ids[key] = self.add(f"VERTEX_POINT('',#{self.point(v.xy)})")
        return self._ids[key]

    def curve(self, e: Edge) -> int:
        if e.kind == "line":
            p0 = np.array(e.start.xy, float)
            d = np.array(e.end.xy, float) - p0
            length = float(np.linalg.norm(d))
            pid = self.point(p0)
            did = self.direction(d / length)
            vid = self.add(f"VECTOR('',#{did},{_f(length)})")
            return self.add(f"LINE('',#{pid},#{vid})")
        if e.kind == "arc":
            ax = self.axis(e.center)
            return self.add(f"CIRCLE('',#{ax},{_f(e.radius)})")
        if e.kind == "bspline":
            cps = ",".join(f"#{self.point(p)}" for p in e.ctrl)
            mults = ",".join(str(m) for m in e.mults)
            knots = ",".join(_f(k) for k in e.knots)
            return self.add(
                f"B_SPLINE_CURVE_WITH_KNOTS('',{e.degree},({cps}),.UNSPECIFIED.,.F.,.F.,"
                f"({mults}),({knots}),.UNSPECIFIED.)"
            )
        raise ValueError(e.kind)

    def edge(self, e: Edge) -> int:
        key = id(e)
        if key not in self._ids:
            c = self.curve(e)
            self._ids[key] = self.add(
                f"EDGE_CURVE('{e.name}',#{self.vertex(e.start)},#{self.vertex(e.end)},#{c},.T.)"
            )
        return self._ids[key]

    def loop(self, edges: list[tuple[Edge, bool]]) -> int:
        oes = []
        for e, sense in edges:
            eid = self.edge(e)
            oes.append(self.add(f"ORIENTED_EDGE('',*,*,#{eid},{'.T.' if sense else '.F.'})"))
        return self.add("EDGE_LOOP('',(" + ",".join(f"#{i}" for i in oes) + "))")

    def face(self, f: Face) -> int:
        bounds = [self.add(f"FACE_OUTER_BOUND('',#{self.loop(f.outer)},.T.)")]
        for h in f.holes:
            bounds.append(self.add(f"FACE_BOUND('',#{self.loop(h)},.T.)"))
        plane = self.add(f"PLANE('',#{self.axis((0, 0, 0))})")
        return self.add("ADVANCED_FACE('',(" + ",".join(f"#{b}" for b in bounds) + f"),#{plane},.T.)")

    # -- file -----------------------------------------------------------

    def document(self, face: Face, name: str = "domain", tol: float = 1e-7) -> str:
        fid = self.face(face)
        shell = self.add(f"OPEN_SHELL('',(#{fid}))")
        sbsm = self.add(f"SHELL_BASED_SURFACE_MODEL('',(#{shell}))")
        origin = self.axis((0, 0, 0))
        lu = self.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) )")
        au = self.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
        su = self.add("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
        unc = self.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({_f(tol)}),#{lu},'distance_accuracy_value','')")
        ctx = self.add(
            "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#%d)) "
            "GLOBAL_UNIT_ASSIGNED_CONTEXT((#%d,#%d,#%d)) REPRESENTATION_CONTEXT('','3D') )" % (unc, lu, au, su)
        )
        rep = self.add(f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('{name}',(#{origin},#{sbsm}),#{ctx})")
        app = self.add("APPLICATION_CONTEXT('automotive design')")
        self.add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app})")
        pctx = self.add(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
        prod = self.add(f"PRODUCT('{name}','{name}','',(#{pctx}))")
        pdf = self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
        pdc = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
        pd = self.add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdc})")
        pds = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")

        stamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        head = (
            "ISO-10303-21;\nHEADER;\n"
            "FILE_DESCRIPTION(('2D CFD domain'),'2;1');\n"
            f"FILE_NAME('{name}.step','{stamp}',(''),(''),'ansys-study-runner','ansys-study-runner','');\n"
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
        )
        body = "".join(f"#{i}={t};\n" for i, t in enumerate(self.lines, 1))
        return head + body + "ENDSEC;\nEND-ISO-10303-21;\n"
