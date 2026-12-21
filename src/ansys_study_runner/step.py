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
        return self._wrap(sbsm, "MANIFOLD_SURFACE_SHAPE_REPRESENTATION", name, tol)

    def _wrap(self, item: int, rep_type: str, name: str, tol: float) -> str:
        origin = self.axis((0, 0, 0))
        lu = self.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) )")
        au = self.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
        su = self.add("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
        unc = self.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({_f(tol)}),#{lu},'distance_accuracy_value','')")
        ctx = self.add(
            "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#%d)) "
            "GLOBAL_UNIT_ASSIGNED_CONTEXT((#%d,#%d,#%d)) REPRESENTATION_CONTEXT('','3D') )" % (unc, lu, au, su)
        )
        rep = self.add(f"{rep_type}('{name}',(#{origin},#{item}),#{ctx})")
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


# ---------------------------------------------------------------------------
# Extruded solid (pseudo-2D slab for 3D-only solvers such as the Fluent GPU solver)


class SolidStepWriter(StepWriter):
    """Extrudes a Face by `span` in +z and writes it as a closed B-rep solid.

    Side faces: lines -> PLANE, arcs -> CYLINDRICAL_SURFACE, B-splines -> SURFACE_OF_LINEAR_EXTRUSION.
    """

    def point3(self, p, z: float) -> int:
        return self.add(f"CARTESIAN_POINT('',{_pt((p[0], p[1], z))})")

    def vertex_z(self, v: Vertex, z: float) -> int:
        key = (id(v), z)
        if key not in self._vz:
            self._vz[key] = self.add(f"VERTEX_POINT('',#{self.point3(v.xy, z)})")
        return self._vz[key]

    def curve_z(self, e: Edge, z: float) -> int:
        if e.kind == "line":
            p0 = np.array(e.start.xy, float)
            d = np.array(e.end.xy, float) - p0
            length = float(np.linalg.norm(d))
            pid = self.point3(p0, z)
            did = self.direction((d[0] / length, d[1] / length, 0.0))
            vid = self.add(f"VECTOR('',#{did},{_f(length)})")
            return self.add(f"LINE('',#{pid},#{vid})")
        if e.kind == "arc":
            ax = self.axis((e.center[0], e.center[1], z))
            return self.add(f"CIRCLE('',#{ax},{_f(e.radius)})")
        cps = ",".join(f"#{self.point3(p, z)}" for p in e.ctrl)
        mults = ",".join(str(m) for m in e.mults)
        knots = ",".join(_f(k) for k in e.knots)
        return self.add(
            f"B_SPLINE_CURVE_WITH_KNOTS('',{e.degree},({cps}),.UNSPECIFIED.,.F.,.F.,"
            f"({mults}),({knots}),.UNSPECIFIED.)"
        )

    def edge_z(self, e: Edge, z: float) -> tuple[int, int]:
        key = (id(e), z)
        if key not in self._ez:
            c = self.curve_z(e, z)
            eid = self.add(f"EDGE_CURVE('{e.name}',#{self.vertex_z(e.start, z)},#{self.vertex_z(e.end, z)},#{c},.T.)")
            self._ez[key] = (eid, c)
        return self._ez[key]

    def vertical(self, v: Vertex, span: float) -> int:
        if id(v) not in self._vert:
            pid = self.point3(v.xy, 0.0)
            did = self.direction((0, 0, 1))
            vec = self.add(f"VECTOR('',#{did},{_f(span)})")
            line = self.add(f"LINE('',#{pid},#{vec})")
            self._vert[id(v)] = self.add(
                f"EDGE_CURVE('',#{self.vertex_z(v, 0.0)},#{self.vertex_z(v, span)},#{line},.T.)")
        return self._vert[id(v)]

    def oe(self, eid: int, sense: bool) -> int:
        return self.add(f"ORIENTED_EDGE('',*,*,#{eid},{'.T.' if sense else '.F.'})")

    def cap(self, f: Face, z: float, top: bool) -> int:
        def loop(edges):
            ids = [self.oe(self.edge_z(e, z)[0], s) for e, s in edges]
            return self.add("EDGE_LOOP('',(" + ",".join(f"#{i}" for i in ids) + "))")
        flag = ".T." if top else ".F."
        bounds = [self.add(f"FACE_OUTER_BOUND('',#{loop(f.outer)},{flag})")]
        bounds += [self.add(f"FACE_BOUND('',#{loop(h)},{flag})") for h in f.holes]
        plane = self.add(f"PLANE('',#{self.axis((0, 0, z))})")
        return self.add("ADVANCED_FACE('" + ("sym_top" if top else "sym_bottom") + "',("
                        + ",".join(f"#{b}" for b in bounds) + f"),#{plane},{flag})")

    def side(self, e: Edge, sense: bool, span: float) -> int:
        a, b = (e.start, e.end) if sense else (e.end, e.start)
        bot, bot_curve = self.edge_z(e, 0.0)
        top, _ = self.edge_z(e, span)
        ids = [self.oe(bot, sense), self.oe(self.vertical(b, span), True),
               self.oe(top, not sense), self.oe(self.vertical(a, span), False)]
        lp = self.add("EDGE_LOOP('',(" + ",".join(f"#{i}" for i in ids) + "))")
        bound = self.add(f"FACE_OUTER_BOUND('',#{lp},.T.)")
        # outward normal of the side face = loop direction x z
        pa, pb = np.array(a.xy, float), np.array(b.xy, float)
        if e.kind == "line":
            d = pb - pa
            n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
            ax = self.axis((pa[0], pa[1], 0.0), z=(n[0], n[1], 0.0), x=(0, 0, 1))
            surf, same = self.add(f"PLANE('',#{ax})"), True
        elif e.kind == "arc":
            surf = self.add(f"CYLINDRICAL_SURFACE('',#{self.axis((e.center[0], e.center[1], 0.0))},{_f(e.radius)})")
            # arcs run counter-clockwise start -> end; used forward the outward side is away from the centre
            same = sense
        else:
            did = self.direction((0, 0, 1))
            vec = self.add(f"VECTOR('',#{did},{_f(span)})")
            surf = self.add(f"SURFACE_OF_LINEAR_EXTRUSION('',#{bot_curve},#{vec})")
            same = sense
        return self.add(f"ADVANCED_FACE('{e.name}',(#{bound}),#{surf},{'.T.' if same else '.F.'})")

    def solid_document(self, face: Face, span: float, name: str = "domain", tol: float = 1e-7) -> str:
        self._vz, self._ez, self._vert = {}, {}, {}
        faces = [self.cap(face, 0.0, False), self.cap(face, span, True)]
        for lp in [face.outer] + face.holes:
            for e, s in lp:
                faces.append(self.side(e, s, span))
        shell = self.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in faces) + "))")
        brep = self.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")
        return self._wrap(brep, "ADVANCED_BREP_SHAPE_REPRESENTATION", name, tol)
