"""Independent reference mesh for SM mode, built without Ansys Meshing.

Why: with the brief's method the wall spacing hardly reacts to the parameters, and Ansys Meshing
2026 R1 crashed when asked for much finer walls, so it cannot supply its own converged reference.
Here the wall is discretised directly (fine at LE and TE), a structured quad layer is grown along
smoothed wall normals, and gmsh fills the C-domain with triangles, refined in the wake. The
reference uses the same geometry, domain and Fluent setup; it is never part of an M2 family.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from .geometry import _sample

# lengths in metres; each level has about 0.6 x the spacing of the one before
LEVELS = [
    {"ds_max": 8.0e-3, "ds_le": 5.0e-4, "ds_te": 1.6e-4, "ds_growth": 0.10, "h1": 4.0e-6, "growth": 1.16,
     "stack": 0.040, "wake": 5.0e-3, "far": 0.8, "size_growth": 0.12},
    {"ds_max": 5.0e-3, "ds_le": 3.0e-4, "ds_te": 1.0e-4, "ds_growth": 0.06, "h1": 2.5e-6, "growth": 1.10,
     "stack": 0.040, "wake": 3.0e-3, "far": 0.5, "size_growth": 0.08},
    {"ds_max": 3.0e-3, "ds_le": 1.8e-4, "ds_te": 6.0e-5, "ds_growth": 0.036, "h1": 1.6e-6, "growth": 1.065,
     "stack": 0.040, "wake": 1.8e-3, "far": 0.35, "size_growth": 0.055},
]


def _resample(p: np.ndarray, spacing) -> np.ndarray:
    """Points along polyline p (kept end points) with local spacing(xy)."""
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    f = np.r_[0.0, np.cumsum(np.diff(s) / spacing(0.5 * (p[1:] + p[:-1])))]
    n = max(2, int(math.ceil(f[-1])))
    si = np.interp(np.linspace(0, f[-1], n + 1), f, s)
    return np.column_stack([interp1d(s, p[:, 0])(si), interp1d(s, p[:, 1])(si)])


def wall_loop(dom, lv: dict) -> np.ndarray:
    """Closed wall loop (counter-clockwise, first point not repeated): te, upper, lower."""
    by = {e.name: e for e in dom.edges}
    te_up, te_lo, le = dom.points[0], dom.points[-1], np.array([0.0, 0.0])

    def sp(q):
        d_te = np.minimum(np.hypot(*(q - te_up).T), np.hypot(*(q - te_lo).T))
        d_te = np.where(q[:, 0] > 1.0, 0.0, d_te)
        d_le = np.hypot(*(q - le).T)
        return np.minimum.reduce([np.full(len(q), lv["ds_max"]), lv["ds_te"] + lv["ds_growth"] * d_te,
                                  lv["ds_le"] + lv["ds_growth"] * d_le])
    parts = [_resample(_sample(by[n], 20001), sp)[:-1] for n in ("te", "upper", "lower")]
    return np.vstack(parts)


def _normals(w: np.ndarray) -> np.ndarray:
    """Outward unit normals whose angle never runs backwards near the trailing edge.

    Where the closure meets a surface at a concave kink the raw normals would cross; a running
    minimum/maximum of the angle (averaged) plus smoothing keeps the layer lines apart.
    """
    t = np.roll(w, -1, axis=0) - np.roll(w, 1, axis=0)
    ang = np.unwrap(np.arctan2(-t[:, 0], t[:, 1]))            # outward normal of a CCW loop
    n = len(w)
    k = n // 3                                               # start the unrolled loop mid-surface
    a = np.r_[ang[k:], ang[:k] + 2 * np.pi]
    x = np.r_[w[k:, 0], w[:k, 0]]
    near = x > 0.97
    i0, i1 = np.flatnonzero(near)[[0, -1]]
    seg = a[i0:i1 + 1]
    seg = 0.5 * (np.maximum.accumulate(seg) + np.minimum.accumulate(seg[::-1])[::-1])
    a[i0:i1 + 1] = seg
    ds = np.hypot(*np.diff(np.vstack([w, w[:1]]), axis=0).T)
    ds = np.r_[ds[k:], ds[:k]]
    for _ in range(60):                                      # length-weighted smoothing
        l, r = np.r_[a[-1] - 2 * np.pi, a[:-1]], np.r_[a[1:], a[0] + 2 * np.pi]
        dl, dr = np.r_[ds[-1], ds[:-1]], ds
        a = 0.5 * a + 0.5 * (l * dr + r * dl) / (dl + dr)
    a = np.r_[a[n - k:] - 2 * np.pi, a[:n - k]]
    return np.column_stack([np.cos(a), np.sin(a)])


def layer_heights(lv: dict) -> np.ndarray:
    n = int(math.ceil(math.log(1 + lv["stack"] * (lv["growth"] - 1) / lv["h1"]) / math.log(lv["growth"])))
    return lv["h1"] * (lv["growth"] ** np.arange(n + 1) - 1) / (lv["growth"] - 1)


def _outer_triangles(dom, loop: np.ndarray, lv: dict, aoa: float):
    """gmsh: triangles between the layer's outer loop (kept node for node) and the C-domain."""
    import gmsh

    R, D = dom.spec.radius, dom.spec.downstream
    seg = np.hypot(*np.diff(np.vstack([loop, loop[:1]]), axis=0).T)
    sizes = np.maximum(0.5 * (seg + np.roll(seg, 1)), 0.4 * lv["wake"])
    slope = math.tan(math.radians(aoa)) * 0.6                # wake: between chord line and free stream
    g = lv["size_growth"]
    from scipy.spatial import cKDTree
    tree = cKDTree(loop)

    def size(dim, tag, x, y, z, lc):
        d, i = tree.query((x, y))
        s = sizes[i] + g * d
        if x > 1.0:
            ds = x - 1.0
            off = max(0.0, abs(y - slope * ds) - (0.04 + 0.05 * ds))
            s = min(s, lv["wake"] + lv.get("wake_growth", 0.02) * ds + g * off)
        return float(min(s, lv["far"]))

    gmsh.initialize(["", "-v", "2"], interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        for k, v in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                     ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.Algorithm", 6)):
            gmsh.option.setNumber(k, v)
        geo = gmsh.model.geo
        ip = [geo.addPoint(float(x), float(y), 0.0) for x, y in loop]
        il = [geo.addLine(ip[i], ip[(i + 1) % len(ip)]) for i in range(len(ip))]
        for ln in il:
            geo.mesh.setTransfiniteCurve(ln, 2)
        c = geo.addPoint(1.0, 0.0, 0.0)
        P = [geo.addPoint(x, y, 0.0) for x, y in ((1, -R), (1 + D, -R), (1 + D, R), (1, R), (1 - R, 0))]
        bot, out, top = geo.addLine(P[0], P[1]), geo.addLine(P[1], P[2]), geo.addLine(P[2], P[3])
        a1, a2 = geo.addCircleArc(P[3], c, P[4]), geo.addCircleArc(P[4], c, P[0])
        s = geo.addPlaneSurface([geo.addCurveLoop([bot, out, top, a1, a2]), geo.addCurveLoop(il)])
        geo.synchronize()
        gmsh.model.mesh.setSizeCallback(size)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        xy = np.asarray(xyz).reshape(-1, 3)[:, :2]
        idx = {int(t): i for i, t in enumerate(tags)}
        et, _, en = gmsh.model.mesh.getElements(2, s)
        if list(et) != [2]:
            raise RuntimeError("reference mesh: gmsh returned element types %s" % list(et))
        tri = np.array([idx[int(v)] for v in en[0]]).reshape(-1, 3)
        inner = [idx[int(gmsh.model.mesh.getNodes(0, p)[0][0])] for p in ip]
        edges = {}
        for name, curves in (("inlet", (bot, top, a1, a2)), ("outlet", (out,))):
            for cv in curves:
                n2 = gmsh.model.mesh.getElements(1, cv)[2][0]
                for a, b in np.asarray(n2).reshape(-1, 2):
                    edges[frozenset((idx[int(a)], idx[int(b)]))] = name
    finally:
        gmsh.finalize()
    return xy, tri, inner, edges


def write_msh2d(path: Path, xy: np.ndarray, cells: list, boundary: dict) -> dict:
    """Fluent ASCII 2D mesh. cells: counter-clockwise node tuples (0-based); boundary: edge -> zone name."""
    seen: dict = {}
    for c, nodes in enumerate(cells, 1):
        for i, a in enumerate(nodes):
            b = nodes[(i + 1) % len(nodes)]
            key = (a, b) if a < b else (b, a)
            if key in seen:
                if seen[key][3]:
                    raise ValueError("edge shared by more than two cells")
                seen[key][3] = c
            else:
                seen[key] = [a, b, c, 0]
    zones = {"interior-fluid": [], "inlet": [], "outlet": [], "airfoil": []}
    for (a, b), f in seen.items():
        zones["interior-fluid" if f[3] else boundary[frozenset((a, b))]].append(f)
    meta = {"interior-fluid": (1, 2, "interior"), "inlet": (5, 10, "velocity-inlet"),
            "outlet": (6, 5, "pressure-outlet"), "airfoil": (7, 3, "wall")}
    with Path(path).open("w", encoding="ascii", newline="\n") as f:
        f.write('(0 "reference mesh by ansys-study-runner")\n(2 2)\n(10 (0 1 %x 0 2))\n(10 (3 1 %x 1 2)(\n' % (len(xy), len(xy)))
        np.savetxt(f, xy, fmt="%.15e")
        f.write("))\n(12 (0 1 %x 0))\n(12 (2 1 %x 1 0)(\n" % (len(cells), len(cells)))
        ty = ["1" if len(c) == 3 else "3" for c in cells]
        for i in range(0, len(ty), 40):
            f.write(" ".join(ty[i:i + 40]) + "\n")
        f.write("))\n(13 (0 1 %x 0))\n" % len(seen))
        first = 1
        for name, faces in zones.items():
            zid, bc, _ = meta[name]
            f.write("(13 (%x %x %x %x 2)(\n" % (zid, first, first + len(faces) - 1, bc))
            f.write("\n".join("%x %x %x %x" % (a + 1, b + 1, c0, c1) for a, b, c0, c1 in faces))
            f.write("\n))\n")
            first += len(faces)
        f.write("(45 (2 fluid fluid)())\n")
        for name, (zid, _, t) in meta.items():
            f.write("(45 (%d %s %s)())\n" % (zid, t, name))
    return {k: len(v) for k, v in zones.items()}


def _quality(xy: np.ndarray, cells: list) -> tuple[float, float]:
    """(smallest signed area, largest equiangle skewness)"""
    amin, smax = np.inf, 0.0
    for k, ideal in ((3, 60.0), (4, 90.0)):
        c = np.array([q for q in cells if len(q) == k])
        if not len(c):
            continue
        p = xy[c]
        nx = np.roll(p, -1, axis=1)
        amin = min(amin, float((0.5 * (p[..., 0] * nx[..., 1] - p[..., 1] * nx[..., 0]).sum(axis=1)).min()))
        u, v = nx - p, np.roll(p, 1, axis=1) - p
        cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        ang = np.degrees(np.arctan2(cross, (u * v).sum(-1)))
        smax = max(smax, float(np.maximum((ang.max(1) - ideal) / (180 - ideal), (ideal - ang.min(1)) / ideal).max()))
    return amin, smax


def build_reference(dom, level: int, out: Path, aoa: float = 6.0, levels: list | None = None) -> dict:
    lv = (levels or LEVELS)[level]
    w = wall_loop(dom, lv)
    nrm = _normals(w)
    h = layer_heights(lv)
    n = len(w)
    layers = w[None] + h[:, None, None] * nrm[None]
    xy_o, tri, inner, outer_edges = _outer_triangles(dom, layers[-1], lv, aoa)
    nl = len(h) - 1
    # global numbering: layers 0..nl first, then the gmsh nodes that are not on the inner loop
    gid = np.full(len(xy_o), -1)
    gid[inner] = nl * n + np.arange(n)
    used = np.zeros(len(xy_o), bool)
    used[tri.ravel()] = True
    free = np.flatnonzero((gid < 0) & used)
    gid[free] = (nl + 1) * n + np.arange(len(free))
    xy = np.vstack([layers.reshape(-1, 2), xy_o[free]])
    cells = []
    for j in range(nl):
        for i in range(n):
            k = (i + 1) % n
            cells.append((j * n + k, j * n + i, (j + 1) * n + i, (j + 1) * n + k))
    p = xy_o[tri]
    ccw = np.cross(np.c_[p[:, 1] - p[:, 0], np.zeros(len(p))], np.c_[p[:, 2] - p[:, 0], np.zeros(len(p))])[:, 2] > 0
    cells += [tuple(gid[t] if o else gid[t[::-1]]) for t, o in zip(tri, ccw)]
    amin, skew = _quality(xy, cells)
    if amin <= 0:
        raise RuntimeError("reference mesh has %.3g m2 cells (layer lines cross)" % amin)
    boundary = {frozenset((i, (i + 1) % n)): "airfoil" for i in range(n)}
    boundary.update({frozenset(int(gid[v]) for v in e): name for e, name in outer_edges.items()})
    faces = write_msh2d(out, xy, cells, boundary)
    return {"elements": len(cells), "nodes": len(xy), "wall_faces": faces["airfoil"], "layers": nl,
            "quads": nl * n, "min_area": amin, "skewness": {"max": skew}, "h1": lv["h1"]}
