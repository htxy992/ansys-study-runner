"""Read a 2D Fluent mesh (.msh, ASCII or binary) and extrude it into a one-cell-thick 3D mesh.

The Fluent GPU solver is 3D only. Extruding the 2D mesh keeps exactly the same in-plane cells
(and inflation layers), adds a symmetry zone on each side, and avoids 3D meshing altogether:
triangles become wedges, quadrilaterals become hexahedra.

Format reference: Fluent User's Guide, "Mesh File Format" (sections 0/1/2/4/10/12/13/39/45 and
their binary 20xx/30xx variants; header integers are hexadecimal).
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BC_SYMMETRY = 7
BC_INTERIOR = 2


@dataclass
class FaceZone:
    zid: int
    bctype: int
    nodes: list[tuple[int, ...]] = field(default_factory=list)  # 1-based node ids
    c0: list[int] = field(default_factory=list)
    c1: list[int] = field(default_factory=list)


@dataclass
class Mesh2D:
    nodes: np.ndarray                    # (n, 2)
    face_zones: dict[int, FaceZone]
    cell_zone: int
    n_cells: int
    zone_names: dict[int, tuple[str, str]]  # zid -> (type, name)
    node_zone: int = 1


# ---------------------------------------------------------------------------
# reading


def _skip_balanced(data: bytes, i: int) -> int:
    """Index after the parenthesis group starting at data[i] == '(' (ASCII sections only)."""
    depth, n, in_str = 0, len(data), False
    while i < n:
        ch = data[i]
        if in_str:
            if ch == 0x22:
                in_str = False
        elif ch == 0x22:
            in_str = True
        elif ch == 0x28:
            depth += 1
        elif ch == 0x29:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


_HDR = re.compile(rb"\s*\(([0-9a-fA-F\s]+)\)")


def _header(data: bytes, j: int) -> tuple[list[int], int]:
    m = _HDR.match(data, j)
    if not m:
        raise ValueError(f"bad section header at byte {j}")
    return [int(x, 16) for x in m.group(1).split()], m.end()


def _body_start(data: bytes, j: int) -> int | None:
    k = j
    while k < len(data) and data[k] in b" \t\r\n":
        k += 1
    return k + 1 if k < len(data) and data[k] == 0x28 else None


def _end_binary(data: bytes, k: int, sid: int) -> int:
    """Skip ')' and the optional 'End of Binary Section ...)' trailer after binary data."""
    tail = data.find(b"End of Binary Section", k, k + 64)
    if tail >= 0:
        return data.index(b")", tail) + 1
    return data.index(b")", data.index(b")", k) + 1) + 1


def read_msh(path: str | Path) -> Mesh2D:
    data = Path(path).read_bytes()
    nodes: np.ndarray | None = None
    node_zone = 1
    face_zones: dict[int, FaceZone] = {}
    zone_names: dict[int, tuple[str, str]] = {}
    cell_zone, n_cells, dim = 0, 0, 2
    pos = 0
    n = len(data)
    while True:
        i = data.find(b"(", pos)
        if i < 0:
            break
        m = re.match(rb"\((\d+)", data[i:i + 8])
        if not m:
            pos = i + 1
            continue
        sid = int(m.group(1))
        j = i + m.end()
        if sid in (0, 1, 4):
            pos = _skip_balanced(data, i)
            continue
        if sid == 2:
            dim = int(re.match(rb"\s*(\d+)", data[j:j + 8]).group(1))
            pos = _skip_balanced(data, i)
            continue
        if sid in (39, 45):
            mm = re.match(rb"\s*\(\s*(\d+)\s+(\S+)\s+([^\s\)]+)", data[j:j + 300])
            if mm:
                zone_names[int(mm.group(1))] = (mm.group(2).decode(), mm.group(3).decode())
            pos = _skip_balanced(data, i)
            continue
        if sid not in (10, 2010, 3010, 12, 2012, 3012, 13, 2013, 3013):
            pos = _skip_balanced(data, i) if sid < 2000 else i + 1
            continue
        hdr, j = _header(data, j)
        zid, first, last = hdr[0], hdr[1], hdr[2]
        if zid == 0:  # declaration
            if sid in (10, 2010, 3010):
                nodes = np.zeros((last, 2))
            pos = _skip_balanced(data, i) if sid < 2000 else j + 1
            continue
        count = last - first + 1
        k = _body_start(data, j)
        base = sid % 1000
        if base == 10:
            node_zone = zid
            nd = hdr[4] if len(hdr) > 4 else dim
            if sid == 10:
                end = _skip_balanced(data, k - 1)
                vals = np.array(data[k:end - 1].split(), dtype=float).reshape(count, nd)
                pos = data.index(b")", end) + 1
            else:
                size = 8 if sid == 3010 else 4
                arr = np.frombuffer(data, dtype="<f8" if size == 8 else "<f4", count=count * nd, offset=k)
                vals = arr.reshape(count, nd).astype(float)
                pos = _end_binary(data, k + count * nd * size, sid)
            if nodes is None or len(nodes) < last:
                grown = np.zeros((last, 2))
                if nodes is not None:
                    grown[: len(nodes)] = nodes
                nodes = grown
            nodes[first - 1:last] = vals[:, :2]
        elif base == 12:
            cell_zone, n_cells = zid, max(n_cells, last)
            elem = hdr[4] if len(hdr) > 4 else 0
            if k is None:
                pos = _skip_balanced(data, i) if sid == 12 else j + 1
            elif sid == 12:
                pos = data.index(b")", _skip_balanced(data, k - 1)) + 1
            else:
                pos = _end_binary(data, k + (count * 4 if elem == 0 else 0), sid)
        else:  # faces
            bctype, ftype = hdr[3], hdr[4] if len(hdr) > 4 else 0
            fz = face_zones.setdefault(zid, FaceZone(zid, bctype))
            if sid == 13:
                end = _skip_balanced(data, k - 1)
                ints = [int(x, 16) for x in data[k:end - 1].split()]
                pos = data.index(b")", end) + 1
                it = iter(ints)
                for _ in range(count):
                    nn = next(it) if ftype in (0, 5) else ftype
                    fz.nodes.append(tuple(next(it) for _ in range(nn)))
                    fz.c0.append(next(it))
                    fz.c1.append(next(it))
            else:
                isz, fmt = (8, "<q") if sid == 3013 else (4, "<i")
                off = k
                for _ in range(count):
                    if ftype in (0, 5):
                        nn = struct.unpack_from(fmt, data, off)[0]
                        off += isz
                    else:
                        nn = ftype
                    vals = struct.unpack_from("<%d%s" % (nn + 2, fmt[1]), data, off)
                    off += (nn + 2) * isz
                    fz.nodes.append(tuple(vals[:nn]))
                    fz.c0.append(vals[nn])
                    fz.c1.append(vals[nn + 1])
                pos = _end_binary(data, off, sid)
        if pos <= i:
            pos = i + 1
        if pos >= n:
            break
    if nodes is None or not face_zones or not n_cells:
        raise ValueError(f"{path}: no 2D mesh found")
    if dim != 2:
        raise ValueError(f"{path}: expected a 2D mesh, found dimension {dim}")
    return Mesh2D(nodes, face_zones, cell_zone, n_cells, zone_names, node_zone)


# ---------------------------------------------------------------------------
# extrusion


def wall_layers(m: Mesh2D, wall: str = "airfoil", max_layers: int = 100) -> dict:
    """What Ansys Meshing really built: cell types, first-layer height and inflation layers.

    From every wall face the quadrilaterals are followed away from the wall until a triangle, the
    domain boundary, a jump in height (ratio outside 0.8 ... 1.6) or `max_layers`.
    """
    loops = _cell_loops(m)
    xy = m.nodes
    n_tri = sum(len(loops[c]) == 3 for c in range(1, m.n_cells + 1))
    zone = next(z for zid, z in m.face_zones.items() if m.zone_names.get(zid, ("", ""))[1] == wall)
    faces = {}
    for fz in m.face_zones.values():
        for nodes, c0, c1 in zip(fz.nodes, fz.c0, fz.c1):
            faces[frozenset((nodes[0], nodes[-1]))] = (c0, c1)
    first, count, stack = [], [], []
    for nodes, c0, c1 in zip(zone.nodes, zone.c0, zone.c1):
        cell, e = c0 or c1, (nodes[0], nodes[-1])
        t = xy[e[1] - 1] - xy[e[0] - 1]
        n = np.array([-t[1], t[0]]) / np.hypot(*t)
        prev, h = 0.5 * (xy[e[0] - 1] + xy[e[1] - 1]), []
        while cell and len(loops[cell]) == 4 and len(h) < max_layers:
            opp = tuple(v for v in loops[cell] if v not in e)
            if len(opp) != 2:
                break
            mid = 0.5 * (xy[opp[0] - 1] + xy[opp[1] - 1])
            d = abs(float((mid - prev) @ n))
            if h and not 0.8 <= d / h[-1] <= 1.6:
                break
            h.append(d)
            a, b = faces[frozenset(opp)]
            cell, e, prev = (b if a == cell else a), opp, mid
        first.append(h[0] if h else 0.0)
        count.append(len(h))
        stack.append(sum(h))
    return {"cells": m.n_cells, "triangles": n_tri, "triangle_frac": n_tri / m.n_cells, "wall_faces": len(first),
            "h1_min": min(first), "h1_median": float(np.median(first)), "h1_max": max(first),
            "layers_min": min(count), "layers_median": float(np.median(count)),
            "stack_min": min(stack), "stack_median": float(np.median(stack))}


def _cell_loops(m: Mesh2D) -> list[list[int]]:
    """Node loop of every cell (1-based node ids), counter-clockwise."""
    adj: list[dict[int, list[int]]] = [dict() for _ in range(m.n_cells + 1)]
    for fz in m.face_zones.values():
        for nodes, c0, c1 in zip(fz.nodes, fz.c0, fz.c1):
            a, b = nodes[0], nodes[-1]
            for c in (c0, c1):
                if c:
                    adj[c].setdefault(a, []).append(b)
                    adj[c].setdefault(b, []).append(a)
    loops: list[list[int]] = [[] for _ in range(m.n_cells + 1)]
    xy = m.nodes
    for c in range(1, m.n_cells + 1):
        g = adj[c]
        if len(g) < 3:
            raise ValueError(f"cell {c} has {len(g)} nodes")
        start = next(iter(g))
        loop, prev, cur = [start], None, start
        while True:
            nxt = g[cur][0] if g[cur][0] != prev else g[cur][1]
            if nxt == start:
                break
            loop.append(nxt)
            prev, cur = cur, nxt
            if len(loop) > len(g):
                raise ValueError(f"cell {c}: open loop")
        p = xy[np.array(loop) - 1]
        area2 = np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))
        loops[c] = loop if area2 > 0 else loop[::-1]
    return loops


def _normal_points_to_c1(m: Mesh2D, loops: list[list[int]]) -> bool:
    """Which way the file's right-hand-rule face normals point (decided from the 2D data)."""
    cent = np.zeros((m.n_cells + 1, 2))
    for c in range(1, m.n_cells + 1):
        cent[c] = m.nodes[np.array(loops[c]) - 1].mean(axis=0)
    votes = 0
    for fz in m.face_zones.values():
        for nodes, c0, c1 in zip(fz.nodes[:2000], fz.c0[:2000], fz.c1[:2000]):
            if not (c0 and c1):
                continue
            a, b = m.nodes[nodes[0] - 1], m.nodes[nodes[-1] - 1]
            n = np.array([b[1] - a[1], a[0] - b[0]])  # (b - a) x z
            votes += 1 if np.dot(n, cent[c1] - cent[c0]) > 0 else -1
    if votes == 0:
        raise ValueError("cannot determine face orientation (no interior faces)")
    return votes > 0


def extrude(m: Mesh2D, span: float, out: str | Path, title: str = "", fluent_3d: bool = True) -> dict:
    """Write a 3D ASCII .msh with one layer of cells of thickness `span`.

    The faces are first built so that their right-hand normal relates to c0/c1 the same way as the
    2D edges' (b - a) x z normal does in the input. Fluent's 3D convention turns out to be the
    opposite of that (all cells had non-positive volume in Fluent 2026 R1), so with fluent_3d every
    face's node order is reversed.
    """
    loops = _cell_loops(m)
    to_c1 = _normal_points_to_c1(m, loops)
    rev = fluent_3d
    nn = len(m.nodes)
    ids = set(m.face_zones) | {m.cell_zone, m.node_zone}
    z_bot, z_top = max(ids) + 1, max(ids) + 2
    ctype = []
    for c in range(1, m.n_cells + 1):
        k = len(loops[c])
        if k not in (3, 4):
            raise ValueError(f"cell {c} has {k} nodes; only triangles and quads can be extruded")
        ctype.append(6 if k == 3 else 4)  # wedge / hex

    zones_out: list[tuple[int, int, list[str]]] = []
    for zid in sorted(m.face_zones):
        fz = m.face_zones[zid]
        lines = []
        for nodes, c0, c1 in zip(fz.nodes, fz.c0, fz.c1):
            a, b = nodes[0], nodes[-1]
            # side face a, b, b', a': its right-hand normal equals the 2D (b - a) x z, so c0/c1 keep their meaning
            q = (a + nn, b + nn, b, a) if rev else (a, b, b + nn, a + nn)
            lines.append("4 %x %x %x %x %x %x" % (q + (c0, c1)))
        zones_out.append((zid, fz.bctype, lines))
    bot, top = [], []
    for c in range(1, m.n_cells + 1):
        loop = loops[c]  # counter-clockwise seen from +z -> right-hand normal +z
        # boundary faces: c0 = cell, c1 = 0 (outside); normal must point outward if normals point to c1
        down = loop[::-1] if to_c1 != rev else loop
        up = loop if to_c1 != rev else loop[::-1]
        bot.append("%x " % len(loop) + " ".join("%x" % v for v in down) + " %x 0" % c)
        top.append("%x " % len(loop) + " ".join("%x" % (v + nn) for v in up) + " %x 0" % c)
    zones_out += [(z_bot, BC_SYMMETRY, bot), (z_top, BC_SYMMETRY, top)]
    n_faces = sum(len(z[2]) for z in zones_out)

    names = dict(m.zone_names)
    names[z_bot] = ("symmetry", "sym_bottom")
    names[z_top] = ("symmetry", "sym_top")
    names.setdefault(m.cell_zone, ("fluid", "fluid"))

    out = Path(out)
    with out.open("w", encoding="ascii", newline="\n") as f:
        f.write('(0 "%s")\n(2 3)\n' % (title or "one-cell extrusion by ansys-study-runner"))
        f.write("(10 (0 1 %x 0 3))\n" % (2 * nn))
        f.write("(10 (%x 1 %x 1 3)(\n" % (m.node_zone, 2 * nn))
        for zc in (0.0, span):
            np.savetxt(f, np.column_stack([m.nodes, np.full(nn, zc)]), fmt="%.12e")
        f.write("))\n")
        f.write("(12 (0 1 %x 0))\n" % m.n_cells)
        f.write("(12 (%x 1 %x 1 0)(\n" % (m.cell_zone, m.n_cells))
        for i in range(0, len(ctype), 30):
            f.write(" ".join(str(t) for t in ctype[i:i + 30]) + "\n")
        f.write("))\n")
        f.write("(13 (0 1 %x 0))\n" % n_faces)
        first = 1
        for zid, bc, lines in zones_out:
            last = first + len(lines) - 1
            f.write("(13 (%x %x %x %x 0)(\n" % (zid, first, last, bc))
            f.write("\n".join(lines))
            f.write("\n))\n")
            first = last + 1
        for zid in sorted(names):
            t, nm = names[zid]
            f.write("(45 (%d %s %s)())\n" % (zid, t, nm))
    return {"cells": m.n_cells, "faces": n_faces, "nodes": 2 * nn, "wedges": ctype.count(6), "hexes": ctype.count(4),
            "symmetry_zones": [z_bot, z_top], "normals_point_to_c1": to_c1, "reversed": rev}
