import re
import struct

import numpy as np
import pytest

from ansys_study_runner.msh import extrude, read_msh


def _grid(nx=6, ny=4, tri_row=1):
    """Small 2D mesh: quads, one row split into triangles. Returns nodes, cells (CCW loops)."""
    xs, ys = np.linspace(0, 3, nx + 1), np.linspace(0, 1, ny + 1)
    nid = lambda i, j: j * (nx + 1) + i + 1
    nodes = np.array([(x, y) for y in ys for x in xs])
    cells = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            if j == tri_row:
                cells += [[a, b, c], [a, c, d]]
            else:
                cells.append([a, b, c, d])
    return nodes, cells


def _faces(nodes, cells, to_c1):
    """Edges with c0/c1 so that the right-hand normal (b - a) x z points to c1 (to_c1) or to c0."""
    edges = {}
    for ci, loop in enumerate(cells, 1):
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            edges.setdefault(frozenset((a, b)), []).append((ci, a, b))
    zones = {"interior": [], "wall": [], "inlet": []}
    for e, owners in edges.items():
        ci, a, b = owners[0]  # CCW loop of ci: interior of ci lies left of a->b, so (b-a) x z points away from ci
        if len(owners) == 2:
            cj = owners[1][0]
            zones["interior"].append((a, b, ci, cj) if to_c1 else (a, b, cj, ci))
        else:
            # boundary: c1 = 0 (outside), c0 = ci
            row = (a, b, ci, 0) if to_c1 else (b, a, ci, 0)
            (zones["inlet"] if nodes[a - 1][0] == 0 and nodes[b - 1][0] == 0 else zones["wall"]).append(row)
    return zones


def _write(path, nodes, cells, zones, binary):
    ztype = {"interior": (2, 2), "wall": (3, 3), "inlet": (4, 10)}
    out = [b'(0 "test")\n(2 2)\n(4 (60 0 0 1 2 4 4 4 8 4 8 4))\n']
    out.append(b"(10 (0 1 %x 0 2))\n" % len(nodes))
    if binary:
        out.append(b"(3010 (1 1 %x 1 2)(" % len(nodes) + nodes.astype("<f8").tobytes() + b")End of Binary Section   3010)\n")
    else:
        out.append(b"(10 (1 1 %x 1 2)(\n" % len(nodes) + "".join("%.12g %.12g\n" % tuple(p) for p in nodes).encode() + b"))\n")
    out.append(b"(12 (0 1 %x 0))\n" % len(cells))
    types = [1 if len(c) == 3 else 3 for c in cells]
    if binary:
        out.append(b"(2012 (5 1 %x 1 0)(" % len(cells) + struct.pack("<%di" % len(types), *types) + b")End of Binary Section   2012)\n")
    else:
        out.append(b"(12 (5 1 %x 1 0)(\n" % len(cells) + " ".join(map(str, types)).encode() + b"\n))\n")
    nf = sum(len(v) for v in zones.values())
    out.append(b"(13 (0 1 %x 0))\n" % nf)
    first = 1
    for name, rows in zones.items():
        zid, bc = ztype[name]
        last = first + len(rows) - 1
        if binary:
            payload = b"".join(struct.pack("<4i", *r) for r in rows)
            out.append(b"(2013 (%x %x %x %x 2)(" % (zid, first, last, bc) + payload + b")End of Binary Section   2013)\n")
        else:
            out.append(b"(13 (%x %x %x %x 2)(\n" % (zid, first, last, bc) + "".join("%x %x %x %x\n" % r for r in rows).encode() + b"))\n")
        first = last + 1
    out.append(b"(45 (2 interior interior-fluid)())\n(45 (3 wall airfoil)())\n(45 (4 velocity-inlet inlet)())\n(45 (5 fluid fluid)())\n")
    path.write_bytes(b"".join(out))


def _check_3d(path, span, area, to_c1):
    """Parse our ASCII output and check every cell is closed with positive volume."""
    txt = path.read_text()
    m = re.search(r"\(10 \(1 1 ([0-9a-f]+) 1 3\)\(\n(.*?)\)\)", txt, re.S)
    nodes = np.array(m.group(2).split(), float).reshape(-1, 3)
    ncell = int(re.search(r"\(12 \(0 1 ([0-9a-f]+) 0\)\)", txt).group(1), 16)
    acc = np.zeros((ncell + 1, 3))
    vol = np.zeros(ncell + 1)
    for body in re.findall(r"\(13 \([0-9a-f]+ [0-9a-f]+ [0-9a-f]+ [0-9a-f]+ 0\)\(\n(.*?)\n\)\)", txt, re.S):
        for line in body.splitlines():
            v = [int(x, 16) for x in line.split()]
            k = v[0]
            p = nodes[np.array(v[1:1 + k]) - 1]
            c0, c1 = v[1 + k], v[2 + k]
            n = 0.5 * sum(np.cross(p[i], p[(i + 1) % k]) for i in range(k))  # right-hand area vector
            ctr = p.mean(axis=0)
            out_c0 = n if to_c1 else -n  # outward from c0
            acc[c0] += out_c0
            vol[c0] += np.dot(ctr, out_c0) / 3
            if c1:
                acc[c1] -= out_c0
                vol[c1] -= np.dot(ctr, out_c0) / 3
    assert np.abs(acc[1:]).max() < 1e-9
    assert (vol[1:] > 0).all()
    assert vol[1:].sum() == pytest.approx(area * span, rel=1e-9)


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("to_c1", [False, True])
def test_extrude_roundtrip(tmp_path, binary, to_c1):
    nodes, cells = _grid()
    zones = _faces(nodes, cells, to_c1)
    _write(tmp_path / "m2.msh", nodes, cells, zones, binary)
    m = read_msh(tmp_path / "m2.msh")
    assert m.n_cells == len(cells) and len(m.nodes) == len(nodes)
    assert m.zone_names[3] == ("wall", "airfoil")
    info = extrude(m, 0.05, tmp_path / "m3.msh", fluent_3d=False)
    assert info["normals_point_to_c1"] == to_c1
    assert info["wedges"] == 12 and info["hexes"] == 18
    _check_3d(tmp_path / "m3.msh", 0.05, 3.0, to_c1)
    # Fluent 3D: every face reversed, i.e. consistent under the opposite convention
    extrude(m, 0.05, tmp_path / "f3.msh", fluent_3d=True)
    _check_3d(tmp_path / "f3.msh", 0.05, 3.0, not to_c1)
    txt = (tmp_path / "m3.msh").read_text()
    assert "symmetry sym_bottom" in txt and "velocity-inlet inlet" in txt
