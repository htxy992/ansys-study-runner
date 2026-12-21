"""Meshing in Ansys Workbench (Ansys Meshing) through ansys-workbench-mcp.

One Workbench session and one "Fluid Flow (Fluent)" system are reused for every run:
import the new STEP, set the mesh controls in the Meshing app, close the editor (Ansys Student
runs one application at a time), update the Mesh cell and copy the Fluent mesh it writes.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("ansys_study_runner.mesh")

SYSTEM = "FFF"

# Runs inside Mechanical/Meshing (IronPython 2.7): no f-strings.
MESH_SCRIPT = r'''
import time
a = _mcp_args
model = ExtAPI.DataModel.Project.Model
mesh = model.Mesh
for o in list(mesh.Children):
    if o.DataModelObjectCategory in (DataModelObjectCategory.Inflation, DataModelObjectCategory.Sizing,
                                     DataModelObjectCategory.AutomaticMethod, DataModelObjectCategory.FaceMeshing):
        o.Delete()
if model.NamedSelections is not None:
    for n in list(model.NamedSelections.Children):
        n.Delete()

body = model.Geometry.GetChildren(DataModelObjectCategory.Body, True)[0]
gb = body.GetGeoBody()
body.Name = "fluid"

def sel(ids):
    s = ExtAPI.SelectionManager.CreateSelectionInfo(SelectionTypeEnum.GeometryEntities)
    s.Ids = list(ids)
    return s

def q(v):
    return Quantity(float(v), "m")

# Geometry API lengths are in CAD units (mm for our STEP); scale the expected metres to match.
exp = a["edges"]
slab = a.get("span") is not None
geo_edges = list(gb.Edges)
far_exp = max(e["length"] for e in exp)
if slab:
    span = a["span"]
    zmax = max(e.Centroid[2] for e in geo_edges)
    scale = zmax / span if span else 1.0
else:
    far_geo = max(e.Length for e in geo_edges)
    scale = far_geo / far_exp

def nearest(items, centroid_xy, z=None):
    best, bd = None, 1e300
    for it in items:
        c = it.Centroid
        d = (c[0] / scale - centroid_xy[0]) ** 2 + (c[1] / scale - centroid_xy[1]) ** 2
        if z is not None:
            d += (c[2] / scale - z) ** 2
        if d < bd:
            best, bd = it, d
    return best

names = {}
if not slab:
    for e in exp:
        names[e["name"]] = [nearest(geo_edges, e["centroid"]).Id]
    face_ids = [f.Id for f in gb.Faces]
    src_edges = names
else:
    faces = list(gb.Faces)
    zs = [f.Centroid[2] for f in faces]
    bottom = min(faces, key=lambda f: f.Centroid[2])
    top = max(faces, key=lambda f: f.Centroid[2])
    side = [f for f in faces if f.Id not in (bottom.Id, top.Id)]
    for e in exp:
        names[e["name"]] = [nearest(side, e["centroid"], span / 2.0).Id]
    names["symmetry"] = [bottom.Id, top.Id]
    face_ids = [bottom.Id]
    # edges of the source (bottom) face, matched to the 2D edges
    bot_edges = [ed for ed in geo_edges if abs(ed.Centroid[2]) < 1e-9 * scale + 1e-12]
    src_edges = {}
    for e in exp:
        src_edges[e["name"]] = [nearest(bot_edges, e["centroid"], 0.0).Id]

airfoil = [n for n in ("upper", "lower", "te") if n in names]
groups = {"inlet": names["inlet"], "outlet": names["outlet"],
          "airfoil": sum([names[n] for n in airfoil], [])}
if slab:
    groups["symmetry"] = names["symmetry"]
for name in groups:
    ns = model.AddNamedSelection()
    ns.Location = sel(groups[name])
    ns.Name = name

mesh.PhysicsPreference = MeshPhysicsPreferenceType.CFD
mesh.SolverPreference = MeshSolverPreferenceType.Fluent
mesh.ElementSize = q(a["farfield_size"])
mesh.GrowthRate = float(a["growth_rate"])
# Default defeaturing would swallow short edges such as a blunt TE; keep it below the smallest cell.
_te_len = min([e["length"] for e in exp] + [1.0])
_defeat = min(_te_len / max(int(a["te_divisions"]), 1), a["first_layer_height"] * 5) / 4.0
for _name in ("DefeaturingTolerance", "DefeatureTolerance", "DefeatureSize"):
    try:
        setattr(mesh, _name, q(_defeat))
        break
    except Exception:
        pass
for _name in ("CurvatureMinimumSize", "MinimumSize"):
    try:
        setattr(mesh, _name, q(_defeat * 2))
    except Exception:
        pass

m = mesh.AddAutomaticMethod()
m.Location = sel([gb.Id])
if slab:
    m.Method = MethodType.Sweep
    m.SourceTargetSelection = 2  # manual source and target
    m.SourceLocation = sel(names["symmetry"][:1])
    m.TargetLocation = sel(names["symmetry"][1:])
    m.SweepNumberDivisions = 1
    try:
        m.FreeFaceMeshType = {"quad_dominant": 1, "triangles": 0, "all_quad": 2}.get(a["method"], 1)
    except Exception:
        pass
else:
    m.Method = {"quad_dominant": MethodType.Automatic, "triangles": MethodType.AllTriAllTet,
                "multizone": MethodType.QuadTri}[a["method"]]

surf = src_edges["upper"] + src_edges["lower"]
s = mesh.AddSizing()
s.Location = sel(surf)
s.Type = SizingType.NumberOfDivisions
s.NumberOfDivisions = int(a["surface_divisions"])
s.Behavior = SizingBehavior.Hard
if float(a["surface_bias"]) > 1.0:
    s.BiasType = BiasType.ooooo_ooo_o_ooo_ooooo   # fine at both ends: LE and TE
    s.BiasFactor = float(a["surface_bias"])
if "te" in src_edges:
    t = mesh.AddSizing()
    t.Location = sel(src_edges["te"])
    t.Type = SizingType.NumberOfDivisions
    t.NumberOfDivisions = int(a["te_divisions"])
    t.Behavior = SizingBehavior.Hard

wall = sum([src_edges[n] for n in airfoil], [])
inf = mesh.AddInflation()
inf.Location = sel(face_ids)
inf.BoundaryLocation = sel(wall)
inf.InflationOption = 1          # first layer thickness
inf.FirstLayerHeight = q(a["first_layer_height"])
inf.MaximumLayers = int(a["inflation_layers"])
inf.GrowthRate = float(a["inflation_growth"])

t0 = time.time()
mesh.GenerateMesh()
out = {"mesh_s": round(time.time() - t0, 2), "nodes": int(mesh.Nodes), "elements": int(mesh.Elements),
       "named_selections": dict((k, list(v)) for k, v in groups.items()), "scale": scale}
if mesh.Elements:
    for key, metric in (("skewness", MeshMetricType.Skewness), ("orthogonal", MeshMetricType.OrthogonalAngle),
                        ("aspect_ratio", MeshMetricType.AspectRatio)):
        mesh.MeshMetric = metric
        out[key] = {"min": float(str(mesh.Minimum)), "max": float(str(mesh.Maximum)), "avg": float(str(mesh.Average))}
    mesh.MeshMetric = getattr(MeshMetricType, "None")
msgs = []
for x in ExtAPI.Application.Messages:
    msgs.append(str(x.DisplayString)[:300])
out["messages"] = msgs[-8:]
_mcp_result = out
'''

MSH_PATH_CODE = r'''
import os
s = mcp_get_system(_mcp_args["system"])
ufd = str(GetUserFilesDirectory()).rstrip("\\/")
p = os.path.join(os.path.dirname(ufd), "dp0", s.Name, "MECH", s.Name + ".msh")
_mcp_result = {"path": p, "exists": os.path.exists(p), "mtime": os.path.getmtime(p) if os.path.exists(p) else None}
'''


class WorkbenchMesher:
    """Keeps one Workbench session with one Fluent system and meshes STEP files with it."""

    def __init__(self, project_dir: Path) -> None:
        from ansys_workbench_mcp.config import Settings
        from ansys_workbench_mcp.session import SessionManager

        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        # Own work folder and no re-attaching, so the runner never shares a Workbench with Claude Desktop.
        settings = Settings(workdir=self.project_dir / "wb", attach_existing=False, on_exit="close")
        settings.ensure_dirs()
        self.manager = SessionManager(settings)
        self._ready = False
        self._mode: str | None = None

    def _wb(self, code: str, args: dict | None = None, label: str = "") -> Any:
        return self.manager.run_wb(code, args or {}, label=label)

    def _call(self, fn: str, label: str = "", **kw) -> Any:
        return self._wb("_mcp_result = %s(**_mcp_args)" % fn, kw, label or fn)

    def setup(self, mode: str) -> None:
        if self._ready and self._mode == mode:
            return
        self._call("mcp_new_project", "new project")
        self._call("mcp_create_system", "create system", template="Fluid Flow", solver=None,
                   display_name="airfoil", share_from=None, share_components=None)
        path = self.project_dir / ("study_%s.wbpj" % mode)
        self._call("mcp_save_project", "save project", path=str(path), overwrite=True)
        self._ready, self._mode = True, mode

    def mesh(self, step_path: Path, info: dict, params: dict, out_msh: Path, mode: str = "2d") -> dict:
        self.setup(mode)
        props = {"GeometryImportAnalysisType": "AnalysisType_2D" if mode == "2d" else "AnalysisType_3D"}
        self._call("mcp_import_geometry", "import geometry", system=SYSTEM, path=str(step_path), properties=props)
        args = dict(params)
        args["edges"] = info["edges"]
        args["span"] = info.get("span")
        t0 = time.time()
        stats = self.manager.run_mech(MESH_SCRIPT, args, system=SYSTEM, component="Mesh", label="mesh")
        if isinstance(stats, dict):
            stats.pop("_stdout", None)
        if not stats.get("elements"):
            raise RuntimeError("Meshing produced no elements: %s" % json.dumps(stats.get("messages", []))[:800])
        # Ansys Student: one application at a time, so close Meshing before Fluent starts.
        self._call("mcp_mech_exit", "close meshing", system=SYSTEM, component="Mesh")
        try:
            self._call("mcp_update", "update mesh", system=SYSTEM, component="Mesh", refresh_only=False)
        except Exception as e:
            try:
                msgs = self._wb("_mcp_result = mcp_messages(15)", {}, "messages")
            except Exception:
                msgs = None
            raise RuntimeError("Mesh cell update failed: %s | Workbench messages: %s | meshing: %s"
                               % (e, json.dumps(msgs, default=str)[:1500], json.dumps(stats.get("messages"))[:800]))
        where = self._wb(MSH_PATH_CODE, {"system": SYSTEM}, "mesh path")
        if not where.get("exists"):
            raise RuntimeError("Workbench did not write the Fluent mesh (%s)" % where.get("path"))
        out_msh.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(where["path"], out_msh)
        stats["wb_mesh_s"] = round(time.time() - t0, 1)
        return stats

    def close(self) -> None:
        try:
            self.manager.stop(save=False)
        except Exception as e:  # pragma: no cover
            log.warning("stopping Workbench failed: %s", e)
        self._ready = False
