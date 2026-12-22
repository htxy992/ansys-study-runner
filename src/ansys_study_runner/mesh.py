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

from .msh import extrude, read_msh
from pathlib import Path
from typing import Any

log = logging.getLogger("ansys_study_runner.mesh")

SYSTEM = "FFF"
MESH_TIMEOUT_S = 3600.0     # a hung mesher costs one run, not the study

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
geo_edges = list(gb.Edges)
scale = max(e.Length for e in geo_edges) / max(e["length"] for e in exp)

def nearest(items, centroid_xy):
    best, bd = None, 1e300
    for it in items:
        c = it.Centroid
        d = (c[0] / scale - centroid_xy[0]) ** 2 + (c[1] / scale - centroid_xy[1]) ** 2
        if d < bd:
            best, bd = it, d
    return best

src_edges = {}
for e in exp:
    src_edges[e["name"]] = [nearest(geo_edges, e["centroid"]).Id]
face_ids = [f.Id for f in gb.Faces]

airfoil = [n for n in ("upper", "lower", "te") if n in src_edges]
groups = {"inlet": src_edges["inlet"], "outlet": src_edges["outlet"],
          "airfoil": sum([src_edges[n] for n in airfoil], [])}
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
import os, re
s = mcp_get_system(_mcp_args["system"])
ufd = str(GetUserFilesDirectory()).rstrip("\\/")
d = os.path.join(os.path.dirname(ufd), "dp0", s.Name, "MECH")
# Workbench alternates between FFF.msh and FFF.1.msh from one update to the next: take the newest
found = []
if os.path.isdir(d):
    for f in os.listdir(d):
        if re.match(re.escape(s.Name) + r"(\.\d+)?\.msh$", f):
            p = os.path.join(d, f)
            if os.path.getmtime(p) >= _mcp_args["newer_than"]:
                found.append((os.path.getmtime(p), p))
found.sort()
_mcp_result = {"path": found[-1][1] if found else d, "exists": bool(found)}
'''


class WorkbenchMesher:
    """Keeps one Workbench session with one Fluent system and meshes STEP files with it."""

    def __init__(self, project_dir: Path) -> None:
        from ansys_workbench_mcp.config import Settings
        from ansys_workbench_mcp.session import SessionManager

        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        # Own work folder and no re-attaching, so the runner never shares a Workbench with Claude Desktop.
        settings = Settings(workdir=self.project_dir / "wb", attach_existing=False, on_exit="close",
                            request_timeout=MESH_TIMEOUT_S)
        settings.ensure_dirs()
        self.manager = SessionManager(settings)
        self._ready = False
        self._mode: str | None = None
        self.count = 0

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
        # A Workbench that was stopped without saving leaves <name>_files/.lock behind. The runner's
        # project folder is its own, so a lock found here before saving is always stale.
        stale = self.project_dir / ("study_%s_files" % mode) / ".lock"
        if stale.exists():
            log.info("removing stale Workbench lock %s", stale)
            stale.unlink(missing_ok=True)
        self._call("mcp_save_project", "save project", path=str(path), overwrite=True)
        self._ready, self._mode = True, mode

    def mesh(self, step_path: Path, info: dict, params: dict, out_msh: Path, mode: str = "2d",
             script: str | None = None) -> dict:
        """Mesh the 2D STEP; for mode "slab" also write the one-cell 3D extrusion (params["span"], metres).

        script: Meshing script to run (default MESH_SCRIPT; SM mode passes the brief-conform one)."""
        self.setup("2d")
        self.count += 1
        props = {"GeometryImportAnalysisType": "AnalysisType_2D"}
        self._call("mcp_import_geometry", "import geometry", system=SYSTEM, path=str(step_path), properties=props)
        args = dict(params)
        args["edges"] = info["edges"]
        t0 = time.time()
        stats = self.manager.run_mech(script or MESH_SCRIPT, args, system=SYSTEM, component="Mesh", label="mesh")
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
        where = self._wb(MSH_PATH_CODE, {"system": SYSTEM, "newer_than": t0 - 2.0}, "mesh path")
        if not where.get("exists"):
            # seen after a previous large mesh in the same session: update once more, then give up
            try:
                self._call("mcp_update", "update mesh (retry)", system=SYSTEM, component="Mesh", refresh_only=False)
            except Exception as e:
                log.warning("mesh update retry failed: %s", e)
            where = self._wb(MSH_PATH_CODE, {"system": SYSTEM, "newer_than": t0 - 2.0}, "mesh path")
        if not where.get("exists"):
            try:
                msgs = self._wb("_mcp_result = mcp_messages(10)", {}, "messages")
            except Exception:
                msgs = None
            self._ready = False   # start from a fresh project next time
            raise RuntimeError("Workbench did not write the Fluent mesh (%s) | messages: %s"
                               % (where.get("path"), json.dumps(msgs, default=str)[:1200]))
        out_msh.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(where["path"], out_msh)
        if mode == "slab":
            # one-cell-thick 3D copy of the 2D mesh for 3D-only solvers (Fluent GPU solver)
            flat = out_msh.with_name(out_msh.stem + "_2d.msh")
            out_msh.replace(flat)
            stats["extrusion"] = extrude(read_msh(flat), float(params["span"]), out_msh)
        stats["wb_mesh_s"] = round(time.time() - t0, 1)
        return stats

    def close(self) -> None:
        try:
            self.manager.stop(save=False, force=True)
        except Exception as e:  # pragma: no cover
            log.warning("stopping Workbench failed: %s", e)
        self._ready = False
