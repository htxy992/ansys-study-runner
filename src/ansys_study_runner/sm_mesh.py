"""Brief-conform mesh for the SM project, built in Ansys Meshing (Workbench) like project V9.

Controls (Milestones 1 and 2 of the brief):
  method       Quadrilateral Dominant on the fluid body, Free Face Mesh Type All Quad
  face sizing  ONE Element Size sizing on the whole fluid face (the M2 parameter P4), Capture
               Curvature Yes with an explicit Normal Angle and Local Min Size, growth rate,
               Capture Proximity No
  inflation    on the airfoil edges (upper, lower, te): First Layer Thickness h1, N layers, rate r
  global       CFD / Fluent, element size 0.5 m, Use Adaptive Sizing No, same curvature values

Nothing else: no edge, wake, body- or sphere-of-influence sizing. The only exception is the
reference mesh of a geometry (params["ref_wall_divisions"]), which is not part of any M2 family
and is used only to measure how close a family's selected mesh comes to the mesh-converged result.

After meshing, every control is read back from the Mechanical API (VisibleProperties) and
stored with the run, so the brief conformity of each mesh is documented.
"""

from __future__ import annotations

# Runs inside Mechanical/Meshing (IronPython 2.7): no f-strings.
SM_MESH_SCRIPT = r'''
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
log = []

def sel(ids):
    s = ExtAPI.SelectionManager.CreateSelectionInfo(SelectionTypeEnum.GeometryEntities)
    s.Ids = list(ids)
    return s

def q(v, unit="m"):
    return Quantity(float(v), unit)

def setp(obj, names, value, label):
    """Set the first property name that exists; remember which one worked."""
    errs = []
    for n in names:
        try:
            setattr(obj, n, value)
            log.append("%s: %s" % (label, n))
            return n
        except Exception as e:
            errs.append("%s(%s)" % (n, str(e)[:60]))
    log.append("%s FAILED: %s" % (label, "; ".join(errs)))
    return None

def enum_value(enum, names):
    for n in names:
        v = getattr(enum, n, None)
        if v is not None:
            return v
    return None

def readback(obj):
    out = {}
    try:
        for p in obj.VisibleProperties:
            try:
                out[str(p.Caption)] = str(p.StringValue)
            except Exception:
                pass
    except Exception as e:
        out["_error"] = str(e)[:200]
    return out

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

eid = {}
for e in exp:
    eid[e["name"]] = nearest(geo_edges, e["centroid"]).Id
face_ids = [f.Id for f in gb.Faces]
groups = {}
for gname, members in a["groups"].items():
    groups[gname] = [eid[m] for m in members if m in eid]
for gname in ("inlet", "outlet", "airfoil"):
    ns = model.AddNamedSelection()
    ns.Location = sel(groups[gname])
    ns.Name = gname

ang = q(a["normal_angle_deg"], "deg")
lmin = q(a["local_min_size"])

# global settings (as in V9)
mesh.PhysicsPreference = MeshPhysicsPreferenceType.CFD
mesh.SolverPreference = MeshSolverPreferenceType.Fluent
setp(mesh, ("ElementSize",), q(a["global_size"]), "global size")
setp(mesh, ("UseAdaptiveSizing",), False, "adaptive sizing")
setp(mesh, ("CaptureCurvature",), True, "global curvature")
setp(mesh, ("CurvatureNormalAngle",), ang, "global normal angle")
setp(mesh, ("CurvatureMinSize", "CurvatureMinimumSize", "MinimumSize"), lmin, "global curvature min size")
setp(mesh, ("CaptureProximity",), False, "global proximity")
setp(mesh, ("GrowthRate",), float(a["face_growth"]), "global growth")
setp(mesh, ("DefeatureTolerance", "DefeaturingTolerance"), q(a["defeature"]), "defeature")

# method: Quadrilateral Dominant, Free Face Mesh Type All Quad
m = mesh.AddAutomaticMethod()
m.Location = sel([gb.Id])
qd = enum_value(MethodType, ("QuadDominant", "QuadrilateralDominant", "Automatic"))
setp(m, ("Method",), qd, "method")
# Free Face Mesh Type: an int-backed property in 2026 R1; pick the value whose read-back says All Quad
ffm_ok = False
for v in (2, 0, 1, 3, 4):
    try:
        m.FreeFaceMeshType = v
    except Exception as e:
        try:
            import System
            m.FreeFaceMeshType = System.Enum.ToObject(m.FreeFaceMeshType.GetType(), v)
        except Exception as e2:
            log.append("free face mesh type %d: %s" % (v, str(e2)[:80]))
            continue
    shown = readback(m).get("Free Face Mesh Type", "")
    log.append("free face mesh type %d -> %s" % (v, shown))
    if "all quad" in shown.lower():
        ffm_ok = True
        break
if not ffm_ok:
    raise Exception("could not set Free Face Mesh Type to All Quad: %s" % "; ".join(log[-5:]))

# the single face sizing (P4 in the brief)
s = mesh.AddSizing()
s.Location = sel(face_ids)
s.Type = SizingType.ElementSize
s.ElementSize = q(a["face_size"])
setp(s, ("CaptureCurvature",), True, "face curvature")
setp(s, ("CurvatureNormalAngle",), ang, "face normal angle")
setp(s, ("LocalMinimumSize", "CurvatureMinSize", "MinimumSize"), lmin, "face local min size")
setp(s, ("GrowthRate",), float(a["face_growth"]), "face growth")
setp(s, ("CaptureProximity",), False, "face proximity")

# reference meshes only: biased wall divisions (never used in an M2 family)
if a.get("ref_wall_divisions"):
    for name in ("upper", "lower"):
        r = mesh.AddSizing()
        r.Location = sel([eid[name]])
        r.Type = SizingType.NumberOfDivisions
        r.NumberOfDivisions = int(a["ref_wall_divisions"])
        r.Behavior = SizingBehavior.Hard
        r.BiasType = BiasType.ooooo_ooo_o_ooo_ooooo
        r.BiasFactor = float(a.get("ref_wall_bias", 10.0))
    r = mesh.AddSizing()
    r.Location = sel([eid["te"]])
    r.Type = SizingType.NumberOfDivisions
    r.NumberOfDivisions = int(a.get("ref_te_divisions", 16))
    r.Behavior = SizingBehavior.Hard

inf = mesh.AddInflation()
inf.Location = sel(face_ids)
inf.BoundaryLocation = sel(groups["airfoil"])
inf.InflationOption = 1          # First Layer Thickness
inf.FirstLayerHeight = q(a["h1"])
inf.MaximumLayers = int(a["layers"])
inf.GrowthRate = float(a["inflation_growth"])

t0 = time.time()
mesh.GenerateMesh()
def sval(obj, name):
    try:
        return str(getattr(obj, name))
    except Exception as e:
        return "n/a (%s)" % str(e)[:60]
explicit = {"method": sval(m, "Method"), "free_face_mesh_type": sval(m, "FreeFaceMeshType"),
            "face_type": sval(s, "Type"), "face_element_size": sval(s, "ElementSize"),
            "face_capture_curvature": sval(s, "CaptureCurvature"), "face_normal_angle": sval(s, "CurvatureNormalAngle"),
            "face_local_min_size": sval(s, "LocalMinimumSize"), "face_growth": sval(s, "GrowthRate"),
            "face_capture_proximity": sval(s, "CaptureProximity"), "global_adaptive": sval(mesh, "UseAdaptiveSizing"),
            "global_normal_angle": sval(mesh, "CurvatureNormalAngle"), "inflation_h1": sval(inf, "FirstLayerHeight"),
            "inflation_layers": sval(inf, "MaximumLayers"), "inflation_growth": sval(inf, "GrowthRate"),
            "sizing_controls": len([o for o in mesh.Children if o.DataModelObjectCategory == DataModelObjectCategory.Sizing])}
out = {"mesh_s": round(time.time() - t0, 2), "controls": explicit, "nodes": int(mesh.Nodes), "elements": int(mesh.Elements),
       "scale": scale, "set_log": log,
       "readback": {"global": readback(mesh), "method": readback(m), "face_sizing": readback(s), "inflation": readback(inf)}}
if mesh.Elements:
    for key, metric in (("skewness", MeshMetricType.Skewness), ("orthogonal", MeshMetricType.OrthogonalAngle),
                        ("aspect_ratio", MeshMetricType.AspectRatio)):
        try:
            mesh.MeshMetric = metric
            out[key] = {"min": float(str(mesh.Minimum)), "max": float(str(mesh.Maximum)), "avg": float(str(mesh.Average))}
        except Exception as e:
            out[key] = {"error": str(e)[:120]}
    try:
        mesh.MeshMetric = getattr(MeshMetricType, "None")
    except Exception:
        pass
msgs = []
for x in ExtAPI.Application.Messages:
    msgs.append(str(x.DisplayString)[:300])
out["messages"] = msgs[-8:]
_mcp_result = out
'''


def layers_for_stack(h1: float, growth: float, stack: float, max_layers: int = 60) -> int:
    """Smallest N whose inflation stack h1 * (r^N - 1) / (r - 1) reaches `stack`."""
    total, h, n = 0.0, h1, 0
    while total < stack and n < max_layers:
        total += h
        h *= growth
        n += 1
    return n


def stack_height(h1: float, growth: float, n: int) -> float:
    return h1 * (growth**n - 1.0) / (growth - 1.0) if growth != 1.0 else h1 * n
