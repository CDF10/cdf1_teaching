"""
Material processes 1 -- clay carving with MESHES, as Rhino.Geometry functions for Grasshopper.

The clay and the tools are closed triangle meshes. 
The booleans are computed by the manifold3d library: it is fast and always returns a closed solid. 
In Grasshopper you only see Rhino meshes going in and coming out.

Manifold3d library: https://github.com/elalish/manifold

* boolean_difference  -- a minus b
* boolean_union       -- a plus b
* iterative_carving   -- subtract a list of toolpaths from a substrate, one
                         toolpath per Grasshopper solution (run / reset)

Inputs can be closed Meshes or closed Breps (Breps are meshed first).

Use in a GHPython 3 component, for example:

    # r: manifold3d==3.5.5
    from cdf.material_processes_1_mesh import iterative_carving
    step, final, count = iterative_carving(
        substrate, toolpaths, run, reset, output_step,
        key=str(ghenv.Component.InstanceGuid),
    )

The "# r:" line installs manifold3d (and numpy) the first time it runs.
Connect a Timer to the component to carve step by step.
"""

import numpy as np
import manifold3d as m3d
import Rhino.Geometry as rg
import scriptcontext as sc


# ---------------------------------------------------------------------------
# helpers: Rhino <-> manifold3d
# ---------------------------------------------------------------------------


def _closed_mesh(geometry, name):
    """Return a closed, triangulated Rhino mesh copy of a Brep or Mesh."""
    if isinstance(geometry, rg.Brep):
        if not geometry.IsSolid:
            raise ValueError("{} is not a closed solid Brep.".format(name))
        mesh = rg.Mesh()
        for part in rg.Mesh.CreateFromBrep(geometry, rg.MeshingParameters.QualityRenderMesh):
            mesh.Append(part)
    elif isinstance(geometry, rg.Mesh):
        mesh = geometry.DuplicateMesh()
    else:
        raise TypeError("{} must be a Brep or a Mesh.".format(name))

    if not mesh.IsClosed:
        raise ValueError("{} is not a closed mesh.".format(name))
    mesh.Faces.ConvertQuadsToTriangles()
    return mesh


def _to_manifold(geometry, name="geometry"):
    """Rhino Brep / Mesh -> manifold3d.Manifold."""
    mesh = _closed_mesh(geometry, name)

    # A mesh is two tables: points (x, y, z) and triangles (3 point indices each).
    points = np.array([[p.X, p.Y, p.Z] for p in mesh.Vertices], dtype=np.float32)
    triangles = np.array([[f.A, f.B, f.C] for f in mesh.Faces], dtype=np.uint32)

    data = m3d.Mesh(vert_properties=points, tri_verts=triangles)
    # Rhino often stores one corner several times (once per face, to keep sharp
    # edges). manifold3d needs every corner once, so join points at the same place.
    data.merge()

    solid = m3d.Manifold(data)
    if solid.status() != m3d.Error.NoError:
        raise ValueError(
            "{} is not a valid closed solid ({}).".format(name, solid.status())
        )
    return solid


def _to_rhino(solid):
    """manifold3d.Manifold -> Rhino.Geometry.Mesh."""
    data = solid.to_mesh()
    points = np.asarray(data.vert_properties)[:, :3]
    triangles = np.asarray(data.tri_verts)

    mesh = rg.Mesh()
    mesh.Vertices.AddVertices([rg.Point3f(x, y, z) for x, y, z in points.tolist()])
    mesh.Faces.AddFaces([rg.MeshFace(a, b, c) for a, b, c in triangles.tolist()])
    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh


# ---------------------------------------------------------------------------
# 1. booleans
# ---------------------------------------------------------------------------


def boolean_difference_mesh(a, b):
    """
    Subtract b from a.

    a : Rhino.Geometry.Mesh or Brep -- closed solid to cut from (e.g. the clay)
    b : Rhino.Geometry.Mesh or Brep -- closed solid to remove (e.g. a tool)

    Returns a Rhino.Geometry.Mesh (empty if nothing is left).
    """
    result = _to_manifold(a, "a") - _to_manifold(b, "b")
    return _to_rhino(result)


def boolean_union_mesh(a, b):
    """
    Join a and b into one solid.

    a, b : Rhino.Geometry.Mesh or Brep -- closed solids

    Returns a Rhino.Geometry.Mesh.
    """
    result = _to_manifold(a, "a") + _to_manifold(b, "b")
    return _to_rhino(result)


# ---------------------------------------------------------------------------
# 2. iterative carving
# ---------------------------------------------------------------------------


def iterative_carving_mesh(
    substrate,
    toolpaths,
    run=False,
    reset=False,
    output_step=False,
    key=None,
):
    """
    Carve the substrate with the toolpaths, one toolpath per Grasshopper solution.

    Works like the simulations in material_processes_0: connect a Timer to the
    component. Every time the component runs while `run` is True, the next
    toolpath is subtracted. The clay is kept in scriptcontext.sticky between runs.

    substrate   : Rhino.Geometry.Mesh or Brep -- the clay before carving (closed)
    toolpaths   : list of Rhino.Geometry.Mesh or Brep -- tool volumes already placed
                  where they cut (a ball strike, a swept stroke, ...), in carving order
    run         : bool -- True: carve the next toolpath. False: pause.
    reset       : bool -- True: start again from the substrate. Press it after
                  changing the substrate or the toolpaths.
    output_step : bool -- True: output the clay after the current toolpath.
                  False: step is None (faster: no Rhino mesh is built while carving).
    key         : str -- name of the stored clay. Use a different key for every
                  carving component, e.g. str(ghenv.Component.InstanceGuid).

    Returns a tuple (step, final, count):
        step  : Rhino.Geometry.Mesh or None -- clay after the current toolpath (Mesh)
        final : Rhino.Geometry.Mesh or None -- clay after all toolpaths (Mesh)
                (None until the last toolpath is done)
        count : int -- number of toolpaths applied so far
    """
    toolpaths = list(toolpaths or [])
    key = "cdf_carving_mesh_" + str(key or "default")

    # 1. Start (again) from the substrate. It is converted to manifold3d once.
    state = sc.sticky.get(key)
    if reset or state is None:
        state = {"clay": _to_manifold(substrate, "substrate"), "index": 0, "meshes": {}}
        sc.sticky[key] = state

    # 2. One step: subtract the next toolpath.
    index = state["index"]
    if run and index < len(toolpaths):
        tool = _to_manifold(toolpaths[index], "toolpath {}".format(index))
        state["clay"] = state["clay"] - tool
        state["index"] = index + 1
        state["meshes"] = {}   # the clay changed, old Rhino meshes are outdated

    # 3. Outputs. Converting back to a Rhino mesh is the slow part, so it is
    #    only done when asked, and only once per step (kept in "meshes").
    def rhino_mesh():
        if "clay" not in state["meshes"]:
            state["meshes"]["clay"] = _to_rhino(state["clay"])
        return state["meshes"]["clay"]

    count = state["index"]
    finished = len(toolpaths) > 0 and count >= len(toolpaths)
    step = rhino_mesh() if output_step else None
    final = rhino_mesh() if finished else None

    print("{} / {} toolpaths{}".format(count, len(toolpaths), " -- finished" if finished else ""))
    return step, final, count
