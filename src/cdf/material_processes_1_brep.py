"""
Material processes 1 -- clay carving with BREPS, as Rhino.Geometry functions for Grasshopper.

The clay and the tools are boundary representations (Breps): exact NURBS surfaces
that wrap a solid. Booleans are done by Rhino itself.

* boolean_difference  -- a minus b
* boolean_union       -- a plus b
* iterative_carving   -- subtract a list of toolpaths from a substrate, one
                         toolpath per Grasshopper solution (run / reset)

Compare with material_processes_1_mesh (triangles) and material_processes_1_volume
(voxels): same functions, different representation of the same clay.

Use in a GHPython 3 component, for example:

    from cdf.material_processes_1_brep import iterative_carving
    step, final, count = iterative_carving(
        substrate, toolpaths, run, reset, output_step,
        key=str(ghenv.Component.InstanceGuid),
    )

where `substrate` is a Brep input (Item Access), `toolpaths` is a Brep input
(List Access), and run / reset / output_step are Boolean Toggles (reset can be a
Button). Connect a Timer to the component to carve step by step.
"""

import Rhino.Geometry as rg
import scriptcontext as sc


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_one_brep(breps):
    """
    Return a list of Breps as a single Brep.

    A boolean can split the clay into several pieces. Appending them into one
    Brep keeps every piece but gives Grasshopper one object per step.
    """
    breps = [b for b in breps if b is not None]
    if len(breps) == 1:
        return breps[0]
    combined = rg.Brep()
    for brep in breps:
        combined.Append(brep)
    return combined


def _check_solid(brep, name):
    if brep is None:
        raise ValueError("{} must be provided.".format(name))
    if not brep.IsSolid:
        raise ValueError("{} is not a closed solid Brep.".format(name))


# ---------------------------------------------------------------------------
# 1. booleans
# ---------------------------------------------------------------------------


def boolean_difference_brep(a, b, tolerance=0.001):
    """
    Subtract b from a.

    a         : Rhino.Geometry.Brep -- closed solid to cut from (e.g. the clay)
    b         : Rhino.Geometry.Brep -- closed solid to remove (e.g. a tool)
    tolerance : float -- model tolerance for the boolean

    Returns a Rhino.Geometry.Brep (several pieces are kept inside one Brep).
    """
    _check_solid(a, "a")
    _check_solid(b, "b")

    result = rg.Brep.CreateBooleanDifference(a, b, tolerance)
    if not result:
        raise ValueError(
            "Boolean difference failed (no overlap, or Rhino could not solve it)."
        )
    return _as_one_brep(result)


def boolean_union_brep(a, b, tolerance=0.001):
    """
    Join a and b into one solid.

    a, b      : Rhino.Geometry.Brep -- closed solids
    tolerance : float -- model tolerance for the boolean

    Returns a Rhino.Geometry.Brep (several pieces are kept inside one Brep).
    """
    _check_solid(a, "a")
    _check_solid(b, "b")

    result = rg.Brep.CreateBooleanUnion([a, b], tolerance)
    if not result:
        raise ValueError("Boolean union failed (Rhino could not solve it).")
    return _as_one_brep(result)


# ---------------------------------------------------------------------------
# 2. iterative carving
# ---------------------------------------------------------------------------


def iterative_carving_brep(
    substrate,
    toolpaths,
    run=False,
    reset=False,
    output_step=False,
    tolerance=0.001,
    key=None,
):
    """
    Carve the substrate with the toolpaths, one toolpath per Grasshopper solution.

    Works like the simulations in material_processes_0: connect a Timer to the
    component. Every time the component runs while `run` is True, the next
    toolpath is subtracted. The clay is kept in scriptcontext.sticky between runs.

    substrate   : Rhino.Geometry.Brep -- the clay before carving (closed solid)
    toolpaths   : list of Rhino.Geometry.Brep -- tool strokes already placed where
                  they cut (a ball strike, a swept stroke, ...), in carving order
    run         : bool -- True: carve the next toolpath. False: pause.
    reset       : bool -- True: start again from the substrate. Press it after
                  changing the substrate or the toolpaths.
    output_step : bool -- True: output the clay after the current toolpath.
                  False: step is None (nothing to display while carving).
    tolerance   : float -- model tolerance for the booleans
    key         : str -- name of the stored clay. Use a different key for every
                  carving component, e.g. str(ghenv.Component.InstanceGuid).

    Returns a tuple (step, final, count):
        step  : Rhino.Geometry.Brep or None -- clay after the current toolpath (Brep)
        final : Rhino.Geometry.Brep or None -- clay after all toolpaths (Brep)
                (None until the last toolpath is done)
        count : int -- number of toolpaths applied so far

    A toolpath that does not touch the clay, or that Rhino cannot solve, is
    skipped (the clay stays as it was) and its index is printed.
    """
    toolpaths = list(toolpaths or [])
    key = "cdf_carving_brep_" + str(key or "default")

    # 1. Start (again) from the substrate.
    state = sc.sticky.get(key)
    if reset or state is None:
        _check_solid(substrate, "substrate")
        state = {"clay": [substrate], "index": 0, "skipped": []}
        sc.sticky[key] = state

    # 2. One step: subtract the next toolpath from every piece of clay.
    index = state["index"]
    if run and index < len(toolpaths):
        toolpath = toolpaths[index]
        _check_solid(toolpath, "toolpath {}".format(index))
        result = rg.Brep.CreateBooleanDifference(state["clay"], [toolpath], tolerance)
        if result:
            state["clay"] = list(result)
        else:
            state["skipped"].append(index)   # keep the clay as it was
        state["index"] = index + 1

    # 3. Outputs.
    count = state["index"]
    finished = len(toolpaths) > 0 and count >= len(toolpaths)
    step = _as_one_brep(state["clay"]) if output_step else None
    final = _as_one_brep(state["clay"]) if finished else None

    print("{} / {} toolpaths{}".format(count, len(toolpaths), " -- finished" if finished else ""))
    if state["skipped"]:
        print("Skipped (no cut or boolean failed): {}".format(state["skipped"]))
    return step, final, count
