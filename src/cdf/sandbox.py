"""
Sandbox: a rectangular (or square) virtual box for the grain pour simulation.

The course module ``material_processes_0`` already supports walls as infinite
planes in ``ParticleSystem`` (each wall is a ``(point, normal)`` pair with the
normal pointing into the allowed region), but ``gh_pour`` never passes any.
This file adds four vertical walls around the pour point and then reuses the
course's ``gh_pour`` driver unchanged, so ``gh_vibrate`` keeps working on the
same simulation.

Kept in a separate file on purpose: the course file can be updated by syncing
the fork without merge conflicts.

Use in a GHPython 3 component:

    # r: numpy
    from cdf.sandbox import gh_pour_box
    grain_points, grain_spheres, pile_profile, box, status = gh_pour_box(
        run, reset, box_length, box_width, box_height,
        drop_height, outlet_diameter, mass, grain_radius,
        finish_pour_button=finish_pour)

Box dimensions are in Rhino model units (mm in a mm document). Leave
``box_width`` empty (or 0) for a square box. The box is centred on the pour
point (0, 0); its floor is the ground plane z = 0.

Vibration at chosen points (instead of random grains):

    from cdf.sandbox import gh_vibrate_at
    triggered, zones, status = gh_vibrate_at(
        beat_button, points, pulses_per_beat, beat_frequency,
        beat_intensity, beat_radius)

``points`` is a list of Rhino points (List Access, Point3d type hint);
``beat_radius`` is the reach of each actuator in model units.

Note on wall height: the walls are infinite planes in the physics, so grains
can never spill over the rim. ``box_height`` is only used for the preview
geometry and for a warning in the status text when sand rises above it.
"""

import numpy as np

from . import material_processes_0 as mp

try:  # the geometry part needs Rhino; box_planes also works without it
    import Rhino.Geometry as rg
    import scriptcontext as sc

    HAS_RHINO = True
except ImportError:
    HAS_RHINO = False


# ----------------------------------------------------------------------------
# physics side (SI units, works in plain Python)
# ----------------------------------------------------------------------------

def box_planes(length, width=None, center=(0.0, 0.0)):
    """
    Four vertical walls of a box, as ``(point, normal)`` pairs in metres.

    Normals point into the box, as ``ParticleSystem`` expects. The floor is
    not included because ``ParticleSystem`` adds the ground plane z = 0.
    """
    width = length if not width else width
    cx, cy = float(center[0]), float(center[1])
    hx, hy = 0.5 * float(length), 0.5 * float(width)
    return [
        ((cx - hx, cy, 0.0), (1.0, 0.0, 0.0)),   # wall at x min
        ((cx + hx, cy, 0.0), (-1.0, 0.0, 0.0)),  # wall at x max
        ((cx, cy - hy, 0.0), (0.0, 1.0, 0.0)),   # wall at y min
        ((cx, cy + hy, 0.0), (0.0, -1.0, 0.0)),  # wall at y max
    ]


def _check_box(length, width, outlet_diameter, grain_radius):
    if length <= 0.0 or width <= 0.0:
        raise ValueError("box_length and box_width must be positive.")
    smallest_side = min(length, width)
    needed = outlet_diameter + 4.0 * grain_radius
    if smallest_side <= needed:
        raise ValueError(
            "Box too small: the shortest side ({:g}) must be larger than the "
            "outlet diameter plus two grain diameters ({:g}).".format(
                smallest_side, needed)
        )


# ----------------------------------------------------------------------------
# Rhino / Grasshopper side (model units)
# ----------------------------------------------------------------------------

def box_geometry(length, width, height, center=(0.0, 0.0)):
    """Open-top box (floor + 4 walls) as a list of Breps, in model units."""
    mp._require_rhino()
    cx, cy = float(center[0]), float(center[1])
    hx, hy, h = 0.5 * length, 0.5 * width, float(height)
    p = [
        rg.Point3d(cx - hx, cy - hy, 0.0), rg.Point3d(cx + hx, cy - hy, 0.0),
        rg.Point3d(cx + hx, cy + hy, 0.0), rg.Point3d(cx - hx, cy + hy, 0.0),
    ]
    t = [rg.Point3d(q.X, q.Y, h) for q in p]
    tol = 1e-6
    faces = [(p[0], p[1], p[2], p[3])]                      # floor
    for i in range(4):                                      # walls
        j = (i + 1) % 4
        faces.append((p[i], p[j], t[j], t[i]))
    return [rg.Brep.CreateFromCornerPoints(a, b, c, d, tol) for a, b, c, d in faces]


def gh_pour_box(run, reset, box_length=200.0, box_width=None, box_height=50.0,
                drop_height=10.0, outlet_diameter=3.0, total_mass=0.3,
                grain_radius=None, steps_per_solve=200, follow_pile=True,
                key="cdf_sand_pour", show_spheres=True, finish_pour_button=False):
    """
    ``gh_pour`` inside a box of ``box_length`` x ``box_width`` (model units),
    centred on the pour point. Empty or 0 ``box_width`` gives a square box.

    Changing any box dimension restarts the simulation, like the other inputs.
    Returns (points, sphere_mesh, profile_curve, box_breps, status_text).
    """
    mp._require_rhino()
    s = mp.model_scale()
    length = float(box_length)
    width = length if not box_width else float(box_width)
    radius = grain_radius if grain_radius is not None else 0.004 * s
    _check_box(length, width, float(outlet_diameter), float(radius))

    # same tuple gh_pour checks, so it accepts the state built here
    params = (drop_height, outlet_diameter, total_mass, grain_radius, follow_pile, s)
    box = (length, width)
    state = sc.sticky.get(key)
    if (
        reset
        or state is None
        or state.get("params") != params
        or state.get("box") != box
        or state.get("vibration_version") != 3
    ):
        mat = mp._material_for(radius, s, None)
        emitter = mp.PourEmitter((0.0, 0.0), drop_height / s, outlet_diameter / s,
                                 None, total_mass, follow_pile=follow_pile,
                                 material=mat)
        state = {
            "sim": mp.Simulation(mat, [emitter], planes=box_planes(length / s, width / s)),
            "params": params,
            "box": box,
            "vibration_version": 3,
            "beat_count": 0,
            "bed_ready": False,
            "finish_requested": False,
            "settling_after_beat": False,
        }
        sc.sticky[key] = state

    points, spheres, profile, status = mp.gh_pour(
        run, False, drop_height, outlet_diameter, total_mass, grain_radius,
        steps_per_solve, follow_pile, key, show_spheres, finish_pour_button,
    )

    current = sc.sticky.get(key) or {}
    if current.get("box") != box:
        status = ("WARNING: the course gh_pour rebuilt the simulation without "
                  "the box (its internal state format changed). " + status)
    else:
        status = "Box {:g} x {:g} x {:g}. ".format(length, width, box_height) + status
        system = current["sim"].system
        # only slow grains (lying on the pile) count; the falling stream is ignored
        resting = system.x[system.speed() < system.settle_speed()] if system.count else system.x
        if len(resting) and float(resting[:, 2].max()) * s > float(box_height):
            status += " Note: sand is above the box rim (walls are modelled as infinitely tall)."

    return points, spheres, profile, box_geometry(length, width, box_height), status


def _vibration_zones(xy_model, radius_model):
    """Circles on the floor showing where each actuator acts."""
    return [rg.Circle(rg.Plane(rg.Point3d(x, y, 0.0), rg.Vector3d.ZAxis), radius_model)
            for x, y in xy_model]


def _point_xy(p):
    """(x, y) of a point, whatever form Grasshopper hands it over in.

    With the default "rhinoscriptsyntax geometry" type hint, points arrive as
    Guids of temporary objects; with a Point3d hint as Point3d.
    """
    if hasattr(p, "X") and hasattr(p, "Y"):
        return float(p.X), float(p.Y)
    import rhinoscriptsyntax as rs
    q = rs.coerce3dpoint(p)
    if q is None:
        raise ValueError("points must be points (got {!r}).".format(p))
    return float(q.X), float(q.Y)


def gh_vibrate_at(beat_button, points, pulses_per_beat=12, beat_frequency=30.0,
                  beat_intensity=3.0, beat_radius=None, key="cdf_sand_pour",
                  lateral_ratio=0.75):
    """
    Like the course ``gh_vibrate``, but the vibration acts at the points YOU
    give instead of at randomly chosen grains.

    beat_button     : button; one burst per press
    points          : Rhino points (only x, y are used), model units
    pulses_per_beat : number of oscillation cycles in one burst
    beat_frequency  : Hz
    beat_intensity  : peak acceleration divided by g
    beat_radius     : reach of each point in model units
                      (empty = 15 grain radii, the course default)
    key             : "cdf_sand_pour" for the pour component (default),
                      "cdf_sand_layer" for the flat-layer component
    lateral_ratio   : sideways push / vertical push. 0.75 = course default;
                      0 = pure vertical shaking, like a tray on a shaker

    Points outside the box are ignored and reported in the status.
    Returns (triggered, zone_circles, status_text).
    """
    mp._require_rhino()
    s = mp.model_scale()
    pts = [p for p in mp._as_list(points) if p is not None]
    xy_model = [_point_xy(p) for p in pts]

    state = sc.sticky.get(key)
    grain_radius_m = state["sim"].system.material.radius if state else 0.004
    radius_model = float(beat_radius) if beat_radius else 15.0 * grain_radius_m * s
    if radius_model <= 0.0:
        raise ValueError("beat_radius must be positive.")

    # keep only points inside the box (if the pour runs in a box)
    outside = 0
    box = state.get("box") if state else None
    if box:
        half_l, half_w = 0.5 * box[0], 0.5 * box[1]
        inside = [(x, y) for x, y in xy_model if abs(x) <= half_l and abs(y) <= half_w]
        outside = len(xy_model) - len(inside)
        xy_model = inside
    zones = _vibration_zones(xy_model, radius_model)
    note = " ({} point(s) outside the box ignored)".format(outside) if outside else ""

    if not xy_model:
        return False, zones, "Connect at least one point inside the box." + note
    if state is None or state.get("vibration_version") != 3:
        return False, zones, "Run the grain-pour component before triggering vibration."

    # one burst per button press (rising edge), same as the course component
    button_key = "cdf_vibrate_at_button_" + str(key)
    button_down = bool(beat_button)
    was_down = bool(sc.sticky.get(button_key, False))
    sc.sticky[button_key] = button_down

    sim = state["sim"]
    system = sim.system
    if sim.is_settled():
        state["bed_ready"] = True

    if sim.emitting():
        msg = "Pour is still running; wait or use Finish Pour on the grain-pour component."
        return False, zones, msg + note
    if system.count == 0:
        return False, zones, "No grains are available to vibrate." + note
    if state["finish_requested"] or not state["bed_ready"]:
        return False, zones, "Waiting for the released grains to settle." + note
    if not button_down or was_down:
        return False, zones, "Vibration ready at {} point(s); press the button for a burst.".format(
            len(xy_model)) + note

    points_m = np.array(xy_model, dtype=float) / s
    if not system.add_vibration_burst(
        points_m, float(beat_frequency), float(beat_intensity),
        int(pulses_per_beat), radius_model / s,
        lateral_ratio=0.75 if lateral_ratio is None else float(lateral_ratio),
    ):
        return False, zones, "Vibration ignored: the simulation has no grains." + note

    state["beat_count"] += 1
    state["settling_after_beat"] = True
    sim._quiet_time = 0.0
    return True, zones, "Triggered vibration burst {} at {} point(s).".format(
        state["beat_count"], len(xy_model)) + note


# ----------------------------------------------------------------------------
# flat layer of grains (no pouring)
# ----------------------------------------------------------------------------

PACKING_FRACTION = 0.6  # random packing of sand-like spheres, roughly 0.58 - 0.64


def layer_positions(length, width, depth, material, rng):
    """
    Grain centres and radii for a flat layer filling a box, in metres.

    The number of grains is chosen so the SETTLED layer is about ``depth``
    thick (packing fraction PACKING_FRACTION). Grains start on a loose
    lattice just above that height, with a tiny random offset, and only
    fall a few millimetres, so they settle much faster than a pour.
    """
    mean_volume = 4.0 / 3.0 * np.pi * material.radius ** 3 * np.exp(
        4.5 * material.radius_spread ** 2)  # mean of r^3 for a lognormal r
    count = int(round(length * width * depth * PACKING_FRACTION / mean_volume))
    count = max(count, 1)
    radii = mp.sample_radii(material, count, rng)

    spacing = 2.02 * float(radii.max())
    nx = max(int((length - spacing) // spacing) + 1, 1)
    ny = max(int((width - spacing) // spacing) + 1, 1)
    xs = -0.5 * (nx - 1) * spacing + spacing * np.arange(nx)
    ys = -0.5 * (ny - 1) * spacing + spacing * np.arange(ny)
    layers = int(np.ceil(count / float(nx * ny)))
    zs = 0.5 * spacing + spacing * np.arange(layers)
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")  # bottom layer first
    pos = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])[:count]
    jitter = 0.01 * spacing  # breaks the perfect lattice, grains never overlap
    pos[:, :2] += rng.uniform(-jitter, jitter, (count, 2))
    return pos, radii


def gh_fill_box(run, reset, box_length=130.0, box_width=None, box_height=30.0,
                layer_depth=12.0, grain_radius=2.0, radius_spread=0.1,
                steps_per_solve=200, show_spheres=True, seed=1,
                key="cdf_sand_layer", youngs_modulus=2.5e6):
    """
    A flat layer of grains filling the box, ready to be vibrated.

    Faster than pouring: no emitter, the grains start almost where they end.
    Uses its own sticky key ("cdf_sand_layer"), so it does not touch the pour
    simulation. Use it with gh_vibrate_at(..., key="cdf_sand_layer").

    box_length, box_width, box_height, layer_depth, grain_radius : model units
    radius_spread : size variation of the grains (lognormal sigma). Smaller =
                    faster (the smallest grain sets the time step), but 0
                    makes the grains stack like a crystal. Course default 0.15.
    youngs_modulus: grain stiffness in Pa. 2.5e6 (4x softer than the course
                    1e7) doubles the time step, so the simulation runs ~2x
                    faster. Reduced stiffness is standard DEM practice
                    (Lommen et al., Particuology 12, 2014, 107-112); here the
                    settled layer changed by < 1 % (height 16.8 vs 16.6 mm,
                    packing 0.493 vs 0.497). Use 1e7 for the course value.
    Returns (points, sphere_mesh, box_breps, status_text).
    """
    mp._require_rhino()
    s = mp.model_scale()

    def _or(value, default):  # unconnected Grasshopper inputs arrive as None
        return default if value is None else value

    length = float(_or(box_length, 130.0))
    width = length if not box_width else float(box_width)
    box_height = float(_or(box_height, 30.0))
    radius = float(_or(grain_radius, 2.0))
    depth = float(_or(layer_depth, 12.0))
    radius_spread = float(_or(radius_spread, 0.1))
    youngs_modulus = float(_or(youngs_modulus, 2.5e6))
    _check_box(length, width, 0.0, radius)
    if depth < 2.0 * radius:
        raise ValueError("layer_depth must be at least one grain diameter.")

    params = ("layer", length, width, depth, radius, float(radius_spread), int(seed), s,
              youngs_modulus)
    box = (length, width)
    state = sc.sticky.get(key)
    if reset or state is None or state.get("params") != params:
        mat = mp._material_for(radius, s, None)
        mat.radius_spread = float(radius_spread)
        mat.youngs_modulus = youngs_modulus
        sim = mp.Simulation(mat, [], planes=box_planes(length / s, width / s), seed=int(seed))
        pos, radii = layer_positions(length / s, width / s, depth / s, mat, sim.rng)
        sim.system.add_particles(pos, radii)
        state = {
            "sim": sim,
            "params": params,
            "box": box,
            "vibration_version": 3,
            "beat_count": 0,
            "bed_ready": False,
            "finish_requested": False,
            "settling_after_beat": False,
        }
        sc.sticky[key] = state

    sim = state["sim"]
    system = sim.system
    active = system.active_vibration_count() > 0
    if (run and not sim.is_settled()) or active or state["settling_after_beat"]:
        sim.advance(int(steps_per_solve))
        if active:
            sim._quiet_time = 0.0
    active = system.active_vibration_count() > 0
    settled = sim.is_settled()
    if settled:
        state["bed_ready"] = True
        if not active:
            state["settling_after_beat"] = False

    if active:
        status = "Vibrating: beat {}, t={:.3f}s".format(state["beat_count"], sim.time)
    elif state["settling_after_beat"]:
        status = "Settling after beat {}, t={:.3f}s".format(state["beat_count"], sim.time)
    elif settled:
        top = float(np.quantile(system.x[:, 2] + system.r, 0.95)) * s
        status = "Settled at t={:.2f}s; layer ~{:.1f} thick; vibration ready.".format(sim.time, top)
    else:
        status = "{} t={:.3f}s".format("Settling" if run else "Paused (turn Run on)", sim.time)
    status = "Box {:g} x {:g}, {} grains, dt={:.1e}s. ".format(
        length, width, system.count, system.dt) + status

    points = mp.grains_to_points(system, s)
    spheres = None
    if show_spheres and system.count:
        # rebuilding ~3500 spheres every Timer tick is slow; only redo it when
        # the grains have actually moved (simulation time changed)
        cache = state.get("mesh_cache")
        if cache is None or cache[0] != sim.time:
            cache = (sim.time, mp.grains_to_mesh(system, s))
            state["mesh_cache"] = cache
        spheres = cache[1]
    return points, spheres, box_geometry(length, width, box_height), status


# ----------------------------------------------------------------------------
# save / load the layer simulation, and a light viewer for a saved state
# ----------------------------------------------------------------------------
#
# The state is written as plain numbers (numpy arrays, floats, dicts), not as
# pickled course classes, so a file stays readable after sandbox.py or the
# course file is reloaded or edited. Saving + loading gives back EXACTLY the
# same simulation: positions, velocities, spins, contact memory, time, random
# generator and pending vibration bursts.

STATE_VERSION = 1


def _system_arrays(system):
    out = {}
    for name, value in vars(system).items():
        if name in ("material",):
            continue
        if isinstance(value, np.ndarray) or isinstance(value, (int, float, bool)):
            out[name] = value
    out["_vibration_bursts"] = [
        dict(b, points=np.asarray(b["points"])) for b in system._vibration_bursts
    ]
    return out


def save_layer_state(path, key="cdf_sand_layer"):
    """Write the running layer simulation (sticky[key]) to ``path``."""
    import os
    import pickle
    import time
    from dataclasses import asdict

    state = sc.sticky.get(key)
    if not state:
        raise RuntimeError("No layer simulation in memory to save.")
    sim = state["sim"]
    data = {
        "version": STATE_VERSION,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "material": asdict(sim.system.material),
        "system": _system_arrays(sim.system),
        "quiet_time": float(sim._quiet_time),
        "rng_state": sim.rng.bit_generator.state,
        "flags": {k: v for k, v in state.items() if k not in ("sim", "mesh_cache")},
    }
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        os.makedirs(folder)
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=4)
    # human-readable copy of the grains (mm, model units of the save)
    s = state["params"][7] if len(state["params"]) > 7 else 1.0
    np.savetxt(os.path.splitext(path)[0] + "_grains.csv",
               np.column_stack([sim.system.x * s, sim.system.r * s]),
               delimiter=",", header="x,y,z,radius (model units)", comments="")
    return "Saved t={:.3f}s, {} grains -> {}".format(sim.time, sim.system.count, path)


def _read_state(path):
    import pickle
    with open(path, "rb") as f:
        data = pickle.load(f)
    if data.get("version") != STATE_VERSION:
        raise ValueError("Unknown state file version: {}".format(data.get("version")))
    return data


def load_layer_state(path, key="cdf_sand_layer"):
    """Rebuild the layer simulation from ``path`` into sticky[key]."""
    data = _read_state(path)
    mat = mp.SandMaterial(**data["material"])
    sim = mp.Simulation(mat, [], planes=None, drag=bool(data["system"].get("drag", True)))
    system = sim.system
    for name, value in data["system"].items():
        if name == "_vibration_bursts":
            system._vibration_bursts = [dict(b) for b in value]
        else:
            setattr(system, name, value)
    sim._quiet_time = data["quiet_time"]
    sim.rng.bit_generator.state = data["rng_state"]
    state = dict(data["flags"])
    state["sim"] = sim
    sc.sticky[key] = state
    return "Loaded t={:.3f}s, {} grains (saved {}) from {}".format(
        sim.time, system.count, data["saved_at"], path)


def gh_layer_state(save_button, load_button, path, key="cdf_sand_layer"):
    """Grasshopper component: one save / one load per button press."""
    mp._require_rhino()
    if not path:
        return "Connect a file path."
    msg = None
    for name, pressed, action in (("save", save_button, save_layer_state),
                                  ("load", load_button, load_layer_state)):
        bkey = "cdf_state_{}_{}".format(name, key)
        down = bool(pressed)
        was = bool(sc.sticky.get(bkey, False))
        sc.sticky[bkey] = down
        if down and not was:
            msg = action(str(path), key)
    if msg:
        sc.sticky["cdf_state_msg_" + key] = msg
    return sc.sticky.get("cdf_state_msg_" + key, "Ready. Press save or load.")


def gh_saved_layer_view(path, show_spheres=True, box_height=30.0):
    """
    Show a saved layer WITHOUT running any physics: reads the file once
    (again only if the file changes) and returns (points, spheres, box, info).
    """
    import os
    mp._require_rhino()
    if not path or not os.path.isfile(str(path)):
        return None, None, None, "No saved state at: {}".format(path)
    path = str(path)
    mtime = os.path.getmtime(path)
    cache = sc.sticky.get("cdf_saved_view")
    if cache is None or cache["path"] != path or cache["mtime"] != mtime:
        data = _read_state(path)
        mat = mp.SandMaterial(**data["material"])
        system = mp.ParticleSystem(mat)
        system.x = data["system"]["x"]
        system.r = data["system"]["r"]
        s = data["flags"]["params"][7]
        length, width = data["flags"]["box"]
        cache = {"path": path, "mtime": mtime, "system": system, "s": s,
                 "box": (length, width), "mesh": None,
                 "info": "Saved state: t={:.3f}s, {} grains, box {:g} x {:g} (saved {})".format(
                     data["system"]["time"], len(system.r), length, width, data["saved_at"])}
        sc.sticky["cdf_saved_view"] = cache
    system, s = cache["system"], cache["s"]
    spheres = None
    if show_spheres:
        if cache["mesh"] is None:
            cache["mesh"] = mp.grains_to_mesh(system, s)
        spheres = cache["mesh"]
    length, width = cache["box"]
    return (mp.grains_to_points(system, s), spheres,
            box_geometry(length, width, float(box_height or 30.0)), cache["info"])
