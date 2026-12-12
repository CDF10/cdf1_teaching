"""
Material processes 1 -- clay carving with VOLUMES (voxels) for Grasshopper.

The clay is stored as numbers on a 3D grid of small cubes (voxels). Every voxel
holds a SIGNED DISTANCE: how far its centre is from the clay surface.

    negative  -> inside the clay
    positive  -> outside, in the air
    zero      -> exactly on the surface

The surface itself is never stored. It is wherever the numbers cross zero.
This is called an IMPLICIT representation. Booleans become simple rules on
the numbers of each voxel:

    union      (a + b) : min(a, b)    inside if inside a OR inside b
    difference (a - b) : max(a, -b)   inside if inside a AND NOT inside b

All volumes that are combined must live on the same grid:

* make_grid           -- the 3D grid, made once from a bounding box
* brep_to_volume      -- closed Brep (or Mesh) -> volume on that grid
* volume_to_mesh      -- volume -> Rhino Mesh ("voxels" = blocky, "smooth")
* boolean_difference  -- a minus b
* boolean_union       -- a plus b
* iterative_carving   -- subtract a list of toolpaths from a substrate, one
                         toolpath per Grasshopper solution (run / reset)

Use in GHPython 3 components, for example:

    # r: numpy, scikit-image==0.24.0
    from cdf.material_processes_1_volume import make_grid, brep_to_volume, volume_to_mesh

    grid = make_grid(substrate, voxel_size)
    clay = brep_to_volume(substrate, grid)
    a = volume_to_mesh(clay, "voxels")

scikit-image is only needed for the "smooth" mesh.
"""

import numpy as np
import Rhino.Geometry as rg
import scriptcontext as sc

# Distances are only stored up to this many voxels away from the surface.
# Further away the value is capped ("truncated"): we only need to know the
# exact surface position, and inside / outside everywhere else.
BAND_VOXELS = 3


# ---------------------------------------------------------------------------
# the grid and the volume
# ---------------------------------------------------------------------------


class Grid(object):
    """
    A regular 3D grid of voxels.

    origin     : (x, y, z) -- corner of the grid with the smallest coordinates
    voxel_size : float -- edge length of one voxel (model units)
    shape      : (nx, ny, nz) -- number of voxels along x, y and z

    Voxel (i, j, k) is the cube from origin + (i, j, k) * voxel_size to
    origin + (i + 1, j + 1, k + 1) * voxel_size. Its centre is half a voxel in.
    """

    def __init__(self, origin, voxel_size, shape):
        self.origin = np.array(origin, dtype=float)
        self.voxel_size = float(voxel_size)
        self.shape = tuple(int(n) for n in shape)
        self.band = BAND_VOXELS * self.voxel_size

    def centres(self, axis, start, stop):
        """Coordinates of the voxel centres along one axis (0 = x, 1 = y, 2 = z)."""
        return self.origin[axis] + (np.arange(start, stop) + 0.5) * self.voxel_size

    def index_range(self, low, high, pad=0):
        """
        Voxels whose centres lie between the points low and high (+ pad voxels).

        Returns (start, stop) index arrays, clipped to the grid, or None if the
        box does not touch the grid.
        """
        s = self.voxel_size
        start = np.ceil((np.array(low) - self.origin) / s - 0.5).astype(int) - pad
        stop = np.floor((np.array(high) - self.origin) / s - 0.5).astype(int) + 1 + pad
        start = np.clip(start, 0, self.shape)
        stop = np.clip(stop, 0, self.shape)
        if np.any(start >= stop):
            return None
        return start, stop

    def same_as(self, other):
        return (
            self.shape == other.shape
            and abs(self.voxel_size - other.voxel_size) < 1e-9
            and np.allclose(self.origin, other.origin)
        )

    def __repr__(self):
        count = int(np.prod(self.shape))
        return "Grid {} x {} x {} @ {:g} | {:.2f} M voxels | {:.1f} MB per volume".format(
            self.shape[0], self.shape[1], self.shape[2], self.voxel_size,
            count / 1e6, count * 4 / 1e6,
        )


class Volume(object):
    """
    Signed distances on (part of) a grid.

    grid   : Grid -- the grid the volume lives on
    values : numpy float32 array -- one signed distance per voxel
    start  : (i, j, k) -- grid index of the first voxel in values

    A small tool only stores the block of voxels around itself, not the whole
    grid. Outside its block it counts as "far outside" (+ band).
    """

    def __init__(self, grid, values, start):
        self.grid = grid
        self.values = values
        self.start = tuple(int(i) for i in start)

    @property
    def stop(self):
        return tuple(i + n for i, n in zip(self.start, self.values.shape))

    def __repr__(self):
        values = self.values
        inside = int(np.count_nonzero(values < 0))
        return "Volume block {} x {} x {} | {} voxels inside | {:g} units3".format(
            values.shape[0], values.shape[1], values.shape[2],
            inside, inside * self.grid.voxel_size ** 3,
        )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _bounding_box(geometry):
    """Bounding box of a BoundingBox, a Box, any geometry or a list of geometry."""
    if isinstance(geometry, rg.BoundingBox):
        return geometry
    if isinstance(geometry, rg.Box):
        return geometry.BoundingBox
    if isinstance(geometry, (list, tuple)):
        bbox = rg.BoundingBox.Empty
        for item in geometry:
            bbox.Union(_bounding_box(item))
        return bbox
    return geometry.GetBoundingBox(True)


def _mesh_arrays(geometry):
    """Closed Brep / Mesh -> (points, triangles) numpy arrays."""
    if isinstance(geometry, rg.Brep):
        if not geometry.IsSolid:
            raise ValueError("The Brep is not a closed solid.")
        mesh = rg.Mesh()
        for part in rg.Mesh.CreateFromBrep(geometry, rg.MeshingParameters.QualityRenderMesh):
            mesh.Append(part)
    elif isinstance(geometry, rg.Mesh):
        mesh = geometry.DuplicateMesh()
    else:
        raise TypeError("Expected a closed Brep or Mesh.")

    if not mesh.IsClosed:
        raise ValueError("The mesh is not closed.")
    mesh.Faces.ConvertQuadsToTriangles()

    points = np.array([[p.X, p.Y, p.Z] for p in mesh.Vertices], dtype=float)
    triangles = np.array([[f.A, f.B, f.C] for f in mesh.Faces], dtype=np.int64)
    return points, triangles


def _cast_rays(points, triangles, grid, start, stop, axis, distance, votes):
    """
    Shoot one ray along `axis` through every voxel centre line of the block.

    For each ray, find where it crosses the triangles of the closed mesh. Then:
    * a voxel is inside if an odd number of crossings lie below it,
    * its distance is how far (along the ray) it is to the nearest crossing.

    Results are written into `distance` (keep the smallest) and `votes` (+1 if
    inside). Both arrays are block-sized and changed in place.
    """
    u, v = (axis + 1) % 3, (axis + 2) % 3   # the two other axes
    s = grid.voxel_size

    # Ray positions in the (u, v) plane. A tiny irrational shift keeps rays off
    # triangle edges, where a crossing could be counted twice or not at all.
    ray_u = grid.centres(u, start[u], stop[u]) + s * 1e-4 * (np.sqrt(2.0) - 1.0)
    ray_v = grid.centres(v, start[v], stop[v]) + s * 1e-4 * (np.sqrt(3.0) - 1.0)

    hit_u, hit_v, hit_w = [], [], []
    corners = points[triangles]   # (triangles, 3 corners, xyz)

    for tri in corners:
        pu, pv, pw = tri[:, u], tri[:, v], tri[:, axis]

        # Only the rays inside the triangle's shadow on the (u, v) plane.
        i0, i1 = np.searchsorted(ray_u, [pu.min(), pu.max()], side="left")
        j0, j1 = np.searchsorted(ray_v, [pv.min(), pv.max()], side="left")
        if i0 >= i1 or j0 >= j1:
            continue

        # Barycentric weights: how much each corner "pulls" on the ray position.
        # All three weights >= 0 means the ray passes through the triangle.
        det = (pv[1] - pv[2]) * (pu[0] - pu[2]) + (pu[2] - pu[1]) * (pv[0] - pv[2])
        if abs(det) < 1e-12:
            continue   # triangle is seen edge-on, the ray slides along it
        U = ray_u[i0:i1, None] - pu[2]
        V = ray_v[None, j0:j1] - pv[2]
        w0 = ((pv[1] - pv[2]) * U + (pu[2] - pu[1]) * V) / det
        w1 = ((pv[2] - pv[0]) * U + (pu[0] - pu[2]) * V) / det
        w2 = 1.0 - w0 - w1
        hit = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not hit.any():
            continue

        iu, iv = np.nonzero(hit)
        hit_u.append(iu + i0)
        hit_v.append(iv + j0)
        # Height of the crossing along the ray, from the same weights.
        hit_w.append(w0[hit] * pw[0] + w1[hit] * pw[1] + w2[hit] * pw[2])

    if not hit_u:
        return

    hit_u = np.concatenate(hit_u)
    hit_v = np.concatenate(hit_v)
    # Crossing position measured in voxels along the ray: voxel k has its centre at k.
    hit_k = (np.concatenate(hit_w) - grid.origin[axis]) / s - 0.5 - start[axis]

    n = stop[axis] - start[axis]
    # Look at the block with the ray axis last: [u, v, along the ray].
    # moveaxis gives a view, so writing into it writes into the block itself.
    distance_rays = np.moveaxis(distance, (u, v, axis), (0, 1, 2))
    votes_rays = np.moveaxis(votes, (u, v, axis), (0, 1, 2))

    # Inside / outside: count crossings below each voxel (running sum along the ray).
    first_above = np.clip(np.floor(hit_k).astype(int) + 1, 0, n)
    crossings = np.zeros(distance_rays.shape[:2] + (n + 1,), dtype=np.int16)
    np.add.at(crossings, (hit_u, hit_v, first_above), 1)
    crossings = np.cumsum(crossings, axis=2)[:, :, :n]
    votes_rays += (crossings % 2).astype(np.uint8)

    # Distance: only the voxels within the band around each crossing.
    base = np.floor(hit_k).astype(int)
    for offset in range(-BAND_VOXELS, BAND_VOXELS + 2):
        k = base + offset
        ok = (k >= 0) & (k < n)
        d = (np.abs(k[ok] - hit_k[ok]) * s).astype(np.float32)
        np.minimum.at(distance_rays, (hit_u[ok], hit_v[ok], k[ok]), d)


def _check_same_grid(a, b):
    if not a.grid.same_as(b.grid):
        raise ValueError(
            "The volumes are on different grids. Voxelize every Brep with the same grid."
        )


def _overlap(a, b):
    """Slices of a and of b that cover the voxels both blocks share (or None, None)."""
    low = np.maximum(a.start, b.start)
    high = np.minimum(a.stop, b.stop)
    if np.any(low >= high):
        return None, None
    in_a = tuple(slice(l - s, h - s) for l, h, s in zip(low, high, a.start))
    in_b = tuple(slice(l - s, h - s) for l, h, s in zip(low, high, b.start))
    return in_a, in_b


def _is_volume(item):
    return hasattr(item, "grid") and hasattr(item, "values")


def _rhino_mesh(points, faces):
    """numpy points (n, 3) and faces (m, 3 or 4) -> Rhino.Geometry.Mesh."""
    mesh = rg.Mesh()
    mesh.Vertices.AddVertices([rg.Point3f(x, y, z) for x, y, z in points.tolist()])
    if faces.shape[1] == 4:
        mesh.Faces.AddFaces([rg.MeshFace(a, b, c, d) for a, b, c, d in faces.tolist()])
    else:
        mesh.Faces.AddFaces([rg.MeshFace(a, b, c) for a, b, c in faces.tolist()])
    mesh.Normals.ComputeNormals()
    mesh.Compact()
    return mesh


# The 4 corners (as offsets from the voxel's corner) of each voxel side,
# ordered counter-clockwise when seen from outside, so normals point out.
_SIDES = {
    (0, +1): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
    (0, -1): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
    (1, +1): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)],
    (1, -1): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
    (2, +1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    (2, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
}


def _voxel_faces(solid):
    """
    Blocky mesh of a boolean array: one square for every side of a solid voxel
    that touches an empty voxel. Returns (corner points in voxel units, quads).
    """
    padded = np.pad(solid, 1)   # empty voxels all around the block
    inner = padded[1:-1, 1:-1, 1:-1]
    corners = []
    for (axis, side), offsets in _SIDES.items():
        # The neighbour of every voxel in this direction (shift the array by one).
        index = [slice(1, -1)] * 3
        index[axis] = slice(2, None) if side > 0 else slice(0, -2)
        exposed = inner & ~padded[tuple(index)]
        cells = np.argwhere(exposed)                     # (faces, 3)
        corners.append(cells[:, None, :] + np.array(offsets)[None, :, :])
    corners = np.concatenate(corners).reshape(-1, 3)
    # Corners shared by neighbouring squares become one point.
    points, faces = np.unique(corners, axis=0, return_inverse=True)
    return points.astype(float), faces.reshape(-1, 4)


# ---------------------------------------------------------------------------
# 1. grid
# ---------------------------------------------------------------------------


def make_grid(bounds, voxel_size=1.0, margin=2, max_voxels=5000000):
    """
    Make the grid that all volumes of one design share.

    bounds     : Rhino.Geometry.BoundingBox, Box, any geometry, or a list of
                 geometry -- the region to cover (usually the substrate)
    voxel_size : float -- edge length of one voxel (model units)
    margin     : int -- extra voxels of air added on every side
    max_voxels : int -- safety limit; a larger grid raises an error instead
                 of filling the computer's memory

    Returns a Grid.
    """
    s = float(voxel_size)
    if s <= 0:
        raise ValueError("voxel_size must be positive.")

    bbox = _bounding_box(bounds)
    if not bbox.IsValid:
        raise ValueError("bounds has no valid bounding box.")
    low = np.array([bbox.Min.X, bbox.Min.Y, bbox.Min.Z])
    high = np.array([bbox.Max.X, bbox.Max.Y, bbox.Max.Z])

    shape = np.ceil((high - low) / s).astype(int) + 2 * int(margin)
    shape = np.maximum(shape, 1)
    count = int(np.prod(shape))
    if count > max_voxels:
        smallest = s * (count / float(max_voxels)) ** (1.0 / 3.0)
        raise ValueError(
            "Grid would have {:.1f} M voxels ({:.0f} MB per volume). "
            "Use voxel_size >= {:.2f} or raise max_voxels.".format(
                count / 1e6, count * 4 / 1e6, smallest
            )
        )

    origin = low - int(margin) * s
    return Grid(origin, s, shape)


# ---------------------------------------------------------------------------
# 2. Brep -> volume -> mesh
# ---------------------------------------------------------------------------


def brep_to_volume(geometry, grid):
    """
    Turn a closed Brep (or closed Mesh) into a volume on a grid.

    geometry : Rhino.Geometry.Brep or Mesh -- closed solid (substrate or toolpath)
    grid     : Grid -- from make_grid; use the same grid for every volume

    Returns a Volume. Only the voxels around the geometry are stored, so a
    small tool on a big grid stays small. Parts outside the grid are cut off:
    harmless for carving (there is no clay there), but for a union make the
    grid big enough to hold the added material.
    """
    points, triangles = _mesh_arrays(geometry)

    # The block of voxels around the geometry, plus the distance band.
    pad = BAND_VOXELS + 1
    block = grid.index_range(points.min(axis=0), points.max(axis=0), pad)
    if block is None:
        print("Warning: geometry is completely outside the grid. Volume is empty.")
        return Volume(grid, np.zeros((0, 0, 0), dtype=np.float32), (0, 0, 0))
    start, stop = block

    shape = tuple(stop - start)
    distance = np.full(shape, grid.band, dtype=np.float32)
    votes = np.zeros(shape, dtype=np.uint8)

    # Rays along x, y and z. Each voxel takes the nearest crossing of the three,
    # and is inside if at least 2 of the 3 rays agree.
    for axis in range(3):
        _cast_rays(points, triangles, grid, start, stop, axis, distance, votes)

    distance[votes >= 2] *= -1.0   # inside -> negative
    return Volume(grid, distance, start)


def volume_to_mesh(volume, mode="voxels", face_count=None):
    """
    Turn a volume back into a Rhino mesh.

    volume     : Volume (or a step from iterative_carving)
    mode       : "voxels" -- blocky, one square per exposed voxel side
                 "smooth" -- marching cubes through the zero crossings
                             (needs scikit-image)
    face_count : int, optional -- reduce the mesh to about this many faces

    Returns a Rhino.Geometry.Mesh.
    """
    values = volume.values
    grid = volume.grid
    s = grid.voxel_size
    if values.size == 0 or values.min() >= 0:
        print("Warning: the volume has no voxels inside. Mesh is empty.")
        return rg.Mesh()

    if mode == "voxels":
        points, faces = _voxel_faces(values < 0)
        # Corner (i, j, k) of the block sits at the grid origin + (start + i) voxels.
        points = grid.origin + (points + volume.start) * s
    elif mode == "smooth":
        from skimage.measure import marching_cubes
        # One layer of air around the block so the surface always closes.
        padded = np.pad(values, 1, constant_values=grid.band)
        points, faces, _, _ = marching_cubes(padded, level=0.0)
        # Voxel centre (i, j, k) of the padded block -> world coordinates.
        points = grid.origin + (points - 1 + 0.5 + volume.start) * s
    else:
        raise ValueError('mode must be "voxels" or "smooth".')

    mesh = _rhino_mesh(points, faces)
    if face_count:
        mesh.Reduce(int(face_count), False, 10, False)
    return mesh


# ---------------------------------------------------------------------------
# 3. booleans
# ---------------------------------------------------------------------------


def boolean_difference_volume(a, b):
    """
    Subtract b from a: every voxel keeps max(a, -b).

    a, b : Volume -- on the same grid

    Returns a new Volume (a is copied, never changed).
    """
    _check_same_grid(a, b)
    # Copy a: Grasshopper passes the same object to every component downstream.
    result = Volume(a.grid, a.values.copy(), a.start)

    in_result, in_b = _overlap(result, b)
    if in_result is not None:
        view = result.values[in_result]   # a view: writing to it changes result
        np.maximum(view, -b.values[in_b], out=view)
    return result


def boolean_union_volume(a, b):
    """
    Join a and b: every voxel keeps min(a, b).

    a, b : Volume -- on the same grid

    Returns a new Volume whose block covers both a and b.
    """
    _check_same_grid(a, b)
    if b.values.size == 0:
        return Volume(a.grid, a.values.copy(), a.start)
    if a.values.size == 0:
        return Volume(b.grid, b.values.copy(), b.start)

    # A block large enough for both, filled with "far outside".
    start = np.minimum(a.start, b.start)
    stop = np.maximum(a.stop, b.stop)
    result = Volume(a.grid, np.full(tuple(stop - start), a.grid.band, np.float32), start)

    in_result, in_a = _overlap(result, a)
    result.values[in_result] = a.values[in_a]
    in_result, in_b = _overlap(result, b)
    view = result.values[in_result]
    np.minimum(view, b.values[in_b], out=view)
    return result


# ---------------------------------------------------------------------------
# 4. iterative carving
# ---------------------------------------------------------------------------


def iterative_carving_volume(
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

    substrate   : Volume -- the clay before carving
    toolpaths   : list of Volume or Brep -- tool volumes already placed where they
                  cut, in carving order. Breps are voxelized on the substrate's
                  grid when their turn comes.
    run         : bool -- True: carve the next toolpath. False: pause.
    reset       : bool -- True: start again from the substrate. Press it after
                  changing the substrate or the toolpaths.
    output_step : bool -- True: output the clay after the current toolpath.
                  False: step is None (nothing to mesh while carving).
    key         : str -- name of the stored clay. Use a different key for every
                  carving component, e.g. str(ghenv.Component.InstanceGuid).

    Returns a tuple (step, final, count):
        step  : Volume or None -- clay after the current toolpath (Volume)
        final : Volume or None -- clay after all toolpaths (Volume)
                (None until the last toolpath is done)
        count : int -- number of toolpaths applied so far

    The clay is copied once at the start; every toolpath then changes only the
    voxels inside its own block.
    """
    toolpaths = list(toolpaths or [])
    key = "cdf_carving_volume_" + str(key or "default")

    # 1. Start (again) from a copy of the substrate (the input is never changed).
    state = sc.sticky.get(key)
    if reset or state is None:
        clay = Volume(substrate.grid, substrate.values.copy(), substrate.start)
        state = {"clay": clay, "index": 0}
        sc.sticky[key] = state

    # 2. One step: subtract the next toolpath, only inside its block.
    clay = state["clay"]
    index = state["index"]
    if run and index < len(toolpaths):
        toolpath = toolpaths[index]
        tool = toolpath if _is_volume(toolpath) else brep_to_volume(toolpath, clay.grid)
        _check_same_grid(clay, tool)

        in_clay, in_tool = _overlap(clay, tool)
        if in_clay is not None:   # None: this toolpath does not touch the clay
            view = clay.values[in_clay]   # a view: writing to it changes the clay
            np.maximum(view, -tool.values[in_tool], out=view)
        state["index"] = index + 1

    # 3. Outputs. The stored clay keeps changing, so the step is a copy.
    count = state["index"]
    finished = len(toolpaths) > 0 and count >= len(toolpaths)
    step = Volume(clay.grid, clay.values.copy(), clay.start) if output_step else None
    final = clay if finished else None

    print("{} / {} toolpaths{}".format(count, len(toolpaths), " -- finished" if finished else ""))
    return step, final, count
