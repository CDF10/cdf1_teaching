"""
Assignment 4 -- clay relief with a ZOOMING effect (CDF10).

One clay wall, carved at three scales. Every level is carved into the surface
left by the level before, so what you see changes the nearer you come:

    level 0  WALL      the word (e.g. "TUM") written with one big stroke per
                       cell. Letter cells and background cells are carved with
                       the same tool but in two directions and two depths, so
                       the letters only appear from far away.
    level 1  STROKE    the single stroke in the middle of the wall: its hollow
                       is carved again with a spiral of small strokes,
                       deeper in the centre and shallower outwards.
    level 2  CENTRE    the eye of the spiral: a disc carved with two crossing
                       families of tiny strokes.

Representation: closed triangle MESHES, booleans by manifold3d (the same
library as material_processes_1_mesh). Why meshes:
    * Brep booleans with ~1000 tools are too slow and fail on tangent cuts.
    * Volumes need a voxel smaller than the smallest stroke (~0.5 mm), over a
      wall several metres long: billions of voxels.
    * A mesh only puts triangles where the tools cut, so a 4.6 mm stroke and a
      390 mm stroke live in the same model.

The tool: a RIBBON (loop) TOOL, modelled as an elliptic profile
(half width a, half depth b) that is swept along the toolpath in the TCP
plane (normal to the path, aligned with the clay surface normal). The tool
enters the clay, reaches the maximum depth in the middle of the stroke and
leaves again:

    depth(t) = d_max * sin(pi t) ** sharpness        t = 0 ... 1 along the path

so every stroke leaves a lens-shaped hollow with pointed ends, as in the hands-
on test. The profile can be rolled around the path (tilt = angle of the tool
to the surface), which makes one flank of the hollow steep and the other
gentle, so light from the side reads the stroke direction.

Small strokes are placed ON the carved surface: every station of their
toolpath is projected down onto the clay left by the previous level, and the
profile is oriented with the local surface normal.

Use in GHPython 3 components:

    # r: manifold3d==3.5.5
    from cdf.clay_zoom import wall_strokes, carve, spiral_strokes, crossing_strokes, clay_mesh
"""

import math
import numpy as np
import manifold3d as m3d

try:
    import Rhino.Geometry as rg
except ImportError:            # outside Rhino (testing)
    rg = None


# ---------------------------------------------------------------------------
# pixel font (5 x 7), row 0 = top
# ---------------------------------------------------------------------------

FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    " ": ["000", "000", "000", "000", "000", "000", "000"],
}


def letter_mask(text="TUM", margin_cols=2, margin_rows=2, gap=1, pixel=1):
    """
    The word as a grid of cells. True = letter cell, False = background.

    pixel : int -- strokes per font pixel along each side. pixel = 2 draws the
            same word with 4x as many (smaller) strokes.

    Returns a numpy bool array (rows, cols); row 0 is the TOP row of the wall.
    """
    blocks = []
    for i, ch in enumerate(str(text).upper()):
        glyph = FONT.get(ch, FONT[" "])
        blocks.append(np.array([[c == "1" for c in row] for row in glyph]))
        if i < len(text) - 1:
            blocks.append(np.zeros((7, int(gap)), dtype=bool))
    word = np.hstack(blocks) if blocks else np.zeros((7, 1), dtype=bool)
    word = np.pad(word, ((int(margin_rows),) * 2, (int(margin_cols),) * 2))
    p = max(int(pixel), 1)
    return np.kron(word, np.ones((p, p), dtype=bool)).astype(bool)


# ---------------------------------------------------------------------------
# meshes and booleans
# ---------------------------------------------------------------------------


def _signed_volume(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _manifold(v, t):
    """numpy (points, triangles) -> manifold3d.Manifold (closed, outward)."""
    v = np.asarray(v, dtype=np.float64)
    t = np.asarray(t, dtype=np.int64)
    if _signed_volume(v, t) < 0:
        t = t[:, ::-1]
    mesh = m3d.Mesh(vert_properties=v.astype(np.float32), tri_verts=t.astype(np.uint32))
    mesh.merge()
    solid = m3d.Manifold(mesh)
    if solid.status() != m3d.Error.NoError:
        raise ValueError("Tool mesh is not a closed solid ({}).".format(solid.status()))
    return solid


def _box(low, high):
    """Axis-aligned box as a Manifold."""
    low = np.asarray(low, float)
    size = np.asarray(high, float) - low
    return m3d.Manifold.cube(size.tolist()).translate(low.tolist())


class Clay(object):
    """
    The clay at one stage of the carving: a manifold3d solid.

    It is passed between Grasshopper components as it is (like the Volume of
    material_processes_1_volume), and only turned into a Rhino mesh for
    display (clay_mesh), because that conversion is the slow part.
    """

    def __init__(self, solid, label="clay"):
        self.solid = solid
        self.label = label
        self._mesh = None

    def arrays(self):
        data = self.solid.to_mesh()
        return (np.asarray(data.vert_properties)[:, :3].astype(np.float64),
                np.asarray(data.tri_verts).astype(np.int64))

    def __repr__(self):
        return "Clay '{}' | {} triangles | {:.0f} cm3".format(
            self.label, self.solid.num_tri(), self.solid.volume() / 1000.0)


class Tool(object):
    """One stroke: the toolpath, its TCP frames and the swept tool solid."""

    def __init__(self, path, normals, depths, points, triangles, level):
        self.path = path            # (n, 3) toolpath on the clay surface
        self.normals = normals      # (n, 3) surface normal at every station
        self.depths = depths        # (n,) tool depth below the surface
        self.points = points        # swept solid
        self.triangles = triangles
        self.level = level

    def manifold(self):
        return _manifold(self.points, self.triangles)


def carve(clay, tools, label=None):
    """
    Subtract all tools from the clay in one boolean (strokes may overlap).

    clay  : Clay
    tools : list of Tool
    Returns a new Clay (the input is not changed).
    """
    tools = [t for t in (tools or []) if t is not None]
    if not tools:
        return Clay(clay.solid, label or clay.label)
    cut = m3d.Manifold.batch_boolean([t.manifold() for t in tools], m3d.OpType.Add)
    return Clay(clay.solid - cut, label or clay.label)


# ---------------------------------------------------------------------------
# the stroke tool
# ---------------------------------------------------------------------------


def depth_profile(n, d_max, sharpness=1.6, lift=0.02):
    """
    Tool depth at n stations: in at the start, deepest in the middle, out at
    the end. lift (fraction of d_max) keeps the tool just above the clay at
    both ends so the hollow closes in a clean point.
    """
    t = np.linspace(0.0, 1.0, int(n))
    return d_max * (np.sin(np.pi * t) ** sharpness * (1 + lift) - lift)


def _lowest(a, b, tilt):
    """Depth of the lowest point of the elliptic profile rolled by tilt."""
    return math.sqrt((a * math.sin(tilt)) ** 2 + (b * math.cos(tilt)) ** 2)


def sweep_tool(path, normals, depths, half_width, half_depth, tilt_deg=0.0, profile_n=16):
    """
    Sweep the ribbon-tool profile along a toolpath.

    path        : (n, 3) points of the toolpath ON the clay surface
    normals     : (n, 3) clay surface normal at each point
    depths      : (n,) how deep the lowest point of the tool is below the surface
    half_width  : a -- half width of the tool loop
    half_depth  : b -- half height of the tool loop
    tilt_deg    : roll of the tool around the path (angle of attack)
    profile_n   : points on the profile

    TCP frame at every station: T = path direction, N = surface normal (made
    perpendicular to T), B = N x T. The profile lies in the (B, N) plane.

    Returns (points, triangles) of a closed solid.
    """
    P = np.asarray(path, float)
    N = np.asarray(normals, float)
    d = np.asarray(depths, float)
    n = len(P)

    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = N - (N * T).sum(1)[:, None] * T
    N /= np.linalg.norm(N, axis=1)[:, None]
    B = np.cross(N, T)

    a, b = float(half_width), float(half_depth)
    tilt = math.radians(tilt_deg)
    phi = np.linspace(0, 2 * np.pi, int(profile_n), endpoint=False)
    pv, pw = a * np.cos(phi), b * np.sin(phi)
    rv = pv * math.cos(tilt) - pw * math.sin(tilt)
    rw = pv * math.sin(tilt) + pw * math.cos(tilt)
    low = _lowest(a, b, tilt)

    # Profile centre so that the lowest tool point is `depth` below the surface.
    C = P + N * (low - d)[:, None]
    ring = C[:, None, :] + rv[None, :, None] * B[:, None, :] + rw[None, :, None] * N[:, None, :]
    m = len(phi)
    pts = ring.reshape(-1, 3)

    tris = []
    i = np.arange(n - 1)[:, None]
    k = np.arange(m)[None, :]
    a0 = i * m + k
    a1 = i * m + (k + 1) % m
    b0 = (i + 1) * m + k
    b1 = (i + 1) * m + (k + 1) % m
    tris.append(np.stack([a0, b0, b1], -1).reshape(-1, 3))
    tris.append(np.stack([a0, b1, a1], -1).reshape(-1, 3))

    # caps: fan to the centre of the first and last profile
    start = len(pts)
    pts = np.vstack([pts, C[0], C[-1]])
    k = np.arange(m)
    tris.append(np.stack([np.full(m, start), k, (k + 1) % m], -1))
    tris.append(np.stack([np.full(m, start + 1), (n - 1) * m + (k + 1) % m, (n - 1) * m + k], -1))
    return pts, np.vstack(tris).astype(np.int64)


def _lens_half_width(depth, a, b, tilt_deg):
    """Half width of the hollow on the original surface for a given depth."""
    tilt = math.radians(tilt_deg)
    low = _lowest(a, b, tilt)
    # use the untilted ellipse of the same lowest point (good approximation)
    dd = np.clip(depth, 0, None)
    return a * np.sqrt(np.clip(1 - ((low - dd) / low) ** 2, 0, 1))


# ---------------------------------------------------------------------------
# reading the carved surface (to place the next level on it)
# ---------------------------------------------------------------------------


class Surface(object):
    """
    Height of the carved clay seen from above, z = h(x, y), in a region.

    The clay is cut to the region box (manifold intersection), and every
    upward-facing triangle is bucketed on a 2D grid. A query point takes the
    highest triangle above it: the surface the next tool touches first.
    """

    def __init__(self, clay, low, high, cell=None):
        low = np.asarray(low, float)
        high = np.asarray(high, float)
        piece = Clay(clay.solid ^ _box(low, high))
        v, t = piece.arrays()
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        nz = np.cross(b - a, c - a)[:, 2]
        keep = nz > 1e-12
        self.a, self.b, self.c = a[keep], b[keep], c[keep]
        self.low, self.high = low, high
        if len(self.a) == 0:
            raise ValueError("No clay surface in the region.")

        xy_min = np.minimum(np.minimum(self.a, self.b), self.c)[:, :2]
        xy_max = np.maximum(np.maximum(self.a, self.b), self.c)[:, :2]
        size = high[:2] - low[:2]
        if cell is None:
            cell = max(float(np.median(xy_max - xy_min)) * 2.0, size.max() / 400.0)
        self.cell = cell
        self.nx = int(math.ceil(size[0] / cell)) + 1
        self.ny = int(math.ceil(size[1] / cell)) + 1
        i0 = np.clip(((xy_min - low[:2]) / cell).astype(int), 0, [self.nx - 1, self.ny - 1])
        i1 = np.clip(((xy_max - low[:2]) / cell).astype(int), 0, [self.nx - 1, self.ny - 1])
        buckets = {}
        for f in range(len(i0)):
            for ix in range(i0[f, 0], i1[f, 0] + 1):
                for iy in range(i0[f, 1], i1[f, 1] + 1):
                    buckets.setdefault((ix, iy), []).append(f)
        self.buckets = {k: np.array(v) for k, v in buckets.items()}
        self.top = high[2]

    def height(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        z = np.full(len(xy), np.nan)
        idx = ((xy - self.low[:2]) / self.cell).astype(int)
        for q in range(len(xy)):
            faces = self.buckets.get((idx[q, 0], idx[q, 1]))
            if faces is None:
                continue
            a, b, c = self.a[faces], self.b[faces], self.c[faces]
            p = xy[q]
            v0, v1 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
            v2 = p - a[:, :2]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(den) > 1e-15
            den = np.where(ok, den, 1.0)
            s = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            r = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            e = -1e-9
            hit = ok & (s >= e) & (r >= e) & (s + r <= 1 - e)
            if hit.any():
                zz = a[hit, 2] + s[hit] * (b[hit, 2] - a[hit, 2]) + r[hit] * (c[hit, 2] - a[hit, 2])
                z[q] = zz.max()
        return z

    def normal(self, xy, h):
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        ex, ey = np.array([h, 0.0]), np.array([0.0, h])
        dzx = self.height(xy + ex) - self.height(xy - ex)
        dzy = self.height(xy + ey) - self.height(xy - ey)
        n = np.stack([-dzx / (2 * h), -dzy / (2 * h), np.ones(len(xy))], 1)
        n = np.where(np.isfinite(n), n, [0.0, 0.0, 1.0])
        return n / np.linalg.norm(n, axis=1)[:, None]


def _stroke_on_surface(surface, centre_xy, direction_xy, length, d_max, a, b, tilt,
                       sharpness, stations, profile_n, level):
    """A straight stroke (in plan) draped on the carved surface."""
    u = np.asarray(direction_xy, float)
    u = u / np.linalg.norm(u)
    s = np.linspace(-0.5, 0.5, int(stations)) * length
    xy = np.asarray(centre_xy, float)[None, :] + s[:, None] * u[None, :]
    z = surface.height(xy)
    if np.isnan(z).any():
        return None
    nrm = surface.normal(xy, max(length / (stations * 2.0), 0.05))
    path = np.column_stack([xy, z])
    depths = depth_profile(stations, d_max, sharpness)
    pts, tris = sweep_tool(path, nrm, depths, a, b, tilt, profile_n)
    return Tool(path, nrm, depths, pts, tris, level)


# ---------------------------------------------------------------------------
# level 0: the wall
# ---------------------------------------------------------------------------


class Hole(object):
    """
    One kind of hole of the wall (letter or background), built once in its own
    small block of clay with the stroke centred at (0, 0). Every hole of the
    same kind on the wall is identical (same tool, depth, direction and tilt),
    so the detail carved here (levels 1 and 2) is the detail of ALL of them.

    The real hollow is measured on the carved clay (lens): with a tilted tool
    the hollow is not symmetric about the toolpath, so the spiral and the disc
    are centred on the measured hollow, not on the path.
    """

    def __init__(self, kind, angle, length, a, b, tilt, d_max, sharpness,
                 thickness, stations, profile_n):
        self.kind = kind
        self.angle = angle
        self.u = np.array([math.cos(angle), math.sin(angle)])
        self.v = np.array([-self.u[1], self.u[0]])
        self.length, self.a, self.b = length, a, b
        self.tilt, self.d_max, self.sharpness = tilt, d_max, sharpness
        self.thickness = thickness

        # the hole on its own: a block of clay minus one stroke
        r = length / 2.0 + 2 * a
        block = Clay(_box([-r, -r, -thickness], [r, r, 0.0]), kind)
        s = np.linspace(-0.5, 0.5, int(stations)) * length
        path = np.column_stack([s * self.u[0], s * self.u[1], np.zeros_like(s)])
        nrm = np.tile([0.0, 0.0, 1.0], (len(s), 1))
        depths = depth_profile(len(s), d_max, sharpness)
        pts, tris = sweep_tool(path, nrm, depths, a, b, tilt, int(profile_n))
        self.clay = carve(block, [Tool(path, nrm, depths, pts, tris, 0)], kind)
        self.radius = r
        self._measure()
        self.centre = self.lens_centre
        self.counts = {}

    # -- the measured hollow -------------------------------------------------
    def _measure(self, nu=161, nv=401):
        surface = Surface(self.clay, [-self.radius] * 2 + [-self.thickness], [self.radius] * 2 + [1.0])
        su = np.linspace(-0.5, 0.5, nu) * self.length
        sv = np.linspace(-1.5, 1.5, nv) * self.a
        U, V = np.meshgrid(su, sv, indexing="ij")
        xy = U.reshape(-1, 1) * self.u + V.reshape(-1, 1) * self.v
        z = surface.height(xy).reshape(U.shape)
        inside = np.nan_to_num(z, nan=0.0) < -0.01 * self.d_max
        lo = np.full(nu, np.nan)
        hi = np.full(nu, np.nan)
        for i in range(nu):
            k = np.nonzero(inside[i])[0]
            if len(k):
                lo[i], hi[i] = sv[k[0]], sv[k[-1]]
        ok = np.isfinite(lo)
        self._su = su[ok]
        self._vc = 0.5 * (lo[ok] + hi[ok])
        self._hw = 0.5 * (hi[ok] - lo[ok])
        # the hole's centre: centroid of the measured lens
        w = self._hw
        self.lens_u0 = float(np.sum(self._su * w) / np.sum(w))
        v0 = float(np.sum(self._vc * w) / np.sum(w))
        self.lens_centre = self.lens_u0 * self.u + v0 * self.v

    def half_width_at(self, s):
        return np.interp(s, self._su, self._hw, left=0.0, right=0.0)

    def offset_at(self, s):
        return np.interp(s, self._su, self._vc)

    def prism(self, edge=0.92, height=None):
        """
        Closed lens-shaped prism inside the hollow (edge * measured width),
        from below the hollow up to above the surface. The wall gets this pit
        cut out, and the detailed hole (hole clay AND prism) fills it again.
        """
        su = self._su
        hw = self._hw * edge
        keep = hw > 0.5
        su, hw, vc = su[keep], hw[keep], self._vc[keep]
        pick = np.unique(np.linspace(0, len(su) - 1, 32).round().astype(int))   # 32 points a side
        su, hw, vc = su[pick], hw[pick], vc[pick]
        right = su[:, None] * self.u + (vc + hw)[:, None] * self.v
        left = su[:, None] * self.u + (vc - hw)[:, None] * self.v
        poly = np.vstack([left, right[::-1]])
        # counter-clockwise for manifold
        area = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
        if area < 0:
            poly = poly[::-1]
        depth = height or (self.d_max + 2 * self.b)
        return (m3d.CrossSection([poly.tolist()]).extrude(depth + 1.0).translate([0, 0, -depth]))

    def detail(self, edge=0.92):
        """The carved hole inside its prism: the piece that goes into every pit."""
        return Clay(self.clay.solid ^ self.prism(edge), self.kind + " detail")

    def copy(self):
        h = object.__new__(Hole)
        h.__dict__.update(self.__dict__)
        h.counts = dict(self.counts)
        return h

    def __repr__(self):
        return "Hole '{}' | {:.0f} x {:.0f} mm, depth {:.0f} mm | {} | {}".format(
            self.kind, self.length, 2 * float(self._hw.max()), self.d_max,
            ", ".join("{} {}".format(v, k) for k, v in self.counts.items()) or "plain",
            self.clay)


def wall_strokes(text="TUM", cell=280.0, margin_cols=2, margin_rows=2, thickness=120.0,
                 length=390.0, width=165.0, tool_depth=120.0,
                 depth_letter=60.0, depth_background=40.0,
                 angle_letter=45.0, angle_background=-45.0,
                 tilt_letter=20.0, tilt_background=-20.0,
                 sharpness=1.6, stations=28, profile_n=20, origin=(0.0, 0.0), pixel=1):
    """
    Level 0. One big stroke per cell of the word grid.

    origin : (x, y) -- centre of the wall (its top surface is at z = 0)
    pixel  : int -- strokes per font pixel (see letter_mask)

    Returns (slab, tools, holes, mask):
        slab  : Clay -- the uncarved wall, top surface at z = 0
        tools : list of Tool (each knows its .kind and .centre)
        holes : [Hole letter, Hole background] -- one master hole per kind
        mask  : bool array of letter cells
    """
    mask = letter_mask(text, margin_cols, margin_rows, pixel=pixel)
    rows, cols = mask.shape
    W, H = cols * cell, rows * cell
    ox, oy = float(origin[0]), float(origin[1])
    slab = Clay(_box([ox - W / 2, oy - H / 2, -thickness], [ox + W / 2, oy + H / 2, 0.0]), "wall")

    # one physical ribbon tool for the whole wall: its loop is `width` wide and
    # `tool_depth` high. Letter cells go deeper than background cells, so they
    # are wider and cast darker shadows.
    a = width / 2.0
    b = tool_depth / 2.0
    kinds = {
        "letter": (math.radians(angle_letter), depth_letter, tilt_letter),
        "background": (math.radians(angle_background), depth_background, tilt_background),
    }
    tools = []
    for r in range(rows):
        for c in range(cols):
            kind = "letter" if mask[r, c] else "background"
            ang, dmax, tilt = kinds[kind]
            cx = ox - W / 2 + (c + 0.5) * cell
            cy = oy + H / 2 - (r + 0.5) * cell
            u = np.array([math.cos(ang), math.sin(ang)])
            s = np.linspace(-0.5, 0.5, int(stations)) * length
            path = np.column_stack([cx + s * u[0], cy + s * u[1], np.zeros_like(s)])
            nrm = np.tile([0.0, 0.0, 1.0], (len(s), 1))
            depths = depth_profile(len(s), dmax, sharpness)
            pts, tris = sweep_tool(path, nrm, depths, a, b, tilt, int(profile_n))
            tool = Tool(path, nrm, depths, pts, tris, 0)
            tool.kind = kind
            tool.centre = np.array([cx, cy])
            tools.append(tool)

    holes = [Hole(k, kinds[k][0], length, a, b, kinds[k][2], kinds[k][1], sharpness,
                  thickness, stations, profile_n) for k in ("letter", "background")]
    return slab, tools, holes, mask


# ---------------------------------------------------------------------------
# level 1: spiral in the middle stroke
# ---------------------------------------------------------------------------


GOLDEN = math.pi * (3.0 - math.sqrt(5.0))


def spiral_strokes(clay, hole, disc_diameter=43.0, size_min=2.0, size_max=6.0,
                   spacing=0.6, swirl=65.0, width_ratio=0.32, depth_ratio=0.22,
                   depth_gradient=1.5, edge=0.82, tilt=15.0, sharpness=1.4,
                   stations=7, profile_n=8, max_strokes=12000):
    """
    Level 1. A spiral of strokes in the hollow of a big stroke (a Hole).
    The spiral is centred on the measured hollow, not on the toolpath.

    Positions follow a golden-angle (phyllotaxis) spiral around the centre of
    the hollow; the local spacing grows with the stroke size, so strokes are
    small near the centre and size_max at the rim. Each stroke points along
    the spiral: radial direction turned by `swirl` degrees.

    depth = depth_ratio * size * (1 + depth_gradient * (1 - r/R))
    -> deeper in the centre, shallower outwards: the hollow reads as a vortex.

    edge : keep strokes inside this fraction of the hollow's half width.
    """
    R_in = disc_diameter / 2.0
    zoom = hole
    R_out = zoom.length / 2.0
    R_ref = float(np.max(zoom._hw))  # strokes reach size_max at the hollow's half width

    def size(r):
        x = np.clip((r - R_in) / max(R_ref - R_in, 1e-6), 0, 1)
        return size_min + (size_max - size_min) * x

    r = np.linspace(R_in, R_out, 4000)
    dens = 2 * np.pi * r / (spacing * size(r)) ** 2
    count = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(r))])
    n = int(min(count[-1], max_strokes))
    k = np.arange(n) + 0.5
    rk = np.interp(k, count, r)
    th = k * GOLDEN

    local = np.column_stack([rk * np.cos(th), rk * np.sin(th)])     # (u, v) of the stroke
    su, sv = local[:, 0], local[:, 1]
    sz = size(rk)
    # position along / across the big toolpath, measured from the lens centre
    U = zoom.lens_u0 + su
    V = zoom.offset_at(zoom.lens_u0) + sv
    inside = (np.abs(V - zoom.offset_at(U)) + 0.25 * sz < edge * zoom.half_width_at(U)) & (rk - 0.5 * sz > R_in)
    centre = zoom.centre
    pad = size_max
    low = [centre[0] - R_out - pad, centre[1] - R_out - pad, -zoom.d_max - 5 * zoom.b]
    high = [centre[0] + R_out + pad, centre[1] + R_out + pad, 1.0]
    surface = Surface(clay, low, high)

    tools = []
    sw = math.radians(swirl)
    for i in np.nonzero(inside)[0]:
        ang_local = th[i] + sw
        dl = np.array([math.cos(ang_local), math.sin(ang_local)])
        d_world = dl[0] * zoom.u + dl[1] * zoom.v
        c_world = centre + su[i] * zoom.u + sv[i] * zoom.v
        rn = (rk[i] - R_in) / (R_out - R_in)
        s = sz[i]
        dmax = depth_ratio * s * (1 + depth_gradient * (1 - rn))
        a = width_ratio * s / 2.0
        tool = _stroke_on_surface(surface, c_world, d_world, s, dmax, a, max(a, dmax) * 1.2,
                                  tilt, sharpness, stations, profile_n, 1)
        if tool is not None:
            tools.append(tool)
    return tools


# ---------------------------------------------------------------------------
# level 2: two crossing stroke families in the centre disc
# ---------------------------------------------------------------------------


def crossing_strokes(clay, hole, disc_diameter=43.0, stroke=4.6, pitch=4.6,
                     angle_a=30.0, angle_b=-30.0, gap=1.05, width_ratio=0.5,
                     depth=0.8, tilt=0.0, sharpness=1.0, stations=9, profile_n=10):
    """
    Level 2. The eye of the spiral: two families of short strokes on parallel
    lines (angle_a and angle_b, measured from the big stroke's direction),
    `pitch` apart. Along a line the strokes are stroke * gap apart. Where the
    families cross, the clay is left as a grid of small diamonds.
    """
    zoom = hole
    R = disc_diameter / 2.0
    centre = zoom.centre
    pad = stroke
    low = [centre[0] - R - pad, centre[1] - R - pad, -zoom.d_max - 5 * zoom.b]
    high = [centre[0] + R + pad, centre[1] + R + pad, 1.0]
    surface = Surface(clay, low, high)

    tools = []
    for fam, ang in enumerate((angle_a, angle_b)):
        t = math.radians(ang)
        dl = np.array([math.cos(t), math.sin(t)])
        nl = np.array([-dl[1], dl[0]])
        step = stroke * gap
        nlines = int(R / pitch) + 1
        nstep = int(R / step) + 1
        for i in range(-nlines, nlines + 1):
            shift = 0.5 * step * (i % 2)          # stagger neighbouring lines
            for j in range(-nstep, nstep + 1):
                p = i * pitch * nl + (j * step + shift) * dl
                if np.hypot(*p) + stroke / 2.0 > R:
                    continue
                c_world = centre + p[0] * zoom.u + p[1] * zoom.v
                d_world = dl[0] * zoom.u + dl[1] * zoom.v
                a = width_ratio * stroke / 2.0
                tool = _stroke_on_surface(surface, c_world, d_world, stroke, depth, a,
                                          max(a, depth) * 1.2, tilt, sharpness,
                                          stations, profile_n, 2)
                if tool is not None:
                    tools.append(tool)
    return tools


# ---------------------------------------------------------------------------
# PUSHING (impact): the two inner levels are pressed, not carved
# ---------------------------------------------------------------------------


def _sphere_points(n):
    """n points spread evenly on the unit sphere (Fibonacci)."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    t = k * GOLDEN
    return np.column_stack([r * np.cos(t), r * np.sin(t), z])


class ImpactTool(Tool):
    """
    A tool PUSHED into the clay along a vector (no toolpath to follow).
    path = the push: from where the tool axis enters the clay to the deepest point.
    """

    def __init__(self, solid, push, normal, depth, level):
        data = solid.to_mesh()
        pts = np.asarray(data.vert_properties)[:, :3].astype(np.float64)
        tris = np.asarray(data.tri_verts).astype(np.int64)
        Tool.__init__(self, push, np.vstack([normal, normal]), np.array([0.0, depth]), pts, tris, level)
        self._solid = solid

    def manifold(self):
        return self._solid


def _spiral_layout(hole, disc_diameter, size_min, size_max, spacing, edge, max_marks):
    """Golden-angle spiral in the measured hollow: centres, directions, sizes, r/R."""
    R_in = disc_diameter / 2.0
    R_out = hole.length / 2.0
    R_ref = float(np.max(hole._hw))

    def size(r):
        x = np.clip((r - R_in) / max(R_ref - R_in, 1e-6), 0, 1)
        return size_min + (size_max - size_min) * x

    r = np.linspace(R_in, R_out, 4000)
    dens = 2 * np.pi * r / (spacing * size(r)) ** 2
    count = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(r))])
    n = int(min(count[-1], max_marks))
    k = np.arange(n) + 0.5
    rk = np.interp(k, count, r)
    th = k * GOLDEN
    su, sv = rk * np.cos(th), rk * np.sin(th)
    sz = size(rk)
    U = hole.lens_u0 + su
    V = hole.offset_at(hole.lens_u0) + sv
    inside = (np.abs(V - hole.offset_at(U)) + 0.25 * sz < edge * hole.half_width_at(U)) & (rk - 0.5 * sz > R_in)
    return su[inside], sv[inside], th[inside], sz[inside], ((rk - R_in) / (R_out - R_in))[inside]


def spiral_impacts(clay, hole, disc_diameter=30.0, size_min=2.5, size_max=7.5,
                   spacing=0.6, swirl=65.0, tip_ratio=0.28, push_angle=55.0,
                   depth_ratio=0.22, depth_gradient=1.5, edge=0.82, segments=40,
                   max_marks=12000):
    """
    Level 1, PUSHED. A rounded tip (a rod of radius tip_ratio * size with a
    ball end) is pushed into the hollow along an INCLINED impact vector:
    push_angle degrees away from the clay normal, leaning along the swirl.
    Pushed at an angle, the tip leaves a teardrop: deep and round where the
    tip stops, a shallow tail where the rod entered. Rotating the impact
    vector around the spiral draws the swirl.

    Same spiral layout as before (golden angle, size grows outwards). The
    depth along the normal grows inwards:
        depth = depth_ratio * size * (1 + depth_gradient * (1 - r/R))
    Every impact is aimed with the normal of the hollow where it lands.
    """
    su, sv, th, sz, rn = _spiral_layout(hole, disc_diameter, size_min, size_max, spacing, edge, max_marks)
    R_out = hole.length / 2.0
    c0 = hole.centre
    pad = size_max
    surface = Surface(clay, [c0[0] - R_out - pad, c0[1] - R_out - pad, -hole.d_max - 5 * hole.b],
                      [c0[0] + R_out + pad, c0[1] + R_out + pad, 1.0])
    unit = _sphere_points(int(segments))
    ang = math.radians(push_angle)
    sw = math.radians(swirl)
    tools = []
    for i in range(len(su)):
        p_xy = c0 + su[i] * hole.u + sv[i] * hole.v
        a = th[i] + sw
        d_xy = math.cos(a) * hole.u + math.sin(a) * hole.v
        z = surface.height(p_xy)[0]
        if not np.isfinite(z):
            continue
        N = surface.normal(p_xy, 0.3)[0]
        D = np.array([d_xy[0], d_xy[1], 0.0])
        D -= N * D.dot(N)
        D /= np.linalg.norm(D)
        push = -N * math.cos(ang) + D * math.sin(ang)   # into the clay, leaning forward
        s = sz[i]
        r = tip_ratio * s
        depth = depth_ratio * s * (1 + depth_gradient * (1 - rn[i]))
        # ball centre: its lowest point (along -N) at `depth`; the whole mark centred on p
        reach = max(depth - r, 0.0) / max(math.cos(ang), 1e-3)   # rod length inside the clay
        P = np.array([p_xy[0], p_xy[1], z])
        C = P - N * (depth - r) + D * (0.5 * reach * math.sin(ang))
        back = C - push * (reach + 2.0 * r + 1.0)                  # the rod, out above the clay
        cloud = np.vstack([C + r * unit, back + r * unit])
        solid = m3d.Manifold.hull_points(cloud.astype(np.float32))
        tools.append(ImpactTool(solid, np.vstack([back, C + push * r]), N, depth, 1))
    return tools


def stamp_impacts(clay, hole, disc_diameter=30.0, stroke=3.2, pitch=3.2,
                  angle_a=30.0, angle_b=-30.0, gap=1.05, width_ratio=0.5,
                  depth=0.6, segments=48):
    """
    Level 2, PUSHED. The eye of the spiral is ONE impact of a stamp, pressed
    straight down along the clay normal at the disc centre. The stamp's face
    carries two crossing families of lens-shaped teeth (stroke long,
    width_ratio * stroke wide) on parallel lines `pitch` apart.

    Every hole of a kind is identical, so the stamp face is made to fit that
    hollow: each tooth reaches `depth` below the clay it lands on.
    Returns the teeth as tools (together they are the one stamp).
    """
    R = disc_diameter / 2.0
    c0 = hole.centre
    pad = stroke
    surface = Surface(clay, [c0[0] - R - pad, c0[1] - R - pad, -hole.d_max - 5 * hole.b],
                      [c0[0] + R + pad, c0[1] + R + pad, 1.0])
    N0 = surface.normal(c0, 1.0)[0]                  # the stamp's axis
    ex = np.array([hole.u[0], hole.u[1], 0.0]); ex -= N0 * ex.dot(N0); ex /= np.linalg.norm(ex)
    ey = np.cross(N0, ex)
    unit = _sphere_points(int(segments))
    tall = depth                                     # half a lens-shaped dome: full size at the clay surface
    tools = []
    for ang in (angle_a, angle_b):
        t = math.radians(ang)
        dl = np.array([math.cos(t), math.sin(t)])
        nl = np.array([-dl[1], dl[0]])
        step = stroke * gap
        for i in range(-int(R / pitch) - 1, int(R / pitch) + 2):
            shift = 0.5 * step * (i % 2)
            for j in range(-int(R / step) - 1, int(R / step) + 2):
                p = i * pitch * nl + (j * step + shift) * dl
                if np.hypot(*p) + stroke / 2.0 > R:
                    continue
                xy = c0 + p[0] * hole.u + p[1] * hole.v
                z = surface.height(xy)[0]
                if not np.isfinite(z):
                    continue
                tx = dl[0] * ex + dl[1] * ey          # tooth's long axis on the stamp face
                ty = np.cross(N0, tx)
                centre = np.array([xy[0], xy[1], z])         # the dome's widest section sits on the clay
                cloud = (centre + unit[:, :1] * (stroke / 2.0) * tx
                         + unit[:, 1:2] * (width_ratio * stroke / 2.0) * ty
                         + unit[:, 2:3] * tall * N0)
                solid = m3d.Manifold.hull_points(cloud.astype(np.float32))
                tip = np.array([xy[0], xy[1], z]) - N0 * depth
                tools.append(ImpactTool(solid, np.vstack([tip + N0 * 2 * tall, tip]), N0, depth, 2))
    return tools


def impact_holes(holes, **kw):
    """Level 1 (pushed) on every master hole. Returns (new holes, tools per hole)."""
    return _on_holes(holes, spiral_impacts, "spiral impacts", kw)


def stamp_holes(holes, **kw):
    """Level 2 (one stamp) on every master hole. Returns (new holes, tools per hole)."""
    return _on_holes(holes, stamp_impacts, "stamp teeth", kw)


def _on_holes(holes, make, label, kw):
    out, tools = [], []
    for h in holes:
        t = make(h.clay, h, **kw)
        n = h.copy()
        n.clay = carve(h.clay, t, h.kind)
        n.counts[label] = len(t)
        out.append(n)
        tools.append(t)
    return out, tools


# ---------------------------------------------------------------------------
# the same detail in every hole
# ---------------------------------------------------------------------------


def spiral_holes(holes, **kw):
    """Level 1 on every master hole. Returns (new holes, tools of each hole)."""
    out, tools = [], []
    for h in holes:
        t = spiral_strokes(h.clay, h, **kw)
        n = h.copy()
        n.clay = carve(h.clay, t, h.kind)
        n.counts["spiral"] = len(t)
        out.append(n)
        tools.append(t)
    return out, tools


def crossing_holes(holes, **kw):
    """Level 2 on every master hole. Returns (new holes, tools of each hole)."""
    out, tools = [], []
    for h in holes:
        t = crossing_strokes(h.clay, h, **kw)
        n = h.copy()
        n.clay = carve(h.clay, t, h.kind)
        n.counts["crossing"] = len(t)
        out.append(n)
        tools.append(t)
    return out, tools


def assemble(wall, tools, holes, edge=0.92, only=None):
    """
    Put the carved master holes into every hole of the wall.

    wall  : Clay -- wall carved with level 0
    tools : the level-0 tools (each knows .kind and .centre)
    holes : carved master holes (levels 1 and 2 done)

    The wall gets a lens-shaped pit inside every hollow (wall minus prism),
    and the detailed piece of the matching master hole fills each pit again.
    Every hole is identical, so the piece is stored once per kind and only
    placed (translated) -- the wall itself stays light.

    only : optional list of (kind, x, y) -- pit only these holes (light
           preview: the other holes keep their plain level-0 hollow)

    Returns (wall with pits, {kind: detail Clay}, [(kind, x, y), ...]).
    """
    by_kind = {h.kind: h for h in holes}
    prisms = {h.kind: h.prism(edge) for h in holes}
    keep = None if only is None else set((round(x, 3), round(y, 3)) for _, x, y in only)
    cut = [prisms[t.kind].translate([float(t.centre[0]), float(t.centre[1]), 0.0]) for t in tools
           if keep is None or (round(float(t.centre[0]), 3), round(float(t.centre[1]), 3)) in keep]
    pitted = Clay(wall.solid - m3d.Manifold.batch_boolean(cut, m3d.OpType.Add) if cut else wall.solid,
                  "wall with pits")
    details = {k: h.detail(edge) for k, h in by_kind.items()}
    places = [(t.kind, float(t.centre[0]), float(t.centre[1])) for t in tools]
    return pitted, details, places


def nearest_places(places, centre, count):
    """The `count` holes nearest to a point (for a light preview)."""
    d = [(x - centre[0]) ** 2 + (y - centre[1]) ** 2 for _, x, y in places]
    order = np.argsort(d)
    return [places[i] for i in order[: max(int(count), 0)]]


# ---------------------------------------------------------------------------
# Rhino output
# ---------------------------------------------------------------------------


def _split_flat(v, t, tol=1e-4):
    """
    Give every flat (axis-aligned) face its own vertices. The flat wall top is
    made of a few huge triangles; if they share vertices with a hollow's rim,
    the averaged normals smear light streaks across the whole wall.
    """
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    flat = (np.abs(n) > 1 - tol).any(axis=1)
    if not flat.any():
        return v, t
    t = t.copy()
    k = int(flat.sum())
    extra = v[t[flat]].reshape(-1, 3)
    t[flat] = len(v) + np.arange(3 * k).reshape(-1, 3)
    return np.vstack([v, extra]), t


def _rhino_mesh(v, t):
    v, t = _split_flat(v, t)
    mesh = rg.Mesh()
    mesh.Vertices.AddVertices([rg.Point3f(x, y, z) for x, y, z in v.tolist()])
    mesh.Faces.AddFaces([rg.MeshFace(a, b, c) for a, b, c in t.tolist()])
    # manifold3d can leave a few zero-area slivers where cuts are tangent;
    # Rhino calls such a mesh invalid and Grasshopper would not preview it.
    mesh.Faces.CullDegenerateFaces()
    mesh.Normals.ComputeNormals()
    # split shading at sharp edges (stroke rims), keep it smooth inside a hollow
    mesh.Unweld(math.radians(20.0), True)
    mesh.Compact()
    return mesh


def clay_mesh(clay, region=None):
    """
    Clay -> Rhino mesh. region: optional Rhino BoundingBox to show only a
    piece of the wall (much lighter for close-up views).
    """
    solid = clay.solid
    if region is not None:
        bb = region
        solid = solid ^ _box([bb.Min.X, bb.Min.Y, bb.Min.Z], [bb.Max.X, bb.Max.Y, bb.Max.Z])
    v, t = Clay(solid).arrays()
    return _rhino_mesh(v, t)


def placed_meshes(details, places):
    """Rhino meshes of the detailed holes, moved into their places."""
    base = {k: clay_mesh(c) for k, c in details.items()}
    out = []
    for kind, x, y in places:
        m = base[kind].DuplicateMesh()
        m.Translate(rg.Vector3d(x, y, 0.0))
        out.append(m)
    return out


def bake_blocks(wall_mesh, details, places, layer="CDF10 clay relief"):
    """
    Bake the full wall into the Rhino document: the pitted wall as a mesh, and
    one BLOCK per hole kind placed in every hole (block instances share the
    geometry, so ~1000 detailed holes stay manageable). Replaces whatever is
    on `layer`.
    """
    import Rhino
    import scriptcontext as sc
    doc = Rhino.RhinoDoc.ActiveDoc
    idx = doc.Layers.FindByFullPath(layer, -1)
    if idx < 0:
        idx = doc.Layers.Add(layer, Rhino.Display.Color4f(0.77, 0.52, 0.38, 1).AsSystemColor())
    for obj in list(doc.Objects.FindByLayer(doc.Layers[idx]) or []):
        doc.Objects.Delete(obj, True)
    attr = Rhino.DocObjects.ObjectAttributes()
    attr.LayerIndex = idx
    doc.Objects.AddMesh(wall_mesh, attr)
    for kind, clay in details.items():
        name = "CDF10 hole " + kind
        old = doc.InstanceDefinitions.Find(name)
        geo = [clay_mesh(clay)]
        if old is None:
            k = doc.InstanceDefinitions.Add(name, "", Rhino.Geometry.Point3d.Origin, geo, [attr])
        else:
            k = old.Index
            doc.InstanceDefinitions.ModifyGeometry(k, geo, [attr])
        for kd, x, y in places:
            if kd == kind:
                xf = Rhino.Geometry.Transform.Translation(x, y, 0.0)
                doc.Objects.AddInstanceObject(k, xf, attr)
    doc.Views.Redraw()
    return len(places)


def tool_meshes(tools):
    return [_rhino_mesh(*_oriented(t.points, t.triangles)) for t in tools]


def _oriented(v, t):
    return (v, t if _signed_volume(v, t) > 0 else t[:, ::-1])


def toolpaths(tools):
    return [rg.PolylineCurve([rg.Point3d(*p) for p in t.path.tolist()]) for t in tools]


def tcp_planes(tools, every=4):
    """TCP planes (origin on the toolpath, z = surface normal) for display."""
    planes = []
    for t in tools:
        T = np.gradient(t.path, axis=0)
        for i in range(0, len(t.path), max(int(every), 1)):
            o = rg.Point3d(*t.path[i])
            x = rg.Vector3d(*T[i])
            n = rg.Vector3d(*t.normals[i])
            y = rg.Vector3d.CrossProduct(n, x)
            planes.append(rg.Plane(o, x, y))
    return planes


def zoom_box(centre, length, level, height=200.0):
    """Region box for a close-up view around one hole (level 1: hole, 2: disc)."""
    r = length / 2.0 + 10.0 if level == 1 else 25.0
    c = centre
    return rg.BoundingBox(rg.Point3d(c[0] - r, c[1] - r, -height), rg.Point3d(c[0] + r, c[1] + r, 1.0))
