"""
Outer pattern: the "artificial", poured sand pattern around the vibration box.

Design brief (team text, all sizes relative to the box width W, measured
outward from the box edge):

  1. edge ridge      sand leaning against all four outer box walls,
                     repose triangle that runs out at ~0.06 W
  2. cone ring       (revised by the team) a closed ring of overlapping poured
                     cones around the box, close enough that neighbouring
                     cones meet in a straight valley line; fixed seed
  3. loop line       calligraphic loops (prolate cycloid) on a rounded
                     rectangle 0.31 W outside the box, corner radius 0.26 W,
                     ~26 loops of height ~0.21 W, only left/right + corners,
                     tapering towards the words
  4. words           "natural" (top, ~1.0 W wide) and "artificial" (bottom,
                     ~1.25 W wide), letter height ~0.3 W, single-line script;
                     i-dots and t/f crossbars are separate short pours
  5. line width      from mass conservation  w = 2 sqrt(Q / (rho v tan a)),
                     broad-nib rule  w = w_min + (w_max - w_min)|sin(theta - nib)|
                     with nib angle -40 deg, thin:thick ~ 1:4, smooth, widest in
                     the middle of each curve; drop height constant ~3 cm
  6. order           ridge -> cones -> loops -> words, all on ONE sand field,
                     so crossings add sand

Physics: the course SandField / SandLaw from material_processes_0, i.e. the
same block as sand_pile_at_points (mass conservation, landing disk from
stream width + bounce, avalanche relaxation to the drop-height dependent
repose angle, 40 pour portions per cone). The course file is NOT changed.
Scale: with the course landing spread (~13 mm radius at a 3 cm drop) the
narrowest physical ridge is ~27 mm wide, so the calligraphy needs a design
box of roughly W >= 450 mm; the line widths are then 0.032-0.08 W (contrast
1:2.5, the thin end limited by the landing spread). Default W = 450 mm.

Two numerical (not physical) differences, both switchable:
  * round_cones: the avalanche check also looks at the 8 "knight move"
    neighbours, so cones become round instead of octagonal;
  * each pour relaxes only a window around the outlet that is larger than
    the pile (tested: same heights as the full course field within 0.01 mm).
The varying speed along a curve is done as the brief proposes: the curve is
cut into short pieces, each poured with its own speed. Each pour only
relaxes a local window around the outlet (same rules, much faster).

Part 1 (geometry + pouring) works in metres without Rhino; Part 2 converts
to and from Rhino model units.
"""

import math

import numpy as np

from . import material_processes_0 as mp

try:
    import Rhino.Geometry as rg
    import scriptcontext as sc

    HAS_RHINO = True
except ImportError:
    HAS_RHINO = False


# ============================================================================
# PART 1  GEOMETRY (metres, plain numpy)
# ============================================================================


def _resample(pts, spacing):
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(cum[-1] / spacing), 1)
    s = np.linspace(0.0, cum[-1], n + 1)
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def _chaikin(pts, iterations=2):
    """Corner cutting: smooth polyline, keeps end points."""
    p = np.asarray(pts, float)
    for _ in range(iterations):
        if len(p) < 3:
            return p
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        mid = np.empty((2 * len(q), 2))
        mid[0::2], mid[1::2] = q, r
        p = np.vstack([p[:1], mid, p[-1:]])
    return p


def rounded_rectangle(half_x, half_y, radius, spacing):
    """
    Closed base curve B(s), counter-clockwise, starting at (half_x, 0).
    Returns points, unit tangents T and outward normals N (all (n, 2)).
    """
    r = min(radius, half_x, half_y)
    sx, sy = half_x - r, half_y - r
    pieces = []  # (kind, data)
    # right side up, TR corner, top side left, TL, left down, BL, bottom right, BR
    pieces.append(("line", (half_x, 0.0), (half_x, sy)))
    pieces.append(("arc", (sx, sy), 0.0))
    pieces.append(("line", (sx, half_y), (-sx, half_y)))
    pieces.append(("arc", (-sx, sy), 0.5 * math.pi))
    pieces.append(("line", (-half_x, sy), (-half_x, -sy)))
    pieces.append(("arc", (-sx, -sy), math.pi))
    pieces.append(("line", (-sx, -half_y), (sx, -half_y)))
    pieces.append(("arc", (sx, -sy), 1.5 * math.pi))
    pieces.append(("line", (half_x, -sy), (half_x, 0.0)))
    P, T = [], []
    for kind, a, b in pieces:
        if kind == "line":
            a, b = np.array(a), np.array(b)
            L = np.linalg.norm(b - a)
            n = max(int(L / spacing), 1)
            t = np.linspace(0.0, 1.0, n, endpoint=False)
            P.extend(a + np.outer(t, b - a))
            T.extend([(b - a) / max(L, 1e-12)] * n)
        else:
            c, start = np.array(a), b
            n = max(int(0.5 * math.pi * r / spacing), 1)
            ang = start + np.linspace(0.0, 0.5 * math.pi, n, endpoint=False)
            P.extend(c + r * np.column_stack([np.cos(ang), np.sin(ang)]))
            T.extend(np.column_stack([-np.sin(ang), np.cos(ang)]))
    P, T = np.array(P), np.array(T)
    N = np.column_stack([T[:, 1], -T[:, 0]])  # CCW curve -> right-hand normal points out
    return P, T, N


def edge_ridge_paths(W, H, offset):
    """Four straight pour lines parallel to the box walls, `offset` outside."""
    hx, hy = 0.5 * W + offset, 0.5 * H + offset
    return [
        np.array([[-hx + offset, hy], [hx - offset, hy]]),     # top
        np.array([[hx, hy - offset], [hx, -hy + offset]]),     # right
        np.array([[hx - offset, -hy], [-hx + offset, -hy]]),   # bottom
        np.array([[-hx, -hy + offset], [-hx, hy - offset]]),   # left
    ]


def cone_band(W, H, rng, band=(0.10, 0.18), spacing=(0.055, 0.09),
              radius=(0.02, 0.045), corner_distance=0.15, corner_radius=0.055):
    """
    Cone centres and radii (metres). Irregular spacing along each side,
    random distance inside the band, one larger cone at every corner.
    """
    pts, radii = [], []
    margin = band[1] * W  # keep side cones clear of the corner cones
    for side in range(4):
        horizontal = side in (0, 2)
        length = W if horizontal else H
        t = -0.5 * length + margin * 0.6
        while True:
            t += rng.uniform(*spacing) * W
            if t > 0.5 * length - margin * 0.6:
                break
            d = rng.uniform(*band) * W
            tj = t + rng.uniform(-0.15, 0.15) * spacing[0] * W
            if side == 0:
                p = (tj, 0.5 * H + d)
            elif side == 2:
                p = (tj, -0.5 * H - d)
            elif side == 1:
                p = (0.5 * W + d, tj)
            else:
                p = (-0.5 * W - d, tj)
            pts.append(p)
            radii.append(rng.uniform(*radius) * W)
    k = corner_distance * W / math.sqrt(2.0)
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        pts.append((sx * (0.5 * W + k), sy * (0.5 * H + k)))
        radii.append(corner_radius * W * rng.uniform(0.95, 1.05))
    return np.array(pts), np.array(radii)


def cone_ring(W, H, rng, radius=0.13, spacing=0.16, distance=None, size_jitter=0.12,
              pos_jitter=0.12):
    """
    A closed ring of overlapping cones around the box (metres).
    Centres lie on a rounded rectangle `distance` outside the box edge,
    `spacing` W apart (centre to centre < 2 radius, so neighbouring cones
    overlap and meet in a straight valley line). Random size and position
    jitter with a fixed seed.
    """
    r_mean = radius * W
    d = distance * W if distance is not None else 0.06 * W + 0.6 * r_mean
    B, T, N = rounded_rectangle(0.5 * W + d, 0.5 * H + d, d, 0.0005)
    seg = np.linalg.norm(np.diff(np.vstack([B, B[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg[:-1])])
    perimeter = float(seg.sum())
    n = max(int(round(perimeter / (spacing * W))), 3)
    s0 = rng.uniform(0.0, perimeter / n)
    pts, radii = [], []
    for k in range(n):
        sk = (s0 + k * perimeter / n + rng.uniform(-pos_jitter, pos_jitter) * spacing * W) % perimeter
        i = int(np.searchsorted(cum, sk, side="right") - 1)
        out = rng.uniform(-pos_jitter, pos_jitter) * spacing * W
        pts.append(B[i] + N[i] * out)
        radii.append(r_mean * (1.0 + rng.uniform(-size_jitter, size_jitter)))
    return np.array(pts), np.array(radii)


def loop_line(W, H, offset=0.31, corner=0.26, loop_height=0.21, loops=26,
              gap_half_widths=(0.5, 0.625), gap_margin=0.05, spacing=None):
    """
    Prolate cycloid along the rounded rectangle:
        X(s) = B(s) + T (-b sin phi) + N_out b (1 + cos phi),  phi = s / a
    b = loop_height / 2, a = perimeter / (2 pi loops).
    Cut out at the top / bottom for the words; each returned piece carries a
    taper weight (0..1) that ramps over one loop length towards the cuts.
    Returns list of (points (n,2), taper (n,)).
    """
    hx, hy = 0.5 * W + offset * W, 0.5 * H + offset * W
    ds = spacing or 0.002 * W
    B, T, N = rounded_rectangle(hx, hy, corner * W, ds * 0.5)
    seg = np.linalg.norm(np.diff(np.vstack([B, B[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg[:-1])])
    perimeter = float(seg.sum())
    b = 0.5 * loop_height * W
    a = perimeter / (2.0 * math.pi * loops)
    phi = s / a
    X = B + T * (-b * np.sin(phi))[:, None] + N * (b * (1.0 + np.cos(phi)))[:, None]
    # gaps: base points on the top / bottom side within the word width
    top_half = gap_half_widths[0] * W + gap_margin * W
    bot_half = gap_half_widths[1] * W + gap_margin * W
    in_gap = ((B[:, 1] > 0) & (np.abs(B[:, 0]) < top_half) & (B[:, 1] > 0.5 * H)) | \
             ((B[:, 1] < 0) & (np.abs(B[:, 0]) < bot_half) & (B[:, 1] < -0.5 * H))
    # rotate so that index 0 is inside a gap -> runs between gaps are contiguous
    start = int(np.argmax(in_gap))
    order = np.roll(np.arange(len(B)), -start)
    X, in_gap, s_roll = X[order], in_gap[order], np.roll(s, -start)
    pieces, cur = [], []
    for i in range(len(X)):
        if in_gap[i]:
            if cur:
                pieces.append(np.array(cur))
                cur = []
        else:
            cur.append(i)
    if cur:
        pieces.append(np.array(cur))
    loop_len = 2.0 * math.pi * a
    out = []
    for idx in pieces:
        pts = X[idx]
        d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        # taper in base-curve length (one loop length) from both cut ends
        sb = np.arange(len(idx)) * ds * 0.5
        ramp = np.clip(np.minimum(sb, sb[-1] - sb) / loop_len, 0.0, 1.0)
        taper = 0.5 - 0.5 * np.cos(math.pi * ramp)  # smooth 0 -> 1
        out.append((pts, taper))
    return out


# ---------------------------------------------------------------------------
# words (single-line script font: Hershey "scripts", public domain)
# ---------------------------------------------------------------------------

_FONT_BASELINE = 37.0   # in normalize_rendering(100) units, measured
_FONT_ASCENDER = 100.0


def word_strokes(text):
    """
    Raw strokes of a word in the Hershey 'scripts' font.
    Returns (main_strokes, extra_strokes): main = letter bodies in writing
    order, extra = i-dots and t/f crossbars (short separate pours).
    """
    from HersheyFonts import HersheyFonts
    f = HersheyFonts()
    f.load_default_font("scripts")
    f.normalize_rendering(100)
    main, extra = [], []
    for st in f.strokes_for_text(text):
        p = np.array(st, float)
        size = np.ptp(p, axis=0)
        straight_bar = len(p) == 2 and size[1] < 1.0          # t crossbar
        dot = size.max() < 4.0                                  # i dot
        (extra if (straight_bar or dot) else main).append(p)
    # f in this font has no separate crossbar -> add one at x-height
    if "f" in text:
        for p in main:
            if p[:, 1].min() < _FONT_BASELINE - 10 and np.ptp(p[:, 1]) > 80:  # the f stem
                y = 62.0
                row = p[np.argmin(np.abs(p[:, 1] - y))]
                extra.append(np.array([[row[0] - 9.0, y], [row[0] + 9.0, y]]))
    return main, extra


def word_curves(text, center_x, baseline_y, height, width, upward=True, spacing=None):
    """
    Word as ONE connected pour curve (+ separate dots / bars), metres.
    height = baseline -> ascender height; width = total word width.
    upward=False puts the ascenders towards -y (word below the box, still
    readable: only shifted, not mirrored).
    """
    main, extra = word_strokes(text)
    allp = np.vstack(main + extra)
    sy = height / (_FONT_ASCENDER - _FONT_BASELINE)
    sx = width / max(np.ptp(allp[:, 0]), 1e-9)
    x0 = allp[:, 0].min()

    def tf(p):
        q = np.empty_like(p)
        q[:, 0] = center_x + (p[:, 0] - x0) * sx - 0.5 * width
        q[:, 1] = baseline_y + (p[:, 1] - _FONT_BASELINE) * sy
        return q

    if not upward:  # place the word below: its ascender line on baseline_y
        shift = -height
    else:
        shift = 0.0
    # one continuous curve: letter bodies joined end -> start
    body = [tf(main[0])]
    for p in main[1:]:
        body.append(tf(p))
    joined = np.vstack(body)
    joined[:, 1] += shift
    ds = spacing or height / 60.0
    joined = _chaikin(_resample(joined, ds), 2)
    dots = []
    for p in extra:
        q = tf(p)
        q[:, 1] += shift
        if np.ptp(q, axis=0).max() < 0.12 * height:   # i-dot -> one small cone
            q = q.mean(axis=0, keepdims=True)
        dots.append(q)
    return joined, dots


# ============================================================================
# PART 1  POURING (metres)
# ============================================================================


_DIRS_16 = mp.SandField._DIRS + [(2, 1), (1, 2), (-1, 2), (-2, 1),
                                 (-2, -1), (-1, -2), (1, -2), (2, -1)]


class _Window(mp.SandField):
    """A SandField that is a VIEW into a part of a larger field."""

    def __init__(self, parent, i0, i1, j0, j1):  # noqa: no super().__init__
        self._DIRS = parent._DIRS
        self.law = parent.law
        self.cell = parent.cell
        self.x0 = parent.x0 + i0 * parent.cell
        self.y0 = parent.y0 + j0 * parent.cell
        self.nx, self.ny = i1 - i0, j1 - j0
        self.base = parent.base[i0:i1, j0:j1]
        self.sand = parent.sand[i0:i1, j0:j1]
        self.gx = parent.gx[i0:i1, j0:j1]
        self.gy = parent.gy[i0:i1, j0:j1]
        self.blocked = parent.blocked[i0:i1, j0:j1]

    def relax(self, angle_deg, max_iterations=5000, tolerance=None):
        """
        Course avalanche rule (SandField.relax), with one difference: the
        convergence check ignores cells without sand. The box is a fixed
        'cliff' of base height that can never relax, so the course check
        would otherwise never finish next to the box.
        """
        tan_a = math.tan(math.radians(angle_deg))
        tol = 1e-3 * self.cell if tolerance is None else tolerance
        for it in range(max_iterations):
            surf = self.base + self.sand
            excesses = []
            total_excess = np.zeros_like(surf)
            max_excess = np.zeros_like(surf)
            for dx, dy in self._DIRS:
                dist = self.cell * math.hypot(dx, dy)
                neighbour = np.full_like(surf, np.inf)
                xs, ys, xd, yd = self._slices(dx, dy)
                neighbour[xd, yd] = surf[xs, ys]
                excess = np.maximum(surf - neighbour - tan_a * dist, 0.0)
                excesses.append(excess)
                total_excess += excess
                max_excess = np.maximum(max_excess, excess)
            movable = self.sand > 1e-12
            if not movable.any() or float(max_excess[movable].max()) < tol:
                return it
            share = np.where(total_excess > 0.0, 0.5 * max_excess / np.maximum(total_excess, 1e-30), 0.0)
            outflow = share * total_excess
            limit = np.where(outflow > self.sand, self.sand / np.maximum(outflow, 1e-30), 1.0)
            share *= limit
            for (dx, dy), excess in zip(self._DIRS, excesses):
                move = excess * share
                xs, ys, xd, yd = self._slices(dx, dy)
                self.sand -= move
                self.sand[xs, ys] += move[xd, yd]
        return max_iterations

    def deposit(self, x, y, volume, radius):
        """Course deposit rule, but nothing lands on the box (blocked cells)."""
        radius = max(radius, 0.5 * self.cell)
        d2 = (self.gx - x) ** 2 + (self.gy - y) ** 2
        weight = np.clip(1.0 - d2 / (radius * radius), 0.0, None)
        weight[self.blocked] = 0.0
        total = weight.sum()
        if total <= 0.0:
            return
        self.sand += weight / total * volume / (self.cell * self.cell)


class PatternField(mp.SandField):
    """Course SandField + a blocked region (the box) + local pouring."""

    def __init__(self, xmin, ymin, xmax, ymax, cell, law, box_w, box_h, wall_height,
                 directions=16):
        super().__init__(xmin, ymin, xmax, ymax, cell, law=law)
        # course SandField compares each cell with its 8 neighbours, which
        # makes every cone an octagon; 16 directions (adding the knight
        # moves) give round cones. The rule itself (slope <= tan(repose)
        # between two cells, distance-weighted) is unchanged.
        self._DIRS = _DIRS_16 if directions == 16 else mp.SandField._DIRS
        self.blocked = (np.abs(self.gx) <= 0.5 * box_w) & (np.abs(self.gy) <= 0.5 * box_h)
        self.base[self.blocked] = wall_height  # the box acts as a wall block
        self.pours = 0

    def window(self, x, y, half):
        i0 = max(int((x - half - self.x0) / self.cell), 0)
        i1 = min(int((x + half - self.x0) / self.cell) + 2, self.nx)
        j0 = max(int((y - half - self.y0) / self.cell), 0)
        j1 = min(int((y + half - self.y0) / self.cell) + 2, self.ny)
        return _Window(self, i0, i1, j0, j1)

    def local_pour(self, x, y, mass, drop_height, outlet_diameter, flow_rate,
                   chunks=2, reach=None):
        """Course SandField.pour (outlet height fixed above the ground), local."""
        law = self.law
        landing = law.landing_radius(drop_height, outlet_diameter)
        half = reach or (landing + 0.012 + 4 * self.cell)
        win = self.window(x, y, half)
        outlet_z = float(self.base[min(max(int(round((x - self.x0) / self.cell)), 0), self.nx - 1),
                                   min(max(int(round((y - self.y0) / self.cell)), 0), self.ny - 1)]) + drop_height
        win.pour(x, y, mass, outlet_height=outlet_z, drop_height=drop_height,
                 outlet_diameter=outlet_diameter, flow_rate=flow_rate, chunks=chunks)
        self.pours += 1

    def pour_path(self, pts, mass_per_metre, drop_height, outlet_diameter, flow_rate,
                  spacing):
        """Outlet moves along pts; mass_per_metre may vary per point (array)."""
        pts = np.asarray(pts, float)
        if len(pts) == 1:
            m = float(np.atleast_1d(mass_per_metre)[0]) * spacing
            self.local_pour(pts[0, 0], pts[0, 1], m, drop_height, outlet_diameter, flow_rate)
            return
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(int(cum[-1] / spacing), 1)
        s = np.linspace(0.0, cum[-1], n + 1)
        xs, ys = np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])
        mpm = np.interp(s, cum, np.broadcast_to(mass_per_metre, cum.shape).astype(float))
        step = cum[-1] / n
        for k in range(len(s)):
            w = 0.5 if k in (0, n) else 1.0
            self.local_pour(xs[k], ys[k], mpm[k] * step * w, drop_height,
                            outlet_diameter, flow_rate)


def nib_width(pts, w_min, w_max, nib_deg=-40.0, taper=None, end_taper=0.12, emphasis=0.0):
    """
    Broad-nib width along a polyline (smooth, widest in the middle of a curve).
    w = w_min + (w_max - w_min) |sin(theta - nib)|, theta = stroke direction.
    """
    p = np.asarray(pts, float)
    if len(p) < 2:
        return np.full(len(p), w_max)
    d = np.gradient(p, axis=0)
    theta = np.arctan2(d[:, 1], d[:, 0])
    w = w_min + (w_max - w_min) * np.abs(np.sin(theta - math.radians(nib_deg)))
    # smooth the direction-driven width (no jumps)
    k = 5
    w = np.convolve(np.pad(w, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "same")[k:-k]
    # thin at both ends of the curve -> widest part in the middle
    L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if L[-1] > 0 and end_taper > 0:
        r = np.clip(np.minimum(L, L[-1] - L) / (end_taper * L[-1]), 0.0, 1.0)
        env = 0.5 - 0.5 * np.cos(math.pi * r)
        w = w_min + (w - w_min) * env
    if taper is not None:
        w = w_min * 0.6 + (w - w_min * 0.6) * np.asarray(taper)
    if emphasis:
        # top and left a bit thicker (slower), bottom and right thinner
        cx = np.clip(-p[:, 0] / max(np.abs(p[:, 0]).max(), 1e-9), -1, 1)
        cy = np.clip(p[:, 1] / max(np.abs(p[:, 1]).max(), 1e-9), -1, 1)
        w = w * (1.0 + 0.5 * emphasis * (cx + cy))
    return w


def mass_per_metre_for_width(w, law, drop_height, flow_rate):
    """
    Invert w = 2 sqrt(Q / (rho v tan a)):  m' = Q / v = rho w^2 tan(a) / 4.
    (Triangular ridge cross-section at the repose angle.)
    """
    tan_a = math.tan(math.radians(law.angle(drop_height, flow_rate)))
    return law.bulk_density * np.asarray(w) ** 2 * tan_a / 4.0


def build_outer_pattern(W, H, wall_height=0.06, drop_height=0.03, outlet_diameter=0.003,
                        cell=None, seed=7, line_width=0.08, contrast=2.5,
                        nib_angle=-40.0, emphasis=0.15, ridge_run_out=0.06,
                        words=("natural", "artificial"), word_curve_override=None,
                        bounce_factor=1.0, cone_radius=0.13, cone_spacing=0.16,
                        directions=16, cone_chunks=40, progress=None):
    """
    Pour the whole outer pattern on one PatternField (metres).
    Returns (field, paths, info) where paths is a list of dicts
    {"name", "pts", "speed"} for display.

    bounce_factor: SandLaw calibration of the landing spread (course default
    1.0). At a 3 cm drop the course bounce term spreads every pour over a
    ~13 mm radius, wider than the thin lines of the brief; 0 = stream width
    only, which is the assumption behind the width rule w = 2 sqrt(Q/(rho v tan a)).
    """
    law = mp.SandLaw(bounce_factor=float(bounce_factor))
    q = law.flow_rate(outlet_diameter)
    rho = law.bulk_density
    tan_a = math.tan(math.radians(law.angle(drop_height, q)))
    # course block default (outlet/3, at least 2 mm), coarser for big designs
    cell = cell or max(outlet_diameter / 3.0, 0.002, W / 110.0)
    landing = law.landing_radius(drop_height, outlet_diameter)
    ext_x = 0.5 * W + 0.62 * W + landing + 0.02
    ext_y = 0.5 * H + 0.31 * W + 0.3 * W * 1.6 + landing + 0.02
    field = PatternField(-ext_x, -ext_y, ext_x, ext_y, cell, law, W, H, wall_height,
                         directions=directions)
    spacing = max(2.0 * cell, 0.5 * outlet_diameter)   # course pour_along_path spacing
    rng = np.random.default_rng(seed)
    paths, notes = [], []

    def speed_from_mpm(mpm):
        return q / np.maximum(mpm, 1e-12)

    # 1. edge ridge: repose triangle against the wall, running out at ridge_run_out W
    run = ridge_run_out * W
    ridge_mpm = rho * 0.5 * run * run * tan_a
    for p in edge_ridge_paths(W, H, offset=0.01 * W):
        field.pour_path(p, ridge_mpm, drop_height, outlet_diameter, q, spacing)
        paths.append({"name": "edge ridge", "pts": p, "speed": speed_from_mpm(ridge_mpm)})
    notes.append("edge ridge {:.3g} kg/m -> outlet speed {:.3g} m/s".format(
        ridge_mpm, float(speed_from_mpm(ridge_mpm))))
    if progress:
        progress("edge ridge done")

    # 2. ring of overlapping cones (course pile rule, 40 portions per cone)
    centres, radii = cone_ring(W, H, rng, radius=cone_radius, spacing=cone_spacing)
    for (x, y), r in zip(centres, radii):
        mass = rho * math.pi * r ** 3 * tan_a / 3.0
        field.local_pour(x, y, mass, drop_height, outlet_diameter, q, chunks=cone_chunks,
                         reach=1.6 * r + landing + 4 * cell)
    paths.append({"name": "cones", "pts": centres, "speed": None})
    notes.append("{} cones, radius {:.0f}-{:.0f} mm, {:.0f} mm apart".format(
        len(centres), radii.min() * 1e3, radii.max() * 1e3, cone_spacing * W * 1e3))
    if progress:
        progress("cones done")

    # 3. loop line, 5. width rule
    w_max = line_width * W
    w_min = w_max / contrast
    for pts, taper in loop_line(W, H, spacing=spacing):
        w = nib_width(pts, w_min, w_max, nib_angle, taper=taper, end_taper=0.0, emphasis=emphasis)
        mpm = mass_per_metre_for_width(w, law, drop_height, q)
        field.pour_path(pts, mpm, drop_height, outlet_diameter, q, spacing)
        paths.append({"name": "loop line", "pts": pts, "speed": speed_from_mpm(mpm), "width": w})
    if progress:
        progress("loop line done")

    # 4. words
    y_top = 0.5 * H + 0.31 * W
    y_bot = -(0.5 * H + 0.31 * W)
    specs = [(words[0], 0.0, y_top, 0.3 * W, 1.0 * W, True),
             (words[1], 0.0, y_bot, 0.3 * W, 1.25 * W, False)]
    for k, (text, cx, by, hgt, wid, up) in enumerate(specs):
        if word_curve_override and word_curve_override[k] is not None:
            body, dots = word_curve_override[k]
        else:
            body, dots = word_curves(text, cx, by, hgt, wid, upward=up, spacing=spacing)
        w = nib_width(body, w_min, w_max, nib_angle, end_taper=0.04, emphasis=emphasis)
        mpm = mass_per_metre_for_width(w, law, drop_height, q)
        field.pour_path(body, mpm, drop_height, outlet_diameter, q, spacing)
        paths.append({"name": text, "pts": body, "speed": speed_from_mpm(mpm), "width": w})
        for d in dots:
            wd = nib_width(d, w_min, w_max, nib_angle, end_taper=0.25) if len(d) > 1 else np.array([0.8 * w_max])
            mpm_d = mass_per_metre_for_width(wd, law, drop_height, q)
            if len(d) == 1:
                mass = rho * math.pi * (0.5 * wd[0]) ** 3 * tan_a / 3.0
                field.local_pour(d[0, 0], d[0, 1], mass, drop_height, outlet_diameter, q, chunks=6)
            else:
                field.pour_path(d, mpm_d, drop_height, outlet_diameter, q, spacing)
            paths.append({"name": text + " dot/bar", "pts": d, "speed": None})
        if progress:
            progress(text + " done")

    v = np.concatenate([p["speed"] for p in paths if isinstance(p.get("speed"), np.ndarray)])
    info = ("Outer pattern W={:.0f} H={:.0f} mm | Q={:.3g} g/s, drop {:.0f} mm, landing radius {:.1f} mm "
            "(bounce factor {:g}), "
            "repose {:.1f} deg | line width {:.1f}-{:.1f} mm -> speed {:.3g}-{:.3g} mm/s | "
            "sand {:.3g} kg, {} pours | {}").format(
        W * 1e3, H * 1e3, q * 1e3, drop_height * 1e3, landing * 1e3, law.bounce_factor,
        law.angle(drop_height, q), w_min * 1e3, w_max * 1e3,
        float(v.min()) * 1e3, float(v.max()) * 1e3,
        field.sand_volume() * rho, field.pours, "; ".join(notes))
    return field, paths, info


# ============================================================================
# PART 2  RHINO / GRASSHOPPER
# ============================================================================


def field_to_floor_mesh(field, s):
    """
    The whole sand floor as one mesh: flat ground where there is no sand,
    the poured mounds where there is, continuing under the box.
    (The course field_to_mesh only keeps cells with sand, which leaves a
    jagged stair-step edge around every mound.)
    """
    surf = field.surface
    mesh = rg.Mesh()
    for i in range(field.nx):
        for j in range(field.ny):
            mesh.Vertices.Add(float(field.gx[i, j]) * s, float(field.gy[i, j]) * s,
                              float(surf[i, j]) * s if not field.blocked[i, j] else 0.0)
    # the floor also runs under the box (at ground level), so the box sits
    # on it and there is no stair-step opening along the box walls
    for i in range(field.nx - 1):
        for j in range(field.ny - 1):
            k = i * field.ny + j
            mesh.Faces.AddFace(k, k + field.ny, k + field.ny + 1, k + 1)
    mesh.Compact()
    mesh.Normals.ComputeNormals()
    return mesh


def _curve_to_xy(curve, s, spacing_model):
    n = max(int(curve.GetLength() / max(spacing_model, 1e-9)), 1)
    return np.array([(curve.PointAt(t).X / s, curve.PointAt(t).Y / s)
                     for t in curve.DivideByCount(n, True)])


def gh_outer_pattern(run, box_length=450.0, box_width=None, box_height=60.0,
                     drop_height=30.0, outlet_diameter=3.0, cell=None, seed=7,
                     line_width=0.08, contrast=2.5, nib_angle=-40.0, emphasis=0.15,
                     natural_curves=None, artificial_curves=None, bounce_factor=1.0,
                     cone_radius=0.13, cone_spacing=0.16, round_cones=True,
                     full_floor=True, key="cdf_outer_pattern"):
    """
    Grasshopper driver. Computes only when `run` is True and an input changed;
    otherwise returns the cached result (so it never recomputes by accident).

    Lengths in model units. natural_curves / artificial_curves: optional
    hand-drawn single-line curves (first = word body, rest = dots / bars)
    that replace the built-in script font.
    Returns (sand_mesh, pour_curves, info).
    """
    mp._require_rhino()
    s = mp.model_scale()
    W = float(box_length or 450.0) / s
    H = float(box_width or box_length or 450.0) / s
    override = [None, None]
    for k, crvs in enumerate((natural_curves, artificial_curves)):
        crvs = [c for c in mp._as_list(crvs) if c is not None]
        if crvs:
            sp = 0.5 * outlet_diameter
            override[k] = (_curve_to_xy(crvs[0], s, sp), [_curve_to_xy(c, s, sp) for c in crvs[1:]])
    params = (W, H, box_height, drop_height, outlet_diameter, cell, seed, line_width,
              contrast, nib_angle, emphasis, s, bounce_factor, cone_radius, cone_spacing,
              bool(round_cones),
              tuple(id(c) for c in mp._as_list(natural_curves) + mp._as_list(artificial_curves)))
    cache = sc.sticky.get(key)
    if cache is not None and (cache["params"] == params or not run):
        floor_key = "floor" if full_floor else "sand_only"
        if floor_key not in cache and cache.get("field") is not None:
            f = cache["field"]
            cache[floor_key] = (field_to_floor_mesh(f, s) if full_floor
                                else mp.field_to_mesh(f, s, sand_only=True))
        mesh = cache.get(floor_key, cache.get("mesh"))
        note = "" if cache["params"] == params else " (inputs changed: set run to recompute)"
        return mesh, cache["curves"], cache["info"] + note
    if not run:
        return None, None, "Set run to True to pour the outer pattern (takes a while)."
    field, paths, info = build_outer_pattern(
        W, H, wall_height=float(box_height) / s, drop_height=float(drop_height) / s,
        outlet_diameter=float(outlet_diameter) / s,
        cell=(float(cell) / s) if cell else None, seed=int(seed),
        line_width=float(line_width), contrast=float(contrast),
        nib_angle=float(nib_angle), emphasis=float(emphasis),
        word_curve_override=override,
        bounce_factor=1.0 if bounce_factor is None else float(bounce_factor),
        cone_radius=0.13 if cone_radius is None else float(cone_radius),
        cone_spacing=0.16 if cone_spacing is None else float(cone_spacing),
        directions=16 if (round_cones is None or round_cones) else 8)
    mesh = field_to_floor_mesh(field, s) if full_floor else mp.field_to_mesh(field, s, sand_only=True)
    curves = []
    for p in paths:
        pts = np.asarray(p["pts"])
        if p["name"] == "cones" or len(pts) < 2:
            continue
        curves.append(rg.PolylineCurve([rg.Point3d(float(x) * s, float(y) * s, 0.0) for x, y in pts]))
    sc.sticky[key] = {"params": params, "mesh": mesh, "curves": curves, "info": info,
                      "field": field, ("floor" if full_floor else "sand_only"): mesh}
    return mesh, curves, info
