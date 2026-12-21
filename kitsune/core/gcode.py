"""
G-code generation for GRBL laser mode ($32=1).

Pure Python + numpy; no Qt. The GUI flattens its scene into `LayerJob`s
(polylines in canvas millimetres, Y pointing *down* / toward the front, plus
pre-rendered grayscale rasters) and this module turns them into G-code.

Modes (per layer):
  line  - trace vectors: kerf compensation, tabs/bridges, inner shapes first,
          nearest-neighbour ordering
  fill  - scanline fill (even-odd), any angle, optional cross-hatch, fill all
          together or shape-by-shape, bidirectional with overscan
  image - raster engrave: threshold / ordered / Floyd–Steinberg / Jarvis /
          Stucki / Atkinson / Sierra / grayscale

Output can be streamed straight to a file (`generate_to_file`) so very large
rasters never sit in memory as one big list.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Callable, Iterable, Optional

import numpy as np

from . import geometry as geo


# ---------------------------------------------------------------- settings
@dataclass
class CutSettings:
    name: str = "C00"
    color: str = "#000000"
    mode: str = "line"            # line | fill | image
    speed: float = 1000.0         # mm/min
    power: float = 50.0           # % of S max
    min_power: float = 0.0        # % (grayscale images)
    passes: int = 1
    interval: float = 0.1         # mm between scan lines (fill/image)
    overscan: float = 2.5         # mm extra travel at scanline ends
    bidirectional: bool = True
    fill_angle: float = 0.0       # degrees (fill mode)
    crosshatch: bool = False      # second fill pass at +90°
    fill_individually: bool = False
    kerf: float = 0.0             # mm (line mode) – grows outlines, shrinks holes by kerf/2
    tabs: int = 0                 # bridges per closed shape (line mode)
    tab_width: float = 0.5        # mm
    tabs_outer_only: bool = True
    dither: str = "floyd"         # threshold | ordered | floyd | jarvis | stucki | atkinson | sierra | grayscale
    invert: bool = False          # images: engrave light areas instead of dark
    gamma: float = 1.0            # images
    constant_power: bool = False  # M3 instead of M4 (dynamic)
    air_assist: bool = False
    enabled: bool = True

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class MachineProfile:
    bed_w: float = 400.0
    bed_h: float = 400.0
    origin: str = "front-left"    # front-left | rear-left | front-right | rear-right
    s_max: float = 1000.0         # GRBL $30
    travel_speed: float = 6000.0  # mm/min, for estimates
    max_speed: float = 6000.0     # mm/min, from $110/$111 (informational / clamps material tests)
    return_to_origin: bool = True
    name: str = "Custom"
    laser_head: str = ""
    optical_watts: float = 0.0
    # rotary (replaces the Y axis)
    rotary_enabled: bool = False
    rotary_type: str = "roller"   # roller | chuck
    rotary_mm_per_rotation: float = 100.0   # Y travel (mm, as GRBL counts it) for one full rotation
    rotary_roller_diameter: float = 20.0    # roller type
    rotary_object_diameter: float = 80.0    # chuck type (and for preview of roller jobs)

    def to_machine(self, x: float, y: float) -> tuple[float, float]:
        """Canvas mm (origin top-left = rear-left, Y down) -> GRBL work coordinates."""
        mx = self.bed_w - x if "right" in self.origin else x
        my = self.bed_h - y if "front" in self.origin else y
        return mx, my

    def to_canvas(self, mx: float, my: float) -> tuple[float, float]:
        x = self.bed_w - mx if "right" in self.origin else mx
        y = self.bed_h - my if "front" in self.origin else my
        return x, y

    @property
    def rotary_y_scale(self) -> float:
        """GRBL Y mm to send per mm of surface travel on the object."""
        if not self.rotary_enabled:
            return 1.0
        if self.rotary_type == "chuck":
            circ = math.pi * max(self.rotary_object_diameter, 0.1)
        else:
            circ = math.pi * max(self.rotary_roller_diameter, 0.1)
        return self.rotary_mm_per_rotation / circ


@dataclass
class Raster:
    gray: np.ndarray       # uint8, 0 = black (burn), 255 = white
    x0: float              # canvas mm of the top-left corner
    y0: float
    pixel: float           # mm per pixel (== layer interval)


@dataclass
class LayerJob:
    settings: CutSettings
    polylines: list[np.ndarray] = field(default_factory=list)   # each (N,2) canvas mm
    rasters: list[Raster] = field(default_factory=list)


# ---------------------------------------------------------------- emitter
class _Emitter:
    """Writes compact G-code: drops words whose modal value has not changed.
    Applies origin flip, job offset and rotary Y scaling."""

    def __init__(self, profile: MachineProfile, offset=(0.0, 0.0), sink: Optional[Callable[[str], None]] = None,
                 y_pivot: float = 0.0):
        self.p = profile
        self.ox, self.oy = offset
        self.lines: list[str] = []
        self.sink = sink or self.lines.append
        self.count = 0
        self.x = self.y = None
        self.f = None
        self.s = None
        self.g = None
        self.ys = profile.rotary_y_scale
        self.y_pivot = y_pivot

    def raw(self, line: str):
        self.sink(line)
        self.count += 1

    def _xy(self, x, y):
        mx, my = self.p.to_machine(x, y)
        mx, my = mx + self.ox, my + self.oy
        if self.ys != 1.0:
            my = self.y_pivot + (my - self.y_pivot) * self.ys
        return round(mx, 3), round(my, 3)

    def rapid(self, x, y):
        mx, my = self._xy(x, y)
        if (mx, my) == (self.x, self.y):
            return
        words = ["G0"]
        if mx != self.x: words.append(f"X{mx:g}")
        if my != self.y: words.append(f"Y{my:g}")
        self.raw(" ".join(words))
        self.x, self.y, self.g = mx, my, 0

    def cut(self, x, y, s, f):
        mx, my = self._xy(x, y)
        s = int(round(s))
        if (mx, my) == (self.x, self.y):
            self.s_only(s)
            return
        words = [] if self.g == 1 else ["G1"]
        if mx != self.x: words.append(f"X{mx:g}")
        if my != self.y: words.append(f"Y{my:g}")
        if s != self.s: words.append(f"S{s}")
        if f != self.f: words.append(f"F{f:g}")
        self.raw(" ".join(words))
        self.x, self.y, self.s, self.f, self.g = mx, my, s, f, 1

    def s_only(self, s):
        if s != self.s:
            self.raw(f"S{s}")
            self.s = s


def _s(profile: MachineProfile, pct: float) -> float:
    return max(0.0, min(100.0, pct)) / 100.0 * profile.s_max


# ---------------------------------------------------------------- ordering
def order_paths(polys: list[np.ndarray], start=(0.0, 0.0), inner_first=True) -> list[np.ndarray]:
    """Inner shapes before the shapes that contain them, then nearest-neighbour within each depth.
    Open paths may be reversed; closed loops are rotated to start at the nearest vertex."""
    polys = [np.asarray(p, float) for p in polys if len(p) >= 2]
    if not polys:
        return []
    depth = geo.nesting(polys)[0] if inner_first else [0] * len(polys)
    out, cur = [], np.asarray(start, float)
    for d in sorted(set(depth), reverse=True):
        remaining = [p for p, dd in zip(polys, depth) if dd == d]
        while remaining:
            best_i, best_cost, best_variant = -1, math.inf, None
            for i, p in enumerate(remaining):
                if geo.is_closed(p):
                    dists = np.hypot(p[:-1, 0] - cur[0], p[:-1, 1] - cur[1])
                    k = int(np.argmin(dists))
                    if dists[k] < best_cost:
                        best_cost, best_i = dists[k], i
                        best_variant = np.vstack([p[k:-1], p[:k + 1]])
                else:
                    c0 = np.hypot(*(p[0] - cur))
                    c1 = np.hypot(*(p[-1] - cur))
                    if c0 < best_cost:
                        best_cost, best_i, best_variant = c0, i, p
                    if c1 < best_cost:
                        best_cost, best_i, best_variant = c1, i, p[::-1]
            out.append(best_variant)
            cur = best_variant[-1]
            remaining.pop(best_i)
    return out


def scanline_segments(polys: list[np.ndarray], interval: float):
    """Yield (y, [(xa, xb), ...]) for each scanline crossing the closed shapes (even-odd)."""
    closed = [geo.close(p) for p in polys if len(p) >= 3]
    if not closed:
        return
    edges = np.vstack([np.hstack([p[:-1], p[1:]]) for p in closed])   # x1 y1 x2 y2
    x1, y1, x2, y2 = edges.T
    ymin, ymax = edges[:, [1, 3]].min(), edges[:, [1, 3]].max()
    n = int(math.floor((ymax - ymin) / interval))
    for i in range(n + 1):
        y = ymin + (i + 0.5) * interval
        if y > ymax:
            break
        m = ((y1 <= y) & (y < y2)) | ((y2 <= y) & (y < y1))
        if not np.any(m):
            continue
        xs = x1[m] + (y - y1[m]) * (x2[m] - x1[m]) / (y2[m] - y1[m])
        xs.sort()
        segs = [(xs[k], xs[k + 1]) for k in range(0, len(xs) - 1, 2) if xs[k + 1] - xs[k] > 1e-6]
        if segs:
            yield y, segs


# ---------------------------------------------------------------- image processing
_BAYER8 = (np.array([
    [0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]]) + 0.5) / 64.0

# error-diffusion kernels: list of (dx, dy, weight); dx is mirrored on serpentine rows
_KERNELS = {
    "floyd": [(1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)],
    "jarvis": [(1, 0, 7), (2, 0, 5), (-2, 1, 3), (-1, 1, 5), (0, 1, 7), (1, 1, 5), (2, 1, 3),
               (-2, 2, 1), (-1, 2, 3), (0, 2, 5), (1, 2, 3), (2, 2, 1)],
    "stucki": [(1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2),
               (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1)],
    "atkinson": [(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)],
    "sierra": [(1, 0, 5), (2, 0, 3), (-2, 1, 2), (-1, 1, 4), (0, 1, 5), (1, 1, 4), (2, 1, 2),
               (-1, 2, 2), (0, 2, 3), (1, 2, 2)],
}
_KERNEL_DIV = {"floyd": 16, "jarvis": 48, "stucki": 42, "atkinson": 8, "sierra": 32}

DITHER_MODES = ["floyd", "jarvis", "stucki", "atkinson", "sierra", "ordered", "threshold", "grayscale"]


def _error_diffuse(burn: np.ndarray, kernel: str) -> np.ndarray:
    h, w = burn.shape
    taps = _KERNELS[kernel]
    div = float(_KERNEL_DIV[kernel])
    depth = max(dy for _, dy, _ in taps) + 1
    rows = [burn[y].astype(np.float64).tolist() for y in range(min(depth, h))]
    out = np.zeros((h, w), np.float32)
    for y in range(h):
        row = rows[0]
        serp = y % 2 == 1
        xs = range(w - 1, -1, -1) if serp else range(w)
        sign = -1 if serp else 1
        res = [0.0] * w
        for x in xs:
            old = row[x]
            new = 1.0 if old >= 0.5 else 0.0
            res[x] = new
            err = (old - new) / div
            if err == 0.0:
                continue
            for dx, dy, wt in taps:
                xx = x + dx * sign
                if 0 <= xx < w and dy < len(rows):
                    rows[dy][xx] += err * wt
        out[y] = res
        rows.pop(0)
        nxt = y + depth
        if nxt < h:
            rows.append(burn[nxt].astype(np.float64).tolist())
    return out


def prepare_raster(gray: np.ndarray, s: CutSettings) -> np.ndarray:
    """Returns burn intensity 0..1 per pixel (1 = full power) after gamma/invert/dither."""
    g = gray.astype(np.float32) / 255.0
    if s.gamma and abs(s.gamma - 1.0) > 1e-3:
        g = np.power(g, s.gamma)
    burn = g if s.invert else 1.0 - g
    if s.dither == "grayscale":
        return burn
    if s.dither == "threshold":
        return (burn >= 0.5).astype(np.float32)
    if s.dither == "ordered":
        h, w = burn.shape
        tile = np.tile(_BAYER8, (h // 8 + 1, w // 8 + 1))[:h, :w]
        return (burn > tile).astype(np.float32)
    return _error_diffuse(burn, s.dither if s.dither in _KERNELS else "floyd")


# ---------------------------------------------------------------- generation
def _line_paths(job: LayerJob, cursor):
    s = job.settings
    polys = [np.asarray(p, float) for p in job.polylines if len(p) >= 2]
    if s.kerf:
        polys = geo.kerf_compensate(polys, s.kerf)
    ordered = order_paths(polys, start=cursor)
    if s.tabs > 0:
        depth = geo.nesting(ordered)[0] if s.tabs_outer_only else [0] * len(ordered)
        out = []
        for p, d in zip(ordered, depth):
            if geo.is_closed(p) and (not s.tabs_outer_only or d == 0):
                out.extend(geo.add_tabs(p, s.tabs, s.tab_width))
            else:
                out.append(p)
        return out
    return ordered


def _emit_paths(em: _Emitter, paths, power, speed, cursor):
    for p in paths:
        em.rapid(*p[0])
        for pt in p[1:]:
            em.cut(pt[0], pt[1], power, speed)
        cursor = tuple(p[-1])
    return cursor


def _emit_scan(em: _Emitter, rows, s: CutSettings, cursor, angle: float = 0.0):
    """rows: iterable of (y, [(xa, xb, S), ...]) in a frame rotated by `angle` (degrees).
    Handles direction, overscan and long gaps (rapid across empty space)."""
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)

    def to_canvas(x, y):          # rotated frame -> canvas
        return x * ca - y * sa, x * sa + y * ca

    forward = True
    gap_rapid = max(10.0, 3 * s.overscan)
    for y, runs in rows:
        if not runs:
            continue
        if not forward:
            runs = [(xb, xa, S) for xa, xb, S in reversed(runs)]
        d = 1 if forward else -1
        em.rapid(*to_canvas(runs[0][0] - d * s.overscan, y))
        prev_end = None
        for xa, xb, S in runs:
            if prev_end is not None and abs(xa - prev_end) > gap_rapid:
                em.cut(*to_canvas(prev_end + d * s.overscan, y), 0, s.speed)
                em.rapid(*to_canvas(xa - d * s.overscan, y))
            em.cut(*to_canvas(xa, y), 0, s.speed)
            em.cut(*to_canvas(xb, y), S, s.speed)
            prev_end = xb
        end = to_canvas(runs[-1][1] + d * s.overscan, y)
        em.cut(*end, 0, s.speed)
        cursor = end
        if s.bidirectional:
            forward = not forward
    return cursor


def _fill_rows(polys, s: CutSettings, profile: MachineProfile, angle: float):
    power = _s(profile, s.power)
    rot = geo.rotate(polys, -angle) if angle else polys
    for y, segs in scanline_segments(rot, s.interval):
        yield y, [(a, b, power) for a, b in segs]


def _emit_fill(em, job: LayerJob, profile, cursor):
    s = job.settings
    angles = [s.fill_angle] + ([s.fill_angle + 90.0] if s.crosshatch else [])
    groups = geo.group_shapes([np.asarray(p, float) for p in job.polylines]) if s.fill_individually \
        else [job.polylines]
    # order groups nearest-first
    remaining = [g for g in groups if g]
    while remaining:
        cur = np.asarray(cursor)
        k = min(range(len(remaining)),
                key=lambda i: np.hypot(*(np.array(geo.bounds(remaining[i])[:2]) - cur)))
        grp = remaining.pop(k)
        for ang in angles:
            cursor = _emit_scan(em, _fill_rows(grp, s, profile, ang), s, cursor, ang)
    return cursor


def _raster_rows(r: Raster, s: CutSettings, profile: MachineProfile):
    burn = prepare_raster(r.gray, s)
    lo, hi = _s(profile, s.min_power), _s(profile, s.power)
    S = np.where(burn > 1e-3, lo + (hi - lo) * burn, 0.0)
    S = np.round(S).astype(np.int32)
    for row_i in range(S.shape[0]):
        row = S[row_i]
        nz = np.nonzero(row)[0]
        if nz.size == 0:
            continue
        c0, c1 = nz[0], nz[-1] + 1
        seg = row[c0:c1]
        change = np.nonzero(np.diff(seg))[0] + 1
        bounds_ = np.concatenate([[0], change, [len(seg)]])
        y = r.y0 + (row_i + 0.5) * r.pixel
        runs = []
        for a, b in zip(bounds_[:-1], bounds_[1:]):
            val = int(seg[a])
            if val == 0:
                continue
            runs.append((r.x0 + (c0 + a) * r.pixel, r.x0 + (c0 + b) * r.pixel, val))
        if runs:
            yield y, runs


def generate(layers: list[LayerJob], profile: MachineProfile, offset=(0.0, 0.0),
             sink: Optional[Callable[[str], None]] = None):
    """Returns a list of lines, or (if `sink` is given) streams lines into it and returns the count."""
    y_pivot = 0.0
    if profile.rotary_enabled:
        b = job_bounds(layers)
        if b:
            y_pivot = profile.to_machine(b[0], b[1])[1] + offset[1]
    em = _Emitter(profile, offset, sink, y_pivot)
    em.raw("; Kitsune Laser — GRBL laser-mode G-code")
    em.raw(f"; machine {profile.name}, bed {profile.bed_w:g}x{profile.bed_h:g} mm, origin {profile.origin}, "
           f"S max {profile.s_max:g}")
    if profile.rotary_enabled:
        em.raw(f"; ROTARY {profile.rotary_type}: Y scale {profile.rotary_y_scale:.5f}")
    em.raw("G90")
    em.raw("G21")
    cursor = profile.to_canvas(0, 0)
    for job in layers:
        s = job.settings
        if not s.enabled or (not job.polylines and not job.rasters):
            continue
        em.raw(f"; layer {s.name} mode={s.mode} speed={s.speed:g} power={s.power:g}% passes={s.passes}")
        em.raw("M8" if s.air_assist else "M9")
        em.raw("M3 S0" if s.constant_power else "M4 S0")
        em.s = 0
        line_paths = _line_paths(job, cursor) if s.mode == "line" else None
        for n in range(max(1, s.passes)):
            if s.passes > 1:
                em.raw(f"; pass {n + 1}/{s.passes}")
            if s.mode == "line":
                cursor = _emit_paths(em, line_paths, _s(profile, s.power), s.speed, cursor)
            elif s.mode == "fill":
                cursor = _emit_fill(em, job, profile, cursor)
            elif s.mode == "image":
                for r in job.rasters:
                    cursor = _emit_scan(em, _raster_rows(r, s, profile), s, cursor)
        em.raw("M5 S0")
        em.s = 0
    em.raw("M9")
    if profile.return_to_origin and not profile.rotary_enabled:
        em.raw("G0 X0 Y0")
    em.raw("M2")
    return em.count if sink is not None else em.lines


def generate_to_file(path: str, layers, profile, offset=(0.0, 0.0)) -> int:
    with open(path, "w", buffering=1 << 20) as f:
        return generate(layers, profile, offset, sink=lambda line: f.write(line + "\n"))


# ---------------------------------------------------------------- analysis
def job_bounds(layers: list[LayerJob]) -> Optional[tuple[float, float, float, float]]:
    xs, ys = [], []
    for job in layers:
        if not job.settings.enabled:
            continue
        for p in job.polylines:
            xs += [p[:, 0].min(), p[:, 0].max()]
            ys += [p[:, 1].min(), p[:, 1].max()]
        for r in job.rasters:
            h, w = r.gray.shape
            xs += [r.x0, r.x0 + w * r.pixel]
            ys += [r.y0, r.y0 + h * r.pixel]
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def estimate_time(lines: Iterable[str], travel_speed: float = 6000.0, accel_factor: float = 1.15) -> float:
    """Rough seconds: distance / feed for each move, with a fudge for acceleration."""
    x = y = 0.0
    f = 1000.0
    g = 0
    total = 0.0
    for line in lines:
        line = line.strip()
        if not line or line[0] == ";":
            continue
        nx, ny = x, y
        for w in line.split():
            c, v = w[0], w[1:]
            try:
                val = float(v)
            except ValueError:
                continue
            if c == "G":
                g = int(val)
            elif c == "X":
                nx = val
            elif c == "Y":
                ny = val
            elif c == "F":
                f = val
        dist = math.hypot(nx - x, ny - y)
        if dist:
            speed = travel_speed if g == 0 else f
            total += dist / max(speed, 1) * 60
        x, y = nx, ny
    return total * accel_factor


def frame_path(bounds, profile: MachineProfile) -> list[str]:
    """Trace the job outline with the laser off (G0 moves)."""
    x0, y0, x1, y1 = bounds
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    out = ["G90", "G21", "M5"]
    for x, y in pts:
        mx, my = profile.to_machine(x, y)
        out.append(f"G0 X{mx:.3f} Y{my:.3f}")
    return out
