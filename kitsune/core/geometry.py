"""
Vector geometry: boolean ops, offsets, kerf compensation, tabs, shape grouping,
rotation, and bitmap tracing. Polylines are (N,2) float arrays in mm; a closed
polyline repeats its first point at the end.

Booleans/offsets use Clipper (pyclipper) on integer coordinates at 1 µm resolution.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pyclipper

SCALE = 1000.0   # 1 unit = 1 µm


# ---------------------------------------------------------------- helpers
def is_closed(p: np.ndarray, tol: float = 1e-3) -> bool:
    return len(p) > 2 and float(np.hypot(*(p[0] - p[-1]))) < tol


def close(p: np.ndarray) -> np.ndarray:
    return p if is_closed(p) else np.vstack([p, p[:1]])


def length(p: np.ndarray) -> float:
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0


def area(p: np.ndarray) -> float:
    """Signed shoelace area (positive = counter-clockwise in Y-up, i.e. clockwise on screen)."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def bounds(polys):
    allp = np.vstack(polys)
    return allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()


def rotate(polys, angle_deg: float, center=(0.0, 0.0)):
    if not angle_deg:
        return [np.asarray(p, float) for p in polys]
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, -s], [s, c]])
    cx, cy = center
    return [(np.asarray(p, float) - (cx, cy)) @ R.T + (cx, cy) for p in polys]


def _to_c(polys):
    out = []
    for p in polys:
        q = p[:-1] if is_closed(p) else p
        if len(q) >= 3:
            out.append([(int(round(x * SCALE)), int(round(y * SCALE))) for x, y in q])
    return out


def _from_c(paths):
    out = []
    for path in paths:
        if len(path) >= 3:
            a = np.array(path, float) / SCALE
            out.append(np.vstack([a, a[:1]]))
    return out


# ---------------------------------------------------------------- booleans
_OPS = {"union": pyclipper.CT_UNION, "difference": pyclipper.CT_DIFFERENCE,
        "intersection": pyclipper.CT_INTERSECTION, "xor": pyclipper.CT_XOR}


def boolean(subject, clip, op: str = "union"):
    """Boolean op between two sets of closed shapes (each set uses even-odd fill)."""
    pc = pyclipper.Pyclipper()
    s, c = _to_c(subject), _to_c(clip)
    if s:
        pc.AddPaths(s, pyclipper.PT_SUBJECT, True)
    if c:
        pc.AddPaths(c, pyclipper.PT_CLIP, True)
    if not s:
        return []
    res = pc.Execute(_OPS[op], pyclipper.PFT_EVENODD, pyclipper.PFT_EVENODD)
    return _from_c(res)


def normalize(polys):
    """Even-odd regions -> clean, non-overlapping outlines (outers + holes with proper winding)."""
    return boolean(polys, [], "union") if polys else []


# ---------------------------------------------------------------- offsets
_JOINS = {"round": pyclipper.JT_ROUND, "miter": pyclipper.JT_MITER, "square": pyclipper.JT_SQUARE}


def offset(polys, distance: float, join: str = "round", miter_limit: float = 4.0, tolerance: float = 0.02):
    """Offset closed shapes outward (+) or inward (-). Open paths become outlines of width 2·|d|."""
    closed = [p for p in polys if is_closed(p)]
    opened = [p for p in polys if not is_closed(p) and len(p) >= 2]
    co = pyclipper.PyclipperOffset(miter_limit, tolerance * SCALE)
    if closed:
        co.AddPaths(_to_c(normalize(closed)), _JOINS[join], pyclipper.ET_CLOSEDPOLYGON)
    if opened and distance > 0:
        co.AddPaths([[(int(x * SCALE), int(y * SCALE)) for x, y in p] for p in opened],
                    _JOINS[join], pyclipper.ET_OPENROUND)
    return _from_c(co.Execute(distance * SCALE))


def kerf_compensate(polys, kerf: float):
    """Grow outer contours / shrink holes by kerf/2 so the finished part is the drawn size."""
    if not kerf:
        return polys
    closed = [p for p in polys if is_closed(p)]
    opened = [p for p in polys if not is_closed(p)]
    return offset(closed, kerf / 2.0, join="miter") + opened   # keep part corners sharp


# ---------------------------------------------------------------- nesting / grouping
def point_in_poly(pt, poly) -> bool:
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    xj, yj = np.roll(xs, 1), np.roll(ys, 1)
    cond = (ys > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = (xj - xs) * (y - ys) / (yj - ys) + xs
    return bool(np.count_nonzero(cond & (x < xint)) % 2)


def nesting(polys):
    """Returns (depth, parent) for each polyline. parent = index of the smallest closed shape
    that contains it, or -1."""
    boxes = [(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in polys]
    closed = [is_closed(p) for p in polys]
    areas = [abs(area(p)) if c else 0.0 for p, c in zip(polys, closed)]
    depth, parent = [0] * len(polys), [-1] * len(polys)
    for i, p in enumerate(polys):
        probe = p[len(p) // 2] if not closed[i] else p[0]
        bx = boxes[i]
        best = None
        for j, q in enumerate(polys):
            if i == j or not closed[j]:
                continue
            by = boxes[j]
            if bx[0] >= by[0] - 1e-9 and bx[1] >= by[1] - 1e-9 and bx[2] <= by[2] + 1e-9 and bx[3] <= by[3] + 1e-9:
                if areas[j] > areas[i] and point_in_poly(probe, q):
                    depth[i] += 1
                    if best is None or areas[j] < areas[best]:
                        best = j
        parent[i] = -1 if best is None else best
    return depth, parent


def group_shapes(polys):
    """Split into independent 'parts': each even-depth shape with its direct holes."""
    if not polys:
        return []
    depth, parent = nesting(polys)
    groups = {}
    for i, d in enumerate(depth):
        if d % 2 == 0:
            groups.setdefault(i, [polys[i]])
    for i, d in enumerate(depth):
        if d % 2 == 1 and parent[i] in groups:
            groups[parent[i]].append(polys[i])
    return list(groups.values())


# ---------------------------------------------------------------- tabs
def add_tabs(poly: np.ndarray, count: int, width: float):
    """Break a closed path into `count` cut segments separated by uncut tabs of `width` mm."""
    if count <= 0 or width <= 0 or not is_closed(poly):
        return [poly]
    seg = np.hypot(*np.diff(poly, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = cum[-1]
    if L <= count * width * 1.5:
        return [poly]
    step = L / count
    out = []

    def point_at(d):
        d = d % L
        k = int(np.searchsorted(cum, d, side="right") - 1)
        k = min(k, len(seg) - 1)
        t = (d - cum[k]) / seg[k] if seg[k] else 0.0
        return poly[k] + (poly[k + 1] - poly[k]) * t

    for n in range(count):
        start = n * step + width / 2
        end = (n + 1) * step - width / 2
        ds = [start] + [c for c in cum[1:-1] if start < c < end] + [end]
        out.append(np.array([point_at(d) for d in ds]))
    return out


# ---------------------------------------------------------------- tracing
def trace_bitmap(gray: np.ndarray, threshold: int = 128, invert: bool = False, smooth: float = 1.0,
                 min_area_px: float = 20.0, blur: int = 0):
    """Bitmap -> closed polylines in pixel coordinates (pixel centres). Dark pixels are 'ink'
    unless invert=True; threshold<0 uses Otsu."""
    g = gray
    if blur > 0:
        k = blur * 2 + 1
        g = cv2.GaussianBlur(g, (k, k), 0)
    mode = cv2.THRESH_BINARY if invert else cv2.THRESH_BINARY_INV
    if threshold < 0:
        _, mask = cv2.threshold(g, 0, 255, mode + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(g, threshold, 255, mode)
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        if abs(cv2.contourArea(c)) < min_area_px:
            continue
        a = cv2.approxPolyDP(c, max(0.25, smooth), True).reshape(-1, 2).astype(float)
        if len(a) >= 3:
            out.append(np.vstack([a, a[:1]]))
    return out


# ---------------------------------------------------------------- transforms
def similarity_from_points(src, dst, allow_scale: bool = True):
    """Best rotation+translation(+uniform scale) taking src points onto dst points (2+ pairs).
    Returns (2x3 matrix, rms error mm)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if len(src) < 2:
        raise ValueError("need at least two point pairs")
    sc, dc = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - sc, dst - dc
    # Umeyama / Kabsch in 2D
    H = a.T @ b
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, d])
    R = Vt.T @ D @ U.T
    s = (S * np.diag(D)).sum() / (a ** 2).sum() if allow_scale else 1.0
    t = dc - s * R @ sc
    M = np.hstack([s * R, t[:, None]])
    pred = src @ (s * R).T + t
    rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return M, rms
