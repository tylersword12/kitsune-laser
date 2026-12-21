"""File importers -> lists of (N,2) numpy polylines in millimetres (Y down)."""
from __future__ import annotations

import math

import cv2
import numpy as np


def import_svg(path: str, tolerance: float = 0.1) -> list[np.ndarray]:
    from svgelements import SVG, Shape, Path, Move, Close

    svg = SVG.parse(path, ppi=25.4)       # 1 user unit == 1 mm
    out = []
    for el in svg.elements():
        if not isinstance(el, Shape):
            continue
        try:
            p = Path(el)
            p.reify()
        except Exception:
            continue
        for sub in p.as_subpaths():
            sub = Path(sub)
            try:
                length = sub.length(error=1e-3)
            except Exception:
                length = 0
            if not length:
                continue
            n = max(2, int(math.ceil(length / tolerance)))
            pts = sub.npoint(np.linspace(0, 1, n))
            pts = np.asarray(pts, float)
            closed = any(isinstance(seg, Close) for seg in sub)
            if closed and np.hypot(*(pts[0] - pts[-1])) > 1e-6:
                pts = np.vstack([pts, pts[:1]])
            out.append(_simplify(pts, tolerance / 2))
    return out


def import_dxf(path: str, tolerance: float = 0.05) -> list[np.ndarray]:
    import ezdxf
    from ezdxf import path as ezpath

    doc = ezdxf.readfile(path)
    out = []
    for e in doc.modelspace():
        try:
            p = ezpath.make_path(e)
        except Exception:
            continue
        for sub in p.sub_paths() if hasattr(p, "sub_paths") else [p]:
            verts = [(v.x, -v.y) for v in sub.flattening(distance=tolerance)]   # DXF is Y-up
            if len(verts) >= 2:
                out.append(np.array(verts, float))
    if out:   # shift so the drawing's top-left sits at (0, 0)
        allp = np.vstack(out)
        mn = allp.min(axis=0)
        out = [p - mn for p in out]
    return out


def load_image_gray(path: str) -> np.ndarray:
    """Load any image as uint8 grayscale; transparent pixels become white. Unicode-path safe."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = rgb.astype(np.uint8)
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def _simplify(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) < 3:
        return pts
    closed = np.hypot(*(pts[0] - pts[-1])) < 1e-6
    src = pts[:-1] if closed else pts
    s = cv2.approxPolyDP(src.astype(np.float32).reshape(-1, 1, 2), eps, closed).reshape(-1, 2).astype(float)
    return np.vstack([s, s[:1]]) if closed else s
