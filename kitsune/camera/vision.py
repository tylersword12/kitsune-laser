"""
Camera pipeline — the part meant to beat LightBurn's camera workflow.

Pipeline (each stage optional, each saved to JSON so you only calibrate once):

  raw frame ──► lens model (K, dist) ──► bed homography (+ camera pose) ──► thickness
               checkerboard calib       9-point burned marks, auto-snapped   compensation
                                                     │
                                                     ▼
                       ONE precomputed cv2.remap per frame → top-down bed image,
                       1 px = 1/ppm mm, drawn directly under the design canvas.

Improvements over a typical LightBurn setup:
  * Single combined remap (undistort + perspective + thickness) built once, so the
    live overlay is cheap enough to run continuously instead of "Update Overlay".
  * Alignment uses up to 9 burned marks, clicks are auto-snapped to the true mark
    centre (sub-pixel), solved with least squares, and the residual error in mm is
    reported per mark so you can see how good the calibration really is.
  * The camera's 3D position is recovered (solvePnP) from the alignment, so the
    overlay can be corrected for material thickness: change "material thickness"
    and the overlay re-projects onto the material's top surface — no re-alignment.
  * Frame averaging to cut sensor noise in dim enclosures.
  * Empty-bed reference capture + background subtraction finds parts you put on the
    bed and turns their outlines into vectors you can engrave/cut or snap designs to.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


# ====================================================================== capture
class CameraStream:
    """Background capture thread. `latest()` returns the newest (optionally averaged) BGR frame."""

    def __init__(self, index: int = 0, width: int = 1920, height: int = 1080, average: int = 1,
                 backend: int | None = None):
        self.index, self.width, self.height = index, width, height
        self.average = max(1, average)
        self.backend = DEFAULT_BACKEND if backend is None else backend
        self._cap = None
        self._frame = None
        self._acc = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.fps = 0.0
        self.error = ""

    def start(self) -> bool:
        self.stop()
        cap = cv2.VideoCapture(self.index, self.backend)
        if not cap.isOpened():
            self.error = f"Could not open camera {self.index}"
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera")
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        if self._cap is not None:
            self._cap.release()
        self._cap, self._thread, self._acc = None, None, None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _loop(self):
        t_last, n = time.time(), 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            if self.average > 1:
                f32 = frame.astype(np.float32)
                if self._acc is None or self._acc.shape != f32.shape:
                    self._acc = f32
                else:
                    cv2.accumulateWeighted(f32, self._acc, 1.0 / self.average)
                frame = cv2.convertScaleAbs(self._acc)
            with self._lock:
                self._frame = frame
            n += 1
            if time.time() - t_last >= 1.0:
                self.fps, n, t_last = n / (time.time() - t_last), 0, time.time()

    def latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()


DEFAULT_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def probe_cameras(max_index: int = 5) -> list[int]:
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, DEFAULT_BACKEND)
        if cap.isOpened():
            found.append(i)
        cap.release()
    return found


# ====================================================================== lens
_UNDIST_CRIT = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 50, 1e-9)


def precise_undistort(pts, K, dist, P):
    """cv2.undistortPoints with many more iterations than the default 5 — the default is
    noticeably wrong in the corners of wide-angle lenses (exactly where bed corners are)."""
    if hasattr(cv2, "undistortPointsIter"):          # OpenCV 4.x
        return cv2.undistortPointsIter(pts, K, dist, None, P, _UNDIST_CRIT)
    return cv2.undistortPoints(pts, K, dist, None, P, criteria=_UNDIST_CRIT)   # OpenCV 5


@dataclass
class LensCalibration:
    K: Optional[np.ndarray] = None
    dist: Optional[np.ndarray] = None
    image_size: tuple[int, int] = (0, 0)   # (w, h)
    rms: float = 0.0

    @property
    def valid(self) -> bool:
        return self.K is not None

    @staticmethod
    def find_corners(frame: np.ndarray, pattern=(9, 6)):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners = cv2.findChessboardCorners(gray, pattern, flags)
        if not ok:
            return None
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
        return corners.reshape(-1, 2)

    @classmethod
    def calibrate(cls, corner_sets: list[np.ndarray], pattern, square_mm: float, image_size,
                  wide_angle: bool = True, reject_outliers: bool = True) -> "LensCalibration":
        """Checkerboard calibration (all corners visible in every view)."""
        objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
        return cls.calibrate_views([(objp, c) for c in corner_sets], image_size, wide_angle, reject_outliers)

    @classmethod
    def calibrate_views(cls, views, image_size, wide_angle: bool = True,
                        reject_outliers: bool = True) -> "LensCalibration":
        """views: list of (object_points Nx3, image_points Nx2). Works with partial ChArUco boards.
        Views much worse than the rest (blur, mis-detection) are dropped and the fit repeated."""
        flags = cv2.CALIB_RATIONAL_MODEL if wide_angle else 0
        objs = [np.asarray(o, np.float32).reshape(-1, 3) for o, _ in views]
        imgs = [np.asarray(i, np.float32).reshape(-1, 1, 2) for _, i in views]
        dropped = 0
        while True:
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, tuple(image_size), None, None, flags=flags)
            errs = []
            for o, im, r, t in zip(objs, imgs, rvecs, tvecs):
                proj, _ = cv2.projectPoints(o, r, t, K, dist)
                errs.append(float(np.sqrt(np.mean(np.sum((proj - im) ** 2, axis=2)))))
            errs = np.array(errs)
            worst = int(np.argmax(errs))
            if (not reject_outliers or len(objs) <= 6
                    or errs[worst] < max(0.5, 3 * float(np.median(errs)))):
                break
            objs.pop(worst); imgs.pop(worst)
            dropped += 1
        cal = cls(K=K, dist=dist, image_size=tuple(image_size), rms=float(rms))
        cal.views_used, cal.views_dropped = len(objs), dropped
        return cal

    def undistort_points(self, pts: np.ndarray) -> np.ndarray:
        """Raw pixel -> undistorted pixel (same K)."""
        if not self.valid:
            return np.asarray(pts, float)
        p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return precise_undistort(p, self.K, self.dist, self.K).reshape(-1, 2)

    def distort_points(self, pts: np.ndarray) -> np.ndarray:
        """Undistorted pixel -> raw pixel."""
        if not self.valid:
            return np.asarray(pts, float)
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        Kinv = np.linalg.inv(self.K)
        homog = np.hstack([p, np.ones((len(p), 1))]) @ Kinv.T
        obj = homog.reshape(-1, 1, 3)
        out, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self.K, self.dist)
        return out.reshape(-1, 2)

    def undistort_image(self, frame: np.ndarray) -> np.ndarray:
        return cv2.undistort(frame, self.K, self.dist) if self.valid else frame

    def to_dict(self):
        if not self.valid:
            return {}
        return {"K": self.K.tolist(), "dist": self.dist.ravel().tolist(),
                "image_size": list(self.image_size), "rms": self.rms}

    @classmethod
    def from_dict(cls, d):
        if not d or "K" not in d:
            return cls()
        return cls(K=np.array(d["K"], float), dist=np.array(d["dist"], float).reshape(1, -1),
                   image_size=tuple(d["image_size"]), rms=d.get("rms", 0.0))


def calibration_coverage(corner_sets: list[np.ndarray], image_size, grid=(4, 3)):
    """Fraction of the image (split into grid cells) that has checkerboard corners in it.
    Lens models extrapolate badly, so marks near the frame edge need corners near the edge."""
    w, h = image_size
    hit = np.zeros((grid[1], grid[0]), bool)
    for c in corner_sets:
        gx = np.clip((c[:, 0] / w * grid[0]).astype(int), 0, grid[0] - 1)
        gy = np.clip((c[:, 1] / h * grid[1]).astype(int), 0, grid[1] - 1)
        hit[gy, gx] = True
    return float(hit.mean()), hit


# ---------------------------------------------------------------- ChArUco
@dataclass
class CharucoSpec:
    """A ChArUco board: checkerboard with ArUco markers in the white squares, so every corner is
    identifiable — the board can be partly out of frame or partly covered and still calibrate.
    That makes it far easier to get corner coverage on wide-angle lenses."""
    squares_x: int = 11
    squares_y: int = 8
    square_mm: float = 20.0
    marker_mm: float = 15.0
    dictionary: int = cv2.aruco.DICT_5X5_250

    def board(self):
        d = cv2.aruco.getPredefinedDictionary(self.dictionary)
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_mm, self.marker_mm, d)

    def image(self, dpi: int = 300) -> np.ndarray:
        px = self.square_mm / 25.4 * dpi
        w, h = int(round(self.squares_x * px)), int(round(self.squares_y * px))
        return self.board().generateImage((w + int(2 * px), h + int(2 * px)), marginSize=int(px))

    def detect(self, frame: np.ndarray, min_corners: int = 8):
        """Returns (object_points Nx3, image_points Nx2) or None."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        board = self.board()
        det = cv2.aruco.CharucoDetector(board)
        cc, ci, _, _ = det.detectBoard(gray)
        if cc is None or ci is None or len(cc) < min_corners:
            return None
        obj, img = board.matchImagePoints(cc, ci)
        if obj is None or len(obj) < min_corners:
            return None
        return obj.reshape(-1, 3), img.reshape(-1, 2)


def checkerboard_image(pattern=(9, 6), square_mm=20.0, dpi=150) -> np.ndarray:
    """Printable checkerboard; pattern = inner corners, so squares = pattern + 1."""
    px = int(round(square_mm / 25.4 * dpi))
    cols, rows = pattern[0] + 1, pattern[1] + 1
    margin = px
    img = np.full((rows * px + 2 * margin, cols * px + 2 * margin), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[margin + r * px: margin + (r + 1) * px, margin + c * px: margin + (c + 1) * px] = 0
    return img


# ====================================================================== bed alignment
@dataclass
class BedAlignment:
    H: Optional[np.ndarray] = None            # undistorted image px -> bed mm (canvas coords)
    cam_xy: tuple[float, float] = (0.0, 0.0)  # camera centre projected onto bed (mm)
    cam_height: float = 0.0                   # mm above the alignment plane
    residuals: list[float] = field(default_factory=list)  # per-mark error in mm
    image_size: tuple[int, int] = (0, 0)

    @property
    def valid(self) -> bool:
        return self.H is not None

    @property
    def rms_mm(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.residuals)))) if self.residuals else 0.0

    @classmethod
    def fit(cls, image_pts_undist: np.ndarray, bed_pts: np.ndarray, lens: LensCalibration,
            image_size, manual_height: float = 0.0) -> "BedAlignment":
        img = np.asarray(image_pts_undist, np.float64).reshape(-1, 2)
        bed = np.asarray(bed_pts, np.float64).reshape(-1, 2)
        if len(img) < 4:
            raise ValueError("Need at least 4 marks")
        H, _ = cv2.findHomography(img, bed, 0)
        proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
        residuals = np.hypot(*(proj - bed).T).tolist()

        cam_xy, cam_h = None, manual_height
        if lens.valid:
            # Recover camera pose from the plane: bed points at z=0, image points undistorted.
            obj = np.hstack([bed, np.zeros((len(bed), 1))]).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj, img, lens.K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                R, _ = cv2.Rodrigues(rvec)
                C = (-R.T @ tvec).ravel()
                cam_xy, cam_h = (float(C[0]), float(C[1])), abs(float(C[2]))
        if cam_xy is None:
            w, h = image_size
            c = cv2.perspectiveTransform(np.array([[[w / 2, h / 2]]], np.float64), H).ravel()
            cam_xy = (float(c[0]), float(c[1]))
        return cls(H=H, cam_xy=cam_xy, cam_height=cam_h, residuals=residuals, image_size=tuple(image_size))

    def surface_to_reference(self, pts_mm: np.ndarray, thickness: float) -> np.ndarray:
        """A point on top of material `thickness` mm thick appears, through the camera, at the
        same image location as this point on the alignment plane (pinhole parallax)."""
        pts = np.asarray(pts_mm, np.float64)
        if thickness == 0 or self.cam_height <= thickness + 1:
            return pts
        c = np.array(self.cam_xy)
        return c + (pts - c) * (self.cam_height / (self.cam_height - thickness))

    def reference_to_surface(self, pts_mm: np.ndarray, thickness: float) -> np.ndarray:
        pts = np.asarray(pts_mm, np.float64)
        if thickness == 0 or self.cam_height <= thickness + 1:
            return pts
        c = np.array(self.cam_xy)
        return c + (pts - c) * ((self.cam_height - thickness) / self.cam_height)

    def image_to_bed(self, raw_px: np.ndarray, lens: LensCalibration, thickness: float = 0.0) -> np.ndarray:
        und = lens.undistort_points(raw_px)
        ref = cv2.perspectiveTransform(und.reshape(-1, 1, 2), self.H).reshape(-1, 2)
        return self.reference_to_surface(ref, thickness)

    def to_dict(self):
        if not self.valid:
            return {}
        return {"H": self.H.tolist(), "cam_xy": list(self.cam_xy), "cam_height": self.cam_height,
                "residuals": self.residuals, "image_size": list(self.image_size)}

    @classmethod
    def from_dict(cls, d):
        if not d or "H" not in d:
            return cls()
        return cls(H=np.array(d["H"], float), cam_xy=tuple(d["cam_xy"]), cam_height=d["cam_height"],
                   residuals=d.get("residuals", []), image_size=tuple(d.get("image_size", (0, 0))))


def alignment_targets(bed_w: float, bed_h: float, region=(0.1, 0.1, 0.9, 0.9), grid=3) -> np.ndarray:
    """Bed positions (mm) for the burned alignment marks, row-major from top-left."""
    x0, y0, x1, y1 = region
    xs = np.linspace(x0 * bed_w, x1 * bed_w, grid)
    ys = np.linspace(y0 * bed_h, y1 * bed_h, grid)
    return np.array([(x, y) for y in ys for x in xs])


def cross_polylines(centres: np.ndarray, size: float = 8.0) -> list[np.ndarray]:
    h = size / 2
    out = []
    for x, y in centres:
        out.append(np.array([[x - h, y], [x + h, y]]))
        out.append(np.array([[x, y - h], [x, y + h]]))
    return out


def refine_mark(frame: np.ndarray, click_xy, radius: int = 40) -> tuple[tuple[float, float], bool]:
    """Snap a rough click to the centre of the dark burned mark under it.
    Returns ((x, y), found). Works on raw or undistorted frames."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape
    cx, cy = int(round(click_xy[0])), int(round(click_xy[1]))
    x0, y0 = max(cx - radius, 0), max(cy - radius, 0)
    x1, y1 = min(cx + radius + 1, w), min(cy + radius + 1, h)
    roi = gray[y0:y1, x0:x1]
    if roi.size < 25:
        return (float(click_xy[0]), float(click_xy[1])), False
    roi = cv2.GaussianBlur(roi, (5, 5), 0)
    _, mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # require real contrast, otherwise Otsu just splits noise
    if roi.max() - roi.min() < 30:
        return (float(click_xy[0]), float(click_xy[1])), False
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return (float(click_xy[0]), float(click_xy[1])), False
    local = np.array([cx - x0, cy - y0])
    best, best_d = None, 1e9
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 8:
            continue
        # distance from click to nearest pixel of the component
        ys, xs = np.nonzero(labels == i)
        d = np.min(np.hypot(xs - local[0], ys - local[1]))
        if d < best_d:
            best, best_d = i, d
    if best is None or best_d > radius * 0.5:
        return (float(click_xy[0]), float(click_xy[1])), False
    # intensity-weighted centroid of the component (sub-pixel)
    weights = (255 - roi.astype(np.float64)) * (labels == best)
    ys, xs = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    tot = weights.sum()
    mx, my = (weights * xs).sum() / tot, (weights * ys).sum() / tot
    return (float(mx + x0), float(my + y0)), True


def orientation_bar(targets: np.ndarray, length: float = 6.0) -> np.ndarray:
    """A short bar burned next to mark 1 so the app can tell which way the camera is mounted."""
    x, y = targets[0]
    # off the grid diagonal, so a transposed / mirrored grid can't explain it equally well
    return np.array([[x + 9 - length / 2, y + 3.5], [x + 9 + length / 2, y + 3.5]])


def _cross_candidates(gray: np.ndarray):
    h, w = gray.shape
    block = max(15, (min(h, w) // 20) | 1)
    mask = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, 12)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    crosses, bars = [], []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 8:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        fill = area / float(bw * bh)
        if min(bw, bh) >= 5 and aspect < 1.6 and 0.08 < fill < 0.6 and bw < w / 8:
            sub = labels[y:y + bh, x:x + bw] == i
            q = max(1, bw // 4), max(1, bh // 4)
            corners = (sub[:q[1], :q[0]].mean() + sub[:q[1], -q[0]:].mean() +
                       sub[-q[1]:, :q[0]].mean() + sub[-q[1]:, -q[0]:].mean()) / 4
            centre = sub[bh // 2 - q[1] // 2: bh // 2 + q[1] // 2 + 1, bw // 2 - q[0] // 2: bw // 2 + q[0] // 2 + 1].mean()
            if corners < 0.25 and centre > 0.4:
                crosses.append((cents[i][0], cents[i][1], max(bw, bh)))
        elif aspect >= 1.7 and fill > 0.45 and max(bw, bh) < w / 8:
            bars.append((cents[i][0], cents[i][1], max(bw, bh)))
    return crosses, bars


def auto_locate_marks(frame: np.ndarray, targets: np.ndarray, grid: int, lens: "LensCalibration"):
    """Find all burned crosses with no clicks. Returns (raw image points aligned with `targets`,
    message) or (None, reason). Uses the orientation bar to resolve camera rotation."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    crosses, bars = _cross_candidates(gray)
    need = grid * grid
    if len(crosses) < need:
        return None, f"Found {len(crosses)} cross-shaped marks, need {need}."
    sizes = np.array([c[2] for c in crosses])
    med = np.median(sorted(sizes)[-need:])
    crosses = [c for c in crosses if 0.55 * med < c[2] < 1.8 * med]
    if len(crosses) != need:
        return None, f"Found {len(crosses)} similar-sized marks, need exactly {need}. Clear the bed or click them."
    pts = np.array([(c[0], c[1]) for c in crosses], np.float64)
    und = lens.undistort_points(pts) if lens.valid else pts
    # extreme points -> grid corners in image orientation
    s, d = und.sum(axis=1), und[:, 0] - und[:, 1]
    tl, br, tr, bl = und[np.argmin(s)], und[np.argmax(s)], und[np.argmax(d)], und[np.argmin(d)]
    n1 = grid - 1
    Hg = cv2.getPerspectiveTransform(np.float32([tl, tr, bl, br]), np.float32([[0, 0], [n1, 0], [0, n1], [n1, n1]]))
    g = cv2.perspectiveTransform(und.reshape(-1, 1, 2), Hg).reshape(-1, 2)
    cells = np.round(g).astype(int)
    if np.max(np.abs(g - cells)) > 0.3 or len({tuple(c) for c in cells}) != need:
        return None, "Marks don't form a clean grid; click them instead."
    best = None
    for rot in range(4):
        for mirror in (False, True):
            order = np.zeros(need, int)
            for k, (cx, cy) in enumerate(cells):
                i, j = (cy, cx) if not mirror else (cy, n1 - cx)
                for _ in range(rot):
                    i, j = j, n1 - i
                order[i * grid + j] = k
            img_pts = und[order]
            H, _ = cv2.findHomography(img_pts, targets, 0)
            if H is None:
                continue
            res = np.hypot(*(cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), H).reshape(-1, 2) - targets).T).max()
            bar_mm = orientation_bar(targets).mean(axis=0)
            Hinv = np.linalg.inv(H)
            bar_img = cv2.perspectiveTransform(np.array([[bar_mm]], np.float64), Hinv).reshape(2)
            bar_raw = lens.distort_points(bar_img[None])[0] if lens.valid else bar_img
            px_per_mm = np.hypot(*(cv2.perspectiveTransform(np.array([[targets[0], targets[1]]], np.float64), Hinv)[0, 0]
                                    - cv2.perspectiveTransform(np.array([[targets[0], targets[1]]], np.float64), Hinv)[0, 1])) \
                / max(np.hypot(*(targets[0] - targets[1])), 1e-6)
            near = min((np.hypot(b[0] - bar_raw[0], b[1] - bar_raw[1]) for b in bars), default=1e9)
            ok = near < 4 * px_per_mm
            score = (ok, not mirror, -res)
            if best is None or score > best[0]:
                best = (score, order, ok)
    if best is None:
        return None, "Could not fit the grid."
    (_, order, bar_ok) = best[0], best[1], best[2]
    msg = "All marks found automatically." if bar_ok else \
        "Marks found, but the orientation bar wasn't — assumed camera top = back of the machine."
    return pts[order], msg


def find_laser_dot(frame: np.ndarray, background: Optional[np.ndarray] = None, min_contrast: int = 40):
    """Locate a laser/pointer dot. With a `background` frame (same view, dot off) uses the
    difference (robust); otherwise looks for the brightest saturated blob. Returns ((x, y), ok)."""
    if background is not None and background.shape == frame.shape:
        diff = cv2.absdiff(frame, background).max(axis=2) if frame.ndim == 3 else cv2.absdiff(frame, background)
        score = cv2.GaussianBlur(diff, (5, 5), 0)
    else:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        score = cv2.GaussianBlur(cv2.min(hsv[:, :, 1], hsv[:, :, 2]), (5, 5), 0)
    _, mx, _, loc = cv2.minMaxLoc(score)
    if mx < min_contrast:
        return (0.0, 0.0), False
    mask = (score >= max(min_contrast, mx * 0.6)).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    lab = labels[loc[1], loc[0]]
    ys, xs = np.nonzero(labels == lab)
    wts = score[ys, xs].astype(np.float64)
    return (float((xs * wts).sum() / wts.sum()), float((ys * wts).sum() / wts.sum())), True


# ====================================================================== rectified view
class BedRectifier:
    """Builds and caches one cv2.remap that goes raw frame -> top-down bed image."""

    def __init__(self):
        self._key = None
        self._maps = None

    def rectify(self, frame: np.ndarray, lens: LensCalibration, align: BedAlignment,
                bed_w: float, bed_h: float, ppm: float = 2.0, thickness: float = 0.0) -> Optional[np.ndarray]:
        if not align.valid or frame is None:
            return None
        key = (id(lens), id(align), lens.rms, float(align.H[0, 0]), bed_w, bed_h, ppm, thickness, frame.shape)
        if key != self._key:
            self._maps = self._build(lens, align, bed_w, bed_h, ppm, thickness)
            self._key = key
        mx, my = self._maps
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 40, 40))

    @staticmethod
    def _build(lens, align, bed_w, bed_h, ppm, thickness):
        W, Hh = int(round(bed_w * ppm)), int(round(bed_h * ppm))
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(Hh, dtype=np.float64))
        bed = np.stack([(u.ravel() + 0.5) / ppm, (v.ravel() + 0.5) / ppm], axis=1)
        ref = align.surface_to_reference(bed, thickness)
        Hinv = np.linalg.inv(align.H)
        und = cv2.perspectiveTransform(ref.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        raw = lens.distort_points(und) if lens.valid else und
        mx = raw[:, 0].reshape(Hh, W).astype(np.float32)
        my = raw[:, 1].reshape(Hh, W).astype(np.float32)
        return cv2.convertMaps(mx, my, cv2.CV_16SC2)


# ====================================================================== object detection
@dataclass
class DetectedObject:
    outline_mm: np.ndarray            # closed (N,2) polygon in canvas mm
    center: tuple[float, float]
    size: tuple[float, float]         # min-area-rect w,h (mm)
    angle: float                      # degrees
    area_mm2: float


def detect_objects(bed_img: np.ndarray, ppm: float, reference: Optional[np.ndarray] = None,
                   min_area_mm2: float = 100.0, simplify_mm: float = 0.3,
                   sensitivity: int = 30) -> list[DetectedObject]:
    """Find things on the bed in a rectified bed image.
    With an empty-bed `reference`, uses background subtraction (robust, finds low-contrast parts).
    Without one, falls back to edge detection."""
    if reference is not None and reference.shape == bed_img.shape:
        a = cv2.GaussianBlur(cv2.cvtColor(bed_img, cv2.COLOR_BGR2LAB), (5, 5), 0)
        b = cv2.GaussianBlur(cv2.cvtColor(reference, cv2.COLOR_BGR2LAB), (5, 5), 0)
        diff = cv2.absdiff(a, b).max(axis=2)
        _, mask = cv2.threshold(diff, sensitivity, 255, cv2.THRESH_BINARY)
    else:
        gray = cv2.GaussianBlur(cv2.cvtColor(bed_img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        mask = cv2.Canny(gray, sensitivity, sensitivity * 3)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
    k = max(3, int(ppm * 2) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found = []
    for c in contours:
        area = cv2.contourArea(c) / (ppm * ppm)
        if area < min_area_mm2:
            continue
        approx = cv2.approxPolyDP(c, simplify_mm * ppm, True).reshape(-1, 2).astype(np.float64)
        pts = (approx + 0.5) / ppm
        pts = np.vstack([pts, pts[:1]])
        (rx, ry), (rw, rh), ang = cv2.minAreaRect(c)
        found.append(DetectedObject(pts, ((rx + 0.5) / ppm, (ry + 0.5) / ppm), (rw / ppm, rh / ppm), float(ang), area))
    found.sort(key=lambda o: -o.area_mm2)
    return found


# ====================================================================== persistence
def save_camera_config(path, lens: LensCalibration, align: BedAlignment, extra: dict | None = None):
    with open(path, "w") as f:
        json.dump({"lens": lens.to_dict(), "alignment": align.to_dict(), **(extra or {})}, f, indent=1)


def load_camera_config(path):
    with open(path) as f:
        d = json.load(f)
    return LensCalibration.from_dict(d.get("lens")), BedAlignment.from_dict(d.get("alignment")), d
