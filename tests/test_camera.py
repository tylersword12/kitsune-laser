"""
End-to-end camera tests on a synthetic, physically modelled camera:
known intrinsics + lens distortion, tilted camera 400 mm above the bed.
We render images by ray-casting each pixel onto a plane, then check that
calibration, alignment, thickness compensation and detection recover the truth.
"""
import cv2
import numpy as np
import pytest

from kitsune.camera.vision import (LensCalibration, BedAlignment, BedRectifier, alignment_targets,
                                   refine_mark, detect_objects, calibration_coverage,
                                   precise_undistort)

W, H = 800, 600
K_TRUE = np.array([[520.0, 0, 405.0], [0, 520.0, 296.0], [0, 0, 1]])
D_TRUE = np.array([[-0.28, 0.09, 0.0005, -0.0004, -0.012]])
BED = 400.0
CAM_C = np.array([200.0, 210.0, -400.0])     # z negative = above the bed


def rot(ax, ay, az):
    rx, _ = cv2.Rodrigues(np.array([np.radians(ax), 0, 0]))
    ry, _ = cv2.Rodrigues(np.array([0, np.radians(ay), 0]))
    rz, _ = cv2.Rodrigues(np.array([0, 0, np.radians(az)]))
    return rx @ ry @ rz


def render(R, C, plane_z, texture, ss=2):
    """Ray-cast each (supersampled) pixel onto plane z=plane_z, sample texture(x, y)->gray."""
    w, h = W * ss, H * ss
    u, v = np.meshgrid((np.arange(w) + 0.5) / ss - 0.5, (np.arange(h) + 0.5) / ss - 0.5)
    pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    n = precise_undistort(pts, K_TRUE, D_TRUE, None).reshape(-1, 2)
    d_cam = np.hstack([n, np.ones((len(n), 1))])
    d_w = d_cam @ R            # R^T d for each row
    s = (plane_z - C[2]) / d_w[:, 2]
    P = C + d_w * s[:, None]
    img = texture(P[:, 0], P[:, 1]).reshape(h, w).astype(np.float32)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def checker_tex(sq=20.0, pattern=(9, 6)):
    cols, rows = pattern[0] + 1, pattern[1] + 1
    def f(x, y):
        inside = (x >= 0) & (y >= 0) & (x < cols * sq) & (y < rows * sq)
        c = ((np.floor(x / sq) + np.floor(y / sq)) % 2 == 0)
        out = np.where(inside, np.where(c, 20, 235), 235)
        margin = (x < -sq) | (y < -sq) | (x > (cols + 1) * sq) | (y > (rows + 1) * sq)
        return np.where(margin, 120, out)
    return f


def bed_tex(marks, extra=None):
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 4, 4096)
    def f(x, y):
        base = 200 + noise[(np.abs(x * 7 + y * 13).astype(int)) % 4096]
        dark = np.zeros_like(x, bool)
        for mx, my in marks:
            dark |= (np.abs(x - mx) < 0.6) & (np.abs(y - my) < 4)
            dark |= (np.abs(y - my) < 0.6) & (np.abs(x - mx) < 4)
        out = np.where(dark, 45, base)
        if extra is not None:
            out = extra(x, y, out)
        return out
    return f


R_BED = rot(8, -6, 2)


def true_project(pts_xy, z=0.0):
    obj = np.hstack([pts_xy, np.full((len(pts_xy), 1), z)]).astype(np.float64)
    rvec, _ = cv2.Rodrigues(R_BED)
    tvec = -R_BED @ CAM_C
    out, _ = cv2.projectPoints(obj, rvec, tvec, K_TRUE, D_TRUE)
    return out.reshape(-1, 2)


@pytest.fixture(scope="module")
def lens():
    sets = []
    rng = np.random.default_rng(1)
    # aim the board at a 4x3 grid of image positions so the whole frame (corners!) is covered
    aims = [(u, v) for v in (110, 300, 490) for u in (130, 300, 500, 670)]
    for u, v in aims * 2:
        R = rot(rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-20, 20))
        ray = np.array([(u - K_TRUE[0, 2]) / K_TRUE[0, 0], (v - K_TRUE[1, 2]) / K_TRUE[1, 1], 1.0])
        ray /= np.linalg.norm(ray)
        C = np.array([100.0, 70.0, 0.0]) - R.T @ ray * rng.uniform(380, 520)
        img = render(R, C, 0.0, checker_tex())
        c = LensCalibration.find_corners(img)
        if c is not None:
            sets.append(c)
    assert len(sets) >= 12, f"only {len(sets)} boards found"
    cov, _ = calibration_coverage(sets, (W, H))
    assert cov >= 0.9
    return LensCalibration.calibrate(sets, (9, 6), 20.0, (W, H))


def test_lens_calibration_recovers_intrinsics(lens):
    assert lens.rms < 0.5
    assert lens.K[0, 0] == pytest.approx(520, rel=0.02)
    assert lens.K[0, 2] == pytest.approx(405, abs=6)
    # distort(undistort(p)) round-trips
    p = np.array([[50.0, 40.0], [400, 300], [760, 560]])
    assert np.allclose(lens.distort_points(lens.undistort_points(p)), p, atol=0.2)


@pytest.fixture(scope="module")
def aligned(lens):
    targets = alignment_targets(BED, BED)
    img = render(R_BED, CAM_C, 0.0, bed_tex(targets))
    truth = true_project(targets)
    rng = np.random.default_rng(2)
    clicks = truth + rng.uniform(-6, 6, truth.shape)        # sloppy human clicks
    refined = []
    for c in clicks:
        p, ok = refine_mark(img, c)
        assert ok
        refined.append(p)
    refined = np.array(refined)
    assert np.max(np.hypot(*(refined - truth).T)) < 0.6      # snapped to sub-pixel-ish
    und = lens.undistort_points(refined)
    return BedAlignment.fit(und, targets, lens, (W, H)), img


def test_alignment_accuracy_and_pose(aligned):
    align, _ = aligned
    assert align.rms_mm < 0.5
    assert align.cam_height == pytest.approx(400, rel=0.03)
    # camera centre ground projection
    assert align.cam_xy[0] == pytest.approx(200, abs=8)
    assert align.cam_xy[1] == pytest.approx(210, abs=8)


def _mark_center_in(bed_img, ppm, near):
    x, y = int(near[0] * ppm), int(near[1] * ppm)
    p, ok = refine_mark(bed_img, (x, y), radius=int(12 * ppm))
    assert ok
    return np.array(p) / ppm + 0.5 / ppm


def test_rectified_view_places_marks_correctly(lens, aligned):
    align, img = aligned
    ppm = 3.0
    bed = BedRectifier().rectify(img, lens, align, BED, BED, ppm)
    assert bed.shape[:2] == (1200, 1200)
    for t in alignment_targets(BED, BED)[[0, 4, 8]]:
        assert np.hypot(*(_mark_center_in(bed, ppm, t) - t)) < 0.8


def test_thickness_compensation(lens, aligned):
    align, _ = aligned
    thickness = 25.0
    marks = np.array([[60.0, 60.0], [340.0, 70.0], [330.0, 330.0]])
    img = render(R_BED, CAM_C, -thickness, bed_tex(marks))   # material top surface 25 mm up
    ppm = 3.0
    rect = BedRectifier()
    flat = rect.rectify(img, lens, align, BED, BED, ppm, thickness=0.0)
    comp = rect.rectify(img, lens, align, BED, BED, ppm, thickness=thickness)
    c = np.array([200.0, 210.0])
    p0 = c + (marks[0] - c) * 400 / (400 - thickness)      # where parallax puts it uncorrected
    seen_flat = _mark_center_in(flat, ppm, p0)
    err_flat = np.hypot(*(seen_flat - marks[0]))
    err_comp = max(np.hypot(*(_mark_center_in(comp, ppm, m) - m)) for m in marks)
    assert err_comp < 1.0, err_comp
    assert err_flat > 3.0       # without compensation the mark is visibly off


def test_object_detection_with_reference(lens, aligned):
    align, _ = aligned
    def with_part(x, y, out):
        c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
        dx, dy = x - 250, y - 230
        u, v = dx * c + dy * s, -dx * s + dy * c
        return np.where((np.abs(u) < 40) & (np.abs(v) < 25), 150, out)
    empty = render(R_BED, CAM_C, 0.0, bed_tex([]))
    part = render(R_BED, CAM_C, 0.0, bed_tex([], with_part))
    ppm = 2.0
    r = BedRectifier()
    ref = r.rectify(empty, lens, align, BED, BED, ppm)
    cur = r.rectify(part, lens, align, BED, BED, ppm)
    objs = detect_objects(cur, ppm, reference=ref)
    assert len(objs) == 1
    o = objs[0]
    assert o.center[0] == pytest.approx(250, abs=2) and o.center[1] == pytest.approx(230, abs=2)
    assert sorted(o.size) == pytest.approx([50, 80], abs=3)
    assert o.area_mm2 == pytest.approx(4000, rel=0.08)


# ---------------------------------------------------------------- new camera features
from kitsune.camera.vision import CharucoSpec, auto_locate_marks, orientation_bar, find_laser_dot


def board_tex(spec: CharucoSpec, ppmm=8):
    img = spec.board().generateImage((int(spec.squares_x * spec.square_mm * ppmm),
                                      int(spec.squares_y * spec.square_mm * ppmm)), marginSize=0)
    H, W = img.shape
    def f(x, y):
        u = np.clip((x * ppmm).astype(int), 0, W - 1)
        v = np.clip((y * ppmm).astype(int), 0, H - 1)
        inside = (x >= 0) & (y >= 0) & (x < W / ppmm) & (y < H / ppmm)
        return np.where(inside, img[v, u], 235)
    return f


def test_charuco_partial_views_calibrate():
    spec = CharucoSpec(11, 8, 20.0, 15.0)
    rng = np.random.default_rng(5)
    views = []
    aims = [(u, v) for v in (90, 300, 510) for u in (110, 300, 500, 690)]
    for u, v in aims:
        R = rot(rng.uniform(-20, 20), rng.uniform(-20, 20), rng.uniform(-15, 15))
        ray = np.array([(u - K_TRUE[0, 2]) / K_TRUE[0, 0], (v - K_TRUE[1, 2]) / K_TRUE[1, 1], 1.0])
        ray /= np.linalg.norm(ray)
        C = np.array([110.0, 80.0, 0.0]) - R.T @ ray * rng.uniform(330, 420)   # board often partly out of frame
        det = spec.detect(render(R, C, 0.0, board_tex(spec)))
        if det is not None:
            views.append(det)
    assert len(views) >= 9
    assert any(len(v[0]) < 70 for v in views)            # some views really were partial
    cal = LensCalibration.calibrate_views(views, (W, H))
    assert cal.rms < 0.6
    assert cal.K[0, 0] == pytest.approx(520, rel=0.03)


def _marks_scene(R):
    targets = alignment_targets(BED, BED)
    bar = orientation_bar(targets)
    def tex(x, y):
        base = bed_tex(targets)(x, y)
        on_bar = (np.abs(y - bar[0, 1]) < 0.6) & (x > bar[0, 0]) & (x < bar[1, 0])
        return np.where(on_bar, 45, base)
    return targets, render(R, CAM_C, 0.0, tex)


@pytest.mark.parametrize("cam_roll", [0, 180, 90])
def test_auto_locate_marks_any_camera_rotation(lens, cam_roll):
    R = rot(8, -6, 2 + cam_roll)
    targets, img = _marks_scene(R)
    pts, msg = auto_locate_marks(img, targets, 3, lens)
    assert pts is not None, msg
    assert "automatically" in msg
    obj = np.hstack([targets, np.zeros((9, 1))])
    rvec, _ = cv2.Rodrigues(R)
    truth, _ = cv2.projectPoints(obj, rvec, -R @ CAM_C, K_TRUE, D_TRUE)
    assert np.max(np.hypot(*(pts - truth.reshape(-1, 2)).T)) < 1.0


def test_find_laser_dot():
    bg = np.full((300, 400, 3), 120, np.uint8)
    on = bg.copy()
    cv2.circle(on, (250, 140), 4, (60, 60, 255), -1)
    (x, y), ok = find_laser_dot(on, bg)
    assert ok and abs(x - 250) < 1 and abs(y - 140) < 1
    (x, y), ok = find_laser_dot(on)
    assert ok and abs(x - 250) < 1.5
    assert not find_laser_dot(bg, bg)[1]
