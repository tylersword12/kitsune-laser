import math

import numpy as np
import pytest

from kitsune.core import geometry as geo
from kitsune.core.gcode import (CutSettings, LayerJob, MachineProfile, generate, generate_to_file,
                                prepare_raster, DITHER_MODES, job_bounds)


def square(x, y, s):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]], float)


def burn_segments(lines, profile):
    """Parse G-code back into burned segments in canvas coords."""
    x = y = 0.0; s = 0; g = 0; segs = []
    for l in lines:
        if not l or l[0] in ";M":
            continue
        nx, ny = x, y
        for w in l.split():
            c, v = w[0], w[1:]
            try:
                f = float(v)
            except ValueError:
                continue
            if c == "G": g = int(f)
            elif c == "X": nx = f
            elif c == "Y": ny = f
            elif c == "S": s = f
        if (nx, ny) != (x, y) and g == 1 and s > 0:
            segs.append((profile.to_canvas(x, y), profile.to_canvas(nx, ny)))
        x, y = nx, ny
    return segs


P = MachineProfile(origin="rear-left", return_to_origin=False)


def test_boolean_union_and_difference():
    a, b = square(0, 0, 10), square(5, 0, 10)
    u = geo.boolean([a], [b], "union")
    assert len(u) == 1 and abs(geo.area(u[0])) == pytest.approx(150, rel=1e-4)
    d = geo.boolean([a], [b], "difference")
    assert abs(geo.area(d[0])) == pytest.approx(50, rel=1e-4)
    i = geo.boolean([a], [b], "intersection")
    assert abs(geo.area(i[0])) == pytest.approx(50, rel=1e-4)


def test_offset_and_kerf():
    o = geo.offset([square(0, 0, 10)], 1.0, join="miter")
    assert geo.bounds(o) == pytest.approx((-1, -1, 11, 11), abs=1e-3)
    inner = geo.offset([square(0, 0, 10)], -2.0)
    assert geo.bounds(inner) == pytest.approx((2, 2, 8, 8), abs=1e-3)
    # kerf grows the outer, shrinks the hole
    k = geo.kerf_compensate([square(0, 0, 20), square(5, 5, 10)], 0.4)
    areas = sorted(abs(geo.area(p)) for p in k)
    assert len(k) == 2
    assert areas[0] < 100 and areas[1] > 400


def test_tabs_leave_gaps():
    segs = geo.add_tabs(square(0, 0, 100), 4, 2.0)
    assert len(segs) == 4
    assert sum(geo.length(s) for s in segs) == pytest.approx(392, abs=1e-6)


def test_line_job_with_kerf_and_tabs():
    s = CutSettings(mode="line", kerf=0.2, tabs=3, tab_width=1.0)
    g = generate([LayerJob(s, [square(10, 10, 30)])], P)
    segs = burn_segments(g, P)
    pts = np.array([p for seg in segs for p in seg])
    assert pts[:, 0].min() == pytest.approx(9.9, abs=1e-3)
    assert pts[:, 0].max() == pytest.approx(40.1, abs=1e-3)
    total = sum(math.dist(a, b) for a, b in segs)
    assert total == pytest.approx(4 * 30.2 - 3.0, abs=0.05)


def test_fill_angle_stays_inside_shape():
    s = CutSettings(mode="fill", interval=0.5, fill_angle=30, overscan=0)
    g = generate([LayerJob(s, [square(10, 10, 20)])], P)
    segs = burn_segments(g, P)
    assert len(segs) > 30
    pts = np.array([p for seg in segs for p in seg])
    assert pts.min() >= 10 - 1e-3 and pts.max() <= 30 + 1e-3
    # all burn strokes are at 30 degrees
    for a, b in segs[:10]:
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180
        assert ang == pytest.approx(30, abs=0.5)


def test_crosshatch_and_individual_fill():
    base = CutSettings(mode="fill", interval=1.0, overscan=0)
    n1 = len(burn_segments(generate([LayerJob(base, [square(0, 0, 20)])], P), P))
    hatch = CutSettings(mode="fill", interval=1.0, overscan=0, crosshatch=True)
    n2 = len(burn_segments(generate([LayerJob(hatch, [square(0, 0, 20)])], P), P))
    assert n2 == 2 * n1
    indiv = CutSettings(mode="fill", interval=1.0, overscan=0, fill_individually=True)
    g = generate([LayerJob(indiv, [square(0, 0, 10), square(200, 0, 10)])], P)
    xs = [seg[0][0] for seg in burn_segments(g, P)]
    first_far = next(i for i, x in enumerate(xs) if x > 100)
    assert all(x > 100 for x in xs[first_far:])     # finished shape 1 before starting shape 2


def test_long_gaps_use_rapids():
    s = CutSettings(mode="fill", interval=1.0, overscan=1)
    g = generate([LayerJob(s, [square(0, 0, 10), square(200, 0, 10)])], P)
    rapids = [l for l in g if l.startswith("G0")]
    assert len(rapids) >= 20


def test_all_dither_modes():
    grad = np.tile(np.linspace(0, 255, 60).astype(np.uint8), (20, 1))
    for mode in DITHER_MODES:
        burn = prepare_raster(grad, CutSettings(dither=mode))
        assert burn[:, :10].mean() > burn[:, -10:].mean()
        if mode not in ("grayscale",):
            assert set(np.unique(burn)).issubset({0.0, 1.0})
    for mode in ("floyd", "jarvis", "stucki", "atkinson", "sierra"):
        mid = np.full((40, 40), 128, np.uint8)
        assert prepare_raster(mid, CutSettings(dither=mode)).mean() == pytest.approx(0.5, abs=0.08)


def test_rotary_scales_y_only():
    p = MachineProfile(origin="rear-left", rotary_enabled=True, rotary_type="chuck",
                       rotary_mm_per_rotation=100, rotary_object_diameter=80)
    assert p.rotary_y_scale == pytest.approx(100 / (math.pi * 80))
    g = generate([LayerJob(CutSettings(), [np.array([[0, 0], [10, 10]], float)])], p)
    segs = burn_segments(g, MachineProfile(origin="rear-left"))
    (x0, y0), (x1, y1) = segs[0]
    assert x1 - x0 == pytest.approx(10)
    assert y1 - y0 == pytest.approx(10 * p.rotary_y_scale, abs=1e-3)


def test_stream_to_file(tmp_path):
    jobs = [LayerJob(CutSettings(mode="fill", interval=0.5), [square(0, 0, 30)])]
    lines = generate(jobs, P)
    n = generate_to_file(str(tmp_path / "a.gcode"), jobs, P)
    assert n == len(lines)
    assert (tmp_path / "a.gcode").read_text().splitlines() == lines


def test_similarity_and_trace():
    src = np.array([[0, 0], [100, 0], [0, 50]], float)
    a = math.radians(12)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    dst = src @ R.T * 1.01 + [30, 40]
    M, rms = geo.similarity_from_points(src, dst)
    assert rms < 1e-6
    assert M[:, :2] == pytest.approx(R * 1.01, abs=1e-6)
    img = np.full((100, 100), 255, np.uint8)
    import cv2
    cv2.circle(img, (50, 50), 30, 0, -1)
    cv2.circle(img, (50, 50), 10, 255, -1)
    polys = geo.trace_bitmap(img)
    assert len(polys) == 2       # outer ring + hole
    areas = sorted(abs(geo.area(p)) for p in polys)
    assert areas[1] == pytest.approx(math.pi * 30 ** 2, rel=0.05)
