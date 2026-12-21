import time

import numpy as np
import pytest

from kitsune.core.gcode import (CutSettings, LayerJob, MachineProfile, Raster, generate, order_paths,
                                scanline_segments, job_bounds, estimate_time, prepare_raster)
from kitsune.machine.grbl import GrblController


def square(x, y, s):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]], float)


def test_coordinate_flip_front_left():
    p = MachineProfile(bed_w=400, bed_h=400, origin="front-left")
    assert p.to_machine(10, 0) == (10, 400)        # rear of bed = max Y
    assert p.to_machine(10, 400) == (10, 0)
    assert p.to_canvas(*p.to_machine(33, 77)) == (33, 77)


def test_inner_shapes_cut_first():
    outer = square(0, 0, 100)
    inner = square(40, 40, 10)
    out = order_paths([outer, inner])
    assert np.allclose(out[0].min(axis=0), [40, 40])   # the hole goes first


def test_line_gcode_basic():
    job = LayerJob(CutSettings(mode="line", speed=1200, power=50, passes=2), [square(10, 10, 20)])
    g = generate([job], MachineProfile(origin="rear-left", s_max=1000))
    text = "\n".join(g)
    assert "M4 S0" in text and "S500" in text and "F1200" in text
    assert text.count("; pass") == 2
    assert g[-1] == "M2"


def test_fill_scanlines_even_odd():
    outer, hole = square(0, 0, 10), square(3, 3, 4)
    rows = list(scanline_segments([outer, hole], 1.0))
    assert len(rows) == 10
    y, segs = rows[5]                       # y = 5.5 passes through the hole
    assert len(segs) == 2
    assert segs[0] == pytest.approx((0, 3)) and segs[1] == pytest.approx((7, 10))


def test_fill_gcode_has_overscan():
    job = LayerJob(CutSettings(mode="fill", interval=1, overscan=3, power=100), [square(10, 10, 5)])
    g = generate([job], MachineProfile(origin="rear-left", return_to_origin=False))
    xs = [float(w[1:]) for l in g for w in l.split() if w.startswith("X")]
    assert min(xs) == pytest.approx(7) and max(xs) == pytest.approx(18)


def test_raster_runs_and_dither_modes():
    grad = np.tile(np.linspace(0, 255, 50).astype(np.uint8), (10, 1))
    for mode in ("threshold", "ordered", "floyd", "grayscale"):
        burn = prepare_raster(grad, CutSettings(dither=mode))
        assert burn.shape == grad.shape
        assert burn[:, 0].mean() > burn[:, -1].mean()     # dark side burns more
    img = np.full((4, 20), 255, np.uint8)
    img[1, 5:10] = 0
    job = LayerJob(CutSettings(mode="image", interval=0.5, dither="threshold", power=80, overscan=0),
                   rasters=[Raster(img, 0, 0, 0.5)])
    g = generate([job], MachineProfile(origin="rear-left"))
    burns = [l for l in g if "S800" in l]
    assert len(burns) == 1 and "X5" in burns[0]


def test_bounds_and_estimate():
    job = LayerJob(CutSettings(), [square(5, 6, 10)])
    assert job_bounds([job]) == (5, 6, 15, 16)
    g = generate([job], MachineProfile())
    assert estimate_time(g) > 0


def test_grbl_streaming_with_simulator():
    c = GrblController(status_interval=0.05)
    done, statuses = [], []
    c.on_job_done = lambda p: done.append(p)
    c.on_status = lambda s: statuses.append(s.state)
    c.connect("SIMULATOR")
    try:
        lines = [f"G1 X{i} Y{i} F1000 S100" for i in range(300)]
        c.run_job(lines)
        t0 = time.time()
        while not done and time.time() - t0 < 10:
            time.sleep(0.02)
        assert done and done[0].acked == 300 and not done[0].errors
        assert statuses
        time.sleep(0.2)   # let a fresh status report arrive
        assert c.status.wpos[0] == pytest.approx(299, abs=1e-6)
        c.jog(dx=5)
        time.sleep(0.3)
        assert c.status.mpos[0] == pytest.approx(304)
    finally:
        c.disconnect()


def test_grbl_pauses_on_error():
    c = GrblController(status_interval=0.05)
    alarms = []
    c.on_alarm = alarms.append
    c.connect("SIMULATOR")
    try:
        c.run_job(["G1 X1", "BADCMD", "G1 X2"] + ["G1 X3"] * 50)
        time.sleep(0.5)
        assert alarms and "error:20" in alarms[0]
        assert c.port.hold
        c.stop()
        assert not c.progress.running
    finally:
        c.disconnect()


def test_svg_import_closes_shapes(tmp_path):
    from kitsune.core.importers import import_svg
    f = tmp_path / "t.svg"
    f.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="50mm" viewBox="0 0 100 50">'
                 '<circle cx="25" cy="25" r="20"/><path d="M60 10 L90 10 L75 40 Z"/></svg>')
    polys = import_svg(str(f))
    assert len(polys) == 2
    tri = polys[1]
    assert len(tri) == 4 and np.allclose(tri[0], tri[-1])
    circle = polys[0]
    r = np.hypot(circle[:, 0] - 25, circle[:, 1] - 25)
    assert np.allclose(r, 20, atol=0.15)
