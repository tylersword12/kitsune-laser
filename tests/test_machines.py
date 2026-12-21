import time

import pytest

from kitsune.core import machines, materials
from kitsune.core.gcode import CutSettings, MachineProfile, LayerJob, generate_to_file
from kitsune.machine.grbl import GrblController
import numpy as np


def test_library_is_complete_and_valid():
    lib = machines.load_library()
    fox = [m for m in lib["machines"] if m["brand"] == "FoxAlien"]
    others = {m["brand"] + " " + m["model"] for m in lib["machines"] if m["brand"] != "FoxAlien"}
    assert len(fox) >= 20 and len(others) == 10
    for m in lib["machines"]:
        assert m["bed"][0] > 0 and m["bed"][1] > 0
        assert m["default_head"] in m["heads"]
        for h in m["heads"]:
            assert h in lib["laser_heads"], h
    assert lib["laser_heads"]["foxalien-80w"]["optical_w"] == 20


def test_apply_machine_uses_head_bed():
    lib = machines.load_library()
    ray5 = next(m for m in lib["machines"] if m["id"] == "longer-ray5")
    p = machines.apply_machine(MachineProfile(), lib, ray5, "ray5-20w")
    assert (p.bed_w, p.bed_h) == (400, 365) and p.optical_watts == 20


def test_auto_detect_from_simulator_and_match():
    c = GrblController(status_interval=0.05)
    c.connect("SIMULATOR")
    try:
        c.request_settings()
        t0 = time.time()
        while (130 not in c.grbl_settings or not c.build_info) and time.time() - t0 < 3:
            time.sleep(0.02)
        det = machines.interpret(c.grbl_settings, c.build_info)
        assert det.bed == (400, 400) and det.s_max == 1000 and det.laser_mode
        p = MachineProfile(bed_w=100, bed_h=100)
        log = machines.apply_detected(p, det)
        assert (p.bed_w, p.bed_h) == (400, 400) and log
        ranked = machines.match_machines(machines.load_library(), det)
        assert ranked[0][1]["bed"] == [400, 400] or tuple(machines.head_bed(machines.load_library(), ranked[0][1], ranked[0][2])) == (400, 400)
    finally:
        c.disconnect()


def test_vendor_keywords_win():
    det = machines.interpret({130: "400", 131: "400", 30: "1000", 32: "1"}, ["[VER:1.1f.ORTUR OLM3:]"])
    assert machines.match_machines(machines.load_library(), det)[0][1]["brand"] == "Ortur"
    det = machines.interpret({130: "400", 131: "400", 32: "0"}, [])
    assert any("Laser mode is OFF" in w for w in det.warnings)


def test_stream_job_from_disk(tmp_path):
    path = tmp_path / "job.gcode"
    sq = np.array([[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]], float)
    n = generate_to_file(str(path), [LayerJob(CutSettings(mode="fill", interval=0.5), [sq])],
                         MachineProfile(origin="rear-left"))
    c = GrblController(status_interval=0.05)
    done = []
    c.on_job_done = done.append
    c.connect("SIMULATOR")
    try:
        c.port.line_delay = 0
        c.run_job_file(str(path))
        t0 = time.time()
        while not done and time.time() - t0 < 20:
            time.sleep(0.02)
        assert done and done[0].acked == done[0].total
        assert done[0].total == n - sum(1 for l in path.read_text().splitlines() if l.startswith(";"))
    finally:
        c.disconnect()


def test_material_presets_roundtrip(tmp_path):
    seeds = materials.load()
    assert len(seeds) >= 30
    p = seeds[0]
    cs = p.apply_to(CutSettings())
    assert cs.mode == p.settings["mode"]
    custom = materials.Preset.from_layer(CutSettings(speed=1234), material="Oak", operation="Engrave")
    materials.save([custom], tmp_path / "m.json")
    back = materials.import_file(tmp_path / "m.json")
    assert back[0].settings["speed"] == 1234
    assert p.scaled_for(p.optical_w * 2)["speed"] == pytest.approx(p.settings["speed"] * 2, abs=10)
