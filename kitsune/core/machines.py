"""Machine library + automatic import of a connected machine's GRBL settings."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .gcode import MachineProfile

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
USER_LIBRARY = Path(os.path.expanduser("~")) / ".kitsune" / "machines_user.json"

GRBL_SETTINGS = {
    0: ("Step pulse time", "µs"), 1: ("Step idle delay", "ms"), 2: ("Step pulse invert", "mask"),
    3: ("Step direction invert", "mask"), 4: ("Invert step enable pin", "bool"),
    5: ("Invert limit pins", "bool"), 6: ("Invert probe pin", "bool"), 10: ("Status report options", "mask"),
    11: ("Junction deviation", "mm"), 12: ("Arc tolerance", "mm"), 13: ("Report in inches", "bool"),
    20: ("Soft limits enable", "bool"), 21: ("Hard limits enable", "bool"), 22: ("Homing cycle enable", "bool"),
    23: ("Homing direction invert", "mask"), 24: ("Homing locate feed rate", "mm/min"),
    25: ("Homing search seek rate", "mm/min"), 26: ("Homing switch debounce", "ms"),
    27: ("Homing switch pull-off", "mm"), 30: ("Maximum spindle/laser S value", "S"),
    31: ("Minimum spindle/laser S value", "S"), 32: ("Laser mode enable", "bool"),
    100: ("X steps/mm", "steps/mm"), 101: ("Y steps/mm", "steps/mm"), 102: ("Z steps/mm", "steps/mm"),
    110: ("X max rate", "mm/min"), 111: ("Y max rate", "mm/min"), 112: ("Z max rate", "mm/min"),
    120: ("X acceleration", "mm/s²"), 121: ("Y acceleration", "mm/s²"), 122: ("Z acceleration", "mm/s²"),
    130: ("X max travel", "mm"), 131: ("Y max travel", "mm"), 132: ("Z max travel", "mm"),
}

VENDOR_KEYWORDS = {
    "FoxAlien": ["FOXALIEN", "FOX"], "Ortur": ["ORTUR", "OLM"], "xTool": ["XTOOL", "MAKEBLOCK"],
    "Sculpfun": ["SCULPFUN"], "Atomstack": ["ATOMSTACK"], "TwoTrees": ["TWOTREES", "TWO TREES"],
    "Longer": ["LONGER"], "Creality": ["CREALITY", "FALCON"], "Elegoo": ["ELEGOO", "PHECDA"],
    "Snapmaker": ["SNAPMAKER"],
}


def load_library() -> dict:
    with open(DATA_DIR / "machines.json", encoding="utf-8") as f:
        lib = json.load(f)
    if USER_LIBRARY.exists():       # user-added machines/heads override or extend
        try:
            user = json.loads(USER_LIBRARY.read_text(encoding="utf-8"))
            lib["laser_heads"].update(user.get("laser_heads", {}))
            ids = {m["id"] for m in user.get("machines", [])}
            lib["machines"] = [m for m in lib["machines"] if m["id"] not in ids] + user.get("machines", [])
        except Exception as exc:
            print("user machine library:", exc)
    return lib


def head_bed(lib, machine: dict, head_id: Optional[str]):
    head = lib["laser_heads"].get(head_id or "", {})
    return tuple(head.get("bed") or machine["bed"])


def apply_machine(profile: MachineProfile, lib: dict, machine: dict, head_id: Optional[str] = None) -> MachineProfile:
    head_id = head_id or machine.get("default_head")
    head = lib["laser_heads"].get(head_id or "", {})
    profile.bed_w, profile.bed_h = head_bed(lib, machine, head_id)
    profile.origin = machine.get("origin", "front-left")
    profile.s_max = float(machine.get("s_max", 1000))
    if machine.get("max_speed"):
        profile.max_speed = float(machine["max_speed"])
        profile.travel_speed = min(float(machine["max_speed"]), 12000.0)
    profile.name = f"{machine['brand']} {machine['model']}"
    profile.laser_head = head.get("name", "")
    profile.optical_watts = float(head.get("optical_w") or 0)
    return profile


# ---------------------------------------------------------------- auto-detect
@dataclass
class Detected:
    bed: Optional[tuple[float, float]]
    s_max: Optional[float]
    max_rate: Optional[float]
    laser_mode: Optional[bool]
    inches: bool
    homing: Optional[bool]
    build: str
    warnings: list[str]


def interpret(settings: dict[int, str], build_info: list[str]) -> Detected:
    def num(k):
        try:
            return float(settings[k])
        except (KeyError, ValueError):
            return None
    bx, by = num(130), num(131)
    warn = []
    lm = num(32)
    if lm is not None and lm != 1:
        warn.append("Laser mode is OFF ($32=0): the laser will pause at every power change. Set $32=1.")
    if num(13) == 1:
        warn.append("Machine reports in inches ($13=1). Set $13=0.")
    rate = None
    if num(110) and num(111):
        rate = min(num(110), num(111))
    if num(30) is not None and num(30) not in (255, 1000, 10000):
        warn.append(f"Unusual S max ($30={num(30):g}); make sure it matches your laser driver.")
    return Detected(bed=(bx, by) if bx and by else None, s_max=num(30), max_rate=rate,
                    laser_mode=None if lm is None else lm == 1, inches=num(13) == 1,
                    homing=None if num(22) is None else num(22) == 1,
                    build=" ".join(build_info), warnings=warn)


def match_machines(lib: dict, det: Detected, limit: int = 5):
    """Rank library entries against what the controller reported. Returns [(score, machine, head_id)]."""
    build = det.build.upper()
    vendor_hits = {v for v, keys in VENDOR_KEYWORDS.items() if any(k in build for k in keys)}
    ranked = []
    for m in lib["machines"]:
        for h in m["heads"]:
            score = 0.0
            if det.bed:
                w, hh = head_bed(lib, m, h)
                err = abs(w - det.bed[0]) + abs(hh - det.bed[1])
                score += max(0.0, 50.0 - err)          # 50 points for an exact bed match
            if m["brand"] in vendor_hits:
                score += 40
            if det.max_rate and m.get("max_speed"):
                score += max(0.0, 10.0 - abs(m["max_speed"] - det.max_rate) / 1000.0)
            ranked.append((score, m, h))
    ranked.sort(key=lambda t: -t[0])
    # keep one entry per machine (its best head)
    seen, out = set(), []
    for s, m, h in ranked:
        if m["id"] in seen:
            continue
        seen.add(m["id"])
        out.append((s, m, h))
        if len(out) >= limit:
            break
    return out


def apply_detected(profile: MachineProfile, det: Detected) -> list[str]:
    """Copy hard facts from the controller into the profile. Returns a change log."""
    log = []
    if det.bed:
        profile.bed_w, profile.bed_h = det.bed
        log.append(f"Bed {det.bed[0]:g} × {det.bed[1]:g} mm (from $130/$131)")
    if det.s_max:
        profile.s_max = det.s_max
        log.append(f"S max {det.s_max:g} (from $30)")
    if det.max_rate:
        profile.max_speed = det.max_rate
        profile.travel_speed = det.max_rate
        log.append(f"Max rate {det.max_rate:g} mm/min (from $110/$111)")
    return log
