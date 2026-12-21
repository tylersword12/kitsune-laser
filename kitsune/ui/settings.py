"""Persistent app settings (~/.kitsune/settings.json) and LightBurn-style layer palette."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

from ..core.gcode import CutSettings, MachineProfile

CONFIG_DIR = Path(os.path.expanduser("~")) / ".kitsune"
SETTINGS_FILE = CONFIG_DIR / "settings.json"
CAMERA_FILE = CONFIG_DIR / "camera.json"

PALETTE = [
    "#000000", "#0000FF", "#FF0000", "#00E000", "#D0D000", "#FF8000", "#00E0E0", "#FF00FF",
    "#B4B4B4", "#0000A0", "#A00000", "#00A000", "#A0A000", "#C08000", "#00A0FF", "#A000A0",
    "#808080", "#7D87B9", "#BB7784", "#4A6FE3", "#D33F6A", "#8CD78C", "#F0B98D", "#F6C4E1",
    "#FA9ED4", "#500A78", "#B45A00", "#004754", "#86FA88", "#FFDB66",
]


def default_layers() -> list[CutSettings]:
    return [CutSettings(name=f"C{i:02d}", color=c) for i, c in enumerate(PALETTE)]


@dataclass
class AppSettings:
    machine: MachineProfile = field(default_factory=MachineProfile)
    port: str = ""
    baud: int = 115200
    jog_step: float = 10.0
    jog_feed: float = 3000.0
    camera_index: int = 0
    camera_width: int = 1920
    camera_height: int = 1080
    camera_average: int = 3           # frames averaged to reduce noise
    camera_ppm: float = 2.0           # overlay resolution, pixels per mm
    camera_fps: int = 8
    overlay_opacity: float = 0.85
    material_thickness: float = 0.0   # current material, mm
    alignment_thickness: float = 0.0  # thickness of what the alignment marks were burned on
    start_from: str = "absolute"      # absolute | current
    last_dir: str = ""
    machine_id: str = ""              # machine library entry
    head_id: str = ""
    auto_import: bool = True          # read $$ on connect and apply bed / S max / speeds

    def save(self):
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        SETTINGS_FILE.write_text(json.dumps(d, indent=1))

    @classmethod
    def load(cls) -> "AppSettings":
        try:
            d = json.loads(SETTINGS_FILE.read_text())
        except Exception:
            return cls()
        m = d.pop("machine", {})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        s = cls(**known)
        s.machine = MachineProfile(**{k: v for k, v in m.items() if k in MachineProfile.__dataclass_fields__})
        return s
