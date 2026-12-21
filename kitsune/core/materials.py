"""Material / cut-settings library (~/.kitsune/materials.json), seeded with starting points."""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .gcode import CutSettings

LIBRARY_FILE = Path(os.path.expanduser("~")) / ".kitsune" / "materials.json"

# fields of CutSettings that a preset carries (not name/colour/enabled)
PRESET_FIELDS = ["mode", "speed", "power", "min_power", "passes", "interval", "overscan", "bidirectional",
                 "fill_angle", "crosshatch", "fill_individually", "kerf", "tabs", "tab_width", "dither",
                 "invert", "gamma", "constant_power", "air_assist"]


@dataclass
class Preset:
    material: str
    operation: str                 # Cut | Engrave | Score | Photo
    thickness: float = 0.0
    optical_w: float = 10.0        # laser class this was dialled in for
    machine: str = ""              # free text, e.g. "FoxAlien Masuter Pro + 80W"
    settings: dict = field(default_factory=dict)
    notes: str = ""
    seed: bool = False             # starting point from the app, not tested on your machine
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    def apply_to(self, cs: CutSettings) -> CutSettings:
        for k, v in self.settings.items():
            if k in PRESET_FIELDS:
                setattr(cs, k, v)
        return cs

    @classmethod
    def from_layer(cls, cs: CutSettings, **kw) -> "Preset":
        return cls(settings={k: getattr(cs, k) for k in PRESET_FIELDS}, **kw)

    def scaled_for(self, optical_w: float) -> dict:
        """Rough translation to another laser power: keep energy per mm (speed ∝ power)."""
        s = dict(self.settings)
        if optical_w and self.optical_w and abs(optical_w - self.optical_w) > 0.5:
            ratio = optical_w / self.optical_w
            s["speed"] = round(s.get("speed", 1000) * ratio, -1)
        return s


def _seed() -> list[Preset]:
    out = []

    def add(material, op, t, w, **settings):
        out.append(Preset(material, op, t, w, settings=settings, seed=True,
                          notes="Starting point only — run a material test on your machine."))
    for w, k in ((5.5, 0.55), (10, 1.0), (20, 2.0)):
        add("Basswood plywood", "Cut", 3, w, mode="line", speed=round(400 * k, -1), power=100, passes=1 if w >= 10 else 2,
            air_assist=True)
        add("Plywood", "Cut", 6, w, mode="line", speed=round(180 * k, -1), power=100, passes=2 if w < 20 else 1,
            air_assist=True)
        add("Wood (light)", "Engrave", 0, w, mode="fill", speed=round(3000 * k, -2), power=35, interval=0.1,
            overscan=2.5)
        add("Wood (light)", "Score", 0, w, mode="line", speed=round(2500 * k, -2), power=25)
        add("Wood (light)", "Photo", 0, w, mode="image", speed=round(3000 * k, -2), power=40, min_power=0,
            interval=0.1, dither="jarvis")
        add("Cardboard", "Cut", 2, w, mode="line", speed=round(1200 * k, -2), power=70, air_assist=True)
        add("Leather (veg-tan)", "Engrave", 0, w, mode="fill", speed=round(4000 * k, -2), power=20, interval=0.08)
        add("Black acrylic (cast)", "Cut", 3, w, mode="line", speed=round(120 * k, -1), power=100, passes=2,
            air_assist=True)
        add("Anodized aluminium", "Engrave", 0, w, mode="fill", speed=round(1500 * k, -2), power=90, interval=0.05)
        add("Slate", "Engrave", 0, w, mode="fill", speed=round(2500 * k, -2), power=60, interval=0.1)
    return out


def load() -> list[Preset]:
    if LIBRARY_FILE.exists():
        try:
            data = json.loads(LIBRARY_FILE.read_text(encoding="utf-8"))
            return [Preset(**d) for d in data]
        except Exception as exc:
            print("materials library:", exc)
    return _seed()


def save(presets: list[Preset], path: Path | str = LIBRARY_FILE):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(x) for x in presets], indent=1), encoding="utf-8")


def import_file(path) -> list[Preset]:
    return [Preset(**{**d, "id": uuid.uuid4().hex[:10]}) for d in json.loads(Path(path).read_text(encoding="utf-8"))]
