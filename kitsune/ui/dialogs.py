"""Tool dialogs: offset, trace, material test, material library, rotary, machine library,
GRBL settings editor and print & cut."""
from __future__ import annotations

import json
import math

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainterPath, QTransform
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPushButton, QSlider, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..core import geometry as geo
from ..core import machines as mlib
from ..core import materials as matlib
from ..core.gcode import CutSettings, LayerJob, MachineProfile
from . import theme


def _dspin(lo, hi, val, step=1.0, dec=2, suffix=""):
    s = QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setSingleStep(step); s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


def _buttons(dlg, ok_text="OK"):
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.button(QDialogButtonBox.Ok).setText(ok_text)
    theme.accent(bb.button(QDialogButtonBox.Ok), "primary")
    bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
    return bb


def text_polylines(text: str, height_mm: float, x: float, y: float, family: str = "Arial") -> list[np.ndarray]:
    f = QFont(family); f.setPointSizeF(100)
    path = QPainterPath(); path.addText(0, 0, f, text)
    r = path.boundingRect()
    if r.height() <= 0:
        return []
    s = height_mm / r.height()
    t = QTransform().translate(x, y).scale(s, s).translate(-r.x(), -r.y())
    return [np.array([[p.x(), p.y()] for p in poly]) for poly in path.toSubpathPolygons(t) if poly.size() > 1]


# ================================================================= offset
class OffsetDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Offset shapes")
        f = QFormLayout(self)
        self.distance = _dspin(0.01, 200, 2, 0.5, 2, " mm")
        self.direction = QComboBox(); self.direction.addItems(["Outward", "Inward", "Both"])
        self.join = QComboBox(); self.join.addItems(["round", "miter", "square"])
        self.count = QSpinBox(); self.count.setRange(1, 50)
        self.keep = QCheckBox("Keep original"); self.keep.setChecked(True)
        for lab, w in [("Distance", self.distance), ("Direction", self.direction), ("Corners", self.join),
                       ("Copies", self.count), ("", self.keep)]:
            f.addRow(lab, w)
        f.addRow(_buttons(self, "Offset"))

    def run(self, polys):
        out = []
        dirs = {"Outward": [1], "Inward": [-1], "Both": [1, -1]}[self.direction.currentText()]
        for sgn in dirs:
            for k in range(1, self.count.value() + 1):
                out += geo.offset(polys, sgn * self.distance.value() * k, self.join.currentText())
        return out


# ================================================================= trace
class TraceDialog(QDialog):
    def __init__(self, gray: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Trace image to vectors")
        self.gray = gray
        f = QFormLayout(self)
        self.auto = QCheckBox("Automatic threshold (Otsu)"); self.auto.setChecked(True)
        self.threshold = QSlider(Qt.Horizontal); self.threshold.setRange(1, 254); self.threshold.setValue(128)
        self.invert = QCheckBox("Trace light areas")
        self.smooth = _dspin(0.25, 10, 1.0, 0.25, 2, " px")
        self.min_area = _dspin(1, 100000, 20, 5, 0, " px²")
        self.blur = QSpinBox(); self.blur.setRange(0, 10)
        self.info = QLabel("")
        for lab, w in [("", self.auto), ("Threshold", self.threshold), ("", self.invert), ("Smoothing", self.smooth),
                       ("Ignore specks under", self.min_area), ("Pre-blur", self.blur), ("", self.info)]:
            f.addRow(lab, w)
        f.addRow(_buttons(self, "Trace"))
        for w in (self.auto, self.invert):
            w.toggled.connect(self._preview)
        for w in (self.threshold,):
            w.valueChanged.connect(self._preview)
        for w in (self.smooth, self.min_area, self.blur):
            w.valueChanged.connect(self._preview)
        self._preview()

    def params(self):
        return dict(threshold=-1 if self.auto.isChecked() else self.threshold.value(), invert=self.invert.isChecked(),
                    smooth=self.smooth.value(), min_area_px=self.min_area.value(), blur=self.blur.value())

    def _preview(self, *_):
        self.threshold.setEnabled(not self.auto.isChecked())
        polys = geo.trace_bitmap(self.gray, **self.params())
        self.info.setText(f"{len(polys)} shapes, {sum(len(p) for p in polys)} nodes")

    def run(self):
        return geo.trace_bitmap(self.gray, **self.params())


# ================================================================= material test
class MaterialTestDialog(QDialog):
    """Speed × power grid, each cell with its own settings, labelled. Runs directly (no layers used)."""
    action = Signal(str, list)      # ("preview" | "run" | "save" | "frame", jobs)

    def __init__(self, profile: MachineProfile, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Material test generator")
        self.profile = profile
        g = QGridLayout(self)
        self.mode = QComboBox(); self.mode.addItems(["fill", "line"])
        self.speed_lo = _dspin(10, 60000, 1000, 100, 0, " mm/min"); self.speed_hi = _dspin(10, 60000, 6000, 100, 0, " mm/min")
        self.power_lo = _dspin(1, 100, 10, 5, 0, " %"); self.power_hi = _dspin(1, 100, 100, 5, 0, " %")
        self.rows = QSpinBox(); self.rows.setRange(1, 15); self.rows.setValue(5)
        self.cols = QSpinBox(); self.cols.setRange(1, 15); self.cols.setValue(5)
        self.cell = _dspin(3, 50, 8, 1, 1, " mm"); self.gap = _dspin(0.5, 20, 2, 0.5, 1, " mm")
        self.interval = _dspin(0.02, 1, 0.1, 0.01, 3, " mm"); self.passes = QSpinBox(); self.passes.setRange(1, 20)
        self.x0 = _dspin(0, 2000, 10, 5, 1, " mm"); self.y0 = _dspin(0, 2000, 10, 5, 1, " mm")
        self.label_power = _dspin(1, 100, 15, 1, 0, " %"); self.label_speed = _dspin(10, 60000, 2000, 100, 0, " mm/min")
        self.air = QCheckBox("Air assist")
        form = [("Mode", self.mode), ("Speed from", self.speed_lo), ("to", self.speed_hi), ("Power from", self.power_lo),
                ("to", self.power_hi), ("Speed rows", self.rows), ("Power columns", self.cols), ("Cell size", self.cell),
                ("Gap", self.gap), ("Interval (fill)", self.interval), ("Passes", self.passes),
                ("Position X (canvas)", self.x0), ("Position Y (canvas)", self.y0), ("Label power", self.label_power),
                ("Label speed", self.label_speed), ("", self.air)]
        for i, (lab, w) in enumerate(form):
            g.addWidget(QLabel(lab), i % 8, (i // 8) * 2)
            g.addWidget(w, i % 8, (i // 8) * 2 + 1)
        self.summary = QLabel(""); g.addWidget(self.summary, 8, 0, 1, 4)
        row = QHBoxLayout()
        for name, text, kind in [("preview", "Preview", ""), ("frame", "Frame", ""), ("save", "Save G-code…", ""),
                                 ("run", "▶ Run test", "go")]:
            b = QPushButton(text)
            if kind:
                theme.accent(b, kind)
            b.clicked.connect(lambda _=False, n=name: self.action.emit(n, self.jobs()))
            row.addWidget(b)
        close = QPushButton("Close"); close.clicked.connect(self.reject); row.addWidget(close)
        g.addLayout(row, 9, 0, 1, 4)
        for w in (self.rows, self.cols, self.cell, self.gap):
            w.valueChanged.connect(self._update)
        self._update()

    def _values(self, lo, hi, n):
        return [lo] if n == 1 else [lo + (hi - lo) * i / (n - 1) for i in range(n)]

    def _update(self, *_):
        w = 12 + self.cols.value() * (self.cell.value() + self.gap.value())
        h = 8 + self.rows.value() * (self.cell.value() + self.gap.value())
        self.summary.setText(f"Test size ≈ {w:.0f} × {h:.0f} mm, {self.rows.value() * self.cols.value()} cells")

    def jobs(self) -> list[LayerJob]:
        cell, gap = self.cell.value(), self.gap.value()
        x0, y0 = self.x0.value() + 12, self.y0.value() + 8
        speeds = self._values(self.speed_lo.value(), self.speed_hi.value(), self.rows.value())
        powers = self._values(self.power_lo.value(), self.power_hi.value(), self.cols.value())
        label = LayerJob(CutSettings(name="labels", mode="line", speed=self.label_speed.value(),
                                     power=self.label_power.value()))
        jobs = []
        for j, pw in enumerate(powers):
            label.polylines += text_polylines(f"{pw:.0f}", 2.5, x0 + j * (cell + gap) + cell * 0.2, y0 - 5)
        for i, sp in enumerate(speeds):
            label.polylines += text_polylines(f"{sp:.0f}", 2.0, self.x0.value(), y0 + i * (cell + gap) + cell * 0.35)
            for j, pw in enumerate(powers):
                x, y = x0 + j * (cell + gap), y0 + i * (cell + gap)
                sq = np.array([[x, y], [x + cell, y], [x + cell, y + cell], [x, y + cell], [x, y]], float)
                cs = CutSettings(name=f"S{sp:.0f}/P{pw:.0f}", mode=self.mode.currentText(), speed=sp, power=pw,
                                 passes=self.passes.value(), interval=self.interval.value(), overscan=1.5,
                                 air_assist=self.air.isChecked())
                jobs.append(LayerJob(cs, [sq]))
        return [label] + jobs


# ================================================================= material library
class MaterialLibraryDialog(QDialog):
    def __init__(self, presets: list, optical_w: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Material library")
        self.resize(980, 560)
        self.presets = presets
        self.optical_w = optical_w
        self.chosen = None
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText("Search material, operation, machine…")
        self.power_filter = QComboBox(); self.power_filter.addItems(["All lasers", "≤ 6 W", "7–14 W", "15–30 W", "> 30 W"])
        self.scale = QCheckBox(f"Scale speed to my laser ({optical_w:g} W optical)" if optical_w else
                                "Scale speed to my laser (set a machine first)")
        self.scale.setEnabled(bool(optical_w)); self.scale.setChecked(bool(optical_w))
        for w in (self.search, self.power_filter, self.scale):
            top.addWidget(w)
        v.addLayout(top)
        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(["Material", "Operation", "Thick.", "Laser W", "Mode", "Speed", "Power",
                                              "Passes", "Machine", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.doubleClicked.connect(self._apply)
        v.addWidget(self.table)
        row = QHBoxLayout()
        self.apply_btn = QPushButton("Apply to current layer"); theme.accent(self.apply_btn, "primary")
        self.del_btn = QPushButton("Delete")
        self.imp_btn = QPushButton("Import…"); self.exp_btn = QPushButton("Export…")
        self.mark_btn = QPushButton("Mark as tested")
        for b in (self.apply_btn, self.mark_btn, self.del_btn, self.imp_btn, self.exp_btn):
            row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Close"); close.clicked.connect(self.reject); row.addWidget(close)
        v.addLayout(row)
        self.search.textChanged.connect(self._fill)
        self.power_filter.currentIndexChanged.connect(self._fill)
        self.scale.toggled.connect(self._fill)
        self.apply_btn.clicked.connect(self._apply)
        self.del_btn.clicked.connect(self._delete)
        self.imp_btn.clicked.connect(self._import)
        self.exp_btn.clicked.connect(self._export)
        self.mark_btn.clicked.connect(self._mark)
        self._fill()

    def _visible(self):
        q = self.search.text().lower()
        rng = [(0, 999), (0, 6), (7, 14), (15, 30), (30.01, 999)][self.power_filter.currentIndex()]
        out = []
        for p in self.presets:
            text = f"{p.material} {p.operation} {p.machine} {p.notes}".lower()
            if q and q not in text:
                continue
            if not rng[0] <= p.optical_w <= rng[1]:
                continue
            out.append(p)
        return out

    def _fill(self, *_):
        self.rows = self._visible()
        self.table.setRowCount(len(self.rows))
        for r, p in enumerate(self.rows):
            st = p.scaled_for(self.optical_w) if self.scale.isChecked() else p.settings
            vals = [p.material, p.operation, f"{p.thickness:g} mm" if p.thickness else "—", f"{p.optical_w:g}",
                    st.get("mode", ""), f"{st.get('speed', 0):g}", f"{st.get('power', 0):g}%", str(st.get("passes", 1)),
                    p.machine or "—", "starting point" if p.seed else "tested ✓"]
            for c, val in enumerate(vals):
                it = QTableWidgetItem(val)
                if c == 9:
                    it.setForeground(QColor(theme.AMBER if p.seed else theme.GREEN))
                self.table.setItem(r, c, it)

    def _current(self):
        r = self.table.currentRow()
        return self.rows[r] if 0 <= r < len(self.rows) else None

    def _apply(self, *_):
        p = self._current()
        if p:
            settings = p.scaled_for(self.optical_w) if self.scale.isChecked() else p.settings
            self.chosen = matlib.Preset(**{**p.__dict__, "settings": settings})
            self.accept()

    def _delete(self):
        p = self._current()
        if p and QMessageBox.question(self, "Delete", f"Delete '{p.material} — {p.operation}'?") == QMessageBox.Yes:
            self.presets.remove(p)
            matlib.save(self.presets)
            self._fill()

    def _mark(self):
        p = self._current()
        if p:
            p.seed = False
            p.notes = "Tested on my machine."
            matlib.save(self.presets)
            self._fill()

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import presets", "", "JSON (*.json)")
        if path:
            self.presets += matlib.import_file(path)
            matlib.save(self.presets)
            self._fill()

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export presets", "materials.json", "JSON (*.json)")
        if path:
            matlib.save(self._visible(), path)


class SavePresetDialog(QDialog):
    def __init__(self, machine_name: str, optical_w: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save layer settings as preset")
        f = QFormLayout(self)
        self.material = QLineEdit(); self.material.setPlaceholderText("e.g. 3 mm birch plywood")
        self.operation = QComboBox(); self.operation.setEditable(True); self.operation.addItems(["Cut", "Engrave", "Score", "Photo"])
        self.thickness = _dspin(0, 100, 0, 0.5, 1, " mm")
        self.optical = _dspin(0.5, 200, optical_w or 10, 1, 1, " W")
        self.machine = QLineEdit(machine_name)
        self.notes = QLineEdit()
        for lab, w in [("Material", self.material), ("Operation", self.operation), ("Thickness", self.thickness),
                       ("Laser (optical)", self.optical), ("Machine", self.machine), ("Notes", self.notes)]:
            f.addRow(lab, w)
        f.addRow(_buttons(self, "Save"))


# ================================================================= rotary
class RotaryDialog(QDialog):
    testRotation = Signal(float)

    def __init__(self, profile: MachineProfile, connected: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Rotary setup")
        self.p = profile
        f = QFormLayout(self)
        self.enabled = QCheckBox("Rotary enabled (replaces the Y axis)"); self.enabled.setChecked(profile.rotary_enabled)
        self.kind = QComboBox(); self.kind.addItems(["roller", "chuck"]); self.kind.setCurrentText(profile.rotary_type)
        self.mm_rot = _dspin(1, 10000, profile.rotary_mm_per_rotation, 1, 3, " mm")
        self.mm_rot.setToolTip("How far GRBL thinks Y moved when the rotary turns exactly once. "
                               "Use 'Test one rotation' and adjust until it is a full turn.")
        self.roller = _dspin(1, 500, profile.rotary_roller_diameter, 0.5, 2, " mm")
        self.obj = _dspin(1, 1000, profile.rotary_object_diameter, 0.5, 2, " mm")
        self.info = QLabel("")
        self.test = QPushButton("Test one rotation"); self.test.setEnabled(connected)
        for lab, w in [("", self.enabled), ("Type", self.kind), ("mm per rotation", self.mm_rot),
                       ("Roller diameter", self.roller), ("Object diameter", self.obj), ("", self.info), ("", self.test)]:
            f.addRow(lab, w)
        f.addRow(_buttons(self, "Apply"))
        for w in (self.mm_rot, self.roller, self.obj):
            w.valueChanged.connect(self._update)
        self.kind.currentIndexChanged.connect(self._update)
        self.test.clicked.connect(lambda: self.testRotation.emit(self.mm_rot.value()))
        self._update()

    def _update(self, *_):
        tmp = MachineProfile(rotary_enabled=True, rotary_type=self.kind.currentText(),
                             rotary_mm_per_rotation=self.mm_rot.value(), rotary_roller_diameter=self.roller.value(),
                             rotary_object_diameter=self.obj.value())
        circ = math.pi * self.obj.value()
        self.roller.setEnabled(self.kind.currentText() == "roller")
        self.info.setText(f"Y scale {tmp.rotary_y_scale:.4f} · object circumference {circ:.1f} mm "
                          f"(design height for a full wrap)")

    def apply_to(self, p: MachineProfile):
        p.rotary_enabled = self.enabled.isChecked(); p.rotary_type = self.kind.currentText()
        p.rotary_mm_per_rotation = self.mm_rot.value(); p.rotary_roller_diameter = self.roller.value()
        p.rotary_object_diameter = self.obj.value()


# ================================================================= machine library
class MachineLibraryDialog(QDialog):
    readMachine = Signal()

    def __init__(self, profile: MachineProfile, connected: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Machine library")
        self.resize(820, 560)
        self.lib = mlib.load_library()
        self.profile = profile
        self.detected = None
        v = QVBoxLayout(self)
        row = QHBoxLayout()
        left = QVBoxLayout()
        self.brand = QComboBox()
        brands = sorted({m["brand"] for m in self.lib["machines"]}, key=lambda b: (b != "FoxAlien", b))
        self.brand.addItems(brands)
        self.models = QListWidget()
        left.addWidget(QLabel("Brand")); left.addWidget(self.brand)
        left.addWidget(QLabel("Model")); left.addWidget(self.models)
        row.addLayout(left, 1)
        right = QVBoxLayout()
        self.head = QComboBox()
        right.addWidget(QLabel("Laser head")); right.addWidget(self.head)
        self.details = QLabel(""); self.details.setWordWrap(True); self.details.setTextFormat(Qt.RichText)
        self.details.setOpenExternalLinks(True)
        self.details.setStyleSheet(f"background:{theme.RAISED}; border:1px solid {theme.BORDER}; border-radius:8px; padding:10px;")
        right.addWidget(self.details, 1)
        det = QGroupBox("Auto-detect from the connected laser")
        dv = QVBoxLayout(det)
        self.read_btn = QPushButton("Read settings from machine ($$ / $I)"); self.read_btn.setEnabled(connected)
        theme.accent(self.read_btn, "primary")
        self.det_label = QLabel("Connect to your laser to read its real bed size, S max and speeds.")
        self.det_label.setWordWrap(True)
        self.apply_det = QCheckBox("Also apply the values read from the machine"); self.apply_det.setEnabled(False)
        dv.addWidget(self.read_btn); dv.addWidget(self.det_label); dv.addWidget(self.apply_det)
        right.addWidget(det)
        row.addLayout(right, 2)
        v.addLayout(row)
        v.addWidget(_buttons(self, "Use this machine"))
        self.brand.currentTextChanged.connect(self._fill_models)
        self.models.currentRowChanged.connect(self._model_changed)
        self.head.currentIndexChanged.connect(self._show)
        self.read_btn.clicked.connect(self.readMachine.emit)
        self._fill_models(self.brand.currentText())

    def _fill_models(self, brand):
        self._models = [m for m in self.lib["machines"] if m["brand"] == brand]
        self.models.clear()
        self.models.addItems([m["model"] for m in self._models])
        self.models.setCurrentRow(0)

    @property
    def machine(self):
        r = self.models.currentRow()
        return self._models[r] if 0 <= r < len(self._models) else None

    @property
    def head_id(self):
        return self.head.currentData()

    def _model_changed(self, *_):
        m = self.machine
        self.head.blockSignals(True)
        self.head.clear()
        if m:
            for h in m["heads"]:
                self.head.addItem(self.lib["laser_heads"][h]["name"], h)
            self.head.setCurrentIndex(max(0, m["heads"].index(m["default_head"])))
        self.head.blockSignals(False)
        self._show()

    def _show(self, *_):
        m = self.machine
        if not m:
            return
        h = self.lib["laser_heads"].get(self.head_id or "", {})
        bw, bh = mlib.head_bed(self.lib, m, self.head_id)
        speed = f"{m['max_speed']:g} mm/min" if m.get("max_speed") else "read from $110/$111 on connect"
        lines = [f"<b style='font-size:15px'>{m['brand']} {m['model']}</b>",
                 f"Type: {m['type']} · Firmware: {m['firmware']} · {m['baud']} baud",
                 f"Work area: <b>{bw:g} × {bh:g} mm</b> · Origin: {m['origin']} · S max {m['s_max']}",
                 f"Max speed: {speed}",
                 f"Head: <b>{h.get('name', '')}</b>" + (f" — {h['optical_w']:g} W optical" if h.get("optical_w") else "")
                 + (f", focus {h['focus_mm']} mm" if h.get("focus_mm") else "")]
        if m.get("notes"):
            lines.append(f"<i>{m['notes']}</i>")
        if h.get("notes"):
            lines.append(f"<i>{h['notes']}</i>")
        src = h.get("source") or m.get("source")
        if src:
            lines.append(f"<a style='color:{theme.ACCENT}' href='{src}'>Spec source</a>")
        self.details.setText("<br>".join(lines))

    def select(self, machine_id, head_id=None):
        for m in self.lib["machines"]:
            if m["id"] == machine_id:
                self.brand.setCurrentText(m["brand"])
                self.models.setCurrentRow(self._models.index(m))
                if head_id:
                    i = self.head.findData(head_id)
                    if i >= 0:
                        self.head.setCurrentIndex(i)
                return

    def show_detected(self, settings: dict, build: list):
        det = mlib.interpret(settings, build)
        self.detected = det
        if not settings:
            self.det_label.setText("No reply to $$ — is the machine connected and idle?")
            return
        parts = []
        if det.bed:
            parts.append(f"Bed <b>{det.bed[0]:g} × {det.bed[1]:g} mm</b>")
        if det.s_max:
            parts.append(f"S max <b>{det.s_max:g}</b>")
        if det.max_rate:
            parts.append(f"max rate <b>{det.max_rate:g} mm/min</b>")
        parts.append("laser mode " + ("<b style='color:%s'>ON</b>" % theme.GREEN if det.laser_mode
                                      else "<b style='color:%s'>OFF</b>" % theme.RED))
        ranked = mlib.match_machines(self.lib, det, 3)
        txt = "Read: " + ", ".join(parts)
        if det.build:
            txt += f"<br><span style='color:{theme.MUTED}'>{det.build}</span>"
        for w in det.warnings:
            txt += f"<br><span style='color:{theme.AMBER}'>⚠ {w}</span>"
        if ranked:
            txt += "<br>Best matches: " + ", ".join(f"{m['brand']} {m['model']}" for _, m, _ in ranked)
            self.select(ranked[0][1]["id"], ranked[0][2])
        self.det_label.setTextFormat(Qt.RichText)
        self.det_label.setText(txt)
        self.apply_det.setEnabled(True)
        self.apply_det.setChecked(True)

    def apply(self, profile: MachineProfile) -> list[str]:
        mlib.apply_machine(profile, self.lib, self.machine, self.head_id)
        log = [f"Machine: {profile.name} · {profile.laser_head}"]
        if self.detected and self.apply_det.isChecked():
            log += mlib.apply_detected(profile, self.detected)
        return log


# ================================================================= GRBL settings editor
class GrblSettingsDialog(QDialog):
    def __init__(self, ctl, parent=None):
        super().__init__(parent)
        self.setWindowTitle("GRBL settings")
        self.resize(720, 640)
        self.ctl = ctl
        self.original: dict[int, str] = {}
        v = QVBoxLayout(self)
        warn = QLabel("Changes are written to the controller's memory. Back up first; wrong steps/mm, limits or "
                      "homing values can make the machine move unexpectedly.")
        warn.setWordWrap(True); warn.setStyleSheet(f"color:{theme.AMBER};")
        v.addWidget(warn)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["$", "Setting", "Value", "Unit"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.itemChanged.connect(self._changed)
        v.addWidget(self.table)
        row = QHBoxLayout()
        self.read_btn = QPushButton("Read from machine"); theme.accent(self.read_btn, "primary")
        self.write_btn = QPushButton("Write changed values"); theme.accent(self.write_btn, "warn")
        self.backup_btn = QPushButton("Back up to file…"); self.restore_btn = QPushButton("Load from file…")
        for b in (self.read_btn, self.write_btn, self.backup_btn, self.restore_btn):
            row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Close"); close.clicked.connect(self.reject); row.addWidget(close)
        v.addLayout(row)
        self.status = QLabel(""); v.addWidget(self.status)
        self.read_btn.clicked.connect(self.read)
        self.write_btn.clicked.connect(self.write)
        self.backup_btn.clicked.connect(self.backup)
        self.restore_btn.clicked.connect(self.restore)
        if ctl.grbl_settings:
            self._populate(dict(ctl.grbl_settings))
        else:
            self.read()

    def read(self):
        if not self.ctl.connected:
            self.status.setText("Not connected.")
            return
        self.ctl.request_settings()
        self.status.setText("Reading…")
        QTimer.singleShot(1500, lambda: self._populate(dict(self.ctl.grbl_settings)))

    def _populate(self, settings):
        self.original = dict(settings)
        self.table.blockSignals(True)
        keys = sorted(set(settings) | set(mlib.GRBL_SETTINGS))
        self.table.setRowCount(len(keys))
        for r, k in enumerate(keys):
            name, unit = mlib.GRBL_SETTINGS.get(k, ("(vendor setting)", ""))
            items = [QTableWidgetItem(f"${k}"), QTableWidgetItem(name), QTableWidgetItem(settings.get(k, "")),
                     QTableWidgetItem(unit)]
            for c, it in enumerate(items):
                if c != 2:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)
        self.status.setText(f"{len(settings)} settings read." if settings else "No settings received.")

    def _changed(self, item):
        if item.column() == 2:
            k = int(self.table.item(item.row(), 0).text()[1:])
            changed = item.text().strip() != self.original.get(k, "")
            item.setForeground(QColor(theme.AMBER if changed else theme.TEXT))

    def _edits(self):
        out = {}
        for r in range(self.table.rowCount()):
            k = int(self.table.item(r, 0).text()[1:])
            val = self.table.item(r, 2).text().strip()
            if val and val != self.original.get(k, ""):
                try:
                    float(val)
                except ValueError:
                    continue
                out[k] = val
        return out

    def write(self):
        edits = self._edits()
        if not edits:
            self.status.setText("Nothing changed.")
            return
        if not self.ctl.connected or self.ctl.status.state != "Idle":
            QMessageBox.warning(self, "GRBL", "Connect and wait for Idle before writing settings.")
            return
        lines = "\n".join(f"${k}={v}   ({mlib.GRBL_SETTINGS.get(k, ('',))[0]})" for k, v in edits.items())
        if QMessageBox.question(self, "Write settings?", f"Write these to the controller?\n\n{lines}") != QMessageBox.Yes:
            return
        for k, v in edits.items():
            self.ctl.send(f"${k}={v}")
        self.status.setText(f"Wrote {len(edits)} setting(s). Re-reading…")
        QTimer.singleShot(800, self.read)

    def backup(self):
        path, _ = QFileDialog.getSaveFileName(self, "Back up GRBL settings", "grbl_settings.json", "JSON (*.json)")
        if path:
            with open(path, "w") as f:
                json.dump({str(k): v for k, v in self.original.items()}, f, indent=1)

    def restore(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load GRBL settings", "", "JSON (*.json)")
        if not path:
            return
        with open(path) as f:
            data = {int(k): str(v) for k, v in json.load(f).items()}
        for r in range(self.table.rowCount()):
            k = int(self.table.item(r, 0).text()[1:])
            if k in data:
                self.table.item(r, 2).setText(data[k])
        self.status.setText("Loaded into the table — review the amber values, then Write.")


# ================================================================= print & cut
class PrintCutDialog(QDialog):
    """Align a design to a printed / existing piece using 2+ registration points."""
    pickDesign = Signal(int)
    pickCamera = Signal(int)
    useLaser = Signal(int)
    applyTransform = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Print & cut / align to registration marks")
        self.setModal(False)
        self.resize(520, 380)
        v = QVBoxLayout(self)
        tip = QLabel("1) Select the design. 2) For each registration mark, pick it in the design, then show "
                     "where it physically is — jog the laser onto it, or click it in the camera overlay.")
        tip.setWordWrap(True); v.addWidget(tip)
        self.grid = QGridLayout(); v.addLayout(self.grid)
        self.design = {}
        self.physical = {}
        self.labels = {}
        self.n = 0
        for _ in range(2):
            self._add_row()
        add = QPushButton("+ Add point"); add.clicked.connect(self._add_row); v.addWidget(add)
        self.scale = QCheckBox("Allow scaling (printer shrink / stretch)")
        v.addWidget(self.scale)
        self.result = QLabel(""); v.addWidget(self.result)
        row = QHBoxLayout()
        self.apply_btn = QPushButton("Align design"); theme.accent(self.apply_btn, "primary")
        self.apply_btn.clicked.connect(self._apply)
        close = QPushButton("Close"); close.clicked.connect(self.close)
        row.addWidget(self.apply_btn); row.addStretch(1); row.addWidget(close)
        v.addLayout(row)

    def _add_row(self):
        i = self.n
        self.n += 1
        self.grid.addWidget(QLabel(f"Mark {i + 1}"), i, 0)
        b1 = QPushButton("Pick in design"); b1.clicked.connect(lambda: self.pickDesign.emit(i))
        b2 = QPushButton("Laser is on it"); b2.clicked.connect(lambda: self.useLaser.emit(i))
        b3 = QPushButton("Click in camera"); b3.clicked.connect(lambda: self.pickCamera.emit(i))
        lab = QLabel("—"); lab.setStyleSheet(f"color:{theme.MUTED};")
        for c, w in enumerate((b1, b2, b3, lab), start=1):
            self.grid.addWidget(w, i, c)
        self.labels[i] = lab

    def set_design(self, i, x, y):
        self.design[i] = (x, y)
        self._label(i)

    def set_physical(self, i, x, y):
        self.physical[i] = (x, y)
        self._label(i)

    def _label(self, i):
        d, p = self.design.get(i), self.physical.get(i)
        t = f"design {d[0]:.1f},{d[1]:.1f}" if d else "design ?"
        t += f" → bed {p[0]:.1f},{p[1]:.1f}" if p else " → bed ?"
        self.labels[i].setText(t)
        self.labels[i].setStyleSheet(f"color:{theme.GREEN if d and p else theme.MUTED};")

    def _apply(self):
        idx = [i for i in range(self.n) if i in self.design and i in self.physical]
        if len(idx) < 2:
            self.result.setText("Need at least two complete point pairs.")
            return
        M, rms = geo.similarity_from_points([self.design[i] for i in idx], [self.physical[i] for i in idx],
                                            self.scale.isChecked())
        ang = math.degrees(math.atan2(M[1, 0], M[0, 0]))
        sc = math.hypot(M[0, 0], M[1, 0])
        self.result.setText(f"Rotation {ang:+.2f}°, scale {sc:.4f}" + (f", fit error {rms:.2f} mm" if len(idx) > 2 else ""))
        self.applyTransform.emit(M)
