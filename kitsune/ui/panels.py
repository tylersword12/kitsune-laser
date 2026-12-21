"""Dock panels: cut layers, shape properties, machine control, camera."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSpinBox,
                               QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

from ..core.gcode import CutSettings, DITHER_MODES
from . import theme
from .settings import PALETTE


def _dspin(lo, hi, val, step=1.0, dec=2, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi); s.setDecimals(dec); s.setSingleStep(step); s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    return s


# ================================================================= layers
class LayersPanel(QWidget):
    assignLayer = Signal(int)          # palette button clicked -> move selection to layer
    layerChanged = Signal(int)         # settings edited
    libraryRequested = Signal()
    saveToLibraryRequested = Signal()
    currentLayerChanged = Signal(int)

    def __init__(self, layers: list[CutSettings]):
        super().__init__()
        self.layers = layers
        self._used: list[int] = []
        self._loading = False
        v = QVBoxLayout(self)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Layer", "Mode", "Speed", "Power", "Passes", "Out"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.currentCellChanged.connect(lambda r, *_: self._select_row(r))
        v.addWidget(self.table, 2)

        box = QGroupBox("Cut settings")
        f = QFormLayout(box)
        f.setVerticalSpacing(4)
        lib_row = QHBoxLayout()
        self.lib_btn = QPushButton("Material library…")
        self.save_lib_btn = QPushButton("Save as preset…")
        lib_row.addWidget(self.lib_btn); lib_row.addWidget(self.save_lib_btn)
        self.lib_btn.clicked.connect(self.libraryRequested.emit)
        self.save_lib_btn.clicked.connect(self.saveToLibraryRequested.emit)
        f.addRow(lib_row)
        self.mode = QComboBox(); self.mode.addItems(["line", "fill", "image"])
        self.speed = _dspin(1, 60000, 1000, 100, 0, " mm/min")
        self.power = _dspin(0, 100, 50, 1, 1, " %")
        self.min_power = _dspin(0, 100, 0, 1, 1, " %")
        self.passes = QSpinBox(); self.passes.setRange(1, 100)
        self.interval = _dspin(0.02, 2, 0.1, 0.01, 3, " mm")
        self.overscan = _dspin(0, 20, 2.5, 0.5, 1, " mm")
        self.bidir = QCheckBox("Bi-directional scanning")
        self.angle = _dspin(-180, 180, 0, 15, 1, " °")
        self.crosshatch = QCheckBox("Cross-hatch (+90° pass)")
        self.indiv = QCheckBox("Fill shapes individually")
        self.kerf = _dspin(0, 2, 0, 0.01, 3, " mm")
        self.kerf.setToolTip("Line mode: outlines grow and holes shrink by half this, so parts come out true to size")
        self.tabs = QSpinBox(); self.tabs.setRange(0, 50)
        self.tab_width = _dspin(0.1, 10, 0.5, 0.1, 2, " mm")
        self.tabs_outer = QCheckBox("Tabs on outer shapes only")
        self.dither = QComboBox(); self.dither.addItems(DITHER_MODES)
        self.invert = QCheckBox("Negative image")
        self.gamma = _dspin(0.2, 5, 1, 0.1, 2)
        self.constant = QCheckBox("Constant power (M3)")
        self.air = QCheckBox("Air assist (M8)")
        self.enabled = QCheckBox("Output enabled")
        self._rows = {}
        for key, label, w in [("mode", "Mode", self.mode), ("speed", "Speed", self.speed),
                              ("power", "Max power", self.power), ("min_power", "Min power", self.min_power),
                              ("passes", "Passes", self.passes), ("interval", "Line interval", self.interval),
                              ("overscan", "Overscan", self.overscan), ("bidir", "", self.bidir),
                              ("angle", "Fill angle", self.angle), ("crosshatch", "", self.crosshatch),
                              ("indiv", "", self.indiv), ("kerf", "Kerf offset", self.kerf),
                              ("tabs", "Tabs / bridges", self.tabs), ("tab_width", "Tab width", self.tab_width),
                              ("tabs_outer", "", self.tabs_outer), ("dither", "Dither", self.dither),
                              ("gamma", "Gamma", self.gamma), ("invert", "", self.invert),
                              ("constant", "", self.constant), ("air", "", self.air), ("enabled", "", self.enabled)]:
            f.addRow(label, w)
            self._rows[key] = (f.labelForField(w), w)
        self._form = f
        for w in (self.mode, self.dither):
            w.currentIndexChanged.connect(self._save_form)
        for w in (self.speed, self.power, self.min_power, self.passes, self.interval, self.overscan, self.gamma,
                  self.angle, self.kerf, self.tabs, self.tab_width):
            w.valueChanged.connect(self._save_form)
        for w in (self.bidir, self.invert, self.constant, self.air, self.enabled, self.crosshatch, self.indiv,
                  self.tabs_outer):
            w.toggled.connect(self._save_form)
        v.addWidget(box, 3)

        pal = QGroupBox("Assign selection to layer")
        g = QGridLayout(pal); g.setSpacing(2)
        for i, c in enumerate(PALETTE):
            b = QToolButton(); b.setFixedSize(22, 18)
            b.setStyleSheet(f"background:{c}; border:1px solid #555;")
            b.setToolTip(f"C{i:02d}")
            b.clicked.connect(lambda _=False, i=i: self.assignLayer.emit(i))
            g.addWidget(b, i // 10, i % 10)
        v.addWidget(pal)
        self.current = 0
        self._load_form(0)

    def refresh(self, used: list[int]):
        self._used = sorted(set(used)) or [self.current]
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._used))
        for r, idx in enumerate(self._used):
            s = self.layers[idx]
            name = QTableWidgetItem(s.name); name.setBackground(QColor(s.color))
            name.setForeground(QColor("white") if QColor(s.color).lightness() < 128 else QColor("black"))
            vals = [name, QTableWidgetItem(s.mode), QTableWidgetItem(f"{s.speed:g}"),
                    QTableWidgetItem(f"{s.power:g}%"), QTableWidgetItem(str(s.passes)),
                    QTableWidgetItem("✓" if s.enabled else "—")]
            for c, it in enumerate(vals):
                self.table.setItem(r, c, it)
        if self.current in self._used:
            self.table.setCurrentCell(self._used.index(self.current), 0)
        self.table.blockSignals(False)

    def _select_row(self, r):
        if 0 <= r < len(self._used):
            self.current = self._used[r]
            self._load_form(self.current)
            self.currentLayerChanged.emit(self.current)

    def select_layer(self, idx):
        self.current = idx
        self._load_form(idx)
        if idx in self._used:
            self.table.setCurrentCell(self._used.index(idx), 0)

    _VISIBLE = {
        "line": {"kerf", "tabs", "tab_width", "tabs_outer"},
        "fill": {"interval", "overscan", "bidir", "angle", "crosshatch", "indiv"},
        "image": {"min_power", "interval", "overscan", "bidir", "dither", "gamma", "invert"},
    }
    _ALWAYS = {"mode", "speed", "power", "passes", "constant", "air", "enabled"}

    def _update_visibility(self):
        show = self._ALWAYS | self._VISIBLE[self.mode.currentText()]
        for key, (label, w) in self._rows.items():
            vis = key in show
            w.setVisible(vis)
            if label is not None:
                label.setVisible(vis)

    def _load_form(self, idx):
        s = self.layers[idx]
        self._loading = True
        self.mode.setCurrentText(s.mode); self.speed.setValue(s.speed); self.power.setValue(s.power)
        self.min_power.setValue(s.min_power); self.passes.setValue(s.passes); self.interval.setValue(s.interval)
        self.overscan.setValue(s.overscan); self.bidir.setChecked(s.bidirectional)
        self.angle.setValue(s.fill_angle); self.crosshatch.setChecked(s.crosshatch); self.indiv.setChecked(s.fill_individually)
        self.kerf.setValue(s.kerf); self.tabs.setValue(s.tabs); self.tab_width.setValue(s.tab_width)
        self.tabs_outer.setChecked(s.tabs_outer_only)
        self.dither.setCurrentText(s.dither); self.invert.setChecked(s.invert); self.gamma.setValue(s.gamma)
        self.constant.setChecked(s.constant_power); self.air.setChecked(s.air_assist); self.enabled.setChecked(s.enabled)
        self._loading = False
        self._update_visibility()

    def reload(self):
        self._load_form(self.current)
        self.refresh(self._used)

    def _save_form(self, *_):
        if self._loading:
            return
        s = self.layers[self.current]
        s.mode = self.mode.currentText(); s.speed = self.speed.value(); s.power = self.power.value()
        s.min_power = self.min_power.value(); s.passes = self.passes.value(); s.interval = self.interval.value()
        s.overscan = self.overscan.value(); s.bidirectional = self.bidir.isChecked()
        s.fill_angle = self.angle.value(); s.crosshatch = self.crosshatch.isChecked()
        s.fill_individually = self.indiv.isChecked(); s.kerf = self.kerf.value(); s.tabs = self.tabs.value()
        s.tab_width = self.tab_width.value(); s.tabs_outer_only = self.tabs_outer.isChecked()
        s.dither = self.dither.currentText(); s.invert = self.invert.isChecked(); s.gamma = self.gamma.value()
        s.constant_power = self.constant.isChecked(); s.air_assist = self.air.isChecked(); s.enabled = self.enabled.isChecked()
        self._update_visibility()
        self.refresh(self._used)
        self.layerChanged.emit(self.current)


# ================================================================= properties
class PropertiesPanel(QWidget):
    changed = Signal(float, float, float, float, float)   # cx, cy, w, h, rot

    def __init__(self):
        super().__init__()
        f = QFormLayout(self)
        self.cx = _dspin(-5000, 5000, 0, 1, 2, " mm")
        self.cy = _dspin(-5000, 5000, 0, 1, 2, " mm")
        self.w = _dspin(0.01, 5000, 10, 1, 2, " mm")
        self.h = _dspin(0.01, 5000, 10, 1, 2, " mm")
        self.rot = _dspin(-360, 360, 0, 5, 1, " °")
        self.lock = QCheckBox("Lock aspect ratio"); self.lock.setChecked(True)
        f.addRow("Center X", self.cx); f.addRow("Center Y", self.cy)
        f.addRow("Width", self.w); f.addRow("Height", self.h); f.addRow("Rotation", self.rot)
        f.addRow("", self.lock)
        self.info = QLabel("No selection"); f.addRow(self.info)
        self._loading = False
        self._aspect = 1.0
        self.cx.valueChanged.connect(self._emit); self.cy.valueChanged.connect(self._emit)
        self.rot.valueChanged.connect(self._emit)
        self.w.valueChanged.connect(lambda v: self._size_changed("w"))
        self.h.valueChanged.connect(lambda v: self._size_changed("h"))
        self.setEnabled(False)

    def show_item(self, item):
        self._loading = True
        if item is None:
            self.setEnabled(False); self.info.setText("No selection")
        else:
            self.setEnabled(True)
            cx, cy = item.center(); w, h = item.size_mm()
            self.cx.setValue(cx); self.cy.setValue(cy); self.w.setValue(w); self.h.setValue(h)
            self.rot.setValue(item.rot)
            self._aspect = w / h if h else 1.0
            self.info.setText(f"{type(item).__name__.replace('Item', '')} on layer C{item.layer:02d}")
        self._loading = False

    def _size_changed(self, which):
        if self._loading:
            return
        if self.lock.isChecked():
            self._loading = True
            if which == "w":
                self.h.setValue(self.w.value() / self._aspect)
            else:
                self.w.setValue(self.h.value() * self._aspect)
            self._loading = False
        self._emit()

    def _emit(self, *_):
        if not self._loading:
            self.changed.emit(self.cx.value(), self.cy.value(), self.w.value(), self.h.value(), self.rot.value())


# ================================================================= machine
class MachinePanel(QWidget):
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)

        conn = QHBoxLayout()
        self.port = QComboBox(); self.port.setMinimumWidth(130)
        self.refresh_btn = QToolButton(); self.refresh_btn.setText("⟳")
        self.baud = QComboBox(); self.baud.addItems(["115200", "250000", "230400", "57600", "9600"])
        self.connect_btn = QPushButton("Connect"); theme.accent(self.connect_btn, "primary")
        for w in (self.port, self.refresh_btn, self.baud, self.connect_btn):
            conn.addWidget(w)
        v.addLayout(conn)

        self.machine_label = QLabel("Machine: Custom")
        self.machine_label.setStyleSheet(f"color:{theme.MUTED};")
        v.addWidget(self.machine_label)
        self.state = QLabel("Disconnected")
        self.state.setStyleSheet(f"font-size:15px; font-weight:bold; padding:4px; color:{theme.MUTED};")
        self.pos = QLabel("X —  Y —")
        self.pos.setStyleSheet(f"font-family:monospace; font-size:14px; color:{theme.TEXT};")
        v.addWidget(self.state); v.addWidget(self.pos)

        g = QGridLayout()
        self.home_btn = QPushButton("⌂ Home"); self.unlock_btn = QPushButton("Unlock $X")
        self.origin_btn = QPushButton("Set origin"); self.clear_origin_btn = QPushButton("Clear origin")
        g.addWidget(self.home_btn, 0, 0); g.addWidget(self.unlock_btn, 0, 1)
        g.addWidget(self.origin_btn, 1, 0); g.addWidget(self.clear_origin_btn, 1, 1)
        v.addLayout(g)

        jog = QGroupBox("Jog")
        jg = QGridLayout(jog)
        self.jog_buttons = {}
        for label, r, c, dx, dy in [("↖", 0, 0, -1, 1), ("↑", 0, 1, 0, 1), ("↗", 0, 2, 1, 1),
                                    ("←", 1, 0, -1, 0), ("→", 1, 2, 1, 0),
                                    ("↙", 2, 0, -1, -1), ("↓", 2, 1, 0, -1), ("↘", 2, 2, 1, -1)]:
            b = QPushButton(label); b.setFixedSize(42, 36)
            jg.addWidget(b, r, c)
            self.jog_buttons[(dx, dy)] = b
        self.stop_jog = QPushButton("■"); self.stop_jog.setFixedSize(42, 36)
        jg.addWidget(self.stop_jog, 1, 1)
        self.step = _dspin(0.01, 500, 10, 1, 2, " mm")
        self.feed = _dspin(10, 20000, 3000, 100, 0, " mm/min")
        jg.addWidget(QLabel("Step"), 0, 3); jg.addWidget(self.step, 0, 4)
        jg.addWidget(QLabel("Speed"), 1, 3); jg.addWidget(self.feed, 1, 4)
        v.addWidget(jog)

        run = QGroupBox("Job")
        rg = QGridLayout(run)
        self.start_from = QComboBox(); self.start_from.addItems(["Absolute coords", "Current position"])
        self.frame_btn = QPushButton("▭ Frame")
        self.preview_btn = QPushButton("Preview")
        self.start_btn = QPushButton("▶ Start"); theme.accent(self.start_btn, "go")
        self.pause_btn = QPushButton("⏸ Pause"); theme.accent(self.pause_btn, "warn")
        self.stop_btn = QPushButton("■ Stop"); theme.accent(self.stop_btn, "danger")
        self.save_gcode_btn = QPushButton("Save G-code…")
        rg.addWidget(QLabel("Start from"), 0, 0); rg.addWidget(self.start_from, 0, 1, 1, 2)
        rg.addWidget(self.frame_btn, 1, 0); rg.addWidget(self.preview_btn, 1, 1); rg.addWidget(self.save_gcode_btn, 1, 2)
        rg.addWidget(self.start_btn, 2, 0); rg.addWidget(self.pause_btn, 2, 1); rg.addWidget(self.stop_btn, 2, 2)
        self.progress = QProgressBar(); rg.addWidget(self.progress, 3, 0, 1, 3)
        self.eta = QLabel(""); rg.addWidget(self.eta, 4, 0, 1, 3)
        v.addWidget(run)
        v.addStretch(1)


class ConsolePanel(QWidget):
    command = Signal(str)

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(3000)
        self.log.setObjectName("console")
        self.input = QLineEdit(); self.input.setPlaceholderText("Send command (e.g. $$, $I, G0 X10)")
        self.input.returnPressed.connect(self._send)
        v.addWidget(self.log); v.addWidget(self.input)

    def _send(self):
        t = self.input.text().strip()
        if t:
            self.command.emit(t)
            self.input.clear()

    def append(self, text):
        self.log.appendPlainText(text)


# ================================================================= camera
class CameraPanel(QWidget):
    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        row = QHBoxLayout()
        self.camera = QComboBox(); self.camera.setMinimumWidth(80)
        self.scan_btn = QToolButton(); self.scan_btn.setText("⟳")
        self.start_btn = QPushButton("Start camera"); theme.accent(self.start_btn, "primary")
        row.addWidget(QLabel("Camera")); row.addWidget(self.camera); row.addWidget(self.scan_btn); row.addWidget(self.start_btn)
        v.addLayout(row)

        self.preview = QLabel("No camera"); self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(150)
        self.preview.setStyleSheet(f"background:#050506; color:{theme.MUTED}; border:1px solid {theme.BORDER}; border-radius:8px;")
        v.addWidget(self.preview)
        self.status = QLabel(""); self.status.setWordWrap(True)
        v.addWidget(self.status)

        cal = QGroupBox("Calibration")
        cg = QVBoxLayout(cal)
        self.lens_btn = QPushButton("1. Lens calibration…")
        self.align_btn = QPushButton("2. Bed alignment…")
        cg.addWidget(self.lens_btn); cg.addWidget(self.align_btn)
        v.addWidget(cal)

        ov = QGroupBox("Overlay")
        f = QFormLayout(ov)
        self.show_overlay = QCheckBox("Show camera on bed"); self.show_overlay.setChecked(True)
        self.live = QCheckBox("Live (continuous)"); self.live.setChecked(True)
        self.update_btn = QPushButton("Update overlay")
        self.opacity = QSlider(Qt.Horizontal); self.opacity.setRange(10, 100); self.opacity.setValue(85)
        self.thickness = _dspin(0, 100, 0, 0.5, 1, " mm")
        self.thickness.setToolTip("Thickness of the material now on the bed. The overlay is re-projected "
                                  "onto its top surface (parallax correction).")
        f.addRow(self.show_overlay); f.addRow(self.live); f.addRow(self.update_btn)
        f.addRow("Opacity", self.opacity); f.addRow("Material thickness", self.thickness)
        v.addWidget(ov)

        det = QGroupBox("Find parts on the bed")
        dg = QFormLayout(det)
        self.ref_btn = QPushButton("Capture empty-bed reference")
        self.detect_btn = QPushButton("Detect objects")
        self.sensitivity = QSpinBox(); self.sensitivity.setRange(5, 120); self.sensitivity.setValue(30)
        self.trace_btn = QPushButton("Add outlines as vectors")
        self.fit_btn = QPushButton("Center + rotate selection onto object")
        self.clear_det_btn = QPushButton("Clear detections")
        dg.addRow(self.ref_btn); dg.addRow("Sensitivity", self.sensitivity); dg.addRow(self.detect_btn)
        dg.addRow(self.trace_btn); dg.addRow(self.fit_btn); dg.addRow(self.clear_det_btn)
        v.addWidget(det)
        v.addStretch(1)
