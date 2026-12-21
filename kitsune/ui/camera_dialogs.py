"""Lens calibration and bed alignment wizards."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QFont
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QSpinBox, QVBoxLayout, QCheckBox, QComboBox, QGroupBox)

from ..camera.vision import (BedAlignment, CharucoSpec, LensCalibration, alignment_targets, auto_locate_marks,
                             calibration_coverage, checkerboard_image, cross_polylines, find_laser_dot,
                             orientation_bar, refine_mark)
from . import theme
from ..core.gcode import CutSettings, LayerJob, generate


def bgr_to_qimage(img: np.ndarray) -> QImage:
    if img.ndim == 2:
        h, w = img.shape
        return QImage(img.data, w, h, img.strides[0], QImage.Format_Grayscale8).copy()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()


# ================================================================= lens
class LensCalibrationDialog(QDialog):
    """Show a printed board to the camera in many positions; auto-capture when it's found somewhere new,
    with a coverage map so you know which parts of the frame still need it.
    ChArUco boards work even when partly out of frame — the easiest way to cover the corners."""

    def __init__(self, stream, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Lens calibration")
        self.resize(1000, 740)
        self.stream = stream
        self.views: list[tuple[np.ndarray, np.ndarray]] = []    # (object pts, image pts)
        self.result: LensCalibration | None = None
        self.image_size = None

        v = QVBoxLayout(self)
        tip = QLabel("Print the board (flat, on card), lay or hold it under the camera and move it around — "
                     "cover every part of the frame, especially the corners, and tilt it a little. "
                     "Green cells = covered.")
        tip.setWordWrap(True)
        v.addWidget(tip)
        self.view = QLabel(); self.view.setAlignment(Qt.AlignCenter); self.view.setMinimumSize(800, 480)
        self.view.setStyleSheet("background:#050506; border-radius:8px;")
        v.addWidget(self.view, 1)

        row = QHBoxLayout()
        self.kind = QComboBox(); self.kind.addItems(["ChArUco (recommended)", "Checkerboard"])
        self.cols = QSpinBox(); self.cols.setRange(3, 30); self.cols.setValue(11)
        self.rows = QSpinBox(); self.rows.setRange(3, 30); self.rows.setValue(8)
        self.square = QDoubleSpinBox(); self.square.setRange(1, 200); self.square.setValue(20); self.square.setSuffix(" mm")
        self.auto = QCheckBox("Auto-capture"); self.auto.setChecked(True)
        self.wide = QCheckBox("Wide-angle model"); self.wide.setChecked(True)
        self.size_label = QLabel("Squares")
        for w in (self.kind, self.size_label, self.cols, QLabel("×"), self.rows, QLabel("Square"), self.square,
                  self.auto, self.wide):
            row.addWidget(w)
        row.addStretch(1)
        v.addLayout(row)
        self.kind.currentIndexChanged.connect(self._kind_changed)

        row2 = QHBoxLayout()
        self.capture_btn = QPushButton("Capture now")
        self.reset_btn = QPushButton("Reset")
        self.pattern_btn = QPushButton("Save printable pattern…")
        self.calib_btn = QPushButton("Calibrate"); theme.accent(self.calib_btn, "primary")
        self.status = QLabel("0 views")
        for w in (self.capture_btn, self.reset_btn, self.pattern_btn, self.calib_btn, self.status):
            row2.addWidget(w)
        row2.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept); bb.rejected.connect(self.reject)
        row2.addWidget(bb)
        v.addLayout(row2)

        self.capture_btn.clicked.connect(lambda: self._capture(force=True))
        self.reset_btn.clicked.connect(self._reset)
        self.pattern_btn.clicked.connect(self._save_pattern)
        self.calib_btn.clicked.connect(self._calibrate)
        self._frame, self._det = None, None
        self.timer = QTimer(self); self.timer.timeout.connect(self._tick); self.timer.start(150)

    @property
    def charuco(self) -> bool:
        return self.kind.currentIndex() == 0

    @property
    def spec(self) -> CharucoSpec:
        return CharucoSpec(self.cols.value(), self.rows.value(), self.square.value(), self.square.value() * 0.75)

    @property
    def pattern(self):
        return (self.cols.value(), self.rows.value())

    def _kind_changed(self, *_):
        if self.charuco:
            self.size_label.setText("Squares"); self.cols.setValue(11); self.rows.setValue(8)
        else:
            self.size_label.setText("Inner corners"); self.cols.setValue(9); self.rows.setValue(6)
        self._reset()

    def _detect(self, frame):
        if self.charuco:
            return self.spec.detect(frame)
        small_scale = min(1.0, 960 / max(frame.shape[1], 1))
        small = cv2.resize(frame, None, fx=small_scale, fy=small_scale) if small_scale < 1 else frame
        corners = LensCalibration.find_corners(small, self.pattern)
        if corners is None:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        full = (corners / small_scale).astype(np.float32).reshape(-1, 1, 2)
        full = cv2.cornerSubPix(gray, full, (11, 11), (-1, -1),
                                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)).reshape(-1, 2)
        objp = np.zeros((self.pattern[0] * self.pattern[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.pattern[0], 0:self.pattern[1]].T.reshape(-1, 2) * self.square.value()
        return objp, full

    def _tick(self):
        frame = self.stream.latest() if self.stream else None
        if frame is None:
            self.view.setText("Start the camera first (Camera panel)")
            return
        self.image_size = (frame.shape[1], frame.shape[0])
        det = self._detect(frame)
        self._frame, self._det = frame, det
        s = min(1.0, 960 / frame.shape[1])
        disp = cv2.resize(frame, None, fx=s, fy=s) if s < 1 else frame.copy()
        _, hit = calibration_coverage([v[1] for v in self.views], self.image_size) if self.views \
            else (0, np.zeros((3, 4), bool))
        gh, gw = hit.shape
        ch, cw = disp.shape[0] / gh, disp.shape[1] / gw
        overlay = disp.copy()
        for y in range(gh):
            for x in range(gw):
                col = (94, 197, 34) if hit[y, x] else (68, 68, 239)
                cv2.rectangle(overlay, (int(x * cw), int(y * ch)), (int((x + 1) * cw), int((y + 1) * ch)), col, -1)
        disp = cv2.addWeighted(overlay, 0.16, disp, 0.84, 0)
        if det is not None:
            for x, y in det[1] * s:
                cv2.circle(disp, (int(x), int(y)), 3, (246, 130, 59), -1)
            if self.auto.isChecked():
                self._capture(force=False)
        self.view.setPixmap(QPixmap.fromImage(bgr_to_qimage(disp)).scaled(
            self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _capture(self, force):
        if self._det is None:
            if force:
                self.status.setText("No board visible")
            return
        obj, img = self._det
        if not force:
            centre, span = img.mean(axis=0), np.ptp(img, axis=0).mean()
            for _, prev in self.views:
                if (np.hypot(*(prev.mean(axis=0) - centre)) < 0.08 * max(self.image_size)
                        and abs(np.ptp(prev, axis=0).mean() - span) < 0.1 * span):
                    return
        self.views.append((obj.copy(), img.copy()))
        cov, _ = calibration_coverage([v[1] for v in self.views], self.image_size)
        self.status.setText(f"{len(self.views)} views · coverage {cov * 100:.0f}%")

    def _reset(self):
        self.views.clear(); self.result = None
        self.status.setText("0 views")

    def _save_pattern(self):
        name = "charuco.png" if self.charuco else "checkerboard.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save calibration pattern", name, "PNG (*.png)")
        if path:
            img = self.spec.image(300) if self.charuco else checkerboard_image(self.pattern, self.square.value(), dpi=300)
            cv2.imencode(".png", img)[1].tofile(path)
            QMessageBox.information(self, "Pattern saved",
                                    f"Print at 100% scale (300 DPI). Measure a square afterwards and enter the "
                                    f"real size above if it differs from {self.square.value():g} mm.")

    def _calibrate(self):
        if len(self.views) < 8:
            QMessageBox.warning(self, "Need more views", "Capture at least 8 views (15–25 is better).")
            return
        self.result = LensCalibration.calibrate_views(self.views, self.image_size, wide_angle=self.wide.isChecked())
        cov, _ = calibration_coverage([v[1] for v in self.views], self.image_size)
        quality = "excellent" if self.result.rms < 0.4 else "good" if self.result.rms < 0.8 else "poor — recapture"
        self.status.setText(f"RMS {self.result.rms:.3f} px ({quality}) · used {self.result.views_used}, "
                            f"dropped {self.result.views_dropped} · coverage {cov * 100:.0f}%")

    def _accept(self):
        if self.result is None:
            self._calibrate()
        if self.result is not None:
            self.timer.stop()
            self.accept()


# ================================================================= alignment
class _ClickView(QGraphicsView):
    clicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self._pix = None
        self.marks: list[tuple[float, float, int, bool]] = []
        self.predicted: list[tuple[float, float, int]] = []

    def set_image(self, qimg):
        self.scene().clear()
        self._pix = self.scene().addPixmap(QPixmap.fromImage(qimg))
        self.scene().setSceneRect(QRectF(qimg.rect()))
        self.fitInView(self._pix, Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and e.modifiers() == Qt.NoModifier and self._pix is not None:
            p = self.mapToScene(e.position().toPoint())
            self.clicked.emit(p.x(), p.y())
            return
        super().mousePressEvent(e)

    def drawForeground(self, painter, rect):
        s = 1 / max(self.transform().m11(), 1e-6)
        f = QFont(); f.setPointSizeF(max(10 * s, 1)); painter.setFont(f)
        for x, y, n in self.predicted:
            pen = QPen(QColor(255, 200, 0)); pen.setCosmetic(True); pen.setStyle(Qt.DotLine)
            painter.setPen(pen); painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(x, y), 14 * s, 14 * s)
        for x, y, n, snapped in self.marks:
            pen = QPen(QColor(0, 230, 0) if snapped else QColor(255, 60, 60)); pen.setCosmetic(True); pen.setWidth(2)
            painter.setPen(pen)
            painter.drawLine(QPointF(x - 10 * s, y), QPointF(x + 10 * s, y))
            painter.drawLine(QPointF(x, y - 10 * s), QPointF(x, y + 10 * s))
            painter.drawText(QPointF(x + 8 * s, y - 8 * s), str(n + 1))


class AlignmentDialog(QDialog):
    """1) burn a grid of crosses at known positions, 2) click ~4 of them (clicks snap to the real
    centre), 3) the rest are predicted and found automatically, 4) solve + report error per mark."""
    burnRequested = Signal(list)   # G-code lines

    def __init__(self, stream, lens: LensCalibration, bed_w, bed_h, machine_profile, connected, parent=None, ctl=None):
        super().__init__(parent)
        self.setWindowTitle("Camera ↔ bed alignment")
        self.resize(1150, 780)
        self.stream, self.lens = stream, lens
        self.bed_w, self.bed_h, self.profile = bed_w, bed_h, machine_profile
        self.frame = None
        self.result: BedAlignment | None = None
        self.points: dict[int, tuple[float, float, bool]] = {}    # target idx -> raw px
        self.ctl = ctl
        self.pointer_pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []   # (raw px, bed mm)

        v = QHBoxLayout(self)
        left = QVBoxLayout()
        self.view = _ClickView(); self.view.clicked.connect(self._clicked)
        left.addWidget(self.view, 1)
        self.prompt = QLabel(""); self.prompt.setStyleSheet("font-size:14px; padding:4px;")
        left.addWidget(self.prompt)
        v.addLayout(left, 1)

        side = QVBoxLayout()
        b1 = QGroupBox("Step 1 — burn marks")
        f = QFormLayout(b1)
        self.grid = QComboBox(); self.grid.addItems(["3 × 3 (9 marks)", "2 × 2 (4 marks)", "4 × 4 (16 marks)"])
        self.margin = QSpinBox(); self.margin.setRange(2, 40); self.margin.setValue(10); self.margin.setSuffix(" % inset")
        self.power = QDoubleSpinBox(); self.power.setRange(1, 100); self.power.setValue(30); self.power.setSuffix(" %")
        self.speed = QDoubleSpinBox(); self.speed.setRange(50, 10000); self.speed.setValue(1500); self.speed.setSuffix(" mm/min")
        self.mark_thick = QDoubleSpinBox(); self.mark_thick.setRange(0, 100); self.mark_thick.setSuffix(" mm")
        self.mark_thick.setToolTip("Thickness of the scrap you burn the marks on (0 = directly on the bed)")
        self.burn_btn = QPushButton("Burn marks"); self.burn_btn.setEnabled(connected)
        self.save_marks_btn = QPushButton("Save marks G-code…")
        for lab, w in [("Grid", self.grid), ("Region", self.margin), ("Power", self.power), ("Speed", self.speed),
                       ("Burned on material", self.mark_thick)]:
            f.addRow(lab, w)
        f.addRow(self.burn_btn); f.addRow(self.save_marks_btn)
        side.addWidget(b1)

        b2 = QGroupBox("Step 2 — locate marks")
        g = QVBoxLayout(b2)
        self.capture_btn = QPushButton("Capture image")
        self.findall_btn = QPushButton("Find all marks automatically"); theme.accent(self.findall_btn, "primary")
        self.auto_btn = QPushButton("Auto-find remaining marks")
        self.undo_btn = QPushButton("Undo last")
        self.skip_btn = QPushButton("Skip this mark")
        for w in (self.capture_btn, self.findall_btn, self.auto_btn, self.undo_btn, self.skip_btn):
            g.addWidget(w)
        side.addWidget(b2)

        bp = QGroupBox("Or: align with the laser pointer")
        fp = QFormLayout(bp)
        self.ptr_mode = QComboBox(); self.ptr_mode.addItems(["Red-dot pointer", "Laser at very low power"])
        self.ptr_power = QDoubleSpinBox(); self.ptr_power.setRange(0.1, 5); self.ptr_power.setValue(0.5); self.ptr_power.setSuffix(" %")
        self.ptr_dx = QDoubleSpinBox(); self.ptr_dx.setRange(-100, 100); self.ptr_dx.setSuffix(" mm")
        self.ptr_dy = QDoubleSpinBox(); self.ptr_dy.setRange(-100, 100); self.ptr_dy.setSuffix(" mm")
        self.ptr_btn = QPushButton("Run pointer alignment"); self.ptr_btn.setEnabled(connected)
        fp.addRow("Dot source", self.ptr_mode); fp.addRow("Laser power", self.ptr_power)
        fp.addRow("Pointer offset X", self.ptr_dx); fp.addRow("Pointer offset Y", self.ptr_dy)
        fp.addRow(self.ptr_btn)
        side.addWidget(bp)

        b3 = QGroupBox("Step 3 — solve")
        g3 = QVBoxLayout(b3)
        self.solve_btn = QPushButton("Compute alignment")
        self.report = QLabel(""); self.report.setWordWrap(True); self.report.setStyleSheet("font-family:monospace;")
        g3.addWidget(self.solve_btn); g3.addWidget(self.report)
        side.addWidget(b3)
        side.addStretch(1)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._accept); bb.rejected.connect(self.reject)
        side.addWidget(bb)
        v.addLayout(side)

        self.grid.currentIndexChanged.connect(self._reset_points)
        self.margin.valueChanged.connect(self._reset_points)
        self.burn_btn.clicked.connect(self._burn)
        self.save_marks_btn.clicked.connect(self._save_marks)
        self.capture_btn.clicked.connect(self._capture)
        self.findall_btn.clicked.connect(self._find_all)
        self.ptr_btn.clicked.connect(self._pointer_start)
        self.auto_btn.clicked.connect(self._auto_find)
        self.undo_btn.clicked.connect(self._undo)
        self.skip_btn.clicked.connect(self._skip)
        self.solve_btn.clicked.connect(self._solve)
        self._order: list[int] = []
        self._skipped: set[int] = set()
        self._reset_points()

    # ---------------------------------------------------------------- targets
    @property
    def targets(self):
        n = [3, 2, 4][self.grid.currentIndex()]
        m = self.margin.value() / 100
        return alignment_targets(self.bed_w, self.bed_h, (m, m, 1 - m, 1 - m), n)

    def _marks_gcode(self):
        t = self.targets
        job = LayerJob(CutSettings(mode="line", speed=self.speed.value(), power=self.power.value()),
                       cross_polylines(t, 8.0) + [orientation_bar(t)])
        return generate([job], self.profile)

    def _burn(self):
        if QMessageBox.question(self, "Fire laser?",
                                f"This will burn {len(self.targets)} small crosses (plus a short orientation bar by "
                                f"mark 1) at {self.power.value():g}% power.\n"
                                "Put scrap material on the bed, check focus, wear eye protection.\n\nContinue?") \
                == QMessageBox.Yes:
            self.burnRequested.emit(self._marks_gcode())

    def _save_marks(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save marks G-code", "alignment_marks.gcode", "G-code (*.gcode *.nc)")
        if path:
            with open(path, "w") as f:
                f.write("\n".join(self._marks_gcode()) + "\n")

    def _reset_points(self):
        self.points.clear(); self._order.clear(); self._skipped.clear()
        self.view.marks, self.view.predicted = [], []
        self._update_prompt()

    # ---------------------------------------------------------------- picking
    def _capture(self):
        f = self.stream.latest() if self.stream else None
        if f is None:
            QMessageBox.warning(self, "No camera", "Start the camera first.")
            return
        self.frame = f
        self.view.set_image(bgr_to_qimage(f))
        self._update_prompt()

    def _click_order(self):
        """Corners first: after 4 corner clicks the rest are found automatically."""
        n = [3, 2, 4][self.grid.currentIndex()]
        corners = [0, n - 1, n * n - n, n * n - 1]
        return corners + [i for i in range(n * n) if i not in corners]

    def _next_index(self):
        for i in self._click_order():
            if i not in self.points and i not in self._skipped:
                return i
        return None

    def _update_prompt(self):
        if self.frame is None:
            self.prompt.setText("Burn the marks (or use existing ones), then Capture image.")
            return
        i = self._next_index()
        n = len(self.targets)
        if i is None:
            self.prompt.setText(f"All marks located ({len(self.points)}/{n}). Click Compute alignment.")
        else:
            x, y = self.targets[i]
            self.prompt.setText(f"Click mark {i + 1} of {n}  —  bed position ({x:.0f}, {y:.0f}) mm. "
                                f"Scroll to zoom; clicks snap to the mark centre.")
        self.view.marks = [(p[0], p[1], idx, p[2]) for idx, p in self.points.items()]
        self.view.viewport().update()

    def _clicked(self, x, y):
        i = self._next_index()
        if i is None or self.frame is None:
            return
        radius = max(15, int(min(self.frame.shape[:2]) * 0.03))
        (rx, ry), ok = refine_mark(self.frame, (x, y), radius)
        self.points[i] = (rx, ry, ok)
        self._order.append(i)
        self._update_prompt()
        if len(self.points) == 4 and len(self.targets) > 4:
            self._auto_find()

    def _undo(self):
        if self._order:
            self.points.pop(self._order.pop(), None)
            self._update_prompt()

    def _skip(self):
        i = self._next_index()
        if i is not None:
            self._skipped.add(i)
            self._update_prompt()

    def _auto_find(self):
        if self.frame is None or len(self.points) < 4:
            QMessageBox.information(self, "Need 4 marks", "Click at least 4 marks spread across the bed first.")
            return
        idx = list(self.points)
        raw = np.array([self.points[i][:2] for i in idx])
        und = self.lens.undistort_points(raw)
        H, _ = cv2.findHomography(und, self.targets[idx], 0)
        Hinv = np.linalg.inv(H)
        radius = max(15, int(min(self.frame.shape[:2]) * 0.03))
        found, missing = 0, []
        self.view.predicted = []
        for i, t in enumerate(self.targets):
            if i in self.points:
                continue
            u = cv2.perspectiveTransform(np.array([[t]], np.float64), Hinv).reshape(-1, 2)
            guess = self.lens.distort_points(u)[0] if self.lens.valid else u[0]
            self.view.predicted.append((guess[0], guess[1], i))
            (rx, ry), ok = refine_mark(self.frame, guess, radius)
            if ok:
                self.points[i] = (rx, ry, True); self._order.append(i); found += 1
            else:
                missing.append(i + 1)
        self._update_prompt()
        msg = f"Found {found} more mark(s)."
        if missing:
            msg += f" Could not find: {missing} — click them manually or skip."
        self.prompt.setText(msg)

    def _find_all(self):
        if self.frame is None:
            self._capture()
        if self.frame is None:
            return
        n = [3, 2, 4][self.grid.currentIndex()]
        pts, msg = auto_locate_marks(self.frame, self.targets, n, self.lens)
        if pts is None:
            self.prompt.setText(msg)
            return
        self.points = {i: (float(x), float(y), True) for i, (x, y) in enumerate(pts)}
        self._order = list(range(len(pts)))
        self._update_prompt()
        self.prompt.setText(msg + " Click Compute alignment.")

    # ---------------------------------------------------------------- pointer alignment
    def _pointer_start(self):
        if self.ctl is None or not self.ctl.connected:
            return
        laser = self.ptr_mode.currentIndex() == 1
        msg = ("The head will visit each mark position and fire the laser at "
               f"{self.ptr_power.value():g}% while creeping 0.05 mm so the camera can see the dot. "
               "Use scrap material and eye protection." if laser else
               "The head will visit each mark position so the camera can see the red-dot pointer.")
        if QMessageBox.question(self, "Pointer alignment", msg + "\n\nContinue?") != QMessageBox.Yes:
            return
        self.pointer_pairs = []
        self._ptr_queue = list(range(len(self.targets)))
        self._ptr_step = "move"
        self._ptr_timer = QTimer(self)
        self._ptr_timer.timeout.connect(self._pointer_tick)
        self._ptr_wait = 0
        self._ptr_timer.start(150)
        self.prompt.setText("Pointer alignment running…")

    def _pointer_tick(self):
        st = self.ctl.status.state
        if self._ptr_step == "move":
            if not self._ptr_queue:
                self._ptr_timer.stop()
                self._pointer_finish()
                return
            i = self._ptr_queue[0]
            mx, my = self.profile.to_machine(*(self.targets[i] - (self.ptr_dx.value(), self.ptr_dy.value())))
            self.ctl.send(f"G0 X{mx:.3f} Y{my:.3f}")
            self._ptr_step, self._ptr_wait = "wait_idle", 0
        elif self._ptr_step == "wait_idle":
            self._ptr_wait += 1
            if st == "Idle" and self._ptr_wait > 3:
                self._ptr_bg = self.stream.latest() if self.ptr_mode.currentIndex() == 1 else None
                if self.ptr_mode.currentIndex() == 1:
                    s = self.ptr_power.value() / 100 * self.profile.s_max
                    for line in (f"M3 S{s:.0f}", "G91", "G1 X0.05 F3", "G90"):
                        self.ctl.send(line)
                self._ptr_step, self._ptr_wait = "capture", 0
        elif self._ptr_step == "capture":
            self._ptr_wait += 1
            if self._ptr_wait >= 5:
                frame = self.stream.latest()
                if self.ptr_mode.currentIndex() == 1:
                    self.ctl.send("M5 S0")
                i = self._ptr_queue.pop(0)
                if frame is not None:
                    (x, y), ok = find_laser_dot(frame, self._ptr_bg)
                    if ok:
                        self.pointer_pairs.append(((x, y), tuple(self.targets[i])))
                        self.points[i] = (x, y, True)
                        self.frame = frame
                        self.view.set_image(bgr_to_qimage(frame))
                        self._update_prompt()
                self._ptr_step = "move"

    def _pointer_finish(self):
        self.ctl.send("M5 S0")
        found = len(self.pointer_pairs)
        self.prompt.setText(f"Pointer alignment: dot found at {found}/{len(self.targets)} positions. "
                            + ("Click Compute alignment." if found >= 4 else "Need at least 4 — check the dot is visible."))

    # ---------------------------------------------------------------- solve
    def _solve(self):
        if len(self.points) < 4:
            QMessageBox.warning(self, "Not enough marks", "Locate at least 4 marks.")
            return
        idx = sorted(self.points)
        raw = np.array([self.points[i][:2] for i in idx])
        und = self.lens.undistort_points(raw)
        h, w = self.frame.shape[:2]
        self.result = BedAlignment.fit(und, self.targets[idx], self.lens, (w, h))
        lines = [f"RMS error: {self.result.rms_mm:.2f} mm"]
        for i, r in zip(idx, self.result.residuals):
            flag = "" if r < 1.0 else "  ← check"
            lines.append(f"  mark {i + 1:2d}: {r:.2f} mm{flag}")
        if self.result.cam_height:
            lines.append(f"Camera ≈ {self.result.cam_height:.0f} mm above marks,")
            lines.append(f"  over bed ({self.result.cam_xy[0]:.0f}, {self.result.cam_xy[1]:.0f})")
        else:
            lines.append("No lens calibration: thickness")
            lines.append("compensation unavailable.")
        if not self.lens.valid:
            lines.append("Tip: calibrate the lens first for")
            lines.append("much better edge accuracy.")
        self.report.setText("\n".join(lines))

    def _accept(self):
        if self.result is None:
            self._solve()
        if self.result is not None:
            self.accept()
