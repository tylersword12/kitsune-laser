"""Main window: wires the canvas, panels, GRBL controller and camera pipeline together."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal, QPointF
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QKeySequence, QPainterPath, QPen, QPolygonF, QPainter, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDockWidget, QDoubleSpinBox, QFileDialog,
                               QFontComboBox, QFormLayout, QGraphicsScene, QGraphicsView, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QSpinBox, QVBoxLayout, QCheckBox)

from ..camera.vision import (BedAlignment, BedRectifier, CameraStream, LensCalibration, detect_objects,
                             load_camera_config, probe_cameras, refine_mark, save_camera_config)
from ..core import geometry as geo
from ..core import importers
from ..core import machines as mlib
from ..core import materials as matlib
from ..core.gcode import CutSettings, LayerJob, Raster, estimate_time, frame_path, generate_to_file, job_bounds
from ..machine.grbl import GrblController, list_ports
from . import theme
from .camera_dialogs import AlignmentDialog, LensCalibrationDialog, bgr_to_qimage
from .canvas import BedScene, CanvasView, ImageItem, ShapeItem, item_from_dict
from .dialogs import (GrblSettingsDialog, MachineLibraryDialog, MaterialLibraryDialog, MaterialTestDialog,
                      OffsetDialog, PrintCutDialog, RotaryDialog, SavePresetDialog, TraceDialog)
from .history import History
from .panels import CameraPanel, ConsolePanel, LayersPanel, MachinePanel, PropertiesPanel
from .settings import CAMERA_FILE, AppSettings, default_layers


class GrblBridge(QObject):
    """Moves controller callbacks (serial threads) onto the Qt UI thread."""
    line = Signal(str, str)
    status = Signal(object)
    progress = Signal(object)
    done = Signal(object)
    alarm = Signal(str)
    connection = Signal(bool)

    def __init__(self, ctl: GrblController):
        super().__init__()
        ctl.on_line = lambda d, t: self.line.emit(d, t)
        ctl.on_status = lambda s: self.status.emit(s)
        ctl.on_progress = lambda p: self.progress.emit(p)
        ctl.on_job_done = lambda p: self.done.emit(p)
        ctl.on_alarm = lambda m: self.alarm.emit(m)
        ctl.on_connection = lambda c: self.connection.emit(c)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        from .. import __version__
        self.setWindowTitle(f"Kitsune Laser {__version__}")
        self.resize(1560, 980)
        self.settings = AppSettings.load()
        self.layers: list[CutSettings] = default_layers()
        self.project_path: str | None = None
        self.presets = matlib.load()
        self.history = History()
        self.job_dir = tempfile.mkdtemp(prefix="kitsune_")

        self.ctl = GrblController()
        self.bridge = GrblBridge(self.ctl)

        self.stream: CameraStream | None = None
        self.lens, self.align = LensCalibration(), BedAlignment()
        self.rectifier = BedRectifier()
        self.bed_reference: np.ndarray | None = None
        self.last_bed_img: np.ndarray | None = None
        self.detections = []
        if CAMERA_FILE.exists():
            try:
                self.lens, self.align, _ = load_camera_config(CAMERA_FILE)
            except Exception as exc:
                print("camera config:", exc)

        m = self.settings.machine
        self.scene = BedScene(m.bed_w, m.bed_h)
        self.scene.rotary = m.rotary_enabled
        self.view = CanvasView(self.scene)
        self.setCentralWidget(self.view)
        self.scene.selectionChanged.connect(self._selection_changed)
        self.view.created.connect(lambda item: (self._refresh_layers(), self.checkpoint()))
        self.view.edited.connect(self.checkpoint)
        self.view.moveLaserRequested.connect(self._move_laser_to)
        self.view.cursorMoved.connect(lambda x, y: self.cursor_label.setText(f"{x:7.1f}, {y:7.1f} mm"))
        self.view.pointPicked.connect(self._point_picked)
        self._pick_handler = None
        self.print_cut: PrintCutDialog | None = None
        self._pc_items = []

        self._build_docks()
        self._build_menus()
        self._wire()
        self.cursor_label = QLabel(""); self.statusBar().addPermanentWidget(self.cursor_label)
        self.rotary_label = QLabel(""); self.statusBar().addPermanentWidget(self.rotary_label)
        self._refresh_ports()
        self._refresh_layers()
        self._update_camera_status()
        self._update_machine_label()
        self.cam_timer = QTimer(self); self.cam_timer.timeout.connect(self._camera_tick)
        self.history.reset(self._state())
        QTimer.singleShot(0, self.view.zoom_to_bed)

    # ================================================================ layout
    def _build_docks(self):
        def dock(title, widget, area):
            d = QDockWidget(title, self); d.setWidget(widget); d.setObjectName(title)
            self.addDockWidget(area, d)
            return d

        self.layers_panel = LayersPanel(self.layers)
        self.props_panel = PropertiesPanel()
        self.machine_panel = MachinePanel()
        self.camera_panel = CameraPanel()
        self.console = ConsolePanel()
        d1 = dock("Cuts / Layers", self.layers_panel, Qt.RightDockWidgetArea)
        d2 = dock("Laser", self.machine_panel, Qt.RightDockWidgetArea)
        dock("Camera", self.camera_panel, Qt.LeftDockWidgetArea)
        dock("Shape", self.props_panel, Qt.LeftDockWidgetArea)
        d5 = dock("Console", self.console, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(d1, d2); d1.raise_()
        d5.setMaximumHeight(220)
        mp = self.machine_panel
        mp.step.setValue(self.settings.jog_step)
        mp.feed.setValue(self.settings.jog_feed)
        mp.baud.setCurrentText(str(self.settings.baud))
        mp.start_from.setCurrentIndex(0 if self.settings.start_from == "absolute" else 1)
        self.camera_panel.opacity.setValue(int(self.settings.overlay_opacity * 100))
        self.camera_panel.thickness.setValue(self.settings.material_thickness)

    def _build_menus(self):
        mb = self.menuBar()

        def act(menu, text, slot, shortcut=None, checkable=False):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.setCheckable(checkable)
            a.triggered.connect(slot)
            menu.addAction(a)
            return a

        f = mb.addMenu("&File")
        act(f, "New", self._new, "Ctrl+N")
        act(f, "Open project…", self._open, "Ctrl+O")
        act(f, "Save project", self._save, "Ctrl+S")
        act(f, "Save project as…", lambda: self._save(as_new=True), "Ctrl+Shift+S")
        f.addSeparator()
        act(f, "Import (SVG, DXF, PNG, JPG, BMP)…", self._import, "Ctrl+I")
        act(f, "Export G-code…", lambda: self._export_gcode(), "Ctrl+E")
        f.addSeparator()
        act(f, "Quit", self.close, "Ctrl+Q")

        e = mb.addMenu("&Edit")
        act(e, "Undo", self.undo, "Ctrl+Z")
        act(e, "Redo", self.redo, "Ctrl+Shift+Z")
        act(e, "Redo", self.redo, "Ctrl+Y").setVisible(False)
        e.addSeparator()
        act(e, "Select all", lambda: [i.setSelected(True) for i in self.scene.design_items()], "Ctrl+A")
        act(e, "Duplicate", self._duplicate, "Ctrl+D")
        act(e, "Delete", self._delete, "Delete")
        e.addSeparator()
        act(e, "Mirror horizontal", lambda: self._mirror(True), "Ctrl+Shift+H")
        act(e, "Mirror vertical", lambda: self._mirror(False), "Ctrl+Shift+V")
        act(e, "Center on bed", self._center_on_bed, "Ctrl+Shift+C")

        sh = mb.addMenu("&Shape")
        act(sh, "Weld / Union", lambda: self._boolean("union"), "Ctrl+Shift+U")
        act(sh, "Subtract (largest minus the rest)", lambda: self._boolean("difference"), "Ctrl+Shift+D")
        act(sh, "Intersect", lambda: self._boolean("intersection"), "Ctrl+Shift+I")
        act(sh, "Exclude (XOR)", lambda: self._boolean("xor"))
        sh.addSeparator()
        act(sh, "Offset…", self._offset, "Alt+O")
        act(sh, "Combine into one shape", self._combine, "Ctrl+G")
        act(sh, "Break apart", self._break_apart, "Ctrl+B")
        sh.addSeparator()
        act(sh, "Trace image to vectors…", self._trace, "Alt+T")

        t = mb.addMenu("&Tools")
        act(t, "Select", lambda: self.view.set_tool("select"), "Esc")
        act(t, "Edit nodes", lambda: self.view.set_tool("node"), "N")
        act(t, "Rectangle", lambda: self.view.set_tool("rect"), "R")
        act(t, "Ellipse", lambda: self.view.set_tool("ellipse"), "E")
        act(t, "Text…", self._add_text, "T")
        t.addSeparator()
        act(t, "Material test generator…", self._material_test)
        act(t, "Material library…", self._material_library, "Ctrl+L")
        act(t, "Print & cut / align to marks…", self._print_and_cut)

        v = mb.addMenu("&View")
        act(v, "Zoom to bed", self.view.zoom_to_bed, "Ctrl+0")

        m = mb.addMenu("&Machine")
        act(m, "Machine library…", lambda: self._machine_library())
        act(m, "Auto-detect from connected machine", self._auto_detect)
        self.auto_import_act = act(m, "Auto-import settings on connect", self._toggle_auto_import, checkable=True)
        self.auto_import_act.setChecked(self.settings.auto_import)
        m.addSeparator()
        act(m, "GRBL settings editor…", self._grbl_settings)
        act(m, "Rotary setup…", self._rotary)
        act(m, "Machine settings…", self._machine_settings)
        act(m, "Build info ($I)", lambda: self.ctl.send("$I"))

        c = mb.addMenu("&Camera")
        act(c, "Lens calibration…", self._lens_calibration)
        act(c, "Bed alignment…", self._alignment)
        act(c, "Save camera snapshot…", self._save_snapshot)
        act(c, "Reset camera calibration", self._reset_camera)

        hm = mb.addMenu("&Help")
        act(hm, "About Kitsune Laser", self._about)

        tb = self.addToolBar("Tools"); tb.setObjectName("tools")
        grp = QActionGroup(self); grp.setExclusive(True)
        self.tool_actions = {}
        for text, tool in [("Select", "select"), ("Nodes", "node"), ("▭ Rect", "rect"), ("◯ Ellipse", "ellipse")]:
            a = QAction(text, self); a.setCheckable(True); grp.addAction(a)
            a.triggered.connect(lambda _=False, tool=tool: self.view.set_tool(tool))
            tb.addAction(a); self.tool_actions[tool] = a
        self.tool_actions["select"].setChecked(True)
        self.view.toolChanged.connect(lambda tool: tool in self.tool_actions and self.tool_actions[tool].setChecked(True))
        for text, slot in [("T Text", self._add_text), (None, None), ("Weld", lambda: self._boolean("union")),
                           ("Subtract", lambda: self._boolean("difference")), ("Offset", self._offset),
                           ("Trace", self._trace), (None, None), ("Import", self._import), ("Undo", self.undo),
                           ("Redo", self.redo), ("Zoom bed", self.view.zoom_to_bed)]:
            if text is None:
                tb.addSeparator()
                continue
            a = QAction(text, self); a.triggered.connect(slot); tb.addAction(a)

    def _wire(self):
        lp, pp, mp, cp = self.layers_panel, self.props_panel, self.machine_panel, self.camera_panel
        lp.assignLayer.connect(self._assign_layer)
        lp.layerChanged.connect(lambda i: (self._recolor(), self.checkpoint()))
        lp.currentLayerChanged.connect(self._set_current_layer)
        lp.libraryRequested.connect(self._material_library)
        lp.saveToLibraryRequested.connect(self._save_preset)
        pp.changed.connect(self._apply_props)

        mp.refresh_btn.clicked.connect(self._refresh_ports)
        mp.connect_btn.clicked.connect(self._toggle_connect)
        mp.home_btn.clicked.connect(self.ctl.home)
        mp.unlock_btn.clicked.connect(self.ctl.unlock)
        mp.origin_btn.clicked.connect(self.ctl.set_origin_here)
        mp.clear_origin_btn.clicked.connect(self.ctl.clear_origin)
        for (dx, dy), b in mp.jog_buttons.items():
            b.clicked.connect(lambda _=False, dx=dx, dy=dy: self._jog(dx, dy))
        mp.stop_jog.clicked.connect(self.ctl.cancel_jog)
        mp.frame_btn.clicked.connect(lambda: self._frame())
        mp.preview_btn.clicked.connect(lambda: self._preview())
        mp.save_gcode_btn.clicked.connect(lambda: self._export_gcode())
        mp.start_btn.clicked.connect(lambda: self._start())
        mp.pause_btn.clicked.connect(self._pause_resume)
        mp.stop_btn.clicked.connect(self._stop)

        self.console.command.connect(self._console_cmd)
        self.bridge.line.connect(self._console_line)
        self.bridge.status.connect(self._on_status)
        self.bridge.progress.connect(self._on_progress)
        self.bridge.done.connect(self._on_done)
        self.bridge.alarm.connect(self._on_alarm)
        self.bridge.connection.connect(self._on_connection)

        cp.scan_btn.clicked.connect(self._scan_cameras)
        cp.start_btn.clicked.connect(self._toggle_camera)
        cp.lens_btn.clicked.connect(self._lens_calibration)
        cp.align_btn.clicked.connect(self._alignment)
        cp.show_overlay.toggled.connect(self._overlay_visibility)
        cp.live.toggled.connect(lambda on: self._camera_tick(force=True))
        cp.update_btn.clicked.connect(lambda: self._camera_tick(force=True))
        cp.opacity.valueChanged.connect(self._overlay_opacity)
        cp.thickness.valueChanged.connect(self._thickness_changed)
        cp.ref_btn.clicked.connect(self._capture_reference)
        cp.detect_btn.clicked.connect(self._detect)
        cp.trace_btn.clicked.connect(self._trace_detections)
        cp.fit_btn.clicked.connect(self._fit_to_object)
        cp.clear_det_btn.clicked.connect(self._clear_detections)
        cp.camera.addItem(str(self.settings.camera_index))

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.view.nodes.active:
            if self.view.nodes.delete_selected():
                self.checkpoint()
                return
        super().keyPressEvent(e)

    # ================================================================ undo / redo
    def _state(self):
        return {"layers": [l.to_dict() for l in self.layers],
                "items": [it.to_state() for it in reversed(self.scene.design_items())]}

    def checkpoint(self, *_):
        self.history.push(self._state())

    def _restore(self, state):
        self.history.restoring = True
        try:
            if self.view.nodes.active:
                self.view.nodes.detach()
            for it in self.scene.design_items():
                self.scene.removeItem(it)
            self.layers[:] = [CutSettings.from_dict(d) for d in state["layers"]]
            colors = [l.color for l in self.layers]
            for d in state["items"]:
                self.scene.addItem(item_from_dict(d, colors))
            self._recolor()
            self.layers_panel.reload()
        finally:
            self.history.restoring = False

    def undo(self):
        if self.view.nodes.active:
            self.view.set_tool("select")
        s = self.history.undo()
        if s:
            self._restore(s)

    def redo(self):
        s = self.history.redo()
        if s:
            self._restore(s)

    # ================================================================ layers / items
    def _used_layers(self):
        return [i.layer for i in self.scene.design_items()]

    def _refresh_layers(self):
        self.layers_panel.refresh(self._used_layers())

    def _set_current_layer(self, idx):
        self.view.current_layer = idx
        self.view.current_color = self.layers[idx].color

    def _assign_layer(self, idx):
        sel = self._selected()
        if not sel:
            self.layers_panel.select_layer(idx)
            self._set_current_layer(idx)
            self._refresh_layers()
            return
        for it in sel:
            it.layer = idx
        if any(isinstance(i, ImageItem) for i in sel) and self.layers[idx].mode != "image":
            if not any(isinstance(i, ShapeItem) and i.layer == idx for i in self.scene.design_items()):
                self.layers[idx].mode = "image"
        self._recolor()
        self.layers_panel.select_layer(idx)
        self._selection_changed()
        self.checkpoint()

    def _recolor(self):
        for it in self.scene.design_items():
            if isinstance(it, ShapeItem):
                s = self.layers[it.layer]
                it.set_color(s.color, fill=(s.mode == "fill"))
        self._refresh_layers()

    def _selected(self):
        return [i for i in self.scene.selectedItems() if isinstance(i, (ShapeItem, ImageItem))]

    def _selected_shapes(self):
        return [i for i in self._selected() if isinstance(i, ShapeItem)]

    def _selection_changed(self):
        try:
            sel = self._selected()
        except RuntimeError:      # scene already torn down during shutdown
            return
        self.props_panel.show_item(sel[0] if len(sel) == 1 else None)
        if len(sel) == 1:
            self.layers_panel.select_layer(sel[0].layer)

    def _apply_props(self, cx, cy, w, h, rot):
        sel = self._selected()
        if len(sel) != 1:
            return
        it = sel[0]
        it.rot = rot
        it.apply_tf()
        it.set_size_mm(w, h)
        it.set_center(cx, cy)
        self.checkpoint()

    def _add_item(self, item, select=True, record=True):
        self.scene.addItem(item)
        if select:
            self.scene.clearSelection()
            item.setSelected(True)
        self._recolor()
        if record:
            self.checkpoint()

    def _delete(self):
        if self.view.nodes.active and self.view.nodes.delete_selected():
            self.checkpoint()
            return
        for it in self._selected():
            self.scene.removeItem(it)
        self._refresh_layers()
        self.checkpoint()

    def _duplicate(self):
        colors = [l.color for l in self.layers]
        new = []
        for it in self._selected():
            d = it.to_state()
            d["pos"] = [d["pos"][0] + 5, d["pos"][1] + 5]
            new.append(item_from_dict(d, colors))
        self.scene.clearSelection()
        for n in new:
            self._add_item(n, select=False, record=False)
            n.setSelected(True)
        self.checkpoint()

    def _mirror(self, horizontal):
        for it in self._selected():
            c = it.center()
            if horizontal:
                it.sx = -it.sx
            else:
                it.sy = -it.sy
            it.apply_tf()
            it.set_center(*c)
        self.checkpoint()

    def _center_on_bed(self):
        m = self.settings.machine
        for it in self._selected():
            it.set_center(m.bed_w / 2, m.bed_h / 2)
        self._selection_changed()
        self.checkpoint()

    def _add_text(self):
        dlg = QDialog(self); dlg.setWindowTitle("Add text")
        f = QFormLayout(dlg)
        text = QLineEdit("Kitsune"); font = QFontComboBox()
        height = QDoubleSpinBox(); height.setRange(1, 500); height.setValue(20); height.setSuffix(" mm")
        f.addRow("Text", text); f.addRow("Font", font); f.addRow("Cap height", height)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject); f.addRow(bb)
        if dlg.exec() != QDialog.Accepted or not text.text():
            return
        self.add_text(text.text(), height.value(), font.currentFont())

    def add_text(self, text, height, qfont=None):
        qf = QFont(qfont) if qfont is not None else QFont()
        qf.setPointSizeF(100)
        path = QPainterPath(); path.addText(0, 0, qf, text)
        r = path.boundingRect()
        path = path.translated(-r.x(), -r.y())
        item = ShapeItem(path, self.layers_panel.current, self.layers[self.layers_panel.current].color)
        item.apply_tf()
        item.set_size_mm(r.width() * height / r.height(), height)
        m = self.settings.machine
        item.set_center(m.bed_w / 2, m.bed_h / 2)
        self._add_item(item)
        return item

    # ---------------------------------------------------------------- shape ops
    def _replace_with(self, old_items, polys, layer):
        for it in old_items:
            self.scene.removeItem(it)
        if polys:
            item = ShapeItem.from_polylines(polys, layer, self.layers[layer].color)
            item.apply_tf()
            self._add_item(item, record=False)
        self.checkpoint()

    def _boolean(self, op):
        shapes = self._selected_shapes()
        if len(shapes) < 2:
            self.statusBar().showMessage("Select two or more shapes", 4000)
            return
        if op == "difference":
            shapes.sort(key=lambda s: -sum(abs(geo.area(p)) for p in s.world_polylines() if geo.is_closed(p)))
            result = geo.boolean(shapes[0].world_polylines(), [p for s in shapes[1:] for p in s.world_polylines()],
                                 "difference")
        else:
            result = shapes[0].world_polylines()
            for s in shapes[1:]:
                result = geo.boolean(result, s.world_polylines(), op)
        self._replace_with(shapes, result, shapes[0].layer)

    def _offset(self):
        shapes = self._selected_shapes()
        if not shapes:
            self.statusBar().showMessage("Select one or more shapes to offset", 4000)
            return
        dlg = OffsetDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        self.offset_shapes(shapes, dlg)

    def offset_shapes(self, shapes, dlg):
        polys = [p for s in shapes for p in s.world_polylines()]
        out = dlg.run(polys)
        if not out:
            self.statusBar().showMessage("Offset produced nothing (inward offset larger than the shape?)", 5000)
            return
        if dlg.keep.isChecked():
            item = ShapeItem.from_polylines(out, shapes[0].layer, self.layers[shapes[0].layer].color)
            item.apply_tf()
            self._add_item(item)
        else:
            self._replace_with(shapes, out, shapes[0].layer)

    def _combine(self):
        shapes = self._selected_shapes()
        if len(shapes) >= 2:
            self._replace_with(shapes, [p for s in shapes for p in s.world_polylines()], shapes[0].layer)

    def _break_apart(self):
        for s in self._selected_shapes():
            polys = s.world_polylines()
            parts = geo.group_shapes([p for p in polys if geo.is_closed(p)]) + \
                [[p] for p in polys if not geo.is_closed(p)]
            self.scene.removeItem(s)
            for part in parts:
                it = ShapeItem.from_polylines(part, s.layer, self.layers[s.layer].color)
                it.apply_tf()
                self._add_item(it, select=False, record=False)
        self._recolor()
        self.checkpoint()

    def _trace(self):
        imgs = [i for i in self._selected() if isinstance(i, ImageItem)]
        if not imgs:
            self.statusBar().showMessage("Select an image to trace", 4000)
            return
        dlg = TraceDialog(imgs[0].gray, self)
        if dlg.exec() == QDialog.Accepted:
            self.trace_image(imgs[0], dlg.run())

    def trace_image(self, img, pixel_polys):
        T = img.sceneTransform()
        polys = []
        for p in pixel_polys:
            pts = [T.map(QPointF(x + 0.5, y + 0.5)) for x, y in p]
            polys.append(np.array([[q.x(), q.y()] for q in pts]))
        if not polys:
            return None
        layer = next((i for i, l in enumerate(self.layers) if l.mode != "image" and i not in self._used_layers()), 0)
        item = ShapeItem.from_polylines(polys, layer, self.layers[layer].color)
        item.apply_tf()
        self._add_item(item)
        self.statusBar().showMessage(f"Traced {len(polys)} shapes onto layer C{layer:02d}", 5000)
        return item

    # ================================================================ files
    def _new(self):
        if self.scene.design_items() and QMessageBox.question(self, "New", "Discard current design?") != QMessageBox.Yes:
            return
        for it in self.scene.design_items():
            self.scene.removeItem(it)
        self.layers[:] = default_layers()
        self.project_path = None
        self.layers_panel.reload()
        self._refresh_layers()
        self.history.reset(self._state())

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import", self.settings.last_dir,
                                              "Supported (*.svg *.dxf *.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All (*)")
        if path:
            self.import_path(path)

    def import_path(self, path):
        self.settings.last_dir = os.path.dirname(path)
        ext = os.path.splitext(path)[1].lower()
        layer = self.layers_panel.current
        try:
            if ext in (".svg", ".dxf"):
                polys = importers.import_svg(path) if ext == ".svg" else importers.import_dxf(path)
                if not polys:
                    QMessageBox.warning(self, "Import", "No vector shapes found (SVG text must be converted to paths).")
                    return None
                item = ShapeItem.from_polylines(polys, layer, self.layers[layer].color)
                item.apply_tf()
            else:
                gray = importers.load_image_gray(path)
                h, w = gray.shape
                mm_px = min(0.1, 150.0 / max(w, h))
                img_layer = next((i for i, l in enumerate(self.layers) if l.mode == "image"
                                  and i in self._used_layers()), None)
                if img_layer is None:
                    used = set(self._used_layers())
                    img_layer = next(i for i in range(len(self.layers)) if i not in used)
                    self.layers[img_layer].mode = "image"
                    self.layers[img_layer].speed = 3000
                    self.layers[img_layer].power = 40
                item = ImageItem(gray, mm_px, img_layer)
            m = self.settings.machine
            self._add_item(item, record=False)
            item.set_center(m.bed_w / 2, m.bed_h / 2)
            self._selection_changed()
            self.checkpoint()
            return item
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", str(exc))
            return None

    def _project_dict(self):
        return {"version": 2, "layers": [l.to_dict() for l in self.layers],
                "items": [it.to_dict() for it in reversed(self.scene.design_items())]}

    def _save(self, as_new=False):
        if as_new or not self.project_path:
            path, _ = QFileDialog.getSaveFileName(self, "Save project", self.settings.last_dir, "Kitsune project (*.kit)")
            if not path:
                return
            if not path.endswith(".kit"):
                path += ".kit"
            self.project_path = path
        with open(self.project_path, "w") as f:
            json.dump(self._project_dict(), f)
        self.statusBar().showMessage(f"Saved {self.project_path}", 4000)

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open project", self.settings.last_dir, "Kitsune project (*.kit)")
        if path:
            self.open_path(path)

    def open_path(self, path):
        with open(path) as f:
            d = json.load(f)
        self._restore(d)
        self.project_path = path
        self.history.reset(self._state())

    # ================================================================ job building
    def _build_jobs(self) -> tuple[list[LayerJob], list[str]]:
        jobs: dict[int, LayerJob] = {}
        warnings = []
        for it in sorted(self.scene.design_items(), key=lambda i: i.layer):
            s = self.layers[it.layer]
            job = jobs.setdefault(it.layer, LayerJob(s))
            if isinstance(it, ShapeItem):
                if s.mode == "image":
                    warnings.append(f"Vector on image layer {s.name} skipped")
                    continue
                job.polylines.extend(it.world_polylines())
            else:
                if s.mode != "image":
                    warnings.append(f"Image on {s.mode} layer {s.name} skipped — set that layer to 'image'")
                    continue
                gray, x0, y0 = it.render_raster(s.interval)
                job.rasters.append(Raster(gray, x0, y0, s.interval))
        return [jobs[k] for k in sorted(jobs)], warnings

    def _job_offset(self, jobs):
        if self.machine_panel.start_from.currentIndex() == 0:
            return (0.0, 0.0)
        b = job_bounds(jobs)
        if not b:
            return (0.0, 0.0)
        m = self.settings.machine
        corners = [m.to_machine(x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
        ax, ay = min(c[0] for c in corners), min(c[1] for c in corners)
        wx, wy, _ = self.ctl.status.wpos
        return (wx - ax, wy - ay)

    def write_job(self, jobs=None) -> tuple[str | None, int]:
        """Generate G-code straight to a temp file (streams; nothing big held in memory)."""
        if jobs is None:
            jobs, warnings = self._build_jobs()
            for w in warnings:
                self.console.append(f"! {w}")
        if not any(j.polylines or j.rasters for j in jobs if j.settings.enabled):
            QMessageBox.information(self, "Nothing to burn", "Add some shapes or images (and enable their layers).")
            return None, 0
        path = os.path.join(self.job_dir, "job.gcode")
        t0 = time.time()
        n = generate_to_file(path, jobs, self.settings.machine, self._job_offset(jobs))
        self.statusBar().showMessage(f"Generated {n:,} lines in {time.time() - t0:.2f}s", 5000)
        return path, n

    def _export_gcode(self, jobs=None):
        path, n = self.write_job(jobs)
        if not path:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Export G-code", self.settings.last_dir, "G-code (*.gcode *.nc)")
        if out:
            shutil.copyfile(path, out)

    def _preview(self, jobs=None):
        path, n = self.write_job(jobs)
        if path:
            PreviewDialog(path, n, self.settings.machine, self).exec()

    # ================================================================ machine
    def _update_machine_label(self):
        m = self.settings.machine
        head = f" · {m.laser_head}" if m.laser_head else ""
        self.machine_panel.machine_label.setText(f"{m.name}{head} · {m.bed_w:g}×{m.bed_h:g} mm")
        self.scene.rotary = m.rotary_enabled
        self.rotary_label.setText("ROTARY ON" if m.rotary_enabled else "")
        self.rotary_label.setStyleSheet(f"color:{theme.PURPLE}; font-weight:bold;")
        self.scene.update()

    def _refresh_ports(self):
        cur = self.machine_panel.port.currentText() or self.settings.port
        self.machine_panel.port.clear()
        self.machine_panel.port.addItems(list_ports())
        if cur:
            self.machine_panel.port.setCurrentText(cur)

    def _toggle_connect(self):
        if self.ctl.connected:
            self.ctl.disconnect()
            return
        port = self.machine_panel.port.currentText()
        baud = int(self.machine_panel.baud.currentText())
        try:
            self.ctl.connect(port, baud)
            self.settings.port, self.settings.baud = port, baud
        except Exception as exc:
            QMessageBox.critical(self, "Connection failed", f"{port}: {exc}")

    def _on_connection(self, up):
        self.machine_panel.connect_btn.setText("Disconnect" if up else "Connect")
        theme.accent(self.machine_panel.connect_btn, "danger" if up else "primary")
        self.console.append("— connected —" if up else "— disconnected —")
        if up and self.settings.auto_import:
            QTimer.singleShot(800, lambda: self._read_machine(self._auto_import_done))
        if not up:
            self.machine_panel.state.setText("Disconnected")
            self.machine_panel.state.setStyleSheet(f"font-size:15px; font-weight:bold; padding:4px; color:{theme.MUTED};")
            self.scene.laser_pos = None
            self.scene.update()

    def _read_machine(self, callback):
        if not self.ctl.connected:
            return
        self.ctl.request_settings()
        QTimer.singleShot(1500, lambda: callback(dict(self.ctl.grbl_settings), list(self.ctl.build_info)))

    def _auto_import_done(self, settings, build):
        if not settings:
            self.console.append("! Auto-import: no reply to $$")
            return
        det = mlib.interpret(settings, build)
        for line in mlib.apply_detected(self.settings.machine, det):
            self.console.append(f"✓ imported {line}")
        for w in det.warnings:
            self.console.append(f"⚠ {w}")
        self.scene.set_bed(self.settings.machine.bed_w, self.settings.machine.bed_h)
        self.settings.save()
        self._update_machine_label()
        if not self.settings.machine_id:
            best = mlib.match_machines(mlib.load_library(), det, 1)
            if best:
                self.console.append(f"Looks like: {best[0][1]['brand']} {best[0][1]['model']} — "
                                    f"open Machine ▸ Machine library to confirm the laser head.")

    def _auto_detect(self):
        if not self.ctl.connected:
            QMessageBox.information(self, "Not connected", "Connect to the laser first.")
            return
        self._machine_library(read_now=True)

    def _toggle_auto_import(self, on):
        self.settings.auto_import = on
        self.settings.save()

    def _machine_library(self, read_now=False):
        dlg = MachineLibraryDialog(self.settings.machine, self.ctl.connected, self)
        if self.settings.machine_id:
            dlg.select(self.settings.machine_id, self.settings.head_id)
        dlg.readMachine.connect(lambda: self._read_machine(dlg.show_detected))
        if read_now:
            dlg.readMachine.emit()
        if dlg.exec() == QDialog.Accepted and dlg.machine:
            self.apply_machine_dialog(dlg)

    def apply_machine_dialog(self, dlg):
        for line in dlg.apply(self.settings.machine):
            self.console.append(f"✓ {line}")
        self.settings.machine_id, self.settings.head_id = dlg.machine["id"], dlg.head_id or ""
        self.scene.set_bed(self.settings.machine.bed_w, self.settings.machine.bed_h)
        self.settings.save()
        self._update_machine_label()
        self.view.zoom_to_bed()

    def _grbl_settings(self):
        if not self.ctl.connected:
            QMessageBox.information(self, "Not connected", "Connect to the laser first.")
            return
        GrblSettingsDialog(self.ctl, self).exec()

    def _rotary(self):
        dlg = RotaryDialog(self.settings.machine, self.ctl.connected, self)
        dlg.testRotation.connect(lambda mm: self.ctl.jog(dy=mm, feed=1500))
        if dlg.exec() == QDialog.Accepted:
            dlg.apply_to(self.settings.machine)
            self.settings.save()
            self._update_machine_label()
            if self.settings.machine.rotary_enabled and self.machine_panel.start_from.currentIndex() == 0:
                self.machine_panel.start_from.setCurrentIndex(1)
                self.console.append("Rotary on: switched 'Start from' to Current position.")

    def _on_status(self, st):
        key = st.state.split(":")[0]
        self.machine_panel.state.setText(st.state)
        self.machine_panel.state.setStyleSheet(
            f"font-size:15px; font-weight:bold; padding:4px; color:{theme.STATE_COLORS.get(key, theme.TEXT)};")
        self.machine_panel.pos.setText(f"X {st.wpos[0]:8.2f}   Y {st.wpos[1]:8.2f}")
        x, y = self.settings.machine.to_canvas(st.wpos[0], st.wpos[1])
        self.scene.laser_pos = (x, y)
        self.scene.update()

    def _require_idle(self):
        if not self.ctl.connected:
            QMessageBox.information(self, "Not connected", "Connect to the laser first.")
            return False
        if self.ctl.status.state not in ("Idle",):
            QMessageBox.information(self, "Busy", f"Machine is '{self.ctl.status.state}'. Wait for Idle (or Unlock after an alarm).")
            return False
        return True

    def _jog(self, dx, dy):
        m = self.settings.machine
        step = self.machine_panel.step.value()
        mx = dx * step * (-1 if "right" in m.origin else 1)
        my = dy * step * (1 if "front" in m.origin else -1)
        self.ctl.jog(mx, my, self.machine_panel.feed.value())

    def _move_laser_to(self, x, y):
        if not self.ctl.connected:
            return
        mx, my = self.settings.machine.to_machine(x, y)
        self.ctl.jog_to(mx, my, self.machine_panel.feed.value())

    def _frame(self, jobs=None):
        if jobs is None:
            jobs, _ = self._build_jobs()
        b = job_bounds(jobs)
        if not b or not self._require_idle():
            return
        ox, oy = self._job_offset(jobs)
        for line in frame_path(b, self.settings.machine):
            if line.startswith("G0") and (ox or oy):
                parts = dict((w[0], float(w[1:])) for w in line.split()[1:])
                line = f"G0 X{parts['X'] + ox:.3f} Y{parts['Y'] + oy:.3f}"
            self.ctl.send(line)

    def _start(self, jobs=None):
        if not self._require_idle():
            return
        path, n = self.write_job(jobs)
        if not path:
            return
        with open(path) as f:
            est = estimate_time(f, self.settings.machine.travel_speed)
        self.console.append(f"Starting job: {n:,} lines, ~{est / 60:.1f} min (streaming from disk)")
        self.ctl.run_job_file(path)

    def _pause_resume(self):
        if self.ctl.status.state.startswith("Hold"):
            self.ctl.resume(); self.machine_panel.pause_btn.setText("⏸ Pause")
        else:
            self.ctl.pause(); self.machine_panel.pause_btn.setText("▶ Resume")

    def _stop(self):
        self.ctl.stop()
        self.machine_panel.pause_btn.setText("⏸ Pause")
        self.console.append("Job stopped (soft reset).")

    def _on_progress(self, p):
        self.machine_panel.progress.setMaximum(1000)
        self.machine_panel.progress.setValue(int(p.fraction * 1000))
        if p.fraction > 0.02:
            remaining = p.elapsed / p.fraction * (1 - p.fraction)
            self.machine_panel.eta.setText(f"{p.acked:,}/{p.total:,} lines · {p.elapsed / 60:.1f} min elapsed · "
                                           f"~{remaining / 60:.1f} min left")

    def _on_done(self, p):
        self.machine_panel.pause_btn.setText("⏸ Pause")
        if p.total and p.acked >= p.total:
            self.console.append(f"Job complete in {p.elapsed / 60:.1f} min")
            self.machine_panel.eta.setText(f"Done in {p.elapsed / 60:.1f} min")

    def _on_alarm(self, msg):
        self.console.append(f"!! {msg}")
        QMessageBox.warning(self, "Laser", msg)

    def _console_line(self, d, t):
        if d == "<" and t.startswith("$") and "=" in t:
            return        # don't flood the console with $$ dumps
        self.console.append(f"{d} {t}")

    def _console_cmd(self, text):
        if not self.ctl.connected:
            self.console.append("(not connected)")
            return
        self.ctl.send(text)

    def _machine_settings(self):
        m = self.settings.machine
        dlg = QDialog(self); dlg.setWindowTitle("Machine settings")
        f = QFormLayout(dlg)
        bw = QDoubleSpinBox(); bw.setRange(10, 3000); bw.setValue(m.bed_w); bw.setSuffix(" mm")
        bh = QDoubleSpinBox(); bh.setRange(10, 3000); bh.setValue(m.bed_h); bh.setSuffix(" mm")
        origin = QComboBox(); origin.addItems(["front-left", "rear-left", "front-right", "rear-right"]); origin.setCurrentText(m.origin)
        smax = QDoubleSpinBox(); smax.setRange(1, 100000); smax.setValue(m.s_max); smax.setDecimals(0)
        travel = QDoubleSpinBox(); travel.setRange(100, 60000); travel.setValue(m.travel_speed); travel.setSuffix(" mm/min")
        optical = QDoubleSpinBox(); optical.setRange(0, 200); optical.setValue(m.optical_watts); optical.setSuffix(" W optical")
        ret = QCheckBox("Return to origin when finished"); ret.setChecked(m.return_to_origin)
        cam_w = QSpinBox(); cam_w.setRange(160, 8000); cam_w.setValue(self.settings.camera_width)
        cam_h = QSpinBox(); cam_h.setRange(120, 6000); cam_h.setValue(self.settings.camera_height)
        avg = QSpinBox(); avg.setRange(1, 30); avg.setValue(self.settings.camera_average)
        ppm = QDoubleSpinBox(); ppm.setRange(0.5, 10); ppm.setValue(self.settings.camera_ppm); ppm.setSuffix(" px/mm")
        fps = QSpinBox(); fps.setRange(1, 30); fps.setValue(self.settings.camera_fps)
        for lab, w in [("Bed width (X)", bw), ("Bed height (Y)", bh), ("Origin", origin), ("S max ($30)", smax),
                       ("Rapid speed", travel), ("Laser power", optical), ("", ret), ("Camera width", cam_w),
                       ("Camera height", cam_h), ("Frame averaging", avg), ("Overlay resolution", ppm), ("Overlay FPS", fps)]:
            f.addRow(lab, w)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject); f.addRow(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        m.bed_w, m.bed_h, m.origin, m.s_max = bw.value(), bh.value(), origin.currentText(), smax.value()
        m.travel_speed, m.return_to_origin, m.optical_watts = travel.value(), ret.isChecked(), optical.value()
        s = self.settings
        s.camera_width, s.camera_height, s.camera_average = cam_w.value(), cam_h.value(), avg.value()
        s.camera_ppm, s.camera_fps = ppm.value(), fps.value()
        self.scene.set_bed(m.bed_w, m.bed_h)
        self.settings.save()
        self._update_machine_label()
        if self.stream:
            self.stream.average = s.camera_average
            self.cam_timer.setInterval(int(1000 / s.camera_fps))

    # ================================================================ materials
    def _material_library(self):
        dlg = MaterialLibraryDialog(self.presets, self.settings.machine.optical_watts, self)
        if dlg.exec() == QDialog.Accepted and dlg.chosen:
            self.apply_preset(dlg.chosen)

    def apply_preset(self, preset):
        preset.apply_to(self.layers[self.layers_panel.current])
        self.layers_panel.reload()
        self._recolor()
        self.checkpoint()
        self.statusBar().showMessage(f"Applied '{preset.material} — {preset.operation}' to "
                                     f"C{self.layers_panel.current:02d}", 5000)

    def _save_preset(self):
        m = self.settings.machine
        name = f"{m.name}" + (f" + {m.laser_head}" if m.laser_head else "")
        dlg = SavePresetDialog(name, m.optical_watts, self)
        if dlg.exec() == QDialog.Accepted and dlg.material.text().strip():
            p = matlib.Preset.from_layer(self.layers[self.layers_panel.current], material=dlg.material.text().strip(),
                                         operation=dlg.operation.currentText(), thickness=dlg.thickness.value(),
                                         optical_w=dlg.optical.value(), machine=dlg.machine.text(),
                                         notes=dlg.notes.text())
            self.presets.append(p)
            matlib.save(self.presets)
            self.statusBar().showMessage("Preset saved to the material library", 4000)

    def _material_test(self):
        dlg = MaterialTestDialog(self.settings.machine, self)

        def handle(kind, jobs):
            if kind == "preview":
                self._preview(jobs)
            elif kind == "save":
                self._export_gcode(jobs)
            elif kind == "frame":
                self._frame(jobs)
            elif kind == "run":
                if QMessageBox.question(dlg, "Run material test?",
                                        f"Burn {len(jobs) - 1} test cells now?") == QMessageBox.Yes:
                    self._start(jobs)
        dlg.action.connect(handle)
        dlg.exec()

    # ================================================================ print & cut
    def _print_and_cut(self):
        if not self._selected():
            QMessageBox.information(self, "Print & cut", "Select the design to align first.")
            return
        if self.print_cut is None:
            self.print_cut = PrintCutDialog(self)
            self.print_cut.pickDesign.connect(lambda i: self._start_pick(lambda x, y: self._pc_design(i, x, y)))
            self.print_cut.pickCamera.connect(lambda i: self._start_pick(lambda x, y: self._pc_camera(i, x, y)))
            self.print_cut.useLaser.connect(self._pc_laser)
            self.print_cut.applyTransform.connect(self._pc_apply)
        self._pc_items = self._selected()
        self.print_cut.show()
        self.print_cut.raise_()

    def _start_pick(self, handler):
        self._pick_handler = handler
        self.view.set_tool("pick")
        self.statusBar().showMessage("Click the point on the canvas…", 6000)

    def _point_picked(self, x, y):
        h, self._pick_handler = self._pick_handler, None
        self.view.set_tool("select")
        if h:
            h(x, y)

    def _snap_to_design(self, x, y, tol=5.0):
        best = None
        for it in self._pc_items:
            for p in (it.world_polylines() if isinstance(it, ShapeItem) else []):
                d = np.hypot(p[:, 0] - x, p[:, 1] - y)
                k = int(np.argmin(d))
                if d[k] < tol and (best is None or d[k] < best[0]):
                    best = (d[k], p[k])
                if geo.is_closed(p) and geo.length(p) < 40:    # small mark shapes: snap to their centre
                    c = p[:-1].mean(axis=0)
                    dc = np.hypot(c[0] - x, c[1] - y)
                    if dc < tol and (best is None or dc < best[0]):
                        best = (dc, c)
        return (float(best[1][0]), float(best[1][1])) if best else (x, y)

    def _pc_design(self, i, x, y):
        self.print_cut.set_design(i, *self._snap_to_design(x, y))
        self._pc_markers()

    def _pc_camera(self, i, x, y):
        if self.last_bed_img is not None:
            ppm = self.settings.camera_ppm
            (px, py), ok = refine_mark(self.last_bed_img, (x * ppm, y * ppm), int(6 * ppm))
            if ok:
                x, y = (px + 0.5) / ppm, (py + 0.5) / ppm
        self.print_cut.set_physical(i, x, y)
        self._pc_markers()

    def _pc_laser(self, i):
        if not self.ctl.connected:
            QMessageBox.information(self, "Print & cut", "Connect and jog the laser onto the mark first.")
            return
        x, y = self.settings.machine.to_canvas(*self.ctl.status.wpos[:2])
        self.print_cut.set_physical(i, x, y)
        self._pc_markers()

    def _pc_markers(self):
        pc = self.print_cut
        self.scene.markers = [(x, y, f"D{i + 1}") for i, (x, y) in pc.design.items()] + \
                             [(x, y, f"B{i + 1}") for i, (x, y) in pc.physical.items()]
        self.scene.update()

    def _pc_apply(self, M):
        for it in self._pc_items:
            if it.scene() is self.scene:
                it.apply_similarity(M)
        self.scene.markers = []
        self.scene.update()
        self._selection_changed()
        self.checkpoint()

    # ================================================================ camera
    def _scan_cameras(self):
        self.camera_panel.camera.clear()
        found = probe_cameras()
        self.camera_panel.camera.addItems([str(i) for i in found] or ["0"])

    def _toggle_camera(self):
        cp = self.camera_panel
        if self.stream and self.stream.running:
            self.stream.stop(); self.stream = None
            self.cam_timer.stop()
            cp.start_btn.setText("Start camera"); cp.preview.setText("No camera")
            return
        s = self.settings
        s.camera_index = int(cp.camera.currentText() or 0)
        self.stream = CameraStream(s.camera_index, s.camera_width, s.camera_height, s.camera_average)
        if not self.stream.start():
            QMessageBox.warning(self, "Camera", self.stream.error)
            self.stream = None
            return
        cp.start_btn.setText("Stop camera")
        self.cam_timer.start(int(1000 / max(1, s.camera_fps)))

    def _thickness_delta(self):
        return self.camera_panel.thickness.value() - self.settings.alignment_thickness

    def _camera_tick(self, force=False):
        if not self.stream:
            return
        frame = self.stream.latest()
        if frame is None:
            return
        cp = self.camera_panel
        small = cv2.resize(frame, (int(240 * frame.shape[1] / frame.shape[0]), 240))
        cp.preview.setPixmap(QPixmap.fromImage(bgr_to_qimage(small)))
        if not (cp.live.isChecked() or force):
            return
        if self.align.valid:
            s, m = self.settings, self.settings.machine
            bed = self.rectifier.rectify(frame, self.lens, self.align, m.bed_w, m.bed_h, s.camera_ppm,
                                         self._thickness_delta())
            self.last_bed_img = bed
            if cp.show_overlay.isChecked():
                self.scene.camera_image = bgr_to_qimage(bed)
                self.scene.update()
        self._update_camera_status()

    def _update_camera_status(self):
        parts = [f"Lens: {'RMS %.2f px' % self.lens.rms if self.lens.valid else 'not calibrated'}"]
        if self.align.valid:
            parts.append(f"Alignment: {self.align.rms_mm:.2f} mm RMS")
            if self.align.cam_height:
                parts.append(f"Camera height ≈ {self.align.cam_height:.0f} mm")
        else:
            parts.append("Alignment: not done")
        if self.stream and self.stream.running:
            parts.append(f"{self.stream.fps:.0f} fps")
        self.camera_panel.status.setText(" · ".join(parts))

    def _overlay_visibility(self, on):
        self.scene.camera_visible = on
        self.scene.update()

    def _overlay_opacity(self, v):
        self.scene.camera_opacity = v / 100
        self.settings.overlay_opacity = v / 100
        self.scene.update()

    def _thickness_changed(self, v):
        self.settings.material_thickness = v
        if self.align.valid and not self.align.cam_height:
            self.statusBar().showMessage("Thickness compensation needs a lens calibration + re-alignment", 5000)
        self._camera_tick(force=True)

    def _lens_calibration(self):
        if not self.stream:
            QMessageBox.information(self, "Camera", "Start the camera first.")
            return
        dlg = LensCalibrationDialog(self.stream, self)
        if dlg.exec() == QDialog.Accepted and dlg.result:
            self.lens = dlg.result
            self.align = BedAlignment()
            self._save_camera()
            QMessageBox.information(self, "Lens calibrated",
                                    f"RMS reprojection error {self.lens.rms:.3f} px.\nNow run Bed alignment.")

    def _alignment(self):
        if not self.stream:
            QMessageBox.information(self, "Camera", "Start the camera first.")
            return
        m = self.settings.machine
        dlg = AlignmentDialog(self.stream, self.lens, m.bed_w, m.bed_h, m,
                              self.ctl.connected and self.ctl.status.state == "Idle", self, ctl=self.ctl)
        dlg.burnRequested.connect(lambda lines: self.ctl.run_job(lines))
        dlg.mark_thick.setValue(self.settings.alignment_thickness)
        if dlg.exec() == QDialog.Accepted and dlg.result:
            self.align = dlg.result
            self.settings.alignment_thickness = dlg.mark_thick.value()
            self._save_camera()
            self._camera_tick(force=True)

    def _save_camera(self):
        CAMERA_FILE.parent.mkdir(parents=True, exist_ok=True)
        save_camera_config(CAMERA_FILE, self.lens, self.align)
        self.settings.save()
        self._update_camera_status()

    def _reset_camera(self):
        if QMessageBox.question(self, "Reset", "Forget lens calibration and alignment?") == QMessageBox.Yes:
            self.lens, self.align = LensCalibration(), BedAlignment()
            self.scene.camera_image = None
            self._save_camera(); self.scene.update()

    def _save_snapshot(self):
        img = self.last_bed_img if self.last_bed_img is not None else (self.stream.latest() if self.stream else None)
        if img is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save snapshot", "bed.png", "PNG (*.png)")
        if path:
            cv2.imencode(".png", img)[1].tofile(path)

    def _capture_reference(self):
        if self.last_bed_img is None:
            QMessageBox.information(self, "Camera", "Needs a running, aligned camera.")
            return
        self.bed_reference = self.last_bed_img.copy()
        self.statusBar().showMessage("Empty-bed reference captured. Place your parts, then Detect objects.", 6000)

    def _detect(self):
        if self.last_bed_img is None:
            QMessageBox.information(self, "Camera", "Needs a running, aligned camera.")
            return
        self.detections = detect_objects(self.last_bed_img, self.settings.camera_ppm, self.bed_reference,
                                         sensitivity=self.camera_panel.sensitivity.value())
        self.scene.detected = [QPolygonF([QPointF(*p) for p in d.outline_mm]) for d in self.detections]
        self.scene.update()
        how = "background subtraction" if self.bed_reference is not None else "edge detection (capture a reference for better results)"
        self.statusBar().showMessage(f"Found {len(self.detections)} object(s) via {how}", 6000)

    def _trace_detections(self):
        if not self.detections:
            return
        layer = self.layers_panel.current
        for d in self.detections:
            item = ShapeItem.from_polylines([d.outline_mm], layer, self.layers[layer].color)
            item.apply_tf()
            self._add_item(item, select=False, record=False)
        self._clear_detections()
        self.checkpoint()

    def _fit_to_object(self):
        sel = self._selected()
        if not sel or not self.detections:
            QMessageBox.information(self, "Fit", "Select a design and run Detect objects first.")
            return
        cx, cy = sel[0].center()
        obj = min(self.detections, key=lambda d: np.hypot(d.center[0] - cx, d.center[1] - cy))
        w, h = sel[0].size_mm()
        ang = obj.angle
        ow, oh = obj.size
        if (ow > oh) != (w > h):
            ang += 90
        for it in sel:
            it.rot = ((ang + 90) % 180) - 90
            it.apply_tf()
            it.set_center(*obj.center)
        self._selection_changed()
        self.checkpoint()

    def _clear_detections(self):
        self.detections = []
        self.scene.detected = []
        self.scene.update()

    def _about(self):
        from .. import __version__
        QMessageBox.about(self, "About Kitsune Laser",
                          f"<b>Kitsune Laser {__version__}</b><br>GRBL laser controller with an advanced camera system."
                          "<br><br>Settings and logs: ~/.kitsune")

    # ================================================================ shutdown
    def closeEvent(self, e):
        self.settings.jog_step = self.machine_panel.step.value()
        self.settings.jog_feed = self.machine_panel.feed.value()
        self.settings.start_from = "absolute" if self.machine_panel.start_from.currentIndex() == 0 else "current"
        self.settings.save()
        if self.stream:
            self.stream.stop()
        if self.ctl.connected:
            self.ctl.disconnect()
        shutil.rmtree(self.job_dir, ignore_errors=True)
        super().closeEvent(e)


class PreviewDialog(QDialog):
    """Draws the generated toolpath from the job file: burns in red, travel moves as faint dashes."""

    def __init__(self, path, n_lines, profile, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Job preview")
        self.resize(900, 900)
        v = QVBoxLayout(self)
        scene = QGraphicsScene(self)
        scene.setBackgroundBrush(theme.CANVAS_OUTSIDE)
        view = QGraphicsView(scene); view.setRenderHint(QPainter.Antialiasing)
        v.addWidget(view)
        with open(path) as f:
            est = estimate_time(f, profile.travel_speed)
        v.addWidget(QLabel(f"{n_lines:,} lines · estimated {est / 60:.1f} min (rough)"))
        scene.addRect(0, 0, profile.bed_w, profile.bed_h, QPen(theme.BED_BORDER), theme.CANVAS_BED)
        burn = QPainterPath(); travel = QPainterPath()
        x = y = 0.0; s = 0.0; g = 0
        cx, cy = profile.to_canvas(0, 0)
        with open(path) as f:
            for line in f:
                if not line.strip() or line[0] in ";M":
                    continue
                nx, ny = x, y
                for w in line.split():
                    c, val = w[0], w[1:]
                    try:
                        fv = float(val)
                    except ValueError:
                        continue
                    if c == "G": g = int(fv)
                    elif c == "X": nx = fv
                    elif c == "Y": ny = fv
                    elif c == "S": s = fv
                if (nx, ny) != (x, y):
                    px, py = profile.to_canvas(nx, ny)
                    pth = burn if (g == 1 and s > 0) else travel
                    pth.moveTo(cx, cy); pth.lineTo(px, py)
                    cx, cy = px, py
                    x, y = nx, ny
        tp = QPen(QColor(59, 130, 246, 110)); tp.setCosmetic(True); tp.setStyle(Qt.DashLine)
        bp = QPen(QColor(theme.RED)); bp.setCosmetic(True)
        scene.addPath(travel, tp); scene.addPath(burn, bp)
        view.fitInView(scene.itemsBoundingRect(), Qt.KeepAspectRatio)
        view.scale(0.95, 0.95)
