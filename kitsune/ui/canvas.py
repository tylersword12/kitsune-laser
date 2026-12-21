"""Design canvas: 1 scene unit = 1 mm, origin top-left of the bed (rear-left), Y down."""
from __future__ import annotations

import base64

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import (QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap,
                           QTransform, QPolygonF)
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsRectItem,
                               QGraphicsScene, QGraphicsView, QMenu)

from . import theme


# ================================================================= items
class _Transformable:
    """Shared transform model: scale (sx, sy, negative = mirror) and rotation about the item's
    local centre; `unit` converts local units to mm (1 for vectors, mm/pixel for images)."""
    unit = 1.0

    def _init_tf(self):
        self.sx, self.sy, self.rot = 1.0, 1.0, 0.0
        self.layer = 0
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable |
                      QGraphicsItem.ItemSendsGeometryChanges)

    def apply_tf(self):
        c = self.boundingRect().center()
        t = QTransform()
        t.translate(c.x() * self.unit, c.y() * self.unit)
        t.rotate(self.rot)
        t.scale(self.sx * self.unit, self.sy * self.unit)
        t.translate(-c.x(), -c.y())
        self.setTransform(t)

    def size_mm(self):
        r = self.boundingRect()
        return abs(r.width() * self.unit * self.sx), abs(r.height() * self.unit * self.sy)

    def set_size_mm(self, w, h):
        cx, cy = self.center()
        r = self.boundingRect()
        if r.width() > 0:
            self.sx = (w / (r.width() * self.unit)) * (1 if self.sx >= 0 else -1)
        if r.height() > 0:
            self.sy = (h / (r.height() * self.unit)) * (1 if self.sy >= 0 else -1)
        self.apply_tf()
        self.set_center(cx, cy)

    def center(self):
        p = self.mapToScene(self.boundingRect().center())
        return p.x(), p.y()

    def set_center(self, x, y):
        cx, cy = self.center()
        self.setPos(self.pos() + QPointF(x - cx, y - cy))

    def apply_similarity(self, M: np.ndarray):
        """Apply a 2x3 rotation+uniform-scale+translation (print & cut, camera fit)."""
        a = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
        s = float(np.hypot(M[0, 0], M[1, 0]))
        cx, cy = self.center()
        nx, ny = M @ np.array([cx, cy, 1.0])
        self.rot = (self.rot + a) % 360
        self.sx *= s
        self.sy *= s
        self.apply_tf()
        self.set_center(nx, ny)

    def tf_dict(self):
        return {"pos": [self.pos().x(), self.pos().y()], "sx": self.sx, "sy": self.sy,
                "rot": self.rot, "layer": self.layer}

    def load_tf(self, d):
        self.sx, self.sy, self.rot = d["sx"], d["sy"], d["rot"]
        self.layer = d["layer"]
        self.apply_tf()
        self.setPos(*d["pos"])


def polylines_to_path(polys) -> QPainterPath:
    path = QPainterPath()
    for p in polys:
        if len(p) < 2:
            continue
        path.moveTo(float(p[0][0]), float(p[0][1]))
        for x, y in p[1:]:
            path.lineTo(float(x), float(y))
    return path


class ShapeItem(QGraphicsPathItem, _Transformable):
    def __init__(self, path: QPainterPath, layer: int = 0, color: str = "#000000"):
        super().__init__(path)
        self._init_tf()
        self.layer = layer
        self.set_color(color)

    @classmethod
    def from_polylines(cls, polys, layer=0, color="#000000"):
        return cls(polylines_to_path(polys), layer, color)

    def set_color(self, color, fill=False):
        c = theme.display_color(color)
        pen = QPen(c)
        pen.setCosmetic(True)
        pen.setWidthF(1.4)
        self.setPen(pen)
        fc = QColor(c)
        fc.setAlpha(55)
        self.setBrush(QBrush(fc) if fill else Qt.NoBrush)

    def paint(self, painter, option, widget=None):
        if self.isSelected():
            pen = QPen(self.pen())
            pen.setStyle(Qt.DashLine)
            pen.setColor(QColor(theme.ACCENT_HOVER))
            painter.setPen(pen)
            painter.setBrush(self.brush())
            painter.drawPath(self.path())
        else:
            super().paint(painter, option, widget)

    def local_polylines(self) -> list[np.ndarray]:
        return [np.array([[p.x(), p.y()] for p in poly], float)
                for poly in self.path().toSubpathPolygons(QTransform()) if poly.size() >= 2]

    def world_polylines(self) -> list[np.ndarray]:
        out = []
        for poly in self.path().toSubpathPolygons(self.sceneTransform()):
            arr = np.array([[p.x(), p.y()] for p in poly], float)
            if len(arr) >= 2:
                out.append(arr)
        return out

    def bake(self):
        """Move all transforms into the geometry (identity transform afterwards)."""
        polys = self.world_polylines()
        self.setPath(polylines_to_path(polys))
        self.sx = self.sy = 1.0
        self.rot = 0.0
        self.setTransform(QTransform())
        self.setPos(0, 0)

    def to_dict(self):
        return {"type": "shape", "polys": [p.tolist() for p in self.local_polylines()], **self.tf_dict()}

    to_state = to_dict


class ImageItem(QGraphicsPixmapItem, _Transformable):
    def __init__(self, gray: np.ndarray, mm_per_px: float = 0.1, layer: int = 0):
        self.gray = np.ascontiguousarray(gray)
        h, w = self.gray.shape
        qimg = QImage(self.gray.data, w, h, w, QImage.Format_Grayscale8).copy()
        super().__init__(QPixmap.fromImage(qimg))
        self.setTransformationMode(Qt.SmoothTransformation)
        self.unit = mm_per_px
        self._init_tf()
        self.layer = layer
        self.apply_tf()

    def to_dict(self):
        ok, png = cv2.imencode(".png", self.gray)
        return {"type": "image", "png": base64.b64encode(png.tobytes()).decode(), "unit": self.unit,
                **self.tf_dict()}

    def to_state(self):     # in-memory snapshot for undo (no PNG encoding)
        return {"type": "image", "gray": self.gray, "unit": self.unit, **self.tf_dict()}

    def render_raster(self, interval: float):
        """Render this item (rotation/scale/mirror applied) to a grayscale array where each
        pixel is `interval` mm, aligned to the scene axes. Returns (gray, x0, y0)."""
        br = self.sceneBoundingRect()
        w = max(1, int(np.ceil(br.width() / interval)))
        h = max(1, int(np.ceil(br.height() / interval)))
        img = QImage(w, h, QImage.Format_Grayscale8)
        img.fill(255)
        p = QPainter(img)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        view = QTransform().scale(1 / interval, 1 / interval)
        view.translate(-br.x(), -br.y())
        p.setTransform(self.sceneTransform() * view)
        p.drawPixmap(0, 0, self.pixmap())
        p.end()
        ptr = img.constBits()
        arr = np.frombuffer(ptr, np.uint8, img.bytesPerLine() * h).reshape(h, img.bytesPerLine())[:, :w].copy()
        return arr, br.x(), br.y()


def item_from_dict(d, colors):
    if d["type"] == "shape":
        item = ShapeItem.from_polylines([np.array(p) for p in d["polys"]], d["layer"], colors[d["layer"]])
    else:
        if "gray" in d:
            gray = d["gray"]
        else:
            png = np.frombuffer(base64.b64decode(d["png"]), np.uint8)
            gray = cv2.imdecode(png, cv2.IMREAD_GRAYSCALE)
        item = ImageItem(gray, d["unit"], d["layer"])
    item.load_tf(d)
    return item


# ================================================================= node editing
class NodeHandle(QGraphicsRectItem):
    def __init__(self, editor, sub, idx):
        super().__init__(-4, -4, 8, 8)
        self.editor, self.sub, self.idx = editor, sub, idx
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable |
                      QGraphicsItem.ItemIgnoresTransformations | QGraphicsItem.ItemSendsScenePositionChanges)
        self.setBrush(QColor(theme.BG))
        pen = QPen(QColor(theme.ACCENT)); pen.setWidth(2); pen.setCosmetic(True)
        self.setPen(pen)
        self.setZValue(1000)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.editor.handle_moved(self)
        elif change == QGraphicsItem.ItemSelectedHasChanged:
            self.setBrush(QColor(theme.ACCENT) if value else QColor(theme.BG))
        return super().itemChange(change, value)


class NodeEditor:
    """Edit the vertices of one ShapeItem. Drag nodes, double-click a segment to add a node,
    Delete removes selected nodes."""

    def __init__(self, scene):
        self.scene = scene
        self.item: ShapeItem | None = None
        self.polys: list[list[list[float]]] = []
        self.closed: list[bool] = []
        self.handles: list[NodeHandle] = []
        self._syncing = False

    @property
    def active(self):
        return self.item is not None

    def attach(self, item: ShapeItem):
        self.detach()
        item.bake()
        self.item = item
        self.polys, self.closed = [], []
        for p in item.local_polylines():
            closed = len(p) > 2 and np.hypot(*(p[0] - p[-1])) < 1e-6
            pts = p[:-1] if closed else p
            self.polys.append(pts.tolist())
            self.closed.append(closed)
        self._make_handles()

    def _make_handles(self):
        for h in self.handles:
            self.scene.removeItem(h)
        self.handles = []
        self._syncing = True
        for s, pts in enumerate(self.polys):
            for i, (x, y) in enumerate(pts):
                h = NodeHandle(self, s, i)
                self.scene.addItem(h)
                h.setPos(x, y)
                self.handles.append(h)
        self._syncing = False

    def handle_moved(self, h: NodeHandle):
        if self._syncing or self.item is None:
            return
        self.polys[h.sub][h.idx] = [h.pos().x(), h.pos().y()]
        self._rebuild()

    def _rebuild(self):
        polys = []
        for pts, c in zip(self.polys, self.closed):
            if len(pts) < 2:
                continue
            arr = np.array(pts)
            polys.append(np.vstack([arr, arr[:1]]) if c else arr)
        self.item.setPath(polylines_to_path(polys))

    def delete_selected(self) -> bool:
        sel = [h for h in self.handles if h.isSelected()]
        if not sel:
            return False
        for h in sorted(sel, key=lambda h: (h.sub, -h.idx)):
            pts = self.polys[h.sub]
            if len(pts) > (3 if self.closed[h.sub] else 2):
                pts.pop(h.idx)
        self._rebuild()
        self._make_handles()
        return True

    def insert_near(self, x, y, tol=3.0) -> bool:
        best = None
        P = np.array([x, y])
        for s, pts in enumerate(self.polys):
            n = len(pts)
            segs = n if self.closed[s] else n - 1
            for i in range(segs):
                a, b = np.array(pts[i]), np.array(pts[(i + 1) % n])
                ab = b - a
                t = np.clip(np.dot(P - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
                d = np.hypot(*(a + t * ab - P))
                if best is None or d < best[0]:
                    best = (d, s, i + 1, a + t * ab)
        if best is None or best[0] > tol:
            return False
        _, s, i, q = best
        self.polys[s].insert(i, [float(q[0]), float(q[1])])
        self._rebuild()
        self._make_handles()
        return True

    def detach(self):
        for h in self.handles:
            self.scene.removeItem(h)
        self.handles = []
        item, self.item = self.item, None
        return item


# ================================================================= scene / view
class BedScene(QGraphicsScene):
    def __init__(self, bed_w, bed_h):
        super().__init__()
        self.bed_w, self.bed_h = bed_w, bed_h
        self.camera_image: QImage | None = None
        self.camera_opacity = 0.85
        self.camera_visible = True
        self.laser_pos: tuple[float, float] | None = None
        self.detected: list[QPolygonF] = []
        self.markers: list[tuple[float, float, str]] = []   # print&cut picks etc.
        self.rotary = False
        self.set_bed(bed_w, bed_h)

    def set_bed(self, w, h):
        self.bed_w, self.bed_h = w, h
        m = 50
        self.setSceneRect(-m, -m, w + 2 * m, h + 2 * m)
        self.update()

    def design_items(self):
        return [i for i in self.items() if isinstance(i, (ShapeItem, ImageItem))]

    def drawBackground(self, p: QPainter, rect: QRectF):
        p.fillRect(rect, theme.CANVAS_OUTSIDE)
        bed = QRectF(0, 0, self.bed_w, self.bed_h)
        p.fillRect(bed, theme.CANVAS_BED)
        if self.camera_image is not None and self.camera_visible:
            p.setOpacity(self.camera_opacity)
            p.drawImage(bed, self.camera_image)
            p.setOpacity(1.0)
        minor = QPen(theme.GRID_MINOR); minor.setCosmetic(True)
        major = QPen(theme.GRID_MAJOR); major.setCosmetic(True)
        x = 0.0
        while x <= self.bed_w + 1e-6:
            p.setPen(major if int(round(x)) % 50 == 0 else minor)
            p.drawLine(QPointF(x, 0), QPointF(x, self.bed_h))
            x += 10
        y = 0.0
        while y <= self.bed_h + 1e-6:
            p.setPen(major if int(round(y)) % 50 == 0 else minor)
            p.drawLine(QPointF(0, y), QPointF(self.bed_w, y))
            y += 10
        border = QPen(theme.BED_BORDER); border.setCosmetic(True); border.setWidth(2)
        p.setPen(border)
        p.drawRect(bed)
        if self.rotary:
            p.setPen(QPen(QColor(theme.PURPLE)))
            p.drawText(QPointF(2, -4), "ROTARY")

    def drawForeground(self, p: QPainter, rect: QRectF):
        if self.detected:
            pen = QPen(QColor(theme.CYAN)); pen.setCosmetic(True); pen.setWidth(2); pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            p.setBrush(QColor(34, 211, 238, 30))
            for poly in self.detected:
                p.drawPolygon(poly)
        for x, y, label in self.markers:
            pen = QPen(QColor(theme.AMBER)); pen.setCosmetic(True); pen.setWidth(2)
            p.setPen(pen); p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(x, y), 3, 3)
            p.drawText(QPointF(x + 4, y - 4), label)
        if self.laser_pos is not None:
            x, y = self.laser_pos
            pen = QPen(QColor(theme.RED)); pen.setCosmetic(True); pen.setWidth(2)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(x, y), 2.5, 2.5)
            p.drawLine(QPointF(x - 6, y), QPointF(x + 6, y))
            p.drawLine(QPointF(x, y - 6), QPointF(x, y + 6))


class CanvasView(QGraphicsView):
    created = Signal(object)            # new item drawn with a tool
    edited = Signal()                   # something changed (for undo)
    moveLaserRequested = Signal(float, float)
    cursorMoved = Signal(float, float)
    pointPicked = Signal(float, float)
    toolChanged = Signal(str)

    def __init__(self, scene: BedScene):
        super().__init__(scene)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setMouseTracking(True)
        self.tool = "select"              # select | rect | ellipse | node | pick
        self.current_layer = 0
        self.current_color = "#000000"
        self.nodes = NodeEditor(scene)
        self._drag_start = None
        self._preview = None
        self._panning = None
        self._press_positions = None

    def zoom_to_bed(self):
        s: BedScene = self.scene()
        self.fitInView(QRectF(-10, -10, s.bed_w + 20, s.bed_h + 20), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)

    def set_tool(self, tool):
        if self.tool == "node" and tool != "node" and self.nodes.active:
            self.nodes.detach()
            self.edited.emit()
        self.tool = tool
        self.setDragMode(QGraphicsView.RubberBandDrag if tool in ("select", "node") else QGraphicsView.NoDrag)
        self.viewport().setCursor(Qt.ArrowCursor if tool in ("select", "node") else Qt.CrossCursor)
        if tool == "node":
            sel = [i for i in self.scene().selectedItems() if isinstance(i, ShapeItem)]
            if sel:
                self.nodes.attach(sel[0])
        self.toolChanged.emit(tool)

    def mousePressEvent(self, e):
        sp = self.mapToScene(e.position().toPoint())
        if e.button() == Qt.MiddleButton:
            self._panning = e.position()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            return
        if e.button() == Qt.LeftButton and self.tool == "pick":
            self.pointPicked.emit(sp.x(), sp.y())
            return
        if e.button() == Qt.LeftButton and self.tool in ("rect", "ellipse"):
            self._drag_start = sp
            self._preview = ShapeItem(QPainterPath(), self.current_layer, self.current_color)
            self.scene().addItem(self._preview)
            return
        if e.button() == Qt.LeftButton and self.tool == "node":
            under = self.scene().itemAt(sp, self.transform())
            if isinstance(under, ShapeItem) and under is not self.nodes.item:
                self.nodes.detach()
                self.scene().clearSelection()
                self.nodes.attach(under)
                return
        self._press_positions = {id(i): i.pos() for i in self.scene().selectedItems()}
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        if self.tool == "node" and self.nodes.active:
            sp = self.mapToScene(e.position().toPoint())
            tol = 6 / max(self.transform().m11(), 1e-6)
            if self.nodes.insert_near(sp.x(), sp.y(), tol):
                self.edited.emit()
            return
        super().mouseDoubleClickEvent(e)

    def mouseMoveEvent(self, e):
        sp = self.mapToScene(e.position().toPoint())
        self.cursorMoved.emit(sp.x(), sp.y())
        if self._panning is not None:
            d = e.position() - self._panning
            self._panning = e.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            return
        if self._preview is not None:
            r = QRectF(self._drag_start, sp).normalized()
            path = QPainterPath()
            (path.addRect if self.tool == "rect" else path.addEllipse)(r)
            self._preview.setPath(path)
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MiddleButton and self._panning is not None:
            self._panning = None
            self.viewport().setCursor(Qt.ArrowCursor if self.tool in ("select", "node") else Qt.CrossCursor)
            return
        if self._preview is not None:
            item, self._preview = self._preview, None
            r = item.path().boundingRect()
            if r.width() < 0.5 or r.height() < 0.5:
                self.scene().removeItem(item)
            else:
                item.setPath(item.path().translated(-r.x(), -r.y()))
                item.apply_tf()
                item.setPos(r.x(), r.y())
                self.scene().clearSelection()
                item.setSelected(True)
                self.created.emit(item)
            self.set_tool("select")
            return
        super().mouseReleaseEvent(e)
        if self._press_positions is not None:
            moved = any(id(i) in self._press_positions and self._press_positions[id(i)] != i.pos()
                        for i in self.scene().selectedItems())
            self._press_positions = None
            if moved:
                self.edited.emit()

    def contextMenuEvent(self, e):
        sp = self.mapToScene(e.pos())
        menu = QMenu(self)
        act = menu.addAction(f"Move laser here  ({sp.x():.1f}, {sp.y():.1f})")
        chosen = menu.exec(e.globalPos())
        if chosen is act:
            self.moveLaserRequested.emit(sp.x(), sp.y())
