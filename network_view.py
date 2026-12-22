"""Native Qt canvas using the same scene coordinates and artwork as the SVG export."""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QTransform,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView, QStyle

from graph import COLORS, WIDTH, _layout, appearance, edge_route, icon, node_dimensions


def _text(painter, text, size, x, baseline, width, color, *, bold=False, right=False):
    font = painter.font()
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -0.35 if bold else 0)
    metrics = QFontMetricsF(font)
    text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, width)
    if right:
        x -= metrics.horizontalAdvance(text)
    painter.setFont(font)
    painter.setPen(QColor(color))
    painter.drawText(QPointF(x, baseline), text)


class _Node(QGraphicsItem):
    def __init__(self, key, position, graph, icons):
        super().__init__()
        self.key = key
        self.active = False
        role, index = key
        self.dims = node_dimensions(graph, key)
        if role == "layer":
            kind, self.label = appearance(graph["layers"][index]["type"])
            self.fill, self.border, self.accent = COLORS[kind][:3]
            self.art = icons[kind]
            width = WIDTH
        else:
            self.label = role.title() + (f" {index}" if len(graph[role + "s"]) > 1 else "")
            self.fill, self.border = "#ffffff", "#b8c2d1"
            self.accent = "#637490" if role == "input" else "#19a574"
            self.art = None
            width = 256
        x, y, height = position
        self.setPos(x - width / 2, y)
        self.rect = QRectF(0, 0, width, height)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def boundingRect(self):
        return self.rect.adjusted(-4, -4, 4, 4)

    def paint(self, painter, option, widget=None):
        hovered = option.state & QStyle.StateFlag.State_MouseOver
        radius = 12 if self.art else 18
        if self.active:
            painter.setPen(QPen(QColor("#245646fa"), 7))
            painter.drawRoundedRect(self.rect, radius, radius)
        border = "#5846fa" if self.active else "#9189ff" if hovered else self.border
        painter.setPen(QPen(QColor(border), 2.6 if self.active else 1.5))
        painter.setBrush(QColor(self.fill))
        painter.drawRoundedRect(self.rect, radius, radius)

        if self.art:
            self.art.render(painter, QRectF(14, 11, 40, 40))
            number = f"{self.key[1] + 1:02}"
            width = 195 - 9 * len(number)
            _text(painter, number, 14, WIDTH - 14, 24, 50, self.accent, bold=True, right=True)
            _text(painter, self.label, 18, 67, 26, width, "#18253e", bold=True)
            _text(painter, self.dims, 15, 67, 47, 204, "#46536a")
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(self.accent))
            painter.drawEllipse(QPointF(20, 18), 5, 5)
            _text(painter, self.label, 15, 34, 23, 110, "#18253e", bold=True)
            space = 195 - QFontMetricsF(painter.font()).horizontalAdvance(self.label)
            _text(painter, self.dims, 14, 238, 23, space, "#43536c", right=True)


class NetworkView(QGraphicsView):
    nodeClicked = Signal(str, int)
    zoomChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._icons = {}
        for kind in COLORS:
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40">{icon(kind)}</svg>'
            self._icons[kind] = QSvgRenderer(svg.encode(), self)
        self._nodes = {}
        self._active = self._pressed = None
        self._auto_scale = True
        self._tile = QPixmap(36, 36)
        self._tile.setDevicePixelRatio(2)
        self._tile.fill(QColor("#fcfdff"))
        with QPainter(self._tile) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#d6dfff"))
            painter.drawEllipse(QPointF(9, 9), 1, 1)

    def drawBackground(self, painter, rect):
        # Fixed-size grid, independent of model scale.
        painter.save()
        painter.resetTransform()
        painter.drawTiledPixmap(self.viewport().rect(), self._tile, self.mapFromScene(0, 0) * -1)
        painter.restore()

    def set_graph(self, graph):
        scene = self.scene()
        self._nodes.clear()
        self._active = self._pressed = None
        scene.clear()
        positions, edges, width, height = _layout(graph)
        scene.setSceneRect(0, 0, width, height)
        wire = QColor("#8896ae")
        for i, (a, b) in enumerate(edges):
            origin, *points = edge_route(positions[a], positions[b], width, i)
            path = QPainterPath(QPointF(*origin))
            for p in points:
                if len(p) == 2:
                    path.lineTo(*p)
                else:
                    path.quadTo(*p)
            scene.addPath(path, QPen(wire, 1.8))
            x, y = points[-1]
            path = QPainterPath(QPointF(x - 4, y - 7))
            path.lineTo(x, y)
            path.lineTo(x + 4, y - 7)
            path.closeSubpath()
            scene.addPath(path, QPen(wire, 1.8), wire)
        for key, position in positions.items():
            node = _Node(key, position, graph, self._icons)
            self._nodes[key] = node
            scene.addItem(node)
        if not positions:
            scene.addSimpleText("No layers or endpoints").setPos(20, 10)
        self._auto_scale = True
        self._fit_scene()

    def select_node(self, role, index, reveal=False):
        if self._active:
            self._active.active = False
            self._active.update()
        self._active = self._nodes.get((role, index))
        if self._active:
            self._active.active = True
            self._active.update()
            if reveal:
                self.ensureVisible(self._active, 12, 12)

    def _scale(self, ratio):
        self.setTransform(QTransform.fromScale(ratio, ratio))
        self.zoomChanged.emit(round(100 * ratio))

    def _fit_scene(self):
        rect = self.sceneRect()
        if rect.isEmpty():
            return
        ratio = min(
            self.viewport().width() / rect.width(),
            self.viewport().height() / rect.height(),
        )
        # Open long models at a readable scale. Explicit Fit shows the entire graph.
        if self._auto_scale:
            ratio = min(1.25, ratio) if ratio >= 0.68 else 0.9
        self._scale(min(4, ratio))
        self.centerOn(rect.center().x(), 0)

    def fit(self):
        self._auto_scale = False
        self._fit_scene()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_scale:
            self._fit_scene()

    def zoom(self, factor):
        self._auto_scale = False
        current = self.transform().m11()
        self._scale(min(4, max(min(current, 0.05), current * factor)))

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self.zoom(1.15 ** (event.angleDelta().y() / 120))
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
            event.accept()
        else:
            super().wheelEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self._pressed is not None and event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            point = event.position().toPoint()
            clicked = (point - self._pressed).manhattanLength() < 5
            self._pressed = None
            item = self.itemAt(point)
            if clicked and isinstance(item, _Node):
                self.select_node(*item.key)
                self.nodeClicked.emit(*item.key)
