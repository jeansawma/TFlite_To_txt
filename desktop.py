"""Native Qt model inspector. No HTTP server or web view is involved."""

import sys
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, Qt, QThread, QTimer
from PySide6.QtGui import QFont, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from graph import appearance, diagram, icon
from model import input_role, iter_report, parse_model
from network_view import NetworkView
from tensor_view import TensorView

ASSETS = Path(__file__).parent / "static"
SYMBOLS = {
    "open": "M3 10V5h7l2 3h8v3M3 10h19l-3 10H4Z",
    "save": "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    "svg": "M3 3h18v18H3ZM3 18l6-6 4 4 4-6 4 5M8 8h1",
    "prev": "m15 5-7 7 7 7",
    "next": "m9 5 7 7-7 7",
    "fit": "M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5M8 9h8v6H8Z",
    "in": "M4 12h16M12 4v16",
    "out": "M4 12h16",
    "graph": "M8 3h8v6H8ZM12 9v4M5 16v-3h14v3M2 16h6v5H2ZM16 16h6v5h-6Z",
    "txt": "M5 2h9l5 5v15H5ZM13 2v6h6M9 12h6M9 16h6",
}


def label(text="", style=""):
    result = QLabel(text)
    result.setObjectName(style)
    result.setTextFormat(Qt.PlainText)
    return result


def artwork(content, size, box=24):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {box} {box}">{content}</svg>'
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    with QPainter(pix) as painter:
        QSvgRenderer(svg.encode()).render(painter)
    pix.setDevicePixelRatio(2)
    return pix


def button(caption, action, symbol=None, style="", hint=""):
    b = QPushButton(caption)
    b.setObjectName(style)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(action)
    if symbol:
        color = "white" if style == "primary" else "#43516c"
        path = f'<path d="{SYMBOLS[symbol]}" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        b.setIcon(QIcon(artwork(path, 18)))
    if hint:
        b.setToolTip(hint)
        b.setAccessibleName(hint)
    return b


def row(parent, margins=(0, 0, 0, 0), spacing=10):
    line = QHBoxLayout()
    line.setContentsMargins(*margins)
    line.setSpacing(spacing)
    parent.addLayout(line)
    return line


def dimensions(tensor):
    shape = tensor["shape"]
    if shape is None:
        return "Unknown"
    return " × ".join("?" if n < 0 else str(n) for n in shape) or "Scalar"


class Inspector(QFrame):
    """Links the selected graph node to its operator settings and tensor data."""

    def __init__(self, navigate):
        super().__init__()
        self.setObjectName("panel")
        self.setMinimumWidth(360)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        head = row(layout, (17, 10, 13, 10), 6)
        head.addWidget(label("Layer inspector", "heading"))
        head.addStretch()
        self.previous = button("", lambda: navigate(-1), "prev", "tool", "Previous layer")
        self.next = button("", lambda: navigate(1), "next", "tool", "Next layer")
        self.counter = label("", "muted")
        for control in (self.previous, self.counter, self.next):
            head.addWidget(control)
        layout.addWidget(label("", "rule"))
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        self.area.setWidget(body)
        layout.addWidget(self.area)
        inner = QVBoxLayout(body)
        inner.setContentsMargins(18, 15, 18, 15)
        inner.setSpacing(12)
        title = row(inner)
        self.badge = label()
        title.addWidget(self.badge)
        names = QVBoxLayout()
        names.setSpacing(1)
        self.name = label("", "name")
        self.name.setWordWrap(True)
        names.addWidget(self.name)
        self.code = label("", "muted")
        self.code.setWordWrap(True)
        names.addWidget(self.code)
        title.addLayout(names, 1)
        self.settings = QGridLayout()
        self.settings.setHorizontalSpacing(14)
        self.settings.setVerticalSpacing(5)
        inner.addLayout(self.settings)
        self.explanation = label("", "muted")
        self.explanation.setWordWrap(True)
        inner.addWidget(self.explanation)
        self.tensors = QTreeWidget()
        self.tensors.setRootIsDecorated(False)
        self.tensors.setUniformRowHeights(True)
        self.tensors.setHeaderLabels(["Tensor", "Shape", "Type"])
        self.tensors.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tensors.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tensors.header().setStretchLastSection(False)
        self.tensors.header().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tensors.setCursor(Qt.PointingHandCursor)
        self.tensors.currentItemChanged.connect(self._tensor_selected)
        inner.addWidget(self.tensors)
        self.values = TensorView()
        inner.addWidget(self.values)
        inner.addStretch()

    def display(self, graph, data, role, index):
        self.graph, self.data = graph, data
        layers = graph["layers"]
        self.index = index if role == "layer" else (-1 if role == "input" else len(layers))
        self.previous.setEnabled(self.index > 0)
        self.next.setEnabled(self.index < len(layers) - 1)
        self.counter.setText(
            f"{index + 1:02} / {len(layers):02}" if role == "layer" else role.title()
        )
        while self.settings.count():
            item = self.settings.takeAt(0).widget()
            item.hide()
            item.deleteLater()
        if role == "layer":
            layer = layers[index]
            self.op = layer["type"]
            kind, name = appearance(self.op)
            self.name.setText(name)
            self.code.setText(f"{self.op}   ·   v{layer['version']}")
            for j, (key, value) in enumerate(layer["options"].items()):
                item = label(f"{key.capitalize()}    {value}", "option")
                item.setWordWrap(True)
                self.settings.addWidget(item, j // 2, j % 2)
            ports = [(input_role(layer, pos), t) for pos, t in enumerate(layer["inputs"])]
            ports += [("Output", t) for t in layer["outputs"]]
        else:
            self.op, kind = "", "other"
            self.name.setText("Model " + role)
            self.code.setText(graph["tensors"][index]["name"] or f"Tensor {index}")
            ports = [(role.title(), index)]
        self.badge.setPixmap(artwork(icon(kind), 40, 40))
        explanation = {
            "MAX_POOL_2D": "Keeps the largest value in each pooling window, separately for each channel.",
            "AVERAGE_POOL_2D": "Averages values in each pooling window, separately for each channel.",
            "RESHAPE": "Changes the tensor dimensions while keeping the elements in the same order.",
            "CONCATENATION": "Joins the input tensors along the configured axis.",
            "SOFTMAX": "Normalizes the scores along the last dimension into probabilities.",
            "ADD": "Adds corresponding elements, broadcasting smaller dimensions as needed.",
            "RELU": "Replaces negative values with zero.",
        }.get(self.op)
        self.explanation.setVisible(bool(explanation))
        self.explanation.setText(explanation or "")
        self.tensors.clear()
        first, preferred = None, None
        for caption, t in ports:
            if t < 0:
                item = QTreeWidgetItem([caption, "Omitted", "—"])
                item.setDisabled(True)
            else:
                tensor = graph["tensors"][t]
                item = QTreeWidgetItem(
                    [f"{caption}  ·  T{t}", dimensions(tensor), tensor["dtype"].lower()]
                )
                item.setData(0, Qt.UserRole, (caption, t))
                for col in range(3):
                    item.setToolTip(col, f"{tensor['name']}  ·  {item.text(col)}")
                first = first or item
                if tensor["bytes"] and (preferred is None or caption == "Weights"):
                    preferred = item
            self.tensors.addTopLevelItem(item)
        self.tensors.setFixedHeight(31 + min(5, len(ports)) * 30)
        self.tensors.setVisible(bool(ports))
        self.values.setVisible(first is not None)
        if first is not None:
            self.tensors.setCurrentItem(preferred or first)
        self.area.verticalScrollBar().setValue(0)

    def _tensor_selected(self, item, _previous):
        if item is None or item.isDisabled():
            return
        role, t = item.data(0, Qt.UserRole)
        self.values.show_tensor(self.data, self.graph["tensors"][t], t, role, self.op)


class ReportWriter(QThread):
    """Write large weights incrementally and keep an existing file intact on failure."""

    def __init__(self, path, model, data):
        super().__init__()
        self.path, self.model, self.data = path, model, data
        self.error = None

    def run(self):
        out = QSaveFile(str(self.path))
        try:
            if not out.open(QIODevice.WriteOnly):
                raise OSError(out.errorString())
            for chunk in iter_report(self.model, self.data):
                encoded = chunk.encode("utf-8")
                if out.write(encoded) != len(encoded):
                    raise OSError(out.errorString())
            if not out.commit():
                raise OSError(out.errorString())
        except (ValueError, OSError, OverflowError, RuntimeError, MemoryError) as exc:
            out.cancelWriting()
            self.error = str(exc) or type(exc).__name__


class MainWindow(QMainWindow):
    def __init__(self, sample):
        super().__init__()
        self.sample = sample
        self.writer = None
        self.setWindowTitle("LiteLens")
        self.setWindowIcon(QIcon(str(ASSETS / "mark.svg")))
        self.setAcceptDrops(True)
        self.resize(1320, 885)
        self.setMinimumSize(890, 570)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("bar")
        layout.addWidget(bar)
        bar.setFixedHeight(68)
        header = QHBoxLayout(bar)
        header.setContentsMargins(22, 15, 22, 15)
        logo = label()
        logo.setPixmap(self.windowIcon().pixmap(36, 36))
        header.addWidget(logo)
        header.addWidget(label("LiteLens", "brand"))
        header.addStretch()
        header.addWidget(button("Load sample", lambda: self.load(self.sample), style="flat"))
        header.addWidget(button("Open model", self.open_file, "open", hint="Open model (Ctrl+O)"))
        self.subgraphs = QComboBox()
        self.subgraphs.setMaximumWidth(170)
        self.subgraphs.currentIndexChanged.connect(self.change_graph)
        overview = row(layout, (24, 17, 22, 17))
        summary = QVBoxLayout()
        summary.setSpacing(3)
        self.filename = label("", "name")
        self.filename.setMinimumWidth(50)
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.stats = label("", "muted")
        summary.addWidget(self.filename)
        summary.addWidget(self.stats)
        overview.addLayout(summary, 1)
        overview.addWidget(self.subgraphs)
        overview.addWidget(button("Export SVG", self.save_svg, "svg"))
        self.save_btn = button(
            "Save TXT", self.save_txt, "save", "primary", "Save with weight values (Ctrl+S)"
        )
        overview.addWidget(self.save_btn)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(16)
        content = row(layout, (20, 0, 20, 18))
        content.addWidget(split)
        layout.setStretch(2, 1)
        panel = QFrame()
        panel.setObjectName("panel")
        pane = QVBoxLayout(panel)
        pane.setContentsMargins(1, 1, 1, 1)
        pane.setSpacing(0)
        toolbar = row(pane, (12, 10, 12, 10), 4)
        self.graph_tab = button("Network graph", lambda: self.tab(0), "graph", "tab")
        self.text_tab = button("Text report", lambda: self.tab(1), "txt", "tab")
        for b in (self.graph_tab, self.text_tab):
            b.setCheckable(True)
            toolbar.addWidget(b)
        toolbar.addStretch()
        self.network = NetworkView()
        self.network.nodeClicked.connect(self.inspect)
        self.zoom_label = label("100%", "muted")
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.zoom_label.setMinimumWidth(46)
        self.network.zoomChanged.connect(lambda n: self.zoom_label.setText(f"{n}%"))
        self.tools = [
            button("", lambda: self.network.zoom(0.8), "out", "tool", "Zoom out"),
            self.zoom_label,
            button("", lambda: self.network.zoom(1.25), "in", "tool", "Zoom in"),
            button("", self.network.fit, "fit", "tool", "Fit to view"),
        ]
        for control in self.tools:
            toolbar.addWidget(control)
        pane.addWidget(label("", "rule"))
        self.stack = QStackedWidget()
        self.stack.addWidget(self.network)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.stack.addWidget(self.report)
        pane.addWidget(self.stack)
        split.addWidget(panel)
        self.inspector = Inspector(self.navigate)
        split.addWidget(self.inspector)
        split.setSizes([840, 425])
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        QShortcut(QKeySequence.Open, self, activated=self.open_file)
        QShortcut(QKeySequence.Save, self, activated=self.save_txt)
        self.load(sample)

    def open_file(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open model", "", "TensorFlow Lite (*.tflite)")
        if name:
            self.load(Path(name))

    def dragEnterEvent(self, event):
        if any(
            u.isLocalFile() and u.toLocalFile().lower().endswith(".tflite")
            for u in event.mimeData().urls()
        ):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            if url.isLocalFile() and url.toLocalFile().lower().endswith(".tflite"):
                self.load(Path(url.toLocalFile()))
                event.acceptProposedAction()
                break

    def load(self, path):
        try:
            data = path.read_bytes()
            model = parse_model(data, path.name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot open model", str(exc))
            return
        self.data, self.model, self.path = data, model, path
        self.setWindowTitle(f"{path.name} — LiteLens")
        self.filename.setText(path.name)
        self.filename.setToolTip(str(path))
        self.report.clear()
        self.subgraphs.blockSignals(True)
        self.subgraphs.clear()
        for i, graph in enumerate(model["subgraphs"]):
            self.subgraphs.addItem(f"Graph {i}  {graph['name']}")
        self.subgraphs.setVisible(len(model["subgraphs"]) > 1)
        self.subgraphs.blockSignals(False)
        self.change_graph(0)

    def change_graph(self, index):
        self.graph = self.model["subgraphs"][index]
        g = self.graph
        size = len(self.data) / 1024
        unit = f"{size:.1f} KB" if size < 1024 else f"{size / 1024:.1f} MB"
        self.stats.setText(
            f"{unit}    ·    {len(g['layers'])} layers    ·    {len(g['tensors'])} tensors"
        )
        self.tab(0)
        self.network.set_graph(g)
        if g["layers"]:
            self.inspect("layer", 0)
        elif g["inputs"]:
            self.inspect("input", g["inputs"][0])
        elif g["outputs"]:
            self.inspect("output", g["outputs"][0])
        else:
            self.inspector.hide()

    def inspect(self, role, index, reveal=False):
        self.inspector.setVisible(True)
        self.network.select_node(role, index, reveal)
        self.inspector.display(self.graph, self.data, role, index)

    def navigate(self, step):
        index = self.inspector.index + step
        if 0 <= index < len(self.graph["layers"]):
            self.tab(0)
            self.inspect("layer", index, True)

    def tab(self, index):
        self.graph_tab.setChecked(index == 0)
        self.text_tab.setChecked(index == 1)
        self.stack.setCurrentIndex(index)
        for tool in self.tools:
            tool.setVisible(index == 0)
        if index == 1 and self.report.document().isEmpty():
            chunks, count = [], 0
            for chunk in iter_report(self.model, self.data):
                chunks.append(chunk)
                count += len(chunk)
                if count >= 250_000:
                    chunks.append("\nPreview limited. Save TXT to include all stored values.")
                    break
            self.report.setPlainText("".join(chunks))

    def destination(self, suffix):
        dialog = QFileDialog(self, "Save " + suffix.upper())
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setDefaultSuffix(suffix)
        dialog.setNameFilter(f"{suffix.upper()} files (*.{suffix})")
        stem = self.path.stem
        if suffix == "svg" and self.subgraphs.count() > 1:
            stem += f".subgraph-{self.subgraphs.currentIndex()}"
        dialog.selectFile(f"{stem}.{suffix}")
        if dialog.exec():
            target = Path(dialog.selectedFiles()[0])
            if target.suffix.lower() != "." + suffix or target.resolve() == self.path.resolve():
                QMessageBox.warning(self, "Choose another file", f"Choose a .{suffix} output file.")
                return None
            return target
        return None

    def save_svg(self):
        path = self.destination("svg")
        if path:
            try:
                path.write_text(diagram(self.graph), encoding="utf-8")
            except OSError as exc:
                QMessageBox.warning(self, "Export failed", str(exc))

    def save_txt(self):
        if self.writer:
            return
        path = self.destination("txt")
        if path:
            self.save_btn.setEnabled(False)
            self.save_btn.setText("Saving…")
            self.writer = ReportWriter(path, self.model, self.data)
            self.writer.finished.connect(self._saved)
            self.writer.start()

    def _saved(self):
        writer, self.writer = self.writer, None
        self.save_btn.setEnabled(True)
        self.save_btn.setText("Save TXT")
        if writer.error:
            QMessageBox.warning(self, "Export failed", writer.error)
        else:
            self.save_btn.setText("Saved")
            QTimer.singleShot(1800, self, self._reset_button)

    def _reset_button(self):
        if not self.writer:
            self.save_btn.setText("Save TXT")

    def closeEvent(self, event):
        if self.writer and self.writer.isRunning():
            event.ignore()
            QMessageBox.information(
                self, "Saving report", "Please wait for the TXT export to finish."
            )
        else:
            event.accept()


def configure(app):
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    font = QFont("Segoe UI" if sys.platform == "win32" else "Noto Sans")
    font.setPixelSize(14)
    app.setFont(font)
    app.setStyleSheet((ASSETS / "desktop.qss").read_text(encoding="utf-8"))


def run(sample):
    app = QApplication(sys.argv[:1])
    configure(app)
    window = MainWindow(sample)
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(screen.width() - 30, 1320), min(screen.height() - 65, 885))
    window.show()
    return app.exec()
