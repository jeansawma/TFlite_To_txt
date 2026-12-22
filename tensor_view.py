"""A virtualized, read-only view over slices of a TFLite tensor."""

import math

import numpy as np
from PySide6.QtCore import QAbstractTableModel, Qt
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QGridLayout,
    QHeaderView,
    QLabel,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from model import tensor_values


def axes_for(shape, op):
    """Return the row/column axes and named selectors in original tensor order."""
    if len(shape) == 4 and op in ("CONV_2D", "TRANSPOSE_CONV", "DEPTHWISE_CONV_2D"):
        if op == "DEPTHWISE_CONV_2D":
            return (1, 2), {0: "Batch", 3: "Filter"}
        return (1, 2), {0: "Filter", 3: "Channel"}
    n = len(shape)
    return tuple(range(max(n - 2, 0), n)), {i: f"Axis {i}" for i in range(n - 2)}


class Matrix(QAbstractTableModel):
    """Only format visible cells, even for a large dense matrix."""

    def __init__(self, values, parent):
        super().__init__(parent)
        self.values = values
        # Sample a bounded number of cells for color scaling on large matrices.
        rows, cols = values.shape
        sample = values[:: max(1, math.ceil(rows / 256)), :: max(1, math.ceil(cols / 256))]
        numeric = np.abs(sample) if np.iscomplexobj(sample) else sample.astype(float)
        self.limit = float(np.max(np.abs(numeric[np.isfinite(numeric)]), initial=0)) or 1

    def rowCount(self, parent=None):
        return self.values.shape[0]

    def columnCount(self, parent=None):
        return self.values.shape[1]

    def headerData(self, section, orientation, role):
        if role == Qt.DisplayRole:
            return str(section)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self.values[index.row(), index.column()]
        if role == Qt.TextAlignmentRole:
            return Qt.AlignCenter
        if role == Qt.ToolTipRole:
            return str(value)
        if role == Qt.DisplayRole:
            return f"{value:.6g}" if value.dtype.kind in "fc" else str(value)
        if role == Qt.BackgroundRole:
            n = float(abs(value) if np.iscomplexobj(value) else value)
            if n and math.isfinite(n):
                color = QColor("#306fea" if n < 0 else "#00957d")
                color.setAlphaF(0.08 + 0.27 * min(1, abs(n) / self.limit))
                return color
            return QColor("#f6f8fc")
        return None


class TensorView(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        self.title = QLabel()
        self.title.setObjectName("tensorTitle")
        self.title.setTextFormat(Qt.PlainText)
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.info = QLabel()
        self.info.setTextFormat(Qt.PlainText)
        self.info.setWordWrap(True)
        self.info.setObjectName("muted")
        layout.addWidget(self.info)
        self.controls = QGridLayout()
        layout.addLayout(self.controls)
        self.table = QTableView()
        self.table.setObjectName("matrix")
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.horizontalHeader().setDefaultSectionSize(100)
        self.table.verticalHeader().setDefaultSectionSize(34)
        layout.addWidget(self.table)
        self.readout = QLabel()
        self.readout.setObjectName("readout")
        self.readout.setWordWrap(True)
        self.readout.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.readout)
        copy = QShortcut(QKeySequence.Copy, self.table, activated=self.copy_value)
        copy.setContext(Qt.WidgetShortcut)
        self.selectors = {}

    def copy_value(self):
        index = self.table.currentIndex()
        if index.isValid():
            QApplication.clipboard().setText(index.data(Qt.ToolTipRole))

    def show_tensor(self, data, tensor, tensor_id, role, op):
        while self.controls.count():
            item = self.controls.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        self.selectors.clear()
        self.values = None
        old = self.table.model()
        self.table.setModel(None)
        if old is not None:
            old.deleteLater()
        self.table.hide()
        self.readout.hide()
        name = tensor["name"] or "Unnamed tensor"
        self.title.setText(f"{role}   ·   T{tensor_id}   ·   {name}")
        notes = [tensor["quantization"]] if tensor["quantization"] else []
        if not tensor["bytes"]:
            notes.append(
                "Values are supplied or computed at runtime. No values are stored in the file for this tensor."
            )
        else:
            try:
                self.values = tensor_values(data, tensor)
            except ValueError as exc:
                notes.append(str(exc))
        if self.values is not None and self.values.size:
            self.axes, names = axes_for(self.values.shape, op)
            for axis, label in names.items():
                length = self.values.shape[axis]
                if length == 1:
                    continue
                spin = QSpinBox()
                spin.setRange(0, length - 1)
                spin.setSuffix(f" / {length - 1}")
                spin.setToolTip(f"{label} index from 0 to {length - 1}")
                spin.setAccessibleName(label)
                spin.valueChanged.connect(self._slice)
                row, pair = divmod(len(self.selectors), 2)
                self.selectors[axis] = spin
                self.controls.addWidget(QLabel(label), row, 2 * pair)
                self.controls.addWidget(spin, row, 2 * pair + 1)
            self.controls.setColumnStretch(4, 1)
            if op == "FULLY_CONNECTED" and role == "Weights" and self.values.ndim == 2:
                notes.append("Rows are output neurons. Columns are input features.")
            self._slice()
            self.table.show()
            self.readout.show()
        self.info.setText("  ·  ".join(notes))
        self.info.setVisible(bool(notes))

    def _slice(self):
        indices = [slice(None) if i in self.axes else 0 for i in range(self.values.ndim)]
        for axis, spin in self.selectors.items():
            indices[axis] = spin.value()
        self.indices = indices
        plane = np.atleast_2d(self.values[tuple(indices)])
        old = self.table.model()
        matrix = Matrix(plane, self.table)
        self.table.setModel(matrix)
        if old:
            old.deleteLater()
        for header, small in (
            (self.table.horizontalHeader(), plane.shape[1] <= 4),
            (self.table.verticalHeader(), plane.shape[0] <= 4),
        ):
            header.setSectionResizeMode(QHeaderView.Stretch if small else QHeaderView.Interactive)
        self.table.selectionModel().currentChanged.connect(self._inspect)
        self.table.setFixedHeight(85 if plane.shape[0] == 1 else 170)
        self.readout.setText("Select a cell to see its index and full value.")

    def _inspect(self, index, _previous):
        if not index.isValid():
            return
        indices = self.indices.copy()
        coords = (index.row(), index.column())
        for axis, value in zip(reversed(self.axes), reversed(coords)):
            indices[axis] = value
        value = self.values[tuple(indices)]
        self.readout.setText(f"Index {indices}     =     {value!s}")
