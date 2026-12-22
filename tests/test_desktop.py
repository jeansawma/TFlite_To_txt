"""Exercise the standalone window with real Qt clicks, without a display server."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app import SAMPLE, export
from desktop import MainWindow, configure
from graph import _layout
from tests.test_model import custom_model


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])
        configure(cls.app)

    def setUp(self):
        self.window = MainWindow(SAMPLE)
        self.window.show()
        self.app.processEvents()
        self.inspector = self.window.inspector
        self.values = self.inspector.values

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def click_node(self, role, index):
        network = self.window.network
        x, y, height = _layout(self.window.graph)[0][(role, index)]
        point = network.mapFromScene(x, y + height / 2)
        QTest.mouseClick(network.viewport(), Qt.LeftButton, pos=point)
        self.app.processEvents()

    def test_switch_filters_and_read_cell(self):
        self.click_node("layer", 1)
        self.assertIn("horizontal/filters", self.values.title.text())
        matrix = self.values.table
        self.assertEqual(matrix.model().index(0, 1).data(), "-1")
        self.values.selectors[0].setValue(1)
        cell = matrix.model().index(0, 1)
        self.assertEqual(cell.data(), "1")
        QTest.mouseClick(matrix.viewport(), Qt.LeftButton, pos=matrix.visualRect(cell).center())
        self.assertIn("[1, 0, 1, 0]", self.values.readout.text())
        self.assertIn("1.0", self.values.readout.text())

    def test_dense_weights_bias_and_runtime_tensors(self):
        self.click_node("layer", 6)
        self.assertEqual(self.values.values.shape, (3, 196))
        tree = self.inspector.tensors
        pos = tree.visualItemRect(tree.topLevelItem(2)).center()
        QTest.mouseClick(tree.viewport(), Qt.LeftButton, pos=pos)
        np.testing.assert_array_equal(self.values.values, [0, 0, 4])
        self.click_node("layer", 2)
        self.assertIn("runtime", self.values.info.text())
        self.assertFalse(self.values.table.isVisible())
        self.click_node("input", 0)
        self.assertEqual(self.inspector.name.text(), "Model input")
        self.click_node("output", 14)
        self.assertIn("probabilities", self.values.title.text())

    def test_load_quantized_model_and_switch_subgraphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "two.tflite"
            source.write_bytes(custom_model(constant=b"\x80\x7f"))
            self.window.load(source)
            self.window.subgraphs.setCurrentIndex(1)
            self.app.processEvents()
            self.assertEqual(self.window.graph["name"], "unknown")
            self.assertIn("scale=0.25", self.values.info.text())
            np.testing.assert_array_equal(self.values.values, [[-128, 127]])

    def test_save_matches_cli_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            export(SAMPLE, output)
            self.window.text_tab.click()
            preview = self.window.report.toPlainText()
            self.assertIn("[07] FULLY_CONNECTED · Weights", preview)
            self.assertIn("[0:3] 0.0, 0.0, 4.0", preview)
            with patch.object(
                self.window, "destination", side_effect=lambda ext: output / ("test." + ext)
            ):
                self.window.save_svg()
                self.window.save_btn.click()
                self.assertTrue(self.window.writer.wait(5000))
                self.app.processEvents()
                self.assertIsNone(self.window.writer)
            self.assertEqual((output / "test.txt").read_text(encoding="utf-8"), preview)
            for ext in (".txt", ".svg"):
                self.assertEqual(
                    (output / ("test" + ext)).read_bytes(),
                    (output / SAMPLE.with_suffix(ext).name).read_bytes(),
                )
