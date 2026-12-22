"""End-to-end checks for the web API, CLI, and generated artifacts."""

import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from xml.etree import ElementTree

from app import SAMPLE, app
from examples.make_sample import make_model
from graph import diagram
from tests.test_model import custom_model


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.data = SAMPLE.read_bytes()

    def test_example_network(self):
        data = self.client.get("/api/sample").get_json()
        self.assertEqual(data["filename"], SAMPLE.name)
        self.assertEqual(len(data["subgraphs"]), 1)
        graph = data["subgraphs"][0]
        self.assertEqual(len(graph["tensors"]), 15)
        self.assertEqual(graph["inputs"], [0])
        self.assertEqual(graph["outputs"], [14])
        self.assertEqual(graph["layers"][4]["inputs"], [7, 8])
        self.assertEqual(
            graph["layers"][0]["options"],
            {"activation": "RELU", "kernel": "3 × 3", "padding": "VALID", "stride": "1 × 1"},
        )
        self.assertIn("[08] SOFTMAX", data["report"])
        self.assertIn("T14 | probabilities | FLOAT32 [1, 3]", data["report"])
        svg = ElementTree.fromstring(graph["svg"])
        self.assertEqual(len(svg.findall(".//*[@data-index]")), 8)
        self.assertEqual(len(svg.findall(".//*[@marker-end]")), 10)
        self.assertIn("Fully Connected", "".join(svg.itertext()))

    def test_upload_matches_sample(self):
        response = self.client.post("/api/convert?name=tiny_vision.tflite", data=make_model())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), self.client.get("/api/sample").get_json())
        self.assertIn("no-store", response.headers["Cache-Control"])

    def test_download_includes_stored_values(self):
        result = self.client.post(
            "/api/convert?report=full&name=tiny_vision.tflite", data=self.data
        )
        self.assertEqual(result.mimetype, "text/plain")
        report = result.get_data(as_text=True)
        self.assertIn("[01] CONV_2D · Weights", report)
        self.assertIn("[0:3] 0.0, 0.0, 4.0", report)
        self.assertEqual(self.client.get("/api/sample").get_json()["report"], report)

    def test_invalid_files(self):
        for payload in (b"", b"plain text", b"junkTFL3", self.data[:120], self.data[:-100]):
            with self.subTest(size=len(payload)):
                response = self.client.post("/api/convert", data=payload)
                self.assertEqual(response.status_code, 400)
                self.assertTrue(response.get_json()["error"])
        response = self.client.post("/api/convert?name=file.txt", data=self.data)
        self.assertEqual(response.status_code, 400)

    def test_upload_limit(self):
        with unittest.mock.patch.dict(app.config, MAX_CONTENT_LENGTH=16):
            response = self.client.post("/api/convert", data=self.data)
            self.assertEqual(response.status_code, 413)
            self.assertIn("command-line", response.get_json()["error"])

    def test_custom_op_label_is_escaped(self):
        graph = self.client.get("/api/sample").get_json()["subgraphs"][0]
        graph["layers"][0]["type"] = "<script> & </script>"
        root = ElementTree.fromstring(diagram(graph))
        self.assertNotIn("script", [node.tag.split("}")[-1] for node in root.iter()])
        self.assertIn("<script> & </script>", "".join(root.itertext()))

    def test_cli_exports_each_subgraph(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path / "two.tflite"
            source.write_bytes(custom_model())
            result = subprocess.run(
                [sys.executable, str(SAMPLE.parents[1] / "app.py"), str(source), "-o", tmp],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Subgraphs: 2", (path / "two.txt").read_text(encoding="utf-8"))
            for i in (0, 1):
                svg = ElementTree.parse(path / f"two.subgraph-{i}.svg")
                self.assertIn("ExampleOp", "".join(svg.getroot().itertext()))
