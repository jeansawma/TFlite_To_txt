"""Test TFLite metadata parsing, tensor decoding, and full text reports."""

import json
import unittest

import flatbuffers
import numpy as np
import tflite

from examples.make_sample import make_model
from model import input_role, iter_report, parse_model, tensor_values, text_report


def custom_model(optional_input=-1, constant=None):
    """Two subgraphs sharing an op code, each with local tensor IDs."""
    builder = flatbuffers.Builder(512)

    def table(kind, **fields):
        getattr(tflite, kind + "Start")(builder)
        for name, value in fields.items():
            getattr(tflite, kind + "Add" + name)(builder, value)
        return getattr(tflite, kind + "End")(builder)

    def offsets(*items):
        builder.StartVector(4, len(items), 4)
        for item in reversed(items):
            builder.PrependUOffsetTRelative(item)
        return builder.EndVector()

    def vector(*values, dtype=np.int32):
        return builder.CreateNumpyVector(np.array(values, dtype=dtype))

    quant = table(
        "QuantizationParameters",
        Scale=vector(0.25, 0.75, dtype=np.float32),
        ZeroPoint=vector(0, 1, dtype=np.int64),
        QuantizedDimension=1,
    )
    source = table(
        "Tensor",
        Shape=vector(1, 2),
        ShapeSignature=vector(-1, 2),
        Type=tflite.TensorType.INT8,
        Quantization=quant,
        Buffer=int(constant is not None),
    )
    code = table(
        "OperatorCode",
        BuiltinCode=tflite.BuiltinOperator.CUSTOM,
        CustomCode=builder.CreateString("ExampleOp"),
    )
    op = table("Operator", Inputs=vector(0, optional_input), Outputs=vector(1))
    graphs = []
    for name, known_rank in [("scalar", True), ("unknown", False)]:
        output = table("Tensor", HasRank=known_rank)
        graphs.append(
            table(
                "SubGraph",
                Name=builder.CreateString(name),
                Tensors=offsets(source, output),
                Inputs=vector(0) if constant is None else vector(),
                Outputs=vector(1),
                Operators=offsets(op),
            )
        )
    buffers = [table("Buffer")]
    if constant is not None:
        buffers.append(table("Buffer", Data=builder.CreateByteVector(constant)))
    model = table(
        "Model",
        Version=3,
        Subgraphs=offsets(*graphs),
        Buffers=offsets(*buffers),
        OperatorCodes=offsets(code),
    )
    builder.Finish(model, file_identifier=b"TFL3")
    return bytes(builder.Output())


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.model = parse_model(custom_model(), "custom.tflite")

    def test_subgraphs_and_optional_inputs(self):
        first, second = self.model["subgraphs"]
        self.assertEqual(first["tensors"][1]["shape"], [])
        self.assertIsNone(second["tensors"][1]["shape"])
        self.assertEqual(second["layers"][0]["inputs"], [0, -1])
        report = text_report(self.model)
        self.assertIn("Subgraph 1 · unknown", report)
        self.assertEqual(report.count("[01] CUSTOM (ExampleOp)"), 2)
        self.assertIn("T0 INT8 [-1, 2], omitted", report)

    def test_dynamic_shape_and_per_channel_quantization(self):
        tensor = self.model["subgraphs"][0]["tensors"][0]
        self.assertEqual(tensor["shape"], [-1, 2])
        self.assertEqual(tensor["dtype"], "INT8")
        self.assertIn("scale=0.25, 0.75, zero point=0, 1, axis=1", text_report(self.model))

    def test_invalid_tensor_references(self):
        for index in (-2, 2):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "tensor reference"):
                parse_model(custom_model(index), "broken.tflite")


class ValueTests(unittest.TestCase):
    def test_sample_weights_and_biases(self):
        data = make_model()
        model = json.loads(json.dumps(parse_model(data, "tiny_vision.tflite")))
        tensors = model["subgraphs"][0]["tensors"]
        filters = tensor_values(data, tensors[1])
        self.assertEqual(filters.shape, (2, 3, 3, 1))
        np.testing.assert_array_equal(filters[0, 1, :, 0], [-1, 0, 1])
        np.testing.assert_array_equal(tensor_values(data, tensors[12]), [0, 0, 4])
        with self.assertRaisesRegex(ValueError, "runtime"):
            tensor_values(data, tensors[0])

        report = text_report(model, data)
        self.assertEqual(report, "".join(iter_report(model, data)))
        self.assertTrue(report.startswith(text_report(model)))
        self.assertIn("[01] CONV_2D · Weights", report)
        self.assertIn("[07] FULLY_CONNECTED · Bias", report)
        self.assertIn("[0:3] 0.0, 0.0, 4.0", report)
        self.assertEqual(input_role({"type": "TRANSPOSE_CONV"}, 3), "Bias")
        self.assertEqual(input_role({"type": "RESHAPE"}, 1), "Shape")

    def test_shared_quantized_buffer_uses_storage_shape_and_raw_values(self):
        data = custom_model(constant=b"\x80\x7f")
        model = parse_model(data, "quantized.tflite")
        tensor = model["subgraphs"][0]["tensors"][0]
        self.assertEqual(tensor["shape"], [-1, 2])
        np.testing.assert_array_equal(tensor_values(data, tensor), [[-128, 127]])
        report = text_report(model, data)
        self.assertEqual(report.count("[0:2] -128, 127"), 1)
        self.assertIn("Same values as subgraph 0 T0", report)

    def test_packed_and_half_precision_types(self):
        for kind, data, expected in (
            ("INT4", b"\xf8\x17\xf2", [-8, -1, 7, 1, 2]),
            ("FLOAT16", b"\x00\x3c\x00\xc0", [1, -2]),
            ("BFLOAT16", b"\x80\x3f\x00\xc0", [1, -2]),
        ):
            with self.subTest(dtype=kind):
                tensor = {
                    "offset": 0,
                    "bytes": len(data),
                    "dtype": kind,
                    "shape": [len(expected)],
                    "sparse": False,
                }
                np.testing.assert_array_equal(tensor_values(data, tensor), expected)

    def test_large_report_omits_no_values(self):
        values = np.arange(-2100, 2101, dtype="<i2")
        data = values.tobytes()
        model = parse_model(custom_model(), "large.tflite")
        tensor = model["subgraphs"][0]["tensors"][0]
        tensor.update(dtype="INT16", offset=0, bytes=len(data), shape=[values.size])
        chunks = list(iter_report(model, data))
        rows = [c for c in chunks if c.startswith("    [") and ":" in c]
        self.assertGreater(len(rows), 1)
        result = []
        for row in "".join(rows).splitlines():
            indices, items = row.strip().split("] ")
            start, stop = map(int, indices[1:].split(":"))
            self.assertEqual(start, len(result))
            result.extend(map(int, items.split(", ")))
            self.assertEqual(stop, len(result))
        np.testing.assert_array_equal(result, values)

    def test_corrupt_and_unsupported_storage(self):
        data = custom_model(constant=b"\x00")
        model = parse_model(data, "broken.tflite")
        tensor = model["subgraphs"][0]["tensors"][0]
        self.assertIn("Values unavailable", text_report(model, data))
        for changes in ({}, {"sparse": True}, {"dtype": "STRING"}, {"offset": len(data)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                tensor_values(data, tensor | changes)
