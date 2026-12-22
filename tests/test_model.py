"""Schema cases that are absent from the runnable CNN sample."""

import unittest

import flatbuffers
import numpy as np
import tflite

from model import parse_model, text_report


def custom_model(optional_input=-1):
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
                Inputs=vector(0),
                Outputs=vector(1),
                Operators=offsets(op),
            )
        )
    model = table(
        "Model",
        Version=3,
        Subgraphs=offsets(*graphs),
        Buffers=offsets(table("Buffer")),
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
