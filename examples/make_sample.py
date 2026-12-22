"""Generate a tiny two-branch edge classifier without TensorFlow or training.

The input is a 16 x 16 grayscale image with values in [0, 1]. Output scores
are probabilities for a vertical edge, a horizontal edge, and a blank image.
"""

from pathlib import Path

import flatbuffers
import numpy as np
import tflite as tf


def make_model() -> bytes:
    builder = flatbuffers.Builder(4096)

    def table(kind, **fields):
        # The generated schema exposes e.g. TensorStart, TensorAddName, TensorEnd.
        getattr(tf, kind + "Start")(builder)
        for key, value in fields.items():
            getattr(tf, kind + "Add" + key)(builder, value)
        return getattr(tf, kind + "End")(builder)

    def offsets(items):
        builder.StartVector(4, len(items), 4)
        for item in reversed(items):
            builder.PrependUOffsetTRelative(item)
        return builder.EndVector()

    def ints(values):
        return builder.CreateNumpyVector(np.asarray(values, dtype=np.int32))

    buffers = [table("Buffer")]  # Buffer zero is reserved for non-constant tensors.
    tensors = []
    codes = {}
    operators = []

    def tensor(name, shape, values=None):
        index = 0
        if values is not None:
            data = np.asarray(values, dtype="<f4").reshape(shape).tobytes()
            index = len(buffers)
            buffers.append(table("Buffer", Data=builder.CreateByteVector(data)))
        tensors.append(
            table(
                "Tensor",
                Name=builder.CreateString(name),
                Shape=ints(shape),
                Type=tf.TensorType.FLOAT32,
                Buffer=index,
                HasRank=True,
            )
        )
        return len(tensors) - 1

    def layer(code, inputs, output, options, **fields):
        if code not in codes:
            codes[code] = len(codes)
        operators.append(
            table(
                "Operator",
                OpcodeIndex=codes[code],
                Inputs=ints(inputs),
                Outputs=ints([output]),
                BuiltinOptionsType=getattr(tf.BuiltinOptions, options),
                BuiltinOptions=table(options, **fields),
            )
        )
        return output

    image = tensor("image", [1, 16, 16, 1])
    kernel = np.array([[0, 0, 0], [-1, 0, 1], [0, 0, 0]])
    edges = {}
    for name, pattern in [("vertical", kernel), ("horizontal", kernel.T)]:
        # Paired filters detect both dark-to-light and light-to-dark edges.
        weights = tensor(name + "/filters", [2, 3, 3, 1], [pattern, -pattern])
        bias = tensor(name + "/bias", [2], [0, 0])
        edges[name] = layer(
            tf.BuiltinOperator.CONV_2D,
            [image, weights, bias],
            tensor(name + "/edges", [1, 14, 14, 2]),
            "Conv2DOptions",
            Padding=tf.Padding.VALID,
            StrideH=1,
            StrideW=1,
            FusedActivationFunction=tf.ActivationFunctionType.RELU,
        )

    branches = []
    for name, detected in edges.items():
        pooled = layer(
            tf.BuiltinOperator.MAX_POOL_2D,
            [detected],
            tensor(name + "/pooled", [1, 7, 7, 2]),
            "Pool2DOptions",
            Padding=tf.Padding.VALID,
            FilterHeight=2,
            FilterWidth=2,
            StrideH=2,
            StrideW=2,
        )
        branches.append(pooled)

    merged = layer(
        tf.BuiltinOperator.CONCATENATION,
        branches,
        tensor("features", [1, 7, 7, 4]),
        "ConcatenationOptions",
        Axis=3,
    )
    flat = layer(
        tf.BuiltinOperator.RESHAPE,
        [merged],
        tensor("flatten", [1, 196]),
        "ReshapeOptions",
        NewShape=ints([1, 196]),
    )
    # Sum responses for each orientation. A constant blank score wins if both are low.
    weights = np.tile([[1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]], (1, 49))
    logits = layer(
        tf.BuiltinOperator.FULLY_CONNECTED,
        [
            flat,
            tensor("classifier/weights", [3, 196], weights),
            tensor("classifier/bias", [3], [0, 0, 4]),
        ],
        tensor("logits", [1, 3]),
        "FullyConnectedOptions",
    )
    output = layer(
        tf.BuiltinOperator.SOFTMAX,
        [logits],
        tensor("probabilities", [1, 3]),
        "SoftmaxOptions",
        Beta=1.0,
    )

    graph = table(
        "SubGraph",
        Name=builder.CreateString("main"),
        Tensors=offsets(tensors),
        Inputs=ints([image]),
        Outputs=ints([output]),
        Operators=offsets(operators),
    )
    opcodes = [
        table("OperatorCode", DeprecatedBuiltinCode=code, BuiltinCode=code, Version=1)
        for code in codes
    ]
    model = table(
        "Model",
        Version=3,
        Subgraphs=offsets([graph]),
        OperatorCodes=offsets(opcodes),
        Buffers=offsets(buffers),
        Description=builder.CreateString("Tiny Vision: vertical edge, horizontal edge, blank"),
    )
    builder.Finish(model, file_identifier=b"TFL3")
    return bytes(builder.Output())


if __name__ == "__main__":
    Path(__file__).with_name("tiny_vision.tflite").write_bytes(make_model())
