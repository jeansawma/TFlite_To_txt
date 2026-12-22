"""Inspect TensorFlow Lite FlatBuffers without loading or executing operators."""

import math
import struct
from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import tflite
from flatbuffers.number_types import Int32Flags


def _enum(cls):
    return {v: k for k, v in vars(cls).items() if isinstance(v, int)}


_OPERATORS = _enum(tflite.BuiltinOperator)
_OPTIONS = _enum(tflite.BuiltinOptions)
_DTYPES = _enum(tflite.TensorType)
_ACTIVATIONS = _enum(tflite.ActivationFunctionType)
_PADDING = _enum(tflite.Padding)


class _InvalidModel(ValueError):
    pass


def _name(value):
    if not value:
        return ""
    if len(value) > 4096:
        raise _InvalidModel("A model name or description exceeds 4096 bytes.")
    return "".join(c if c.isprintable() else " " for c in value.decode("utf-8", "replace"))


def _op_type(code):
    # Some exporters populate only the new 32-bit field. The generated
    # BuiltinCode() method reads only the legacy byte for codes below 127.
    number = code._tab.GetSlot(10, code.DeprecatedBuiltinCode(), Int32Flags)
    if number == tflite.BuiltinOperator.CUSTOM:
        custom = _name(code.CustomCode())
        return f"CUSTOM ({custom})" if custom else "CUSTOM"
    return _OPERATORS.get(number, f"BUILTIN_{number}")


def _options(op, inputs, tensors):
    """Decode common attributes from the operator's typed options union."""
    result = {}
    kind = _OPTIONS.get(op.BuiltinOptionsType())
    table = op.BuiltinOptions()
    if table is None or not kind or kind == "NONE":
        return result
    options = getattr(tflite, kind)()
    options.Init(table.Bytes, table.Pos)
    if hasattr(options, "FilterHeight"):
        result["kernel"] = f"{options.FilterHeight()} × {options.FilterWidth()}"
    elif (
        kind in ("Conv2DOptions", "DepthwiseConv2DOptions", "TransposeConvOptions")
        and len(inputs) > 1
        and inputs[1] >= 0
    ):
        # TFLite stores convolution filters with height and width at axes 1, 2.
        shape = tensors[inputs[1]]["shape"]
        if shape and len(shape) == 4:
            result["kernel"] = f"{shape[1]} × {shape[2]}"
    if hasattr(options, "StrideH"):
        stride = [options.StrideH(), options.StrideW()]
        if hasattr(options, "StrideD"):
            stride.insert(0, options.StrideD())
        result["stride"] = " × ".join(map(str, stride))
    if hasattr(options, "Padding"):
        padding = options.Padding()
        result["padding"] = _PADDING.get(padding, padding)
    if hasattr(options, "FusedActivationFunction"):
        activation = options.FusedActivationFunction()
        if activation:
            result["activation"] = _ACTIVATIONS.get(activation, activation)
    if hasattr(options, "DilationHFactor"):
        dilation = [options.DilationHFactor(), options.DilationWFactor()]
        if hasattr(options, "DilationDFactor"):
            dilation.insert(0, options.DilationDFactor())
        if any(d != 1 for d in dilation):
            result["dilation"] = " × ".join(map(str, dilation))
    for attr, label in (
        ("DepthMultiplier", "depth multiplier"),
        ("Axis", "axis"),
        ("Beta", "beta"),
        ("Alpha", "alpha"),
        ("NumSplits", "splits"),
        ("KeepDims", "keep dims"),
        ("ThenSubgraphIndex", "then"),
        ("ElseSubgraphIndex", "else"),
        ("CondSubgraphIndex", "condition"),
        ("BodySubgraphIndex", "body"),
        ("InitSubgraphIndex", "initializer"),
    ):
        if hasattr(options, attr):
            value = getattr(options, attr)()
            if isinstance(value, float) and not math.isfinite(value):
                raise _InvalidModel("Invalid numeric layer option.")
            result[label] = value
    return result


def _quantization(q):
    if q is None or not q.ScaleLength():
        return ""

    def preview(values):
        # Read only a prefix, even for per-channel weight quantization.
        items = ", ".join(
            f"{v:.8g}" if isinstance(v, float) else str(v) for v in values[:4].tolist()
        )
        return items if len(values) <= 4 else f"{items}, … ({len(values)} values)"

    result = f"scale={preview(q.ScaleAsNumpy())}"
    if q.ZeroPointLength():
        result += f", zero point={preview(q.ZeroPointAsNumpy())}"
    if q.ScaleLength() > 1:
        result += f", axis={q.QuantizedDimension()}"
    return result


def _tensor(tensor, model, size):
    if tensor.Buffer() >= model.BuffersLength():
        raise _InvalidModel("Tensor refers to a missing data buffer.")
    buffer = model.Buffers(tensor.Buffer())
    if buffer.DataLength():
        # Data is the first field (vtable offset 4) of the Buffer table.
        # Keep only its position, so the model stays JSON-serializable.
        offset = buffer._tab.Vector(buffer._tab.Offset(4))
        length = buffer.DataLength()
    else:
        # Large models can store data after the FlatBuffer.
        offset, length = buffer.Offset(), buffer.Size()
    if length and (offset < 8 or offset + length > size):
        raise _InvalidModel("Invalid or truncated tensor data buffer.")

    if max(tensor.ShapeLength(), tensor.ShapeSignatureLength()) > 32:
        raise _InvalidModel("A tensor exceeds the rank limit of 32.")
    shape = None
    if not tensor.ShapeIsNone() or tensor.HasRank():
        shape = [tensor.Shape(i) for i in range(tensor.ShapeLength())]
    signature = tensor.ShapeSignatureAsNumpy().tolist() if tensor.ShapeSignatureLength() else None
    return {
        "name": _name(tensor.Name()),
        "shape": signature or shape,
        "dtype": _DTYPES.get(tensor.Type(), f"TYPE_{tensor.Type()}"),
        "bytes": length,
        "offset": offset,
        "sparse": tensor.Sparsity() is not None,
        **({"stored_shape": shape} if length and signature and shape is not None else {}),
        "quantization": _quantization(tensor.Quantization()),
        "variable": tensor.IsVariable(),
    }


def _read_graphs(model, size):
    # Never iterate untrusted vector lengths without a bound. Apply totals
    # across all subgraphs, since the same table may be referenced repeatedly.
    if not 1 <= model.SubgraphsLength() <= 256:
        raise _InvalidModel("Expected between 1 and 256 subgraphs.")
    graphs = [model.Subgraphs(i) for i in range(model.SubgraphsLength())]
    tensor_count = sum(g.TensorsLength() for g in graphs)
    if not tensor_count:
        raise _InvalidModel("The model has no tensors.")
    if tensor_count > 25000:
        raise _InvalidModel("This model exceeds the limit of 25,000 tensors.")
    if sum(g.OperatorsLength() for g in graphs) > 5000:
        raise _InvalidModel("This model exceeds the limit of 5,000 layers.")

    remaining = 50000

    def refs(obj, field, *, optional=False):
        nonlocal remaining
        count = getattr(obj, field + "Length")()
        remaining -= count
        if remaining < 0:
            raise _InvalidModel("This model exceeds the limit of 50,000 tensor references.")
        get = getattr(obj, field)
        ids = [get(i) for i in range(count)]
        minimum = -1 if optional else 0
        if any(i < minimum or i >= len(tensors) for i in ids):
            raise _InvalidModel("Invalid tensor reference in the model.")
        return ids

    result = []
    for graph in graphs:
        tensors = [_tensor(graph.Tensors(i), model, size) for i in range(graph.TensorsLength())]
        layers = []
        for i in range(graph.OperatorsLength()):
            op = graph.Operators(i)
            if op.OpcodeIndex() >= model.OperatorCodesLength():
                raise _InvalidModel("Layer refers to a missing operator code.")
            code = model.OperatorCodes(op.OpcodeIndex())
            inputs = refs(op, "Inputs", optional=True)
            layers.append(
                {
                    "type": _op_type(code),
                    "version": code.Version(),
                    "inputs": inputs,
                    "outputs": refs(op, "Outputs"),
                    "options": _options(op, inputs, tensors),
                }
            )
        result.append(
            {
                "name": _name(graph.Name()),
                "inputs": refs(graph, "Inputs"),
                "outputs": refs(graph, "Outputs"),
                "tensors": tensors,
                "layers": layers,
            }
        )
    return result


def parse_model(data: bytes, filename: str) -> dict:
    """Read model structure and metadata. Tensor and layer IDs are local to a subgraph."""
    if data[4:8] != b"TFL3":
        raise ValueError("Expected a TensorFlow Lite model with a TFL3 file identifier.")
    try:
        model = tflite.Model.GetRootAs(data)
        if model.Version() != 3:
            raise _InvalidModel("Unsupported TensorFlow Lite model. Expected schema version 3.")
        return {
            "filename": filename,
            "size": len(data),
            "version": model.Version(),
            "description": _name(model.Description()),
            "subgraphs": _read_graphs(model, len(data)),
        }
    except _InvalidModel:
        raise
    except (struct.error, IndexError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError("The TensorFlow Lite model is damaged or incomplete.") from exc


_NUMERIC_TYPES = {
    "FLOAT16",
    "FLOAT32",
    "FLOAT64",
    "COMPLEX64",
    "COMPLEX128",
    "BOOL",
    "INT8",
    "INT16",
    "INT32",
    "INT64",
    "UINT8",
    "UINT16",
    "UINT32",
    "UINT64",
}


def tensor_values(data: bytes, tensor: dict) -> np.ndarray:
    """Read a dense constant in storage order, without applying quantization."""
    if tensor.get("sparse"):
        raise ValueError("Sparse tensor storage is not supported.")
    offset, length = tensor["offset"], tensor["bytes"]
    if not length:
        raise ValueError("No stored values. This tensor is supplied or computed at runtime.")
    if offset < 0 or length < 0 or offset + length > len(data):
        raise ValueError("Invalid or truncated tensor data buffer.")

    kind = tensor["dtype"]
    shape = tensor.get("stored_shape", tensor["shape"])
    if shape is not None and any(dim < -1 for dim in shape):
        raise ValueError("Invalid negative tensor dimension.")
    if shape is not None and -1 in shape:
        shape = None
    count = math.prod(shape) if shape is not None else None
    if kind == "INT4":
        # Two signed values per byte, low nibble first. An odd element
        # count leaves one unused high nibble in the final byte.
        if count is None:
            raise ValueError("INT4 values need a concrete tensor shape.")
        if (count + 1) // 2 != length:
            raise ValueError("Packed INT4 buffer size does not match the tensor shape.")
        packed = np.frombuffer(data, dtype=np.int8, count=length, offset=offset)
        values = np.empty(count, dtype=np.int8)
        np.left_shift(packed, 4, out=values[::2])
        values[::2] >>= 4
        np.right_shift(packed[: count // 2], 4, out=values[1::2])
    else:
        if kind == "BFLOAT16":
            dtype = np.dtype("<u2")
        elif kind in _NUMERIC_TYPES:
            dtype = np.dtype(kind.lower()).newbyteorder("<")
        else:
            raise ValueError(f"Decoding {kind} tensor storage is not supported.")
        if length % dtype.itemsize or (count is not None and count * dtype.itemsize != length):
            raise ValueError(f"Buffer size does not match {kind} and the tensor shape.")
        values = np.frombuffer(data, dtype=dtype, count=length // dtype.itemsize, offset=offset)
        if kind == "BFLOAT16":
            # A bfloat16 stores the most significant half of a float32.
            values = np.left_shift(values, 16, dtype=np.uint32).view(np.float32)
    return values if shape is None else values.reshape(shape)


_INPUT_ROLES = {
    "CONV_2D": ("Input", "Weights", "Bias"),
    "CONV_3D": ("Input", "Weights", "Bias"),
    "DEPTHWISE_CONV_2D": ("Input", "Weights", "Bias"),
    "FULLY_CONNECTED": ("Input", "Weights", "Bias"),
    "TRANSPOSE_CONV": ("Output shape", "Weights", "Input", "Bias"),
    "CONV_3D_TRANSPOSE": ("Output shape", "Weights", "Input", "Bias"),
    "EMBEDDING_LOOKUP": ("Indices", "Weights"),
    "RNN": ("Input", "Weights", "Recurrent weights", "Bias", "State"),
    "UNIDIRECTIONAL_SEQUENCE_RNN": ("Input", "Weights", "Recurrent weights", "Bias", "State"),
    "SVDF": ("Input", "Feature weights", "Time weights", "Bias", "State"),
    "RESHAPE": ("Input", "Shape"),
    "TRANSPOSE": ("Input", "Permutation"),
    "MEAN": ("Input", "Axes"),
    "PAD": ("Input", "Padding"),
    "PADV2": ("Input", "Padding", "Pad value"),
    "PRELU": ("Input", "Alpha"),
    "RESIZE_BILINEAR": ("Input", "Size"),
    "RESIZE_NEAREST_NEIGHBOR": ("Input", "Size"),
}


def input_role(layer: dict, position: int) -> str:
    """Identify a zero-based operator input by its TFLite signature."""
    roles = _INPUT_ROLES.get(layer["type"], ())
    if layer["type"] in ("LSTM", "UNIDIRECTIONAL_SEQUENCE_LSTM"):
        if len(layer.get("inputs", ())) == 5:
            roles = ("Input", "Previous output", "Weights", "Bias", "Previous state")
        elif 1 <= position <= 11 or position == 16:
            return "Weights"
        elif 12 <= position <= 15 or position == 17:
            return "Bias"
    return roles[position] if 0 <= position < len(roles) else "Input"


def _tensor_info(tensor):
    shape = tensor["shape"]
    dims = "unknown rank" if shape is None else str(shape)
    return f"{tensor['dtype']} {dims}"


def _summary(model: dict) -> str:
    """Describe each graph in operator order with a local tensor directory."""
    graphs = model["subgraphs"]
    lines = [
        "TensorFlow Lite model report",
        "============================",
        f"File: {model['filename']} ({model['size']:,} bytes)",
        f"Schema version: {model['version']}",
        f"Subgraphs: {len(graphs)}",
        f"Layers: {sum(len(g['layers']) for g in graphs)}",
    ]
    if model["description"]:
        lines.append(f"Description: {model['description']}")
    lines.extend(["", "T# refers to a tensor in the current subgraph. -1 in a shape is dynamic."])

    def ports(ids):
        return (
            ", ".join("omitted" if i == -1 else f"T{i} {_tensor_info(tensors[i])}" for i in ids)
            or "none"
        )

    for i, graph in enumerate(graphs):
        tensors, layers = graph["tensors"], graph["layers"]
        title = f"Subgraph {i}" + (f" · {graph['name']}" if graph["name"] else "")
        lines.extend(
            [
                "",
                title,
                "=" * len(title),
                f"Inputs:  {ports(graph['inputs'])}",
                f"Outputs: {ports(graph['outputs'])}",
                "",
                f"Layers ({len(layers)})",
                "--------------------",
            ]
        )
        for j, layer in enumerate(layers, start=1):
            lines.extend(
                [
                    f"[{j:02}] {layer['type']} (v{layer['version']})",
                    f"    Inputs:  {ports(layer['inputs'])}",
                    f"    Outputs: {ports(layer['outputs'])}",
                ]
            )
            if layer["options"]:
                options = ", ".join(f"{k}={v}" for k, v in layer["options"].items())
                lines.append(f"    Options: {options}")
            lines.append("")

        lines.extend([f"Tensors ({len(tensors)})", "--------------------"])
        for j, tensor in enumerate(tensors):
            fields = [f"T{j}", tensor["name"] or "(unnamed)", _tensor_info(tensor)]
            if tensor["variable"]:
                fields.append("variable")
            if tensor.get("sparse"):
                fields.append("sparse")
            if tensor["bytes"]:
                fields.append(f"buffer {tensor['bytes']:,} bytes")
            if tensor["quantization"]:
                fields.append(tensor["quantization"])
            lines.append(" | ".join(fields))
    return "\n".join(lines) + "\n"


def _value_rows(values: np.ndarray) -> Iterator[str]:
    """Format all elements without NumPy truncation or an array-sized text copy."""
    flat = values.reshape(-1)
    for start in range(0, flat.size, 2048):
        block = flat[start : start + 2048]
        # NumPy scalars use the shortest round-trip decimal for each float type.
        strings = list(map(str, block if block.dtype.kind in "fc" else block.tolist()))
        rows = []
        for i in range(0, len(strings), 16):
            row = strings[i : i + 16]
            rows.append(f"    [{start + i}:{start + i + len(row)}] {', '.join(row)}\n")
        yield "".join(rows)


def iter_report(model: dict, data: bytes) -> Iterator[str]:
    """Stream the architecture followed by all stored numeric tensor values."""
    yield _summary(model)
    yield (
        "\nStored tensor values\n====================\n"
        "Raw values before dequantization, in row-major order.\n"
        "[start:stop] gives zero-based flat indices, excluding stop.\n"
    )
    seen = {}
    for graph_id, graph in enumerate(model["subgraphs"]):
        yield f"\nSubgraph {graph_id} · {graph['name'] or '(unnamed)'}\n"
        uses = defaultdict(list)
        for number, layer in enumerate(graph["layers"], start=1):
            for pos, index in enumerate(layer["inputs"]):
                if index >= 0 and graph["tensors"][index]["bytes"]:
                    uses[index].append((number, pos))
        if not any(t["bytes"] for t in graph["tensors"]):
            yield "No stored tensor values.\n"
        for index, tensor in enumerate(graph["tensors"]):
            if not tensor["bytes"]:
                continue
            name = tensor["name"] or "(unnamed)"
            yield f"\nT{index} | {name} | {_tensor_info(tensor)}\n"
            for number, pos in uses[index]:
                layer = graph["layers"][number - 1]
                role = input_role(layer, pos)
                yield f"    [{number:02}] {layer['type']} · {role} (input {pos})\n"
            # Shared tensors need only one copy of a potentially large payload.
            shape = tensor.get("stored_shape", tensor["shape"])
            key = (
                tensor["offset"],
                tensor["bytes"],
                tensor["dtype"],
                tensor.get("sparse", False),
                None if shape is None else tuple(shape),
            )
            if key in seen:
                yield f"    Same values as {seen[key]}.\n"
                continue
            try:
                values = tensor_values(data, tensor)
            except ValueError as error:
                yield f"    Values unavailable: {error}\n"
                continue
            seen[key] = f"subgraph {graph_id} T{index}"
            yield from _value_rows(values)
            del values


def text_report(model: dict, data: bytes | None = None) -> str:
    """Return just the summary, or the complete report when model bytes are supplied."""
    return _summary(model) if data is None else "".join(iter_report(model, data))
