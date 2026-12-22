"""Inspect TensorFlow Lite FlatBuffers without loading or executing operators."""

import math
import struct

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
        # The generated accessor doesn't bounds-check the vector length.
        # Touch its final element without making a copy of the weights.
        buffer.Data(buffer.DataLength() - 1)
    elif buffer.Size() and buffer.Offset() + buffer.Size() > size:
        raise _InvalidModel("Truncated external data buffer.")

    if max(tensor.ShapeLength(), tensor.ShapeSignatureLength()) > 32:
        raise _InvalidModel("A tensor exceeds the rank limit of 32.")
    if tensor.ShapeSignatureLength():
        shape = tensor.ShapeSignatureAsNumpy().tolist()
    elif tensor.ShapeIsNone() and not tensor.HasRank():
        shape = None
    else:
        shape = [tensor.Shape(i) for i in range(tensor.ShapeLength())]
    return {
        "name": _name(tensor.Name()),
        "shape": shape,
        "dtype": _DTYPES.get(tensor.Type(), f"TYPE_{tensor.Type()}"),
        "bytes": buffer.DataLength() or buffer.Size(),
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


def _tensor_info(tensor):
    shape = tensor["shape"]
    dims = "unknown rank" if shape is None else str(shape)
    return f"{tensor['dtype']} {dims}"


def text_report(model: dict) -> str:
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
            if tensor["bytes"]:
                fields.append(f"buffer {tensor['bytes']:,} bytes")
            if tensor["quantization"]:
                fields.append(tensor["quantization"])
            lines.append(" | ".join(fields))
    return "\n".join(lines) + "\n"
