"""Standalone SVG diagrams for TensorFlow Lite dataflow graphs."""

from collections import defaultdict
from html import escape

# Each palette contains a card background, border, accent and two face colors.
COLORS = {
    "conv": ("#eff6ff", "#9fc7ff", "#2563df", "#579afa", "#a4d1ff"),
    "pool": ("#fff6ea", "#f5c184", "#c7660c", "#f49a35", "#ffd496"),
    "merge": ("#e9faf6", "#86d9ca", "#008577", "#18b9a2", "#90e9d4"),
    "shape": ("#f5f0ff", "#cbb1fb", "#7844d3", "#9d72ec", "#d1b5fc"),
    "dense": ("#fef0f6", "#efaccb", "#bd387b", "#eb6ca6", "#f9b6d4"),
    "activation": ("#ecfaf0", "#96daad", "#16844a", "#40bf77", "#a6eabb"),
    "other": ("#eef3fa", "#b7c7df", "#455d85", "#8098bc", "#baceeb"),
}

NAMES = {
    "CONV_2D": "Conv2D",
    "DEPTHWISE_CONV_2D": "DepthwiseConv2D",
    "TRANSPOSE_CONV": "TransposeConv",
    "MAX_POOL_2D": "MaxPool2D",
    "AVERAGE_POOL_2D": "AveragePool2D",
    "L2_POOL_2D": "L2Pool2D",
    "CONCATENATION": "Concatenation",
    "FULLY_CONNECTED": "Fully Connected",
    "RELU": "ReLU",
    "RELU6": "ReLU6",
    "LEAKY_RELU": "Leaky ReLU",
    "LOGISTIC": "Sigmoid",
    "LSTM": "LSTM",
    "GELU": "GELU",
}


def appearance(op):
    if "CONV" in op:
        kind = "conv"
    elif "POOL" in op:
        kind = "pool"
    elif op in {"CONCATENATION", "ADD", "MUL", "SUB", "DIV", "SPLIT", "PACK"}:
        kind = "merge"
    elif op in {"RESHAPE", "SQUEEZE", "TRANSPOSE", "EXPAND_DIMS", "STRIDED_SLICE"}:
        kind = "shape"
    elif op in {"FULLY_CONNECTED", "BATCH_MATMUL", "LSTM"}:
        kind = "dense"
    elif "RELU" in op or op in {"SOFTMAX", "LOGISTIC", "TANH", "GELU"}:
        kind = "activation"
    else:
        kind = "other"
    name = NAMES.get(op, op.replace("_", " ").title() if op.isupper() else op)
    return kind, name


def icon(kind):
    """Small vector illustrations, in a 40 x 40 coordinate system."""
    _, _, dark, mid, light = COLORS[kind]

    def tile(x, y, color, size=17):
        return (
            f'<g transform="translate({x} {y}) scale({size / 17:.3f})">'
            f'<path fill="{dark}" d="M-17 0v4l17 9 17-9V0Z"/>'
            f'<path fill="{mid}" d="M-17 0v4l17 9V9Z"/>'
            f'<path fill="{color}" d="M-17 0 0-9 17 0 0 9Z"/></g>'
        )

    if kind == "conv":
        return (
            tile(20, 25, mid)
            + tile(20, 18, mid)
            + tile(20, 11, light)
            + '<path d="M14 5l17 9M9 8l17 9M26 5 9 14M31 8 14 17" '
            'stroke="white" fill="none" opacity=".85"/>'
        )
    if kind == "pool":
        return "".join(
            tile(x, y, color, 9)
            for x, y, color in [(20, 10, light), (10, 16, mid), (30, 16, light), (20, 22, mid)]
        )
    if kind == "merge":
        return "".join(tile(20, y, color) for y, color in [(26, light), (14, mid)])
    if kind == "shape":
        return "".join(
            f'<rect x="{x}" y="{y}" width="8" height="8" rx="1.6" fill="{color}"/>'
            for x, color in [(6, light), (16, mid), (26, dark)]
            for y in (6, 16, 26)
        )
    if kind == "dense":
        lines = "".join(f"M6 {a}L20 {b}L34 {a}" for a in (12, 28) for b in (5, 20, 35))
        points = [(6, 12), (6, 28), (20, 5), (20, 20), (20, 35), (34, 12), (34, 28)]
        return f'<path d="{lines}" stroke="{mid}" stroke-width="1.8" fill="none"/>' + "".join(
            f'<circle cx="{x}" cy="{y}" r="4.4" fill="{dark if x == 20 else mid}"/>'
            for x, y in points
        )
    if kind == "activation":
        return "".join(
            f'<rect x="{x}" y="{y}" width="8" height="{35 - y}" rx="2" fill="{color}"/>'
            for x, y, color in [(5, 20, mid), (16, 5, dark), (27, 26, mid)]
        )
    return tile(20, 18, light)


WIDTH, HEIGHT, END_HEIGHT, GAP, STEP = 282, 62, 36, 30, 350


def _layout(graph):
    # Lite operators are stored in execution order. Constants belong to their
    # consuming layer's details, leaving only activation paths on the canvas.
    rows = defaultdict(list)
    producer = {}
    edges = []
    ranks = {}

    def add(node, rank, sources):
        ranks[node] = rank
        rows[rank].append(node)
        edges.extend((s, node) for s in sources)

    for t in graph["inputs"]:
        producer[t] = ("input", t)
        add(producer[t], 0, [])
    for i, layer in enumerate(graph["layers"]):
        sources = list(dict.fromkeys(producer[t] for t in layer["inputs"] if t in producer))
        node = ("layer", i)
        add(node, 1 + max((ranks[s] for s in sources), default=0), sources)
        for t in layer["outputs"]:
            producer[t] = node
    end = max(rows, default=0) + 1
    for t in graph["outputs"]:
        add(("output", t), end, [producer[t]] if t in producer else [])

    width = WIDTH + STEP * (max(map(len, rows.values()), default=1) - 1) + 56
    y = 22
    positions = {}
    for rank in sorted(rows):
        nodes = rows[rank]
        height = END_HEIGHT if rank in (0, end) else HEIGHT
        for i, node in enumerate(nodes):
            x = width // 2 + STEP * i - STEP * (len(nodes) - 1) // 2
            positions[node] = (x, y, height)
        y += height + GAP
    return positions, edges, width, y - GAP + 22


def edge_route(start, finish, width, index):
    """Shared path geometry. A point means line-to, two points mean quadratic-to."""
    x, y, h = start
    u, v, _ = finish
    y += h
    points = [(x, y)]
    if v - y > GAP:
        # Route skip connections outside intervening rows.
        inset = 5 + (index % 5) * 4
        side = inset if x + u <= width else width - inset
        r = 10 if side > x else -10
        points.extend(
            [
                (x, y + 5),
                (x, y + 15, x + r, y + 15),
                (side - r, y + 15),
                (side, y + 15, side, y + 25),
                (side, v - 25),
                (side, v - 15, side - r, v - 15),
                (u + r, v - 15),
                (u, v - 15, u, v - 5),
            ]
        )
    elif x != u:
        r = 10 if u > x else -10
        points.extend(
            [
                (x, y + 5),
                (x, y + 15, x + r, y + 15),
                (u - r, v - 15),
                (u, v - 15, u, v - 5),
            ]
        )
    points.append((u, v - 2))
    return points


def _edge(start, finish, width, index):
    origin, *points = edge_route(start, finish, width, index)
    d = f"M{origin[0]} {origin[1]}"
    for p in points:
        d += ("L" if len(p) == 2 else "Q") + " ".join(map(str, p))
    return f'<path d="{d}" marker-end="url(#arrow)"/>'


def _label(text, limit):
    return escape(text if len(text) <= limit else text[: limit - 1] + "…")


def node_dimensions(graph, node):
    role, i = node
    outputs = graph["layers"][i]["outputs"] if role == "layer" else [i]
    shape = graph["tensors"][outputs[0]]["shape"] if outputs else None
    dims = "?" if shape is None else " × ".join("?" if d < 0 else str(d) for d in shape) or "scalar"
    if len(outputs) > 1:
        dims += f"  +{len(outputs) - 1} more"
    return dims


def _node(node, position, graph):
    role, i = node
    x, y, _ = position
    layer = graph["layers"][i] if role == "layer" else None
    dims = node_dimensions(graph, node)
    dims = _label(dims, 24)
    if not layer:
        label = role.title() + (f" {i}" if len(graph[role + "s"]) > 1 else "")
        return f'''<g transform="translate({x - 128} {y})">
<rect width="256" height="36" rx="18" fill="#fff" stroke="#b8c2d1" stroke-width="1.5"/>
<circle cx="20" cy="18" r="5" fill="{"#637490" if role == "input" else "#19a574"}"/>
<text x="34" y="23" font-size="15" font-weight="600">{label}</text>
<text x="238" y="23" font-size="14" text-anchor="end" fill="#43536c">{_label(dims, 17)}</text></g>'''

    kind, name = appearance(layer["type"])
    bg, border, dark, *_ = COLORS[kind]
    return f'''<g data-index="{i}" transform="translate({x - WIDTH // 2} {y})">
<title>Layer {i + 1} · {escape(layer["type"])}</title>
<rect width="{WIDTH}" height="{HEIGHT}" rx="12" fill="{bg}" stroke="{border}" stroke-width="1.5"/>
<g class="illustration" transform="translate(14 11)">{icon(kind)}</g>
<text x="67" y="26" font-size="18" font-weight="600" letter-spacing="-.4">{_label(name, 17)}</text>
<text x="67" y="47" font-size="14.5" fill="#46536a">{dims}</text>
<text x="{WIDTH - 14}" y="24" font-size="13.5" font-weight="600" fill="{dark}" text-anchor="end">{i + 1:02}</text></g>'''


def diagram(graph):
    positions, edges, w, h = _layout(graph)
    paths = "".join(_edge(positions[a], positions[b], w, i) for i, (a, b) in enumerate(edges))
    nodes = "".join(_node(node, pos, graph) for node, pos in positions.items())
    if not nodes:
        nodes = '<text x="20" y="30">No layers or endpoints</text>'
        h = 50
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"
 viewBox="0 0 {w} {h}" font-family="Inter,Arial,sans-serif" fill="#18253e">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5"
 markerWidth="6" markerHeight="6" orient="auto-start-reverse">
<path d="M0 0L10 5 0 10z" fill="#8896ae"/></marker></defs>
<g stroke="#8896ae" stroke-width="1.8" stroke-linejoin="round" fill="none">{paths}</g>
{nodes}</svg>'''
