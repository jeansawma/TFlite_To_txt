"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("canvas"),
  drawing = $("drawing");
let model,
  sourceFile,
  graph,
  svg,
  selected,
  scale,
  noticeTimer,
  loading = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function notify(message, delay = 4500) {
  clearTimeout(noticeTimer);
  $("notice").textContent = message;
  $("notice").hidden = false;
  if (delay) noticeTimer = setTimeout(() => ($("notice").hidden = true), delay);
}

async function load(file) {
  if (loading) return;
  if (file && !/\.tflite$/i.test(file.name)) return notify("Choose a .tflite file.");
  if (file && file.size > 64 * 1024 ** 2)
    return notify("Use the command-line converter for models over 64 MiB.");
  loading = true;
  if (file) notify("Reading model…", 0);
  try {
    const response = await (file
      ? fetch("/api/convert?name=" + encodeURIComponent(file.name), { method: "POST", body: file })
      : fetch("/api/sample"));
    const data = await response.json();
    if (!response.ok) return notify(data.error || "Unable to read model.");
    sourceFile = file;
    model = data;
    document.title = model.filename + " · LiteLens";
    $("filename").textContent = model.filename;
    $("filename").title = model.filename;
    $("sample").hidden = Boolean(file);
    if (model.preview) model.report += "\nPreview only. Download TXT for the full weight values.\n";
    $("report").textContent = model.report;
    $("report").scrollTop = $("report").scrollLeft = 0;
    $("subgraphs").replaceChildren(
      ...model.subgraphs.map((g, i) => new Option("Graph " + i + (g.name ? " · " + g.name : ""), i)),
    );
    $("subgraphs").hidden = model.subgraphs.length < 2;
    $("svg-download").disabled = $("txt-download").disabled = false;
    $("notice").hidden = true;
    renderGraph(0);
  } catch (error) {
    console.error(error);
    notify("Could not load the model. Check that the Python app is running.");
    if (!model) $("filename").textContent = "Open a .tflite file";
  } finally {
    loading = false;
  }
}

function showReport(show) {
  $("report").hidden = $("copy-report").hidden = !show;
  canvas.hidden = $("zoom").hidden = show;
  $("show-graph").setAttribute("aria-pressed", String(!show));
  $("show-report").setAttribute("aria-pressed", String(show));
}

function renderGraph(index) {
  graph = model.subgraphs[index];
  const dtype = graph.tensors[graph.inputs[0]]?.dtype;
  const stats = [
    sizeLabel(model.size),
    plural(graph.layers.length, "layer"),
    plural(graph.tensors.length, "tensor"),
    dtype && dtype.toLowerCase() + " input",
  ];
  $("stats").replaceChildren(...stats.filter(Boolean).map((text) => element("span", text)));
  // The server builds this SVG using fixed elements and escaped labels.
  svg = new DOMParser().parseFromString(graph.svg, "image/svg+xml").documentElement;
  drawing.replaceChildren(svg);
  svg.querySelectorAll("[data-index]").forEach((node) => {
    node.setAttribute("tabindex", "0");
    node.setAttribute("role", "button");
    node.setAttribute("aria-label", node.querySelector("title").textContent);
  });
  showReport(false);
  fit(false);
  selectLayer(0);
}

function sizeLabel(size) {
  if (size < 1024) return size + " B";
  return size < 1024 ** 2 ? (size / 1024).toFixed(1) + " KB" : (size / 1024 ** 2).toFixed(1) + " MB";
}

function plural(count, noun) {
  return count + " " + noun + (count === 1 ? "" : "s");
}

function section(heading) {
  const container = element("section");
  container.append(element("h3", heading));
  $("details").append(container);
  return container;
}

function showTensors(heading, ids) {
  if (!ids.length) return;
  const box = section(heading + " (" + ids.length + ")");
  for (const id of ids) {
    const tensor = graph.tensors[id];
    if (!tensor) {
      box.append(element("small", "Optional tensor omitted"));
      continue;
    }
    const row = element("div", undefined, "tensor"),
      label = element("div");
    const shape = tensor.shape?.map((n) => (n < 0 ? "?" : n)).join(" × ") ?? "Unknown rank";
    label.append(element("b", tensor.name || "Tensor " + id), element("small", shape || "Scalar"));
    if (tensor.quantization) label.append(element("small", tensor.quantization));
    row.append(label, element("code", tensor.dtype.toLowerCase()));
    row.title = "T" + id + (tensor.bytes ? " · " + sizeLabel(tensor.bytes) + " constant" : "");
    box.append(row);
  }
}

function selectLayer(index, reveal = false) {
  const layer = graph.layers[index];
  const details = $("details");
  details.replaceChildren();
  details.scrollTop = 0;
  selected = index;
  $("previous").disabled = index <= 0;
  $("next-layer").disabled = index >= graph.layers.length - 1;
  if (!layer) {
    details.append(element("p", "This subgraph has no operators."));
    showTensors("Inputs", graph.inputs);
    showTensors("Outputs", graph.outputs);
    return;
  }
  const node = svg.querySelector('[data-index="' + index + '"]');
  svg.querySelector(".selected")?.classList.remove("selected");
  node.classList.add("selected");
  if (reveal && !canvas.hidden) {
    const rect = node.getBoundingClientRect(),
      area = canvas.getBoundingClientRect();
    if (
      rect.left < area.left ||
      rect.right > area.right ||
      rect.top < area.top ||
      rect.bottom > area.bottom
    ) {
      canvas.scrollBy(
        rect.left + rect.width / 2 - area.left - area.width / 2,
        rect.top + rect.height / 2 - area.top - area.height / 2,
      );
    }
  }

  const identity = element("div", undefined, "identity");
  const illustration = document.createElementNS(svg.namespaceURI, "svg");
  illustration.setAttribute("viewBox", "-7 -7 54 54");
  illustration.style.backgroundColor = node.querySelector("rect").getAttribute("fill");
  const artwork = node.querySelector(".illustration").cloneNode(true);
  artwork.removeAttribute("transform");
  illustration.append(artwork);
  const title = element("div");
  const label = node.querySelector("text").textContent;
  title.append(
    element("small", "Layer " + String(index + 1).padStart(2, "0") + " of " + graph.layers.length),
    element("h2", label.endsWith("…") ? layer.type : label),
  );
  identity.append(illustration, title);
  details.append(identity);

  const list = element("dl");
  const config = { Operator: layer.type, ...layer.options };
  for (const [key, value] of Object.entries(config)) {
    list.append(element("dt", key), element("dd", value));
  }
  section("Configuration").append(list);
  showTensors("Inputs", layer.inputs);
  showTensors("Outputs", layer.outputs);
}

function zoom(value, center = false) {
  if (!svg || canvas.hidden) return;
  const { width, height } = svg.viewBox.baseVal;
  const cx = canvas.clientWidth / 2,
    cy = canvas.clientHeight / 2;
  const x = (canvas.scrollLeft + cx) / canvas.scrollWidth;
  const y = (canvas.scrollTop + cy) / canvas.scrollHeight;
  scale = Math.min(value, 4);
  svg.setAttribute("width", width * scale);
  svg.setAttribute("height", height * scale);
  $("scale").textContent = (scale < 0.01 ? "<1" : Math.round(scale * 100)) + "%";
  $("zoom-in").disabled = scale >= 4;
  $("zoom-out").disabled = scale <= 0.05;
  canvas.scrollTo(
    (center ? 0.5 : x) * canvas.scrollWidth - cx,
    center ? 0 : y * canvas.scrollHeight - cy,
  );
}

function fit(entire = true) {
  if (!svg || canvas.hidden) return;
  const { width, height } = svg.viewBox.baseVal;
  const ratio = Math.min(canvas.clientWidth / width, canvas.clientHeight / height);
  const minimum = canvas.clientWidth < 550 ? 0.48 : 0.68;
  zoom(entire ? ratio : Math.max(minimum, Math.min(1.25, ratio)), true);
}

function expand() {
  const expanded = document.body.classList.toggle("expanded");
  const label = expanded ? "Restore view" : "Expand view";
  $("expand-view").title = label;
  $("expand-view").setAttribute("aria-label", label);
  $("expand-view")
    .querySelector("use")
    .setAttribute("href", expanded ? "#close" : "#expand");
  fit(false);
}

let drag;
canvas.onpointerdown = (event) => {
  if (event.button !== 0 || event.pointerType === "touch") return;
  drag = { x: event.clientX, y: event.clientY, left: canvas.scrollLeft, top: canvas.scrollTop };
};
canvas.onpointermove = (event) => {
  if (!drag || !event.buttons) return;
  const dx = event.clientX - drag.x,
    dy = event.clientY - drag.y;
  if (Math.hypot(dx, dy) > 4) {
    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add("moving");
    canvas.scrollTo(drag.left - dx, drag.top - dy);
  }
};
window.onpointerup = window.onpointercancel = () => {
  drag = null;
  canvas.classList.remove("moving");
};
drawing.onclick = (event) => {
  const node = event.target.closest("[data-index]");
  if (node) selectLayer(Number(node.dataset.index));
};
drawing.onkeydown = (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    drawing.onclick(event);
  }
};
window.onkeydown = (event) => {
  if (event.key === "Escape" && document.body.classList.contains("expanded")) expand();
};
window.onresize = () => fit(false);

function download(extension, type, contents) {
  const link = element("a");
  const suffix =
    extension === "svg" && model.subgraphs.length > 1 ? ".subgraph-" + $("subgraphs").value : "";
  link.download = model.filename.replace(/\.tflite$/i, "") + suffix + "." + extension;
  link.href = URL.createObjectURL(contents instanceof Blob ? contents : new Blob([contents], { type }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

$("txt-download").onclick = async () => {
  if (!model.preview) return download("txt", "text/plain;charset=utf-8", model.report);
  const current = model;
  try {
    const response = await fetch("/api/convert?report=full&name=" + encodeURIComponent(current.filename), {
      method: "POST", body: sourceFile,
    });
    if (!response.ok) throw new Error("Export failed");
    const report = await response.blob();
    if (model === current) download("txt", "text/plain;charset=utf-8", report);
  } catch {
    notify("Could not export the full report. Try the desktop app or CLI.");
  }
};
$("svg-download").onclick = () => download("svg", "image/svg+xml;charset=utf-8", graph.svg);
$("copy-report").onclick = async () => {
  try {
    await navigator.clipboard.writeText(model.report);
    notify("Text report copied", 2000);
  } catch {
    notify("Clipboard unavailable. Select the report text to copy it.");
  }
};
$("show-report").onclick = () => showReport(true);
$("show-graph").onclick = () => showReport(false);
$("subgraphs").onchange = (event) => renderGraph(Number(event.target.value));
$("expand-view").onclick = expand;
$("fit-view").onclick = () => fit();
$("zoom-in").onclick = () => zoom(scale * 1.2);
$("zoom-out").onclick = () => zoom(Math.max(0.05, scale / 1.2));
$("scale").onclick = () => zoom(1);
$("previous").onclick = () => selectLayer(selected - 1, true);
$("next-layer").onclick = () => selectLayer(selected + 1, true);
$("guide").onclick = () => $("instructions").showModal();
$("dismiss").onclick = () => $("instructions").close();
$("load-sample").onclick = () => {
  $("instructions").close();
  load();
};
$("open").onclick = () => $("picker").click();
$("picker").onchange = (event) => {
  const file = event.target.files[0];
  if (file) load(file);
  event.target.value = "";
};
window.ondragover = (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  $("drop").hidden = false;
};
window.ondragleave = (event) => {
  if (!event.relatedTarget) $("drop").hidden = true;
};
window.ondrop = (event) => {
  event.preventDefault();
  $("drop").hidden = true;
  const file = event.dataTransfer.files[0];
  if (file) load(file);
};

load();
