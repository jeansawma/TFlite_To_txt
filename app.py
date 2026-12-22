"""LiteLens local web app and command-line converter."""

import argparse
import webbrowser
from pathlib import Path
from threading import Thread

from flask import Flask, render_template, request
from werkzeug.serving import make_server

from graph import diagram
from model import parse_model, text_report

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
SAMPLE = Path(__file__).parent / "examples" / "tiny_vision.tflite"


@app.get("/")
def home():
    return render_template("index.html")


@app.errorhandler(413)
def too_large(_):
    return {"error": "This model exceeds 64 MiB. Use the command-line converter instead."}, 413


@app.after_request
def protect(response):
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/sample")
@app.post("/api/convert")
def convert():
    if request.method in ("GET", "HEAD"):
        data, name = SAMPLE.read_bytes(), SAMPLE.name
    else:
        name = Path(request.args.get("name", "model.tflite")).name
        if not name.isprintable() or not name.lower().endswith(".tflite") or len(name) > 255:
            return {"error": "Choose a file ending in .tflite."}, 400
        data = request.get_data(cache=False)
    try:
        model = parse_model(data, name)
    except ValueError as exc:
        return {"error": str(exc)}, 400
    model["report"] = text_report(model)
    for graph in model["subgraphs"]:
        graph["svg"] = diagram(graph)
    return model


def export(source: Path, directory: Path):
    """Write one full report and a separate diagram per subgraph."""
    model = parse_model(source.read_bytes(), source.name)
    directory.mkdir(exist_ok=True, parents=True)
    outputs = {source.stem + ".txt": text_report(model)}
    for i, graph in enumerate(model["subgraphs"]):
        suffix = f".subgraph-{i}" if len(model["subgraphs"]) > 1 else ""
        outputs[source.stem + suffix + ".svg"] = diagram(graph)
    for filename, content in outputs.items():
        path = directory / filename
        if path.exists() and path.samefile(source):
            raise ValueError("Output would overwrite the input model.")
        path.write_text(content, encoding="utf-8")
        print(path)


def main():
    parser = argparse.ArgumentParser(description="Inspect TensorFlow Lite models with LiteLens.")
    parser.add_argument(
        "model", nargs="?", type=Path, help="Model to convert. Omit to run the web app."
    )
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("exports"))
    parser.add_argument("--port", type=int, default=5000, help="Local web app port (default 5000)")
    parser.add_argument("--open-browser", action="store_true", help="Open the app in your browser")
    args = parser.parse_args()
    if args.model is None and args.open_browser:
        # Bind first so the browser always gets the port assigned to this instance.
        with make_server("127.0.0.1", args.port, app, threaded=True) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"LiteLens is running at {url}  Press Ctrl+C to stop.", flush=True)
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            server.serve_forever()
    elif args.model is None:
        app.run(host="127.0.0.1", port=args.port, debug=False)
    else:
        try:
            export(args.model, args.output_dir)
        except (OSError, ValueError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
