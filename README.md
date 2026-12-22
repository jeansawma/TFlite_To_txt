# LiteLens

Turn a TensorFlow Lite model into a plain-text report and an SVG network diagram. Use the Python app to explore a model in your browser, or export both files from the command line. LiteLens reads the FlatBuffer directly, so you can inspect a model without installing TensorFlow or executing its operators.

[Sample model](examples/tiny_vision.tflite) · [Text report](examples/tiny_vision.txt) · [SVG diagram](examples/tiny_vision.svg)

![LiteLens showing two Conv2D branches that merge into a classifier, with the first layer selected](docs/litelens.png)

## Run locally

### Windows quick start

Install [Python 3.10 or newer](https://www.python.org/downloads/windows/), then extract the full project ZIP and double-click **`run.bat`** next to `app.py`. The launcher sets up `.venv`, installs dependencies and opens LiteLens in your default browser on an available local port. The first run needs internet access.

Keep the command window open. If the browser doesn't open automatically, use the address printed in that window. Press **Ctrl+C** there to stop the app.

### Manual setup

Use Python 3.10 or newer. From the project directory, create a virtual environment and install the dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` in place of the `source` command.

Open **http://127.0.0.1:5000** in a browser on the same machine. Use `python app.py --port 5050` if port 5000 is busy.

1. Explore the included sample, or click **Open model** and select a `.tflite` file. Drag and drop also works.
2. Select a layer to inspect its operator, settings, input tensors and outputs. Use the arrow buttons to step through the operators in execution order. Drag the graph to pan and use the zoom controls for large networks.
3. Use **Text report** to preview the conversion. **Download TXT** saves the complete report and **Export SVG** saves the selected subgraph as a scalable image.

The web app runs on the loopback interface. It processes model bytes in memory and loads all web assets locally. Filenames appear in the local server's request logs. Use this development server locally with trusted files.

## Convert from the command line

```sh
python app.py examples/tiny_vision.tflite -o exports
```

This writes `exports/tiny_vision.txt` and `exports/tiny_vision.svg`. The default output directory is `exports`. Rerunning replaces files of the same name. Models with multiple subgraphs produce one report and numbered diagrams such as `model.subgraph-0.svg`.

### Reading the output

- Layer numbers start at 01 and correspond to TFLite operators. Fused activations appear in the operator settings. Tensor and subgraph IDs start at 0.
- Arrows show data flow between operators. Each layer shows its first output shape. Select the layer or read the report to see all outputs, weights and biases. Dynamic dimensions appear as `?` in the graph and `-1` in the report.
- The UTF-8 report describes the architecture, common operator options, tensor shapes, data types, constant buffer sizes and quantization. It summarizes long quantization arrays and omits raw weight values. Custom operators are identified by name when available.
- LiteLens reads TFL3 schema version 3 using the `tflite` 2.18 schema bindings. Newer unknown operator codes appear as numeric labels. The web upload limit is 64 MiB. The CLI has no upload limit. Both interfaces limit metadata to 256 subgraphs, 5,000 layers, 25,000 tensors, and 50,000 tensor references per file.

## Sample and tests

The included [Tiny Vision model](examples/tiny_vision.tflite) is a runnable eight-operator CNN with hand-designed filters. It accepts a grayscale float32 image of shape `[1, 16, 16, 1]` in the range 0–1. Its three softmax scores correspond to a vertical edge, a horizontal edge and a blank image. It is a demonstration model.

```sh
python -m unittest -v
```

To regenerate the sample and its exports, run these commands from the project directory.

```sh
python examples/make_sample.py
python app.py examples/tiny_vision.tflite -o examples
```

The interface uses the [Inter typeface](static/Inter-LICENSE.txt) under the SIL Open Font License.
