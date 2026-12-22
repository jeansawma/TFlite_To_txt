# LiteLens

Turn a TensorFlow Lite model into a plain-text report and an SVG network diagram. Explore the network and its weights in a standalone Qt desktop window, or export both files from the command line. LiteLens reads the FlatBuffer directly, so you can inspect a model without installing TensorFlow or executing its operators.

[Sample model](examples/tiny_vision.tflite) · [Text report](examples/tiny_vision.txt) · [SVG diagram](examples/tiny_vision.svg)

![LiteLens showing two Conv2D branches that merge into a classifier, with the weights of a 3 × 3 kernel displayed](docs/litelens.png)

## Run locally

### Windows quick start

Install [Python 3.10 or newer](https://www.python.org/downloads/windows/), then extract the full project ZIP and double-click **`run.bat`** next to `app.py`. The launcher sets up `.venv`, installs dependencies and opens the LiteLens desktop window. The first run needs internet access to install the dependencies. No browser or local server is required.

Keep the launcher open while you work. Close the LiteLens window to exit.

### Manual setup

Use Python 3.10 or newer. From the project directory, create a virtual environment and install the dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` in place of the `source` command.

## Inspect a layer

1. Click a layer in the sample network or use **Open model** (Ctrl+O) to load your own `.tflite` file. You can also drop a file onto the window.
2. **Layer inspector** shows the operator, its options and the tensors it reads or writes. Choose a **Weights** or **Bias** row. The first convolution in the example shows a 3 × 3 edge filter. Change **Filter** from 0 to 1 to see the filter with reversed signs. Use **Channel** for filters with multiple input channels.
3. Click a grid cell for its exact index and full stored value. Press Ctrl+C to copy the value. The grid uses blue for negative numbers and green for positive numbers. The fully connected layer in the example has three rows (neurons) and 196 columns (features). Scroll horizontally or widen the panel to see more.
4. **Text report** displays the beginning of the report for large models. **Save TXT** (Ctrl+S) writes the entire report, including all supported stored values. **Export SVG** saves the current subgraph as a scalable image.

The arrows beside the inspector title step through operators. Drag the canvas to pan. Use Ctrl+scroll to zoom or click the fit button to see the whole network. Click the input or output node to see its tensor details. Activation values depend on the input data and are normally computed at runtime. LiteLens inspects the file without performing inference.

## Convert from the command line

```sh
python app.py examples/tiny_vision.tflite -o exports
```

This writes `exports/tiny_vision.txt` and `exports/tiny_vision.svg`. The default output directory is `exports`. Rerunning replaces files of the same name. Models with multiple subgraphs produce one report and numbered diagrams such as `model.subgraph-0.svg`.

### Reading the output

- Layer numbers start at 01 and correspond to TFLite operators. Fused activations appear in the operator settings. Tensor and subgraph IDs start at 0.
- Arrows show data flow between operators. Each layer shows its first output shape. Select the layer or read the report to see all outputs, weights and biases. Dynamic dimensions appear as `?` in the graph and `-1` in the report.
- The UTF-8 report describes the architecture, common operator options, tensor shapes, data types, constant buffer sizes and quantization. The **Stored tensor values** section lists numeric weights, biases and other constants by tensor ID and consuming layer. Each line gives a zero-based, half-open range of flat indices in row-major order. Shared buffers can refer back to the first copy. Full exports can be much larger than the model. Custom operators are identified by name when available.
- LiteLens reads TFL3 schema version 3 using the `tflite` 2.18 schema bindings. Newer unknown operator codes appear as numeric labels. LiteLens limits metadata to 256 subgraphs, 5,000 layers, 25,000 tensors, and 50,000 tensor references per file.
- Quantized weights are shown as stored integers alongside quantization metadata. Long scale and zero-point lists are summarized. Dense integer tensors (including packed INT4), floating-point, complex and boolean values are supported. Sparse or unsupported storage is labeled explicitly.

## Optional web interface

For compatibility, `python app.py --web` serves the earlier web interface at `http://127.0.0.1:5000`. It limits uploads to 64 MiB and logs filenames locally. Use the desktop window for the interactive weight grid.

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

The optional web interface uses the [Inter typeface](static/Inter-LICENSE.txt) under the SIL Open Font License.
