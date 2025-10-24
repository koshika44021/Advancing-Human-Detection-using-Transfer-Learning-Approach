# YOLO Flask — Human Detection & Rescue Probability

A small Flask web app that runs a YOLO model to detect humans in uploaded images, draws bounding boxes, computes a simple "rescue probability" heuristic based on detections, and generates three diagnostic plots per image.

## Project structure

- `app.py` — main Flask application. Routes:
  - `/` — web UI (renders `templates/index.html`).
  - `/upload` — POST endpoint that accepts image file(s), runs inference, returns a JSON with:
    - `output_image` (URL to saved image with bounding boxes)
    - `count` (number of detections)
    - `rescue_probability` (Low / Medium / High)
    - `plots` (URLs to three generated plots)
- `trained_model.pt` — the YOLO model file the project loads at runtime.
- `requirements.txt` — Python dependencies.
- `templates/` — contains `index.html` web UI.
- `static/` — contains `uploads/`, `output/`, and `plots/` directories used at runtime.

## High-level flow

1. User uploads one or more images via the web UI or POST to `/upload`.
2. `app.py` saves the files to `static/uploads/`.
3. The `ultralytics.YOLO` model (loaded from `trained_model.pt`) runs inference on each image.
4. Results are saved to `static/output/` (the ultralytics results saver writes images with boxes).
5. The app computes a rescue probability (simple heuristic based on number of detected humans), and generates three plots saved in `static/plots/`.
6. `/upload` returns a JSON listing the output image(s), counts, rescue probability and plot URLs.

## Requirements

A `requirements.txt` is provided in the repo. Core packages include:

- Flask
- ultralytics
- torch (install appropriate CUDA-enabled wheel if you need GPU acceleration)
- torchvision
- numpy
- opencv-python
- Pillow
- matplotlib

See `requirements.txt` for minimum versions. For GPU-enabled PyTorch, follow the instructions at https://pytorch.org/ to get the correct wheel for your CUDA version.

## Setup (Windows / PowerShell)

1. Optional: create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r .\requirements.txt
```

3. Ensure `trained_model.pt` is present in the project root (it is required to run inference). If you have a different model, update `MODEL_PATH` in `app.py` or replace the file.

## Run locally

Start the Flask app (debug mode enabled in `app.py`):

```powershell
python .\app.py
```

Open a browser and go to:

http://127.0.0.1:5000/

Use the web UI to upload an image and view results.

## API usage examples

- PowerShell (upload a single file using `Invoke-RestMethod`):

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:5000/upload' -Method Post -Form @{ file = Get-Item 'C:\path\to\image.jpg' }
```

- curl (Linux/macOS or Windows with curl.exe):

```bash
curl -F "file=@/full/path/to/image.jpg" http://127.0.0.1:5000/upload
```

- Python `requests` example:

```python
import requests
files = {'file': open('path/to/image.jpg', 'rb')}
resp = requests.post('http://127.0.0.1:5000/upload', files=files)
print(resp.json())
```

Response JSON structure:

{
  "results": [
    {
      "output_image": "/static/output/yourimage.jpg",
      "count": 2,
      "rescue_probability": "Medium",
      "plots": ["/static/plots/yourimage_plot1.png", ...],
      "filename": "yourimage.jpg"
    }
  ]
}

## Where outputs are written

- Inference images with bounding boxes: `static/output/`
- Uploaded files: `static/uploads/`
- Diagnostic plots: `static/plots/`

These folders are automatically created by `app.py` at startup.

## Notes & troubleshooting

- Model loading errors: Ensure `trained_model.pt` is a valid ultralytics / PyTorch model compatible with the installed PyTorch version.
- GPU support: If you want GPU inference, install the CUDA-enabled PyTorch build for your GPU and verify `torch.cuda.is_available()` in a Python REPL. The `ultralytics` library will use the GPU if a CUDA-capable torch is available and the model is on the GPU.
- Permission / path errors: On Windows, ensure your user has write permissions to the `static/` subfolders.
- Large images: Very big images consume more memory. Resize before uploading if you see memory issues.

## Development notes

- The app currently runs with `debug=True` in `app.py`. For production, disable debug and use a WSGI server (gunicorn, uvicorn with ASGI wrapper, or similar) behind a reverse proxy.
- The project uses `ultralytics` (YOLO) for inference. If you re-train a model, save/export to a `.pt` file compatible with the same ultralytics version.

## Quick smoke test

1. Start the app: `python .\app.py`
2. From another PowerShell window, upload a sample image using the `Invoke-RestMethod` example above.
3. Verify the JSON response contains `output_image` and that the corresponding file appears in `static/output/` and plots in `static/plots/`.

## Next improvements (suggested)

- Add unit tests for `process_image()` and plot generation.
- Add Dockerfile for reproducible deployments.
- Add an optional config file to control thresholds for `calculate_rescue_probability` and other parameters.
- Add authentication if the app is exposed publicly.

## License & contact

This project does not include an explicit license file. Add a LICENSE if you intend to open-source it. For questions, update the repo or add an Issues tracker describing the problem.

## Configuration & saving the model

This section explains how to configure which model the app loads, how to save/export weights after training, and where to place the model file so the app can use it.

- Model path and configuration
  - By default `app.py` uses:

```python
MODEL_PATH = "trained_model.pt"
```

  - Option 1 — change the path directly: edit `MODEL_PATH` in `app.py` to point to your weights file (for example `models/weights/best.pt`) and restart the app.
  - Option 2 — use an environment variable (recommended for deployments). Update `app.py` to read from env:

```python
MODEL_PATH = os.environ.get('MODEL_PATH', 'trained_model.pt')
```

  Then start the app with an environment variable set (PowerShell):

```powershell
$env:MODEL_PATH = 'C:\full\path\to\runs\train\exp\weights\best.pt'; python .\app.py
```

- Training and where weights are saved
  - If you train with the Ultralytics YOLOv11 CLI or Python API, the weights are written to `runs/train/exp*/weights/` (look for `best.pt` or `last.pt`). Example CLI:

```bash
# train using ultralytics (YOLOv11)
yolo task=detect mode=train model=yolov11l.pt data=model/data.yaml epochs=50 imgsz=640
```


  - After training, locate the best weights (for example `runs/train/exp/weights/best.pt`) and either:
    - copy it to the project root as `trained_model.pt`, or
    - change `MODEL_PATH` (or the `MODEL_PATH` env var) to point to the new file.

PowerShell copy example:

```powershell
copy .\runs\train\exp\weights\best.pt .\trained_model.pt
```

- Exporting to other formats (ONNX / TorchScript / TFLite)
  - Ultralytics supports exporting trained models. CLI example:

```bash
yolo export model=runs/train/exp/weights/best.pt format=onnx
```

  - Python API (depends on `ultralytics` version):

```python
from ultralytics import YOLO
model = YOLO('runs/train/exp/weights/best.pt')
# Export to ONNX (or 'torchscript', 'tflite' etc. if supported)
model.export(format='onnx')
```

  - Note: when exporting to other runtimes you may need to adapt your inference code. The current `app.py` is written to load a PyTorch `.pt` model via `ultralytics.YOLO` and may not work unchanged with raw ONNX/TensorRT/TFLite files.

- Programmatic saving (copy weights after training in scripts/notebooks)

```python
import shutil
shutil.copy('runs/train/exp/weights/best.pt', 'trained_model.pt')
```

  The repository contains `model/yolo-test-recent.ipynb` and `model/data.yaml`; the notebook likely demonstrates training and evaluation — run it in the same environment if you prefer interactive training.

- Configuring rescue probability thresholds
  - The rescue probability heuristic is implemented in `calculate_rescue_probability(count, low_threshold=5, high_threshold=10)` inside `app.py`.
  - To change thresholds globally, either edit the function default values, or add constants / environment variables and read them at startup. Example using environment variables:

```python
LOW_TH = int(os.environ.get('RESCUE_LOW_THRESHOLD', 5))
HIGH_TH = int(os.environ.get('RESCUE_HIGH_THRESHOLD', 10))

def calculate_rescue_probability(count, low_threshold=LOW_TH, high_threshold=HIGH_TH):
    # ...existing code...
```

  - Then start the app with custom thresholds (PowerShell):

```powershell
$env:RESCUE_LOW_THRESHOLD = '3'; $env:RESCUE_HIGH_THRESHOLD = '8'; python .\app.py
```

- GPU & compatibility notes
  - For GPU acceleration, install the CUDA-enabled PyTorch build for your GPU from https://pytorch.org/. The `ultralytics` library will use the GPU if `torch.cuda.is_available()` is True and the model and tensors are moved to CUDA.
  - Keep Ultralytics and PyTorch versions compatible. If you run into model-loading errors, try upgrading/downgrading `ultralytics` to the version used when the model was saved.

If you'd like, I can:
- Add a tiny helper script `scripts/set_model_path.ps1` to set the environment variable and start the app.
- Add a small example notebook that trains for a few epochs and copies the best weights into `trained_model.pt` automatically.

