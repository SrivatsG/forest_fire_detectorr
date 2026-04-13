# Fire Detection with YOLO11

This project trains a YOLO11 object detector on the FireNET fire dataset that is already included in `fire-dataset/`.

## Project Layout

- `fire-dataset/` - source dataset with Pascal VOC XML annotations
- `tools/convert_voc_to_yolo.py` - converts VOC XML labels to YOLO labels
- `dataset.yaml` - Ultralytics dataset definition
- `train.py` - starts training
- `val.py` - evaluates a trained checkpoint
- `predict.py` - runs inference on an image
- `requirements.txt` - Python dependencies

## Setup

Create and activate a Python 3.10 virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Convert Labels

```powershell
python tools\convert_voc_to_yolo.py
```

This creates:

- `fire-dataset/train/labels`
- `fire-dataset/validation/labels`

## Train

```powershell
python train.py
```

Optional arguments:

```powershell
python train.py --model yolo11s.pt --epochs 50 --imgsz 640 --batch 8 --device cpu
```

## Validate

```powershell
python val.py --weights runs\detect\train\weights\best.pt
```

## Predict

```powershell
python predict.py --weights runs\detect\train\weights\best.pt --source 1.jpg
```

Prediction outputs are saved under `runs/detect/`.
