from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("ULTRALYTICS_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO11 fire detector.")
    parser.add_argument("--data", default="dataset.yaml", help="Path to dataset YAML.")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO11 checkpoint.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--device", default="cpu", help="Device, e.g. cpu, 0, 0,1.")
    parser.add_argument("--project", default="runs", help="Output project directory.")
    parser.add_argument("--name", default="train", help="Run name.")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers.")
    parser.add_argument("--cache", default=False, action="store_true", help="Cache images in RAM.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        cache=args.cache,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
