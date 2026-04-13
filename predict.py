from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("ULTRALYTICS_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11 inference on a file.")
    parser.add_argument("--weights", required=True, help="Path to model weights.")
    parser.add_argument("--source", required=True, help="Image, folder, or video path.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", default="cpu", help="Device, e.g. cpu or 0.")
    parser.add_argument("--project", default="runs", help="Output project directory.")
    parser.add_argument("--name", default="predict", help="Run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    source = Path(args.source)

    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")

    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
    )
    print(f"Saved predictions for {len(results)} item(s).")


if __name__ == "__main__":
    main()
