from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("ULTRALYTICS_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a YOLO11 fire detector.")
    parser.add_argument("--weights", required=True, help="Path to trained weights.")
    parser.add_argument("--data", default="dataset.yaml", help="Path to dataset YAML.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--device", default="cpu", help="Device, e.g. cpu or 0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    model = YOLO(str(weights))
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device)
    print(metrics.results_dict)


if __name__ == "__main__":
    main()
