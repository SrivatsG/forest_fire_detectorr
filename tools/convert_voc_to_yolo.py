from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "fire-dataset"
CLASS_MAP = {"fire": 0}
SPLITS = ("train", "validation")


def convert_bbox(width: float, height: float, xmin: float, ymin: float, xmax: float, ymax: float) -> tuple[float, float, float, float]:
    x_center = ((xmin + xmax) / 2.0) / width
    y_center = ((ymin + ymax) / 2.0) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height
    return x_center, y_center, box_width, box_height


def parse_annotation(xml_path: Path) -> list[str]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing size in {xml_path}")

    width = float(size.findtext("width", default="0"))
    height = float(size.findtext("height", default="0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {xml_path}")

    lines: list[str] = []
    for obj in root.findall("object"):
        class_name = obj.findtext("name", default="").strip()
        if class_name not in CLASS_MAP:
            continue

        bbox = obj.find("bndbox")
        if bbox is None:
            continue

        xmin = float(bbox.findtext("xmin", default="0"))
        ymin = float(bbox.findtext("ymin", default="0"))
        xmax = float(bbox.findtext("xmax", default="0"))
        ymax = float(bbox.findtext("ymax", default="0"))

        x_center, y_center, box_width, box_height = convert_bbox(width, height, xmin, ymin, xmax, ymax)
        line = f"{CLASS_MAP[class_name]} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
        lines.append(line)

    return lines


def convert_split(split: str) -> None:
    annotations_dir = DATASET_ROOT / split / "annotations"
    labels_dir = DATASET_ROOT / split / "labels"
    if not annotations_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir}")

    if labels_dir.exists():
        shutil.rmtree(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(annotations_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML annotations found in {annotations_dir}")

    converted = 0
    empty = 0
    for xml_path in xml_files:
        lines = parse_annotation(xml_path)
        label_path = labels_dir / f"{xml_path.stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")
        if lines:
            converted += 1
        else:
            empty += 1

    print(f"{split}: converted {converted} annotation file(s), empty {empty}")


def main() -> None:
    for split in SPLITS:
        convert_split(split)
    print("YOLO label conversion complete.")


if __name__ == "__main__":
    main()
