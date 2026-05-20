import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml


TARGET_NAMES = ["shorts", "slipper", "sandal", "shoe", "pants", "person"]

OPEN_IMAGES_TO_TARGET = {
    "Shorts": "shorts",
    "Sandal": "sandal",
    "Footwear": "shoe",
    "Trousers": "pants",
    "Person": "person",
}


def load_class_map(classes_csv: Path) -> dict[str, str]:
    class_map = {}
    with classes_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                class_map[row[0]] = row[1]
    return class_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a filtered Open Images split to YOLO format.")
    parser.add_argument(
        "--source",
        default=r"C:\Users\Lab User\fiftyone\open-images-v6\validation",
        help="Open Images split directory containing data/, labels/, metadata/.",
    )
    parser.add_argument("--output", default="datasets/open-images-v6-yolo")
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = Path(args.source)
    image_dir = source / "data"
    detections_csv = source / "labels" / "detections.csv"
    classes_csv = source / "metadata" / "classes.csv"
    output = Path(args.output)

    if not image_dir.exists():
        raise SystemExit(f"Image directory not found: {image_dir}")
    if not detections_csv.exists():
        raise SystemExit(f"Open Images detections CSV not found: {detections_csv}")
    if not classes_csv.exists():
        raise SystemExit(f"Open Images classes CSV not found: {classes_csv}")

    class_map = load_class_map(classes_csv)
    labels_by_image: dict[str, list[str]] = defaultdict(list)

    with detections_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = row["ImageID"]
            image_path = image_dir / f"{image_id}.jpg"
            if not image_path.exists():
                continue

            oi_name = class_map.get(row["LabelName"])
            target_name = OPEN_IMAGES_TO_TARGET.get(oi_name)
            if target_name is None:
                continue

            xmin = float(row["XMin"])
            xmax = float(row["XMax"])
            ymin = float(row["YMin"])
            ymax = float(row["YMax"])
            width = max(xmax - xmin, 0.0)
            height = max(ymax - ymin, 0.0)
            if width <= 0 or height <= 0:
                continue

            x_center = xmin + width / 2
            y_center = ymin + height / 2
            class_id = TARGET_NAMES.index(target_name)
            labels_by_image[image_id].append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

    image_ids = sorted(labels_by_image)
    random.Random(args.seed).shuffle(image_ids)
    valid_count = int(len(image_ids) * args.valid_ratio)
    valid_ids = set(image_ids[:valid_count])

    for split in ("train", "valid"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    for image_id in image_ids:
        split = "valid" if image_id in valid_ids else "train"
        src_image = image_dir / f"{image_id}.jpg"
        dst_image = output / "images" / split / src_image.name
        dst_label = output / "labels" / split / f"{image_id}.txt"
        shutil.copy2(src_image, dst_image)
        dst_label.write_text("\n".join(labels_by_image[image_id]) + "\n")

    data_yaml = {
        "path": str(output.resolve()),
        "train": "images/train",
        "val": "images/valid",
        "names": TARGET_NAMES,
    }
    (output / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    print(f"Converted {len(image_ids)} Open Images samples to {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
