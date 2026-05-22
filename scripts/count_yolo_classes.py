import argparse
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def count_split(dataset_dir: Path, split: str) -> tuple[Counter, Counter]:
    box_counts = Counter()
    image_counts = Counter()
    label_dir = dataset_dir / "labels" / split
    if not label_dir.exists():
        label_dir = dataset_dir / split / "labels"
    if not label_dir.exists():
        return box_counts, image_counts

    for label_file in label_dir.glob("*.txt"):
        classes_in_image = set()
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if parts:
                class_id = int(float(parts[0]))
                box_counts[class_id] += 1
                classes_in_image.add(class_id)
        for class_id in classes_in_image:
            image_counts[class_id] += 1
    return box_counts, image_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Count YOLO label instances per class.")
    parser.add_argument("--data", default="datasets/combined_all/data.yaml")
    args = parser.parse_args()

    data_yaml = Path(args.data).resolve()
    data = yaml.safe_load(data_yaml.read_text())
    dataset_dir = Path(data.get("path", data_yaml.parent))
    if not dataset_dir.is_absolute():
        dataset_dir = (data_yaml.parent / dataset_dir).resolve()

    names = data["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]

    split_counts = {split: count_split(dataset_dir, split) for split in ("train", "valid", "val", "test")}
    total_box_counts = Counter()
    total_image_counts = Counter()
    for box_counts, image_counts in split_counts.values():
        total_box_counts.update(box_counts)
        total_image_counts.update(image_counts)

    print(f"Dataset: {dataset_dir}")
    print()
    print("Images containing each class")
    print(f"{'class':<16} {'train':>8} {'valid':>8} {'val':>8} {'test':>8} {'total':>8}")
    print("-" * 60)
    for class_id, name in enumerate(names):
        train = split_counts["train"][1][class_id]
        valid = split_counts["valid"][1][class_id]
        val = split_counts["val"][1][class_id]
        test = split_counts["test"][1][class_id]
        total = total_image_counts[class_id]
        print(f"{name:<16} {train:>8} {valid:>8} {val:>8} {test:>8} {total:>8}")

    print()
    print("Bounding boxes / object instances per class")
    print(f"{'class':<16} {'train':>8} {'valid':>8} {'val':>8} {'test':>8} {'total':>8}")
    print("-" * 60)
    for class_id, name in enumerate(names):
        train = split_counts["train"][0][class_id]
        valid = split_counts["valid"][0][class_id]
        val = split_counts["val"][0][class_id]
        test = split_counts["test"][0][class_id]
        total = total_box_counts[class_id]
        print(f"{name:<16} {train:>8} {valid:>8} {val:>8} {test:>8} {total:>8}")


if __name__ == "__main__":
    main()
