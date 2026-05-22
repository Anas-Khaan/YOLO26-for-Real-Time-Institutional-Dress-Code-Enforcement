import argparse
import hashlib
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml


TARGET_NAMES = ["shorts", "open_footwear", "shoe", "pants", "person"]

ALIASES = {
    "shorts": "shorts",
    "short": "shorts",
    "short_pants": "shorts",
    "short pants": "shorts",
    "slipper": "open_footwear",
    "slippers": "open_footwear",
    "sandal": "open_footwear",
    "sandals": "open_footwear",
    "flip_flop": "open_footwear",
    "flip_flops": "open_footwear",
    "flip-flop": "open_footwear",
    "flip-flops": "open_footwear",
    "slides": "open_footwear",
    "open_footwear": "open_footwear",
    "open footwear": "open_footwear",
    "shoe": "shoe",
    "shoes": "shoe",
    "sport_shoes": "shoe",
    "sport shoes": "shoe",
    "sneaker": "shoe",
    "sneakers": "shoe",
    "pants": "pants",
    "pant": "pants",
    "long_pants": "pants",
    "long pants": "pants",
    "trouser": "pants",
    "trousers": "pants",
    "person": "person",
    "people": "person",
    "human": "person",
}

TARGET_BOX_LIMITS = {
    "shorts": 1700,
    "open_footwear": 4400,
    "shoe": 6000,
    "pants": 850,
    "person": 1100,
}


@dataclass(frozen=True)
class Annotation:
    source_dir: Path
    split: str
    image_path: Path
    label_path: Path
    target_id: int
    line: str


def load_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text())
    names = data["names"]
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)


def normalize(name: str) -> str | None:
    key = name.strip().lower().replace("-", "_")
    return ALIASES.get(key) or ALIASES.get(name.strip().lower())


def split_dirs(dataset_dir: Path, split: str) -> tuple[Path, Path] | None:
    candidates = [
        (dataset_dir / "images" / split, dataset_dir / "labels" / split),
        (dataset_dir / split / "images", dataset_dir / split / "labels"),
    ]
    for image_dir, label_dir in candidates:
        if image_dir.exists() and label_dir.exists():
            return image_dir, label_dir
    return None


def collect_annotations(dataset_dir: Path) -> list[Annotation]:
    names = load_names(dataset_dir / "data.yaml")
    source_to_target = {}
    for source_id, name in enumerate(names):
        target_name = normalize(name)
        if target_name in TARGET_NAMES:
            source_to_target[source_id] = TARGET_NAMES.index(target_name)

    annotations = []
    for split in ("train", "valid", "val", "test"):
        dirs = split_dirs(dataset_dir, split)
        if dirs is None:
            continue
        image_dir, label_dir = dirs
        output_split = "valid" if split == "val" else split
        for label_path in sorted(label_dir.glob("*.txt")):
            image_path = next((p for p in image_dir.glob(label_path.stem + ".*")), None)
            if image_path is None:
                continue
            for line in label_path.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                source_id = int(float(parts[0]))
                if source_id not in source_to_target:
                    continue
                target_id = source_to_target[source_id]
                parts[0] = str(target_id)
                annotations.append(
                    Annotation(
                        source_dir=dataset_dir,
                        split=output_split,
                        image_path=image_path,
                        label_path=label_path,
                        target_id=target_id,
                        line=" ".join(parts),
                    )
                )
    return annotations


def select_annotations(annotations: list[Annotation], seed: int) -> list[Annotation]:
    by_class = {class_id: [] for class_id in range(len(TARGET_NAMES))}
    for ann in annotations:
        by_class[ann.target_id].append(ann)

    selected = []
    rng = random.Random(seed)
    for class_id, class_annotations in by_class.items():
        target_name = TARGET_NAMES[class_id]
        rng.shuffle(class_annotations)
        limit = TARGET_BOX_LIMITS[target_name]
        selected.extend(class_annotations[:limit])
    return selected


def write_dataset(annotations: list[Annotation], output_dir: Path) -> Counter:
    counts = Counter()
    grouped: dict[tuple[str, Path], list[Annotation]] = {}
    for ann in annotations:
        grouped.setdefault((ann.split, ann.image_path), []).append(ann)

    for (split, image_path), image_annotations in grouped.items():
        digest_input = str(image_path.resolve()).encode("utf-8")
        digest = hashlib.sha1(digest_input).hexdigest()[:16]
        out_image = output_dir / "images" / split / f"{image_path.stem}_{digest}{image_path.suffix.lower()}"
        out_label = output_dir / "labels" / split / f"{image_path.stem}_{digest}.txt"
        out_image.parent.mkdir(parents=True, exist_ok=True)
        out_label.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image_path, out_image)
        lines = [ann.line for ann in image_annotations]
        out_label.write_text("\n".join(lines) + "\n")
        for ann in image_annotations:
            counts[TARGET_NAMES[ann.target_id]] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the balanced final dress-code dataset.")
    parser.add_argument("--output", default="datasets/final_dataset")
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument(
        "datasets",
        nargs="*",
        default=[
            "datasets/combined_open_footwear",
            "datasets/footwear-2ws0y-gtjyh-v5",
            "datasets/shoe-and-sandal-xbcff-v1",
            "datasets/slipper-zc5gk-v4",
        ],
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    annotations = []
    for dataset in args.datasets:
        dataset_dir = Path(dataset)
        if not (dataset_dir / "data.yaml").exists():
            print(f"Skipping {dataset_dir}: data.yaml not found")
            continue
        dataset_annotations = collect_annotations(dataset_dir)
        annotations.extend(dataset_annotations)
        print(f"Collected {len(dataset_annotations)} boxes from {dataset_dir}")

    selected = select_annotations(annotations, args.seed)
    counts = write_dataset(selected, output_dir)

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "names": TARGET_NAMES,
    }
    (output_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))

    print(f"Final dataset written to {output_dir / 'data.yaml'}")
    for name in TARGET_NAMES:
        print(f"{name}: {counts[name]}")


if __name__ == "__main__":
    main()
