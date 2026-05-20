import argparse
import hashlib
import shutil
from pathlib import Path

import yaml


TARGET_NAMES = ["shorts", "slipper", "sandal", "shoe", "pants", "person"]

ALIASES = {
    "shorts": "shorts",
    "short_pants": "shorts",
    "short-pants": "shorts",
    "short pants": "shorts",
    "slipper": "slipper",
    "slippers": "slipper",
    "flip_flops": "slipper",
    "flip flops": "slipper",
    "flip-flops": "slipper",
    "slides": "slipper",
    "sandal": "sandal",
    "sandals": "sandal",
    "open_footwear": "sandal",
    "open footwear": "sandal",
    "shoe": "shoe",
    "shoes": "shoe",
    "no_shoes": "slipper",
    "no-shoes": "slipper",
    "barefoot": "slipper",
    "pant": "pants",
    "pants": "pants",
    "long_pants": "pants",
    "long pants": "pants",
    "trouser": "pants",
    "trousers": "pants",
    "short": "shorts",
    "sport_shoes": "shoe",
    "sport shoes": "shoe",
    "sneaker": "shoe",
    "sneakers": "shoe",
    "flats": "shoe",
    "high_heel": "shoe",
    "high heel": "shoe",
    "person": "person",
    "people": "person",
    "human": "person",
}


def load_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text())
    names = data["names"]
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)


def normalize(name: str) -> str | None:
    key = name.strip().lower().replace("-", "_")
    return ALIASES.get(key) or ALIASES.get(name.strip().lower())


def copy_split(dataset_dir: Path, out_dir: Path, split: str) -> None:
    names = load_names(dataset_dir / "data.yaml")
    source_to_target = {}
    for source_id, name in enumerate(names):
        normalized = normalize(name)
        if normalized in TARGET_NAMES:
            source_to_target[source_id] = TARGET_NAMES.index(normalized)

    if not source_to_target:
        print(f"Skipping {dataset_dir}: no matching classes found in {names}")
        return

    image_dir = dataset_dir / "images" / split
    label_dir = dataset_dir / "labels" / split
    if not image_dir.exists() or not label_dir.exists():
        image_dir = dataset_dir / split / "images"
        label_dir = dataset_dir / split / "labels"
    if not image_dir.exists() or not label_dir.exists():
        return

    for label_file in label_dir.glob("*.txt"):
        image_file = next((p for p in image_dir.glob(label_file.stem + ".*")), None)
        if image_file is None:
            continue

        remapped_lines = []
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            source_id = int(float(parts[0]))
            if source_id in source_to_target:
                parts[0] = str(source_to_target[source_id])
                remapped_lines.append(" ".join(parts))

        if not remapped_lines:
            continue

        digest = hashlib.sha1(f"{dataset_dir.name}/{split}/{image_file.name}".encode("utf-8")).hexdigest()[:16]
        out_image = out_dir / "images" / split / f"{dataset_dir.name}_{digest}{image_file.suffix.lower()}"
        out_label = out_dir / "labels" / split / f"{dataset_dir.name}_{digest}.txt"
        shutil.copy2(image_file, out_image)
        out_label.write_text("\n".join(remapped_lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge one or more YOLO datasets into one class map.")
    parser.add_argument("datasets", nargs="+", help="Dataset directories containing data.yaml.")
    parser.add_argument("--output", default="datasets/combined", help="Output dataset directory.")
    args = parser.parse_args()

    out_dir = Path(args.output)
    for split in ("train", "valid", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        dataset_dir = Path(dataset)
        for split in ("train", "valid", "val", "test"):
            copy_split(dataset_dir, out_dir, split)

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/valid" if (out_dir / "images" / "valid").exists() else "images/val",
        "test": "images/test",
        "names": TARGET_NAMES,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    print(f"Combined dataset written to {out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
