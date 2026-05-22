import argparse
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import yaml


ALIASES = {
    "shoe": "shoe",
    "shoes": "shoe",
    "open_footwear": "open_footwear",
    "open footwear": "open_footwear",
    "slipper": "open_footwear",
    "slippers": "open_footwear",
    "sandal": "open_footwear",
    "sandals": "open_footwear",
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


def split_dirs(dataset_dir: Path, split: str) -> tuple[Path, Path] | None:
    candidates = [
        (dataset_dir / "images" / split, dataset_dir / "labels" / split),
        (dataset_dir / split / "images", dataset_dir / split / "labels"),
    ]
    for image_dir, label_dir in candidates:
        if image_dir.exists() and label_dir.exists():
            return image_dir, label_dir
    return None


def append_split(source_dir: Path, target_dir: Path, split: str, source_to_target: dict[int, int]) -> Counter:
    counts = Counter()
    dirs = split_dirs(source_dir, split)
    if dirs is None:
        return counts

    output_split = "valid" if split == "val" else split
    image_dir, label_dir = dirs
    out_image_dir = target_dir / "images" / output_split
    out_label_dir = target_dir / "labels" / output_split
    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)

    for label_path in sorted(label_dir.glob("*.txt")):
        image_path = next((p for p in image_dir.glob(label_path.stem + ".*")), None)
        if image_path is None:
            continue

        remapped_lines = []
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            source_id = int(float(parts[0]))
            if source_id not in source_to_target:
                continue
            target_id = source_to_target[source_id]
            parts[0] = str(target_id)
            remapped_lines.append(" ".join(parts))
            counts[target_id] += 1

        if not remapped_lines:
            continue

        digest = hashlib.sha1(str(image_path.resolve()).encode("utf-8")).hexdigest()[:16]
        out_image = out_image_dir / f"{image_path.stem}_{digest}{image_path.suffix.lower()}"
        out_label = out_label_dir / f"{image_path.stem}_{digest}.txt"
        shutil.copy2(image_path, out_image)
        out_label.write_text("\n".join(remapped_lines) + "\n")

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Append a YOLO dataset into another YOLO dataset with class remapping.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", default="datasets/final_dataset")
    args = parser.parse_args()

    source_dir = Path(args.source)
    target_dir = Path(args.target)
    source_names = load_names(source_dir / "data.yaml")
    target_names = load_names(target_dir / "data.yaml")

    source_to_target = {}
    for source_id, source_name in enumerate(source_names):
        target_name = normalize(source_name)
        if target_name in target_names:
            source_to_target[source_id] = target_names.index(target_name)

    if not source_to_target:
        raise SystemExit(f"No matching classes found from {source_names} into {target_names}")

    totals = Counter()
    for split in ("train", "valid", "val", "test"):
        totals.update(append_split(source_dir, target_dir, split, source_to_target))

    print(f"Appended {source_dir} into {target_dir}")
    for target_id, count in sorted(totals.items()):
        print(f"{target_names[target_id]}: {count}")


if __name__ == "__main__":
    main()
