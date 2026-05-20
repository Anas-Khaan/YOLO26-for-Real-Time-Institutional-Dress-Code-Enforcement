import argparse
import shutil
from pathlib import Path

import yaml


TARGET_NAMES = ["shorts", "open_footwear", "shoe", "pants", "person"]
CLASS_MAP = {
    "shorts": "shorts",
    "slipper": "open_footwear",
    "sandal": "open_footwear",
    "shoe": "shoe",
    "pants": "pants",
    "person": "person",
}


def load_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text())
    names = data["names"]
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)


def resolve_dataset_dir(data_yaml: Path) -> Path:
    data = yaml.safe_load(data_yaml.read_text())
    dataset_dir = Path(data.get("path", data_yaml.parent))
    if not dataset_dir.is_absolute():
        dataset_dir = (data_yaml.parent / dataset_dir).resolve()
    return dataset_dir


def remap_split(source_dir: Path, output_dir: Path, split: str, source_names: list[str]) -> None:
    source_label_dir = source_dir / "labels" / split
    source_image_dir = source_dir / "images" / split
    if not source_label_dir.exists() or not source_image_dir.exists():
        return

    output_label_dir = output_dir / "labels" / split
    output_image_dir = output_dir / "images" / split
    output_label_dir.mkdir(parents=True, exist_ok=True)
    output_image_dir.mkdir(parents=True, exist_ok=True)

    source_to_target = {}
    for source_id, source_name in enumerate(source_names):
        target_name = CLASS_MAP.get(source_name)
        if target_name is not None:
            source_to_target[source_id] = TARGET_NAMES.index(target_name)

    for label_file in source_label_dir.glob("*.txt"):
        remapped_lines = []
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            source_id = int(float(parts[0]))
            if source_id not in source_to_target:
                continue
            parts[0] = str(source_to_target[source_id])
            remapped_lines.append(" ".join(parts))

        if not remapped_lines:
            continue

        image_file = next((p for p in source_image_dir.glob(label_file.stem + ".*")), None)
        if image_file is None:
            continue

        shutil.copy2(image_file, output_image_dir / image_file.name)
        (output_label_dir / label_file.name).write_text("\n".join(remapped_lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge slipper+sandal labels into open_footwear.")
    parser.add_argument("--source", default="datasets/combined_all/data.yaml")
    parser.add_argument("--output", default="datasets/combined_open_footwear")
    args = parser.parse_args()

    source_yaml = Path(args.source)
    source_dir = resolve_dataset_dir(source_yaml)
    output_dir = Path(args.output)
    source_names = load_names(source_yaml)

    for split in ("train", "valid", "test"):
        remap_split(source_dir, output_dir, split, source_names)

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "names": TARGET_NAMES,
    }
    (output_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    print(f"Remapped dataset written to {output_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
