import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow


def env_or_arg(value: str | None, name: str) -> str:
    resolved = value or os.getenv(name)
    if not resolved:
        raise SystemExit(f"Missing {name}. Pass it as an argument or put it in .env.")
    return resolved


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Download a Roboflow dataset in YOLO format.")
    parser.add_argument("--workspace", help="Roboflow workspace slug.")
    parser.add_argument("--project", help="Roboflow project slug.")
    parser.add_argument("--version", type=int, help="Roboflow dataset version number.")
    parser.add_argument("--format", default="yolov8", help="Export format, usually yolov8.")
    parser.add_argument("--output", default="datasets", help="Directory to store downloaded datasets.")
    args = parser.parse_args()

    api_key = env_or_arg(None, "ROBOFLOW_API_KEY")
    workspace = env_or_arg(args.workspace, "ROBOFLOW_WORKSPACE")
    project = env_or_arg(args.project, "ROBOFLOW_PROJECT")
    version = int(env_or_arg(str(args.version) if args.version else None, "ROBOFLOW_VERSION"))

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=api_key)
    dataset = rf.workspace(workspace).project(project).version(version).download(
        args.format,
        location=str(output_dir / f"{project}-v{version}"),
    )

    print(f"Downloaded dataset to: {dataset.location}")
    print(f"YOLO data file should be at: {Path(dataset.location) / 'data.yaml'}")


if __name__ == "__main__":
    main()
