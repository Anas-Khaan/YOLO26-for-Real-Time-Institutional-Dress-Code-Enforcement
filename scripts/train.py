import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained YOLO model.")
    parser.add_argument("--data", default="datasets/combined/data.yaml", help="Path to YOLO data.yaml.")
    parser.add_argument("--model", default="yolo26n.pt", help="Pretrained model, e.g. yolo26n.pt/yolo11n.pt.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", default="runs/dress_code")
    parser.add_argument("--name", default="yolo26_finetune")
    args = parser.parse_args()

    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f"Dataset config not found: {data}")
    project = Path(args.project).resolve()
    project.mkdir(parents=True, exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")

    model = YOLO(args.model)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(project),
        name=args.name,
        workers=2,
    )


if __name__ == "__main__":
    main()
