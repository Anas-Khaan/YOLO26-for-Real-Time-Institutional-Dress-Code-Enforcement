# YOLO26 Real-Time Dress Code Enforcement

This project fine-tunes a pretrained YOLO model for entrance access control.

Decision rule:

```text
shorts OR slippers/sandals/open footwear -> inappropriate -> beep + door locked
otherwise -> appropriate -> door open
```

## Environment

```powershell
conda activate yolo26-for-real-time-dress-code-enforcement
```

## Dataset

Start with one Roboflow dataset if it has both clothing and footwear classes.

Suggested demo candidate:

```text
Short Pants and Shoes
https://universe.roboflow.com/playground-b0jwp/short-pants-and-shoes
Classes: no_shoes, shoes, short_pants
```

If one dataset is not enough, download two Roboflow datasets:

```text
1. shorts / pants dataset
2. slipper / sandal dataset
```

Create `.env` from `.env.example` and put your Roboflow API key there.

Download one dataset:

```powershell
python scripts/download_roboflow.py --workspace playground-b0jwp --project short-pants-and-shoes --version 20
```

Merge/remap one or more YOLO datasets:

```powershell
python scripts/merge_yolo_datasets.py datasets/short-pants-and-shoes-v20 --output datasets/combined
```

## Training

Fine-tune YOLO26:

```powershell
python scripts/train.py --model yolo26n.pt --data datasets/combined/data.yaml --epochs 50 --imgsz 640 --batch 8
```

Continue fine-tuning from an existing checkpoint after adding more data:

```powershell
python scripts/train.py --model runs/dress_code/yolo26_finetune/weights/best.pt --data datasets/combined/data.yaml --epochs 35 --imgsz 640 --batch 8 --name yolo26_finetune_improved
```

If `yolo26n.pt` is not available in your Ultralytics install, use:

```powershell
python scripts/train.py --model yolo11n.pt --data datasets/combined/data.yaml --epochs 50 --imgsz 640 --batch 8
```

## Real-Time Demo

```powershell
python scripts/access_control_demo.py --model runs/dress_code/yolo26_finetune_improved/weights/best.pt --source 0
```

Press `q` to quit.
