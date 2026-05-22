# YOLO26 Real-Time Institutional Dress Code Enforcement

This project implements a real-time vision-based access control system for institutional dress code enforcement. A camera monitors a person approaching an entrance and the system decides whether the person is following the required dress code.

The project focuses on two inappropriate dress conditions:

- Wearing shorts
- Wearing slippers, sandals, flip-flops, or other open footwear

If inappropriate attire is detected, the system shows an inappropriate status, triggers a beep alarm, and keeps the door locked. If a standing person is visible and appropriate attire evidence is detected, the system allows the door to open. If the person is not fully visible or the lower body/footwear region is unclear, the system waits instead of opening the door.

## YOLO Framework

This project uses the Ultralytics YOLO framework with a YOLO26 object detection model.

The final dress-code model is based on:

```text
YOLO26s
```

YOLO26s was selected because it gives a practical balance between accuracy and real-time speed. The final trained model used in the demo is:

```text
runs/dress_code/yolo26s_final_dataset_960/weights/best.pt
```

The real-time demo also uses a pretrained person detector:

```text
yolo26n.pt
```

The person detector helps the system wait until a real standing person is visible before making a door decision.

## Dataset

The dataset is prepared in YOLO object detection format. The final dataset contains five classes:

| Class | Meaning |
|---|---|
| `shorts` | Inappropriate lower-body clothing |
| `open_footwear` | Slippers, sandals, flip-flops, slides, and similar open footwear |
| `shoe` | Closed shoes, sneakers, and formal shoes |
| `pants` | Long trousers or acceptable lower-body clothing |
| `person` | Human/person support class |

The full dataset folder is included in this repository:

```text
datasets/
```

The training-ready dataset is:

```text
datasets/final_dataset/data.yaml
```

## Dataset Sources Used

Multiple public object detection datasets were downloaded, remapped, and merged into one final YOLO dataset.

The public datasets used include:

- Short Pants and Shoes dataset from Roboflow
- Fashion Detection2 dataset from Roboflow
- Clothing Detection dataset from Roboflow
- Footwear datasets from Roboflow
- Shoe-and-Sandal dataset from Roboflow
- Slipper dataset from Roboflow
- Open Images subset converted to YOLO format

These datasets were used to collect examples of shorts, pants, shoes, slippers, sandals, open footwear, and persons.

Slippers and sandals were merged into one final class:

```text
open_footwear
```

This was done because both slippers and sandals are considered inappropriate for this access control system.

## Custom Roboflow Dataset

A custom dataset was also created using mobile-camera images. These images were uploaded to Roboflow and manually annotated with bounding boxes.

The custom dataset contains:

```text
71 captured images
```

The annotated custom classes were:

```text
shoe
open_footwear
```

Roboflow augmentation was applied to increase variation and help the model fine-tune better on real examples. This custom dataset was then merged into `datasets/final_dataset`.

## Fine-Tuning Process

The training process was done in stages.

First, a pretrained YOLO26s model was fine-tuned on the combined public dress-code and footwear datasets.

Then the dataset was improved by:

- merging `slipper` and `sandal` into `open_footwear`
- reducing shoe dominance
- adding more open-footwear examples
- adding the custom Roboflow-annotated mobile images
- rebuilding a cleaner final dataset

After that, continued fine-tuning was performed from the previously fine-tuned YOLO26s checkpoint.

The final fine-tuning was done using:

```text
image size: 960
batch size: 4
epochs: 50
model: YOLO26s
dataset: datasets/final_dataset/data.yaml
```

The higher image size was used because slippers and sandals are small objects and are often difficult to detect in full-body camera frames.

## Project Structure

Only the following files and folders are intended to be pushed to GitHub for this project submission:

```text
.
|-- datasets/
|   `-- final_dataset/
|       |-- images/
|       |-- labels/
|       `-- data.yaml
|-- runs/
|   `-- dress_code/
|       `-- yolo26s_final_dataset_960/
|           |-- weights/
|           |   `-- best.pt
|           |-- args.yaml
|           |-- labels.jpg
|           |-- results.png
|           |-- confusion_matrix.png
|           |-- confusion_matrix_normalized.png
|           |-- val_batch0_pred.jpg
|           `-- val_batch1_pred.jpg
|-- scripts/
|   |-- access_control_demo.py
|   |-- train.py
|   |-- count_yolo_classes.py
|   |-- build_final_dataset.py
|   |-- append_yolo_dataset.py
|   |-- merge_yolo_datasets.py
|   |-- remap_open_footwear_dataset.py
|   `-- check_cameras.py
|-- yolo26n.pt
|-- README.md
`-- requirements.txt
```

The repository does not need old training runs, launcher files, temporary prediction folders, or the pretrained `yolo26s.pt` file. The final fine-tuned YOLO26s model is already stored as:

```text
runs/dress_code/yolo26s_final_dataset_960/weights/best.pt
```

## Reproduce This Project on Your PC

### 1. Clone the Repository

```powershell
git clone https://github.com/Anas-Khaan/YOLO26-for-Real-Time-Institutional-Dress-Code-Enforcement.git
cd YOLO26-for-Real-Time-Institutional-Dress-Code-Enforcement
```

### 2. Create a Conda Environment

```powershell
conda create -n dresscode python=3.11 -y
conda activate dresscode
```

### 3. Install PyTorch

For NVIDIA GPU:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

For CPU only:

```powershell
pip install torch torchvision torchaudio
```

### 4. Install Project Requirements

```powershell
pip install -r requirements.txt
```

### 5. Verify the Dataset

The repository includes the final dataset:

```text
datasets/final_dataset/data.yaml
```

You can check class balance with:

```powershell
python scripts/count_yolo_classes.py --data datasets/final_dataset/data.yaml
```

### 6. Fine-Tune the Model Again

To reproduce training using the included final dataset, run:

```powershell
python scripts/train.py --model yolo26s.pt --data datasets/final_dataset/data.yaml --epochs 50 --imgsz 960 --batch 4 --name yolo26s_final_dataset_960
```

If `yolo26s.pt` is not present locally, Ultralytics can download the pretrained weights automatically when internet access is available.

### 7. Run the Real-Time Demo

Run the Python demo directly:

```powershell
python scripts/access_control_demo.py --model runs/dress_code/yolo26s_final_dataset_960/weights/best.pt --person-model yolo26n.pt --source auto --conf 0.25
```

The `--source auto` option automatically searches for a working webcam.

If you want to use a specific camera index:

```powershell
python scripts/access_control_demo.py --model runs/dress_code/yolo26s_final_dataset_960/weights/best.pt --person-model yolo26n.pt --source 0 --conf 0.25
```

Press `q` to close the camera window.

## Access Control Logic

The demo follows this rule-based logic:

| Condition | System Status |
|---|---|
| No person visible | `WAITING - DOOR CLOSED` |
| Person visible but not full body | `WAITING - SHOW FULL BODY` |
| Full body visible but lower body/footwear unclear | `WAITING - SHOW LOWER BODY` |
| Shorts or open footwear detected | `INAPPROPRIATE - DOOR LOCKED` |
| Appropriate evidence detected | `APPROPRIATE - DOOR OPEN` |

## Notes

- The model performs better when the full standing person is visible.
- Footwear detection is harder when feet are cropped, far away, or hidden.
- More real entrance-camera images can further improve open-footwear detection.
- For deployment, a lower camera angle focused on the foot region can improve slipper/sandal detection.
