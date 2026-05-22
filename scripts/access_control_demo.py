import argparse
import time
import winsound
from collections import deque
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


INAPPROPRIATE_CLASSES = {
    "shorts",
    "short_pants",
    "short-pants",
    "slipper",
    "slippers",
    "sandal",
    "sandals",
    "flip_flops",
    "flip flops",
    "flip-flops",
    "no_shoes",
    "no-shoes",
    "barefoot",
    "open_footwear",
}

APPROPRIATE_EVIDENCE_CLASSES = {
    "shoe",
    "shoes",
    "pants",
    "pant",
    "trouser",
    "trousers",
}


def beep() -> None:
    winsound.Beep(1800, 220)


def center_inside(box_xyxy: tuple[int, int, int, int], container_xyxy: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = box_xyxy
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    px1, py1, px2, py2 = container_xyxy
    return px1 <= cx <= px2 and py1 <= cy <= py2


def is_standing_full_body(
    box_xyxy: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    min_height_ratio: float,
    min_aspect_ratio: float,
    max_width_ratio: float,
    min_foot_y_ratio: float,
    max_foot_y_ratio: float,
    min_border_margin: float,
) -> bool:
    x1, y1, x2, y2 = box_xyxy
    width = max(x2 - x1, 1)
    height = max(y2 - y1, 1)
    height_ratio = height / frame_height
    width_ratio = width / frame_width
    aspect_ratio = height / width
    foot_y_ratio = y2 / frame_height
    x_margin = min(x1, frame_width - x2) / frame_width
    y_margin_top = y1 / frame_height

    return (
        height_ratio >= min_height_ratio
        and aspect_ratio >= min_aspect_ratio
        and width_ratio <= max_width_ratio
        and foot_y_ratio >= min_foot_y_ratio
        and foot_y_ratio <= max_foot_y_ratio
        and x_margin >= min_border_margin
        and y_margin_top >= min_border_margin
    )


def open_video_source(source_arg: str) -> tuple[cv2.VideoCapture, str]:
    if source_arg.lower() != "auto":
        source = int(source_arg) if source_arg.isdigit() else source_arg
        cap = cv2.VideoCapture(source)
        return cap, source_arg

    for camera_index in range(5):
        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"Using camera source: {camera_index}")
                return cap, str(camera_index)
        cap.release()

    return cv2.VideoCapture(-1), "auto"


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time dress-code access-control demo.")
    parser.add_argument("--model", default="runs/dress_code/yolo26_finetune_improved/weights/best.pt")
    parser.add_argument("--person-model", default="yolo26n.pt", help="Pretrained COCO model used only for person detection.")
    parser.add_argument("--source", default="0", help="Camera index, video path, or 'auto'.")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--person-conf", type=float, default=0.55)
    parser.add_argument("--frames", type=int, default=5, help="Consecutive frames before alarm/door decision.")
    parser.add_argument("--min-person-height", type=float, default=0.45, help="Minimum person box height as frame ratio.")
    parser.add_argument("--min-standing-ratio", type=float, default=1.35, help="Minimum height/width ratio for standing person.")
    parser.add_argument("--max-person-width", type=float, default=0.75, help="Reject boxes wider than this frame ratio.")
    parser.add_argument("--min-foot-y", type=float, default=0.72, help="Person box bottom must reach this frame-height ratio.")
    parser.add_argument("--max-foot-y", type=float, default=0.97, help="Reject cropped people whose box touches the frame bottom.")
    parser.add_argument("--border-margin", type=float, default=0.03, help="Reject people cropped by frame edges.")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    person_model = YOLO(args.person_model)
    device = 0 if torch.cuda.is_available() else "cpu"

    cap, selected_source = open_video_source(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    print(f"Camera opened: {selected_source}")

    recent_bad = deque(maxlen=args.frames)
    recent_clear = deque(maxlen=args.frames)
    recent_person = deque(maxlen=args.frames)
    last_beep = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_height, frame_width = frame.shape[:2]

        person_result = person_model.predict(frame, conf=args.person_conf, classes=[0], device=device, verbose=False)[0]
        dress_result = model.predict(frame, conf=args.conf, device=device, verbose=False)[0]

        detected_bad = False
        detected_clear_evidence = False
        detected_any_person = person_result.boxes is not None and len(person_result.boxes) > 0
        qualified_people = []

        if person_result.boxes is not None:
            for box in person_result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                person_box = (x1, y1, x2, y2)
                qualified = is_standing_full_body(
                    person_box,
                    frame_width,
                    frame_height,
                    args.min_person_height,
                    args.min_standing_ratio,
                    args.max_person_width,
                    args.min_foot_y,
                    args.max_foot_y,
                    args.border_margin,
                )
                if qualified:
                    qualified_people.append(person_box)

                color = (255, 180, 0) if qualified else (120, 120, 120)
                label = "standing person" if qualified else "partial/not standing"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if dress_result.boxes is not None:
            for box in dress_result.boxes:
                cls_id = int(box.cls[0])
                name = dress_result.names[cls_id]
                normalized = name.strip().lower()
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                dress_box = (x1, y1, x2, y2)
                inside_qualified_person = any(center_inside(dress_box, person_box) for person_box in qualified_people)
                if not inside_qualified_person:
                    continue

                if normalized in INAPPROPRIATE_CLASSES:
                    detected_bad = True
                if normalized in APPROPRIATE_EVIDENCE_CLASSES:
                    detected_clear_evidence = True

                color = (0, 0, 255) if normalized in INAPPROPRIATE_CLASSES else (0, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, name, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        recent_bad.append(detected_bad)
        recent_clear.append(detected_clear_evidence)
        recent_person.append(len(qualified_people) > 0)
        person_ready = len(recent_person) == args.frames and all(recent_person)
        locked = person_ready and len(recent_bad) == args.frames and all(recent_bad)
        clear_to_open = person_ready and len(recent_clear) == args.frames and any(recent_clear) and not any(recent_bad)

        if not person_ready:
            if detected_any_person:
                status = "WAITING - SHOW FULL BODY"
                color = (0, 165, 255)
            else:
                status = "WAITING - DOOR CLOSED"
                color = (80, 80, 80)
        elif locked:
            status = "INAPPROPRIATE - DOOR LOCKED"
            color = (0, 0, 255)
            if time.time() - last_beep > 1.0:
                beep()
                last_beep = time.time()
        elif clear_to_open:
            status = "APPROPRIATE - DOOR OPEN"
            color = (0, 180, 0)
        else:
            status = "WAITING - SHOW LOWER BODY"
            color = (0, 165, 255)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 54), color, -1)
        cv2.putText(frame, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.imshow("Dress Code Access Control", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
