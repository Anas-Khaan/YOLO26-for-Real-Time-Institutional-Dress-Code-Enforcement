import cv2


BACKENDS = {
    "default": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
}


def main() -> None:
    found = False
    for backend_name, backend in BACKENDS.items():
        print(f"\nBackend: {backend_name}")
        for index in range(10):
            cap = cv2.VideoCapture(index, backend)
            ok = cap.isOpened()
            if ok:
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    print(f"  source {index}: OK ({w}x{h})")
                    found = True
                else:
                    print(f"  source {index}: opens but no frame")
            cap.release()

    if not found:
        print("\nNo working camera indexes found.")
        print("Check that a webcam is connected, not used by another app, and allowed in Windows Camera privacy settings.")


if __name__ == "__main__":
    main()
