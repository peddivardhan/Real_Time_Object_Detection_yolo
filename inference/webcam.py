import argparse
import time
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATHS = {
    "yolo11n": ROOT / "models" / "yolo" / "yolo11n_best.pt",
    "yolo11s": ROOT / "models" / "yolo" / "yolo11s_best.pt",
    "yolo26n": ROOT / "models" / "yolo" / "yolo26n_best.pt",
    "yolo26s": ROOT / "models" / "yolo" / "yolo26s_best.pt",
}

# Class-specific confidence thresholds for live webcam visualization.
# Note: These affect live display filtering only, not benchmark research evaluation.
CLASS_THRESHOLDS = {
    "person": 0.55,
    "bicycle": 0.30,
    "car": 0.30,
    "mobile": 0.50,
    "bus": 0.30,
    "motorcycle": 0.22,
}


def get_default_device() -> str:
    """Auto-detect optimal compute backend: MPS (Apple Silicon), CUDA (NVIDIA), or CPU."""
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time Lightweight YOLO Webcam Object Detection"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["yolo11n", "yolo11s", "yolo26n", "yolo26s"],
        help="Target YOLO model variant."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Webcam camera index (default: 0) or path to video file."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto' (default), 'mps', 'cuda', '0', or 'cpu'."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.20,
        help="Base confidence threshold (default: 0.20)."
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.30,
        help="NMS IoU threshold (default: 0.30)."
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution (default: 640)."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_name = args.model
    model_path = MODEL_PATHS[model_name]

    if not model_path.is_file():
        fallback = ROOT / "models" / f"{model_name}_best.pt"
        if fallback.is_file():
            model_path = fallback
        else:
            raise FileNotFoundError(f"Trained model checkpoint not found: {model_path}")

    device = get_default_device() if args.device == "auto" else args.device
    print("=" * 60)
    print(f"LIGHTWEIGHT YOLO WEBCAM INFERENCE")
    print("=" * 60)
    print(f"Model       : {model_name}")
    print(f"Checkpoint  : {model_path.relative_to(ROOT)}")
    print(f"Device      : {device}")
    print(f"Image Size  : {args.imgsz}")
    print(f"Base Conf   : {args.conf}")
    print("=" * 60)
    print("Controls:")
    print("  Q : Quit inference")
    print("  S : Save annotated snapshot to results/real_world/")
    print()

    model = YOLO(str(model_path))

    # Initialize video capture (numeric index or video path)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    # Attempt macOS AVFoundation backend fallback if default index fails
    if not cap.isOpened() and isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video source '{args.source}'. "
            "Please verify webcam connection and camera permissions."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    output_dir = ROOT / "results" / "real_world"
    output_dir.mkdir(parents=True, exist_ok=True)

    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Failed to read frame from video stream.")
                break

            start_time = time.perf_counter()

            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                max_det=20,
                device=device,
                verbose=False
            )

            inference_time = time.perf_counter() - start_time
            result = results[0]

            # Apply class-specific confidence filtering for clean live display
            if result.boxes is not None and len(result.boxes) > 0:
                keep_indices = []
                for i, box in enumerate(result.boxes):
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0])
                    threshold = CLASS_THRESHOLDS.get(class_name, args.conf)
                    if confidence >= threshold:
                        keep_indices.append(i)

                if keep_indices:
                    result.boxes = result.boxes[keep_indices]
                else:
                    result.boxes = result.boxes[:0]

            annotated = result.plot()

            current_time = time.time()
            fps = 1.0 / max(current_time - prev_time, 1e-6)
            prev_time = current_time

            cv2.putText(
                annotated,
                f"{model_name} | FPS: {fps:.1f} | "
                f"Inference: {inference_time * 1000:.1f} ms",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )

            cv2.imshow("Real-Time Object Detection", annotated)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("s"):
                snapshot_path = output_dir / f"webcam_{model_name}.jpg"
                cv2.imwrite(str(snapshot_path), annotated)
                print(f"Saved snapshot: {snapshot_path.relative_to(ROOT)}")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
