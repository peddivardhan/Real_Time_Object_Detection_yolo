import argparse
import time
from pathlib import Path
import cv2
import torch
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = ROOT / "models" / "classification" / "resnet50" / "best_resnet50.pt"


def get_default_device() -> str:
    """Auto-detect optimal compute backend."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="ResNet-50 Real-Time Camera Image Classification"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to trained ResNet-50 checkpoint (default: models/classification/resnet50/best_resnet50.pt)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera device index (default: 0) or video file path."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run inference on: 'auto' (default), 'mps', 'cuda', or 'cpu'."
    )
    return parser.parse_args()


def open_camera(source_str: str) -> cv2.VideoCapture:
    """Open camera with cross-platform fallback handling."""
    if not source_str.isdigit():
        cap = cv2.VideoCapture(source_str)
        if cap.isOpened():
            return cap
        raise RuntimeError(f"Could not open video file: {source_str}")

    idx = int(source_str)
    # 1. Try standard capture
    cap = cv2.VideoCapture(idx)
    if cap.isOpened():
        return cap

    # 2. Try macOS AVFoundation backend
    cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
    if cap.isOpened():
        return cap

    # 3. Try alternative index (e.g. index 1)
    alt_idx = 1 if idx == 0 else 0
    cap = cv2.VideoCapture(alt_idx)
    if cap.isOpened():
        print(f"Camera index {idx} failed. Successfully opened fallback index {alt_idx}.")
        return cap

    cap = cv2.VideoCapture(alt_idx, cv2.CAP_AVFOUNDATION)
    if cap.isOpened():
        print(f"Camera index {idx} failed. Successfully opened fallback index {alt_idx} with AVFoundation.")
        return cap

    raise RuntimeError(
        f"Could not open camera on index {idx} or {alt_idx}. "
        "Please check hardware connection and OS camera permissions."
    )


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.is_file():
        fallback = ROOT / "models" / "resnet50" / "best_resnet50.pt"
        if fallback.is_file():
            checkpoint_path = fallback
        else:
            raise FileNotFoundError(f"ResNet checkpoint not found: {checkpoint_path}")

    device_str = get_default_device() if args.device == "auto" else args.device
    device = torch.device(device_str)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    image_size = checkpoint.get("image_size", 224)

    # Initialize model
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    camera = open_camera(args.source)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    output_dir = ROOT / "results" / "real_world"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("RESNET-50 REAL-TIME CAMERA CLASSIFICATION")
    print("=" * 60)
    print(f"Checkpoint  : {checkpoint_path.relative_to(ROOT) if checkpoint_path.is_relative_to(ROOT) else checkpoint_path}")
    print(f"Device      : {device}")
    print(f"Classes     : {classes}")
    print(f"Image Size  : {image_size}x{image_size}")
    print("=" * 60)
    print("Controls:")
    print("  Q : Quit classification")
    print("  S : Save annotated snapshot to results/real_world/")
    print()

    prev_time = time.time()

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Could not read a frame. Retrying...")
                cv2.waitKey(100)
                continue

            start_infer = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            tensor = preprocess(pil_image).unsqueeze(0).to(device)

            with torch.inference_mode():
                logits = model(tensor)
                probabilities = torch.softmax(logits, dim=1)[0]
                confidence, index = probabilities.max(dim=0)

            infer_ms = (time.perf_counter() - start_infer) * 1000
            current_time = time.time()
            fps = 1.0 / max(current_time - prev_time, 1e-6)
            prev_time = current_time

            label = classes[index.item()]
            score = confidence.item() * 100
            text = f"{label.upper()}: {score:.1f}% ({infer_ms:.1f}ms | {fps:.1f} FPS)"

            # Draw prediction badge
            cv2.rectangle(frame, (15, 15), (600, 65), (0, 0, 0), -1)
            cv2.putText(
                frame, text, (25, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (0, 255, 120), 2, cv2.LINE_AA
            )

            cv2.imshow("ResNet-50 Live Camera - Classification", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("s"):
                snapshot = output_dir / "webcam_resnet50.jpg"
                cv2.imwrite(str(snapshot), frame)
                print(f"Saved snapshot: {snapshot.relative_to(ROOT)}")

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

