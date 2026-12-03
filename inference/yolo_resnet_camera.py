
import argparse
import sys
import time
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classifier_experiments.mobilevit_xxs.model import MobileViT_XXS

YOLO_PATHS = {
    "yolo11n": ROOT / "models/yolo/yolo11n_best.pt",
    "yolo11s": ROOT / "models/yolo/yolo11s_best.pt",
    "yolo26n": ROOT / "models/yolo/yolo26n_best.pt",
    "yolo26s": ROOT / "models/yolo/yolo26s_best.pt",
}

MOBILEVIT_PATH = (
    ROOT / "models/classification/mobilevit_xxs/best_mobilevit_xxs.pt"
)

# --------------------------------------------------
# DETECTION THRESHOLDS
# --------------------------------------------------

THRESHOLDS = {
    "person": 0.55,
    "bicycle": 0.30,
    "car": 0.30,
    "mobile": 0.50,
    "bus": 0.30,
    "motorcycle": 0.22,
}

IMAGE_SIZE = 224

TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# --------------------------------------------------
# DEVICE SELECTION
# --------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return "cuda"

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps"

    return "cpu"


# --------------------------------------------------
# LOAD MOBILEVIT CLASSIFIER
# --------------------------------------------------

def load_mobilevit(device):

    if not MOBILEVIT_PATH.is_file():
        raise FileNotFoundError(
            f"MobileViT checkpoint not found: {MOBILEVIT_PATH}"
        )

    print("Loading MobileViT-XXS checkpoint...")

    checkpoint = torch.load(
        MOBILEVIT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(
            "Invalid MobileViT checkpoint: "
            "model_state_dict is missing."
        )

    classes = checkpoint.get("classes")

    if not classes:
        raise RuntimeError(
            "Class names are missing from the checkpoint."
        )

    print("Classification classes:", classes)

    classifier = MobileViT_XXS(
        num_classes=len(classes)
    )

    classifier.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    classifier.to(device)
    classifier.eval()

    print("MobileViT-XXS loaded successfully!")
    print("Checkpoint epoch:", checkpoint.get("epoch", "Unknown"))
    print("Validation F1:", checkpoint.get("val_macro_f1", "Unknown"))

    return classifier, classes


# --------------------------------------------------
# MAIN INFERENCE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="YOLO + MobileViT Real-Time Webcam Inference"
    )

    parser.add_argument(
        "--model",
        choices=YOLO_PATHS.keys(),
        default="yolo26n",
    )

    parser.add_argument("--device", default="auto")
    parser.add_argument("--source", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--max-objects", type=int, default=5)

    args = parser.parse_args()

    device = (
        get_device()
        if args.device == "auto"
        else args.device
    )

    yolo_path = YOLO_PATHS[args.model]

    if not yolo_path.is_file():
        raise FileNotFoundError(
            f"YOLO checkpoint not found: {yolo_path}"
        )

    # Load YOLO detector
    print("=" * 60)
    print("YOLO + MOBILEVIT REAL-TIME INFERENCE")
    print("=" * 60)

    print("Loading YOLO:", args.model)

    detector = YOLO(str(yolo_path))

    # Load MobileViT classifier
    classifier, classes = load_mobilevit(device)

    print("Device:", device)
    print("Image Size:", args.imgsz)
    print("Classification Size:", IMAGE_SIZE)

    # --------------------------------------------------
    # CAMERA INITIALIZATION
    # --------------------------------------------------

    source = (
        int(args.source)
        if args.source.isdigit()
        else args.source
    )

    camera = cv2.VideoCapture(source)

    if not camera.isOpened() and isinstance(source, int):
        camera.release()
        camera = cv2.VideoCapture(
            source,
            cv2.CAP_AVFOUNDATION,
        )

    if not camera.isOpened():
        raise RuntimeError(
            "Cannot open camera. Check macOS camera permissions."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("=" * 60)
    print("CAMERA STARTED")
    print("Q : Quit")
    print("S : Save screenshot")
    print("=" * 60)

    previous_time = time.perf_counter()

    # --------------------------------------------------
    # REAL-TIME DETECTION LOOP
    # --------------------------------------------------

    try:

        while True:

            success, frame = camera.read()

            if not success or frame is None:
                print("Could not read camera frame.")
                break

            start = time.perf_counter()

            # YOLO object detection
            results = detector.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=0.30,
                max_det=20,
                device=device,
                verbose=False,
            )

            displayed = frame.copy()
            result = results[0]

            detection_count = 0

            if result.boxes is not None:

                boxes = result.boxes.xyxy.cpu().numpy()

                class_ids = (
                    result.boxes.cls.int().cpu().tolist()
                )

                confidences = (
                    result.boxes.conf.cpu().tolist()
                )

                crops = []
                valid_boxes = []

                # --------------------------------------
                # EXTRACT OBJECT CROPS
                # --------------------------------------

                for coords, class_id, yolo_conf in zip(
                    boxes,
                    class_ids,
                    confidences,
                ):

                    detected_name = detector.names[class_id]

                    if (
                        yolo_conf
                        < THRESHOLDS.get(detected_name, args.conf)
                    ):
                        continue

                    x1, y1, x2, y2 = map(int, coords)

                    x1 = max(0, x1)
                    y1 = max(0, y1)

                    x2 = min(frame.shape[1], x2)
                    y2 = min(frame.shape[0], y2)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    crop = frame[y1:y2, x1:x2]

                    if crop.size == 0:
                        continue

                    if crop.shape[0] < 20 or crop.shape[1] < 20:
                        continue

                    rgb_crop = cv2.cvtColor(
                        crop,
                        cv2.COLOR_BGR2RGB,
                    )

                    pil_image = Image.fromarray(rgb_crop)

                    crops.append(TRANSFORM(pil_image))

                    valid_boxes.append(
                        (
                            x1,
                            y1,
                            x2,
                            y2,
                            detected_name,
                            yolo_conf,
                        )
                    )

                    if len(crops) >= args.max_objects:
                        break

                # --------------------------------------
                # MOBILEVIT BATCH CLASSIFICATION
                # --------------------------------------

                if crops:

                    batch = torch.stack(crops).to(device)

                    with torch.inference_mode():

                        outputs = classifier(batch)

                        probabilities = torch.softmax(
                            outputs,
                            dim=1,
                        )

                        scores, indices = probabilities.max(
                            dim=1
                        )

                    scores = scores.cpu().tolist()
                    indices = indices.cpu().tolist()

                    # ----------------------------------
                    # DRAW PREDICTIONS
                    # ----------------------------------

                    for box, score, index in zip(
                        valid_boxes,
                        scores,
                        indices,
                    ):

                        (
                            x1,
                            y1,
                            x2,
                            y2,
                            detected_name,
                            yolo_conf,
                        ) = box

                        mobilevit_name = classes[index]

                        mobilevit_conf = score * 100

                        label = (
                            f"YOLO: {detected_name} "
                            f"{yolo_conf:.0%} | "
                            f"MobileViT: {mobilevit_name} "
                            f"{mobilevit_conf:.0f}%"
                        )

                        cv2.rectangle(
                            displayed,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2,
                        )

                        text_y = max(22, y1 - 8)

                        cv2.putText(
                            displayed,
                            label,
                            (x1, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )

                        detection_count += 1

            # ------------------------------------------
            # FPS AND PERFORMANCE
            # ------------------------------------------

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            now = time.perf_counter()

            fps = 1.0 / max(
                now - previous_time,
                1e-6,
            )

            previous_time = now

            status = (
                f"{args.model} + MobileViT-XXS | "
                f"FPS: {fps:.1f} | "
                f"Processing: {elapsed_ms:.0f} ms | "
                f"Objects: {detection_count}"
            )

            cv2.putText(
                displayed,
                status,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            # Display webcam
            cv2.imshow(
                "YOLO + MobileViT-XXS Camera",
                displayed,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("s"):

                output = ROOT / "results/real_world"

                output.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                filename = (
                    output / "yolo_mobilevit_camera.jpg"
                )

                cv2.imwrite(
                    str(filename),
                    displayed,
                )

                print("Saved screenshot:", filename)

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("Camera released.")
        print("Inference stopped.")


if __name__ == "__main__":
    main()
