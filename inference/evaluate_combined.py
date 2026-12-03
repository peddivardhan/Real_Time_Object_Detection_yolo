import argparse
import csv
import time
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

YOLO_PATHS = {
    "yolo11n": ROOT / "models/yolo/yolo11n_best.pt",
    "yolo11s": ROOT / "models/yolo/yolo11s_best.pt",
    "yolo26n": ROOT / "models/yolo/yolo26n_best.pt",
    "yolo26s": ROOT / "models/yolo/yolo26s_best.pt",
}

CLASSES = ["bicycle", "bus", "car", "mobile", "motorcycle", "person"]
RESNET_PATH = ROOT / "models/classification/resnet50/best_resnet50.pt"

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo26n", choices=YOLO_PATHS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()

    if args.device == "auto":
        device = (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = args.device

    yolo_path = YOLO_PATHS[args.model]
    if not yolo_path.exists() or not RESNET_PATH.exists():
        raise FileNotFoundError("Check that both model checkpoint files exist.")

    detector = YOLO(str(yolo_path))

    classifier = models.resnet50(weights=None)
    classifier.fc = torch.nn.Linear(classifier.fc.in_features, len(CLASSES))
    checkpoint = torch.load(RESNET_PATH, map_location="cpu", weights_only=False)

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    classifier.load_state_dict(checkpoint)
    classifier.to(device).eval()

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam. Check macOS camera permissions.")

    output_dir = ROOT / "results" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"combined_{args.model}.csv"

    frame_times = []
    object_total = 0
    agreement_total = 0
    disagreement_total = 0
    start_time = time.perf_counter()
    previous_time = start_time

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "elapsed_seconds", "frame_number", "frame_latency_ms",
            "instant_fps", "yolo_class", "yolo_confidence",
            "resnet_class", "resnet_confidence", "prediction_agreement",
        ])

        frame_number = 0
        print(f"Device: {device} | Model: {args.model}")
        print(f"Evaluation duration: {args.seconds} seconds")
        print("Press Q to stop early.")

        try:
            while time.perf_counter() - start_time < args.seconds:
                ok, frame = camera.read()
                if not ok:
                    break

                frame_number += 1
                frame_start = time.perf_counter()

                result = detector.predict(
                    frame, imgsz=640, conf=0.20, iou=0.30,
                    max_det=20, device=device, verbose=False
                )[0]

                boxes = []
                crops = []

                if result.boxes is not None:
                    coords_list = result.boxes.xyxy.cpu().numpy()
                    ids = result.boxes.cls.int().cpu().tolist()
                    scores = result.boxes.conf.cpu().tolist()

                    for coords, class_id, score in zip(coords_list, ids, scores):
                        yolo_class = detector.names[class_id]
                        x1, y1, x2, y2 = map(int, coords)
                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(frame.shape[1], x2)
                        y2 = min(frame.shape[0], y2)

                        if (
                            yolo_class not in CLASSES or score < 0.20
                            or x2 <= x1 or y2 <= y1
                            or x2 - x1 < 20 or y2 - y1 < 20
                        ):
                            continue

                        crop = frame[y1:y2, x1:x2]
                        crops.append(TRANSFORM(
                            Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                        ))
                        boxes.append((yolo_class, score))

                predictions = []
                if crops:
                    batch = torch.stack(crops).to(device)
                    with torch.inference_mode():
                        probs = torch.softmax(classifier(batch), dim=1)
                        scores, ids = probs.max(dim=1)

                    predictions = [
                        (CLASSES[i], float(s))
                        for i, s in zip(ids.cpu().tolist(), scores.cpu().tolist())
                    ]

                elapsed = time.perf_counter() - frame_start
                frame_times.append(elapsed)
                now = time.perf_counter()
                fps = 1.0 / max(now - previous_time, 1e-9)
                previous_time = now

                for (yolo_class, yolo_score), (resnet_class, resnet_score) in zip(
                    boxes, predictions
                ):
                    agree = yolo_class == resnet_class
                    object_total += 1
                    agreement_total += int(agree)
                    disagreement_total += int(not agree)

                    writer.writerow([
                        round(now - start_time, 3), frame_number,
                        round(elapsed * 1000, 2), round(fps, 2),
                        yolo_class, round(yolo_score, 4),
                        resnet_class, round(resnet_score, 4), agree,
                    ])

                cv2.putText(
                    frame,
                    f"{args.model} + ResNet | FPS {fps:.1f} | "
                    f"Latency {elapsed*1000:.1f} ms | Objects {len(boxes)}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2,
                )
                cv2.imshow("Combined Pipeline Evaluation", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            camera.release()
            cv2.destroyAllWindows()

    if frame_times:
        average_latency = sum(frame_times) / len(frame_times) * 1000
        average_fps = len(frame_times) / sum(frame_times)
        agreement = (
            agreement_total / object_total * 100 if object_total else 0
        )

        print("\n--- EVALUATION SUMMARY ---")
        print("Frames processed:", len(frame_times))
        print(f"Average processing latency: {average_latency:.2f} ms")
        print(f"Average processing throughput: {average_fps:.2f} FPS")
        print("Objects compared:", object_total)
        print(f"Prediction agreement: {agreement:.2f}%")
        print("CSV report:", csv_path)
        print("Note: agreement is not ground-truth accuracy.")
    else:
        print("No frames were processed.")

if __name__ == "__main__":
    main()
