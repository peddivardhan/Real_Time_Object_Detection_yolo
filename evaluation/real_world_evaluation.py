import argparse
import csv
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODELS = {
    "YOLO11n": ROOT / "models" / "yolo" / "yolo11n_best.pt",
    "YOLO11s": ROOT / "models" / "yolo" / "yolo11s_best.pt",
    "YOLO26n": ROOT / "models" / "yolo" / "yolo26n_best.pt",
    "YOLO26s": ROOT / "models" / "yolo" / "yolo26s_best.pt",
}


def get_default_device() -> str:
    """Auto-detect optimal compute backend."""
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Qualitative Real-World Evaluation Across Lightweight YOLO Models"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "YOLO11n", "YOLO11s", "YOLO26n", "YOLO26s", "yolo11n", "yolo11s", "yolo26n", "yolo26s"],
        help="Model to evaluate (default: all)."
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=str(ROOT / "results" / "real_world" / "images"),
        help="Directory containing real-world evaluation images."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "results" / "real_world" / "predictions"),
        help="Directory to save predicted images."
    )
    parser.add_argument(
        "--csv-file",
        type=str,
        default=str(ROOT / "results" / "tables" / "real_world_results.csv"),
        help="Output CSV results file."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: 'auto' (default), 'mps', 'cuda', '0', or 'cpu'."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_default_device() if args.device == "auto" else args.device

    image_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    csv_file = Path(args.csv_file)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    # Determine models to evaluate
    if args.model.lower() == "all":
        models_to_run = DEFAULT_MODELS
    else:
        # Match case-insensitively
        canonical = {k.lower(): k for k in DEFAULT_MODELS}
        chosen_key = canonical[args.model.lower()]
        models_to_run = {chosen_key: DEFAULT_MODELS[chosen_key]}

    image_files = sorted([
        f for f in image_dir.iterdir()
        if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not image_files:
        print(f"No valid images found in {image_dir}")
        return

    rows = []

    print("=" * 65)
    print("LIGHTWEIGHT YOLO QUALITATIVE EVALUATION")
    print("=" * 65)
    print(f"Device        : {device}")
    print(f"Image Dir     : {image_dir.relative_to(ROOT) if image_dir.is_relative_to(ROOT) else image_dir}")
    print(f"Images Found  : {len(image_files)}")
    print(f"Confidence    : {args.conf}")
    print("=" * 65)

    for model_name, model_path in models_to_run.items():
        if not model_path.is_file():
            fallback = ROOT / "models" / f"{model_name.lower()}_best.pt"
            if fallback.is_file():
                model_path = fallback
            else:
                print(f"Skipping {model_name}: checkpoint {model_path} not found.")
                continue

        print(f"\nEvaluating {model_name}...")
        model = YOLO(str(model_path))
        model_output_dir = output_dir / model_name
        model_output_dir.mkdir(parents=True, exist_ok=True)

        for img_path in image_files:
            results = model.predict(
                source=str(img_path),
                imgsz=640,
                conf=args.conf,
                device=device,
                save=True,
                project=str(output_dir),
                name=model_name,
                exist_ok=True,
                verbose=False
            )

            result = results[0]
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = model.names[class_id]
                    detections.append(f"{class_name}:{confidence:.3f}")

            detection_text = "; ".join(detections) if detections else "NO_DETECTION"
            rows.append({
                "Model": model_name,
                "Image": img_path.name,
                "Detections": detection_text
            })
            print(f"  {img_path.name:18s} -> {detection_text}")

    # Write results CSV
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "Image", "Detections"])
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 65)
    print("QUALITATIVE EVALUATION COMPLETE")
    print("=" * 65)
    print(f"Summary table saved: {csv_file.relative_to(ROOT) if csv_file.is_relative_to(ROOT) else csv_file}")
    print(f"Predicted images in: {output_dir.relative_to(ROOT) if output_dir.is_relative_to(ROOT) else output_dir}")


if __name__ == "__main__":
    main()
