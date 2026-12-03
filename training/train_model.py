import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

MODEL_FILES = {
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "yolo26n": "yolo26n.pt",
    "yolo26s": "yolo26s.pt",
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
        description="Train Lightweight YOLO Object Detection Models"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["yolo11n", "yolo11s", "yolo26n", "yolo26s"],
        help="Target model architecture variant."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT / "configs" / "data.yaml"),
        help="Path to dataset configuration YAML (default: configs/data.yaml)."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs (default: 30)."
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Batch size (default: 4)."
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size (default: 640)."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on: 'auto' (default), 'mps', 'cuda', '0', or 'cpu'."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader worker count (default: 0)."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_name = args.model
    device = get_default_device() if args.device == "auto" else args.device

    # Ensure dataset file exists (check configs/data.yaml and dataset/data.yaml fallback)
    data_path = Path(args.data)
    if not data_path.is_file():
        fallback = ROOT / "dataset" / "data.yaml"
        if fallback.is_file():
            data_path = fallback
        else:
            raise FileNotFoundError(f"Dataset config not found at '{args.data}' or '{fallback}'")

    run_name = f"{model_name}_{args.imgsz}"
    project_runs = ROOT / "training" / "runs"

    print("=" * 60)
    print("LIGHTWEIGHT YOLO TRAINING PIPELINE")
    print("=" * 60)
    print(f"Model        : {model_name}")
    print(f"Dataset      : {data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path}")
    print(f"Image size   : {args.imgsz}")
    print(f"Epochs       : {args.epochs}")
    print(f"Batch size   : {args.batch}")
    print(f"Optimizer    : AdamW")
    print(f"Learning rate: 0.001")
    print(f"Device       : {device}")
    print(f"Seed         : 42")
    print(f"Pretrained   : Yes")
    print("=" * 60)

    # Initialize model with pretrained checkpoint (downloaded automatically by Ultralytics if absent)
    model = YOLO(MODEL_FILES[model_name])

    model.train(
        data=str(data_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        optimizer="AdamW",
        lr0=0.001,
        seed=42,
        device=device,
        workers=args.workers,
        pretrained=True,
        project=str(project_runs),
        name=run_name,
        exist_ok=False,
        verbose=True
    )

    print()
    print("=" * 60)
    print(f"TRAINING COMPLETE: {model_name}")
    print("=" * 60)
    print(f"Results saved in: {project_runs.relative_to(ROOT)}/{run_name}")


if __name__ == "__main__":
    main()
