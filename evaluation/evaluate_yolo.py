import argparse
import csv
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "yolo11n": ROOT / "models" / "yolo" / "yolo11n_best.pt",
    "yolo11s": ROOT / "models" / "yolo" / "yolo11s_best.pt",
    "yolo26n": ROOT / "models" / "yolo" / "yolo26n_best.pt",
    "yolo26s": ROOT / "models" / "yolo" / "yolo26s_best.pt",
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
        description="Quantitative Evaluation of Trained Lightweight YOLO Models on Test Split"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "yolo11n", "yolo11s", "yolo26n", "yolo26s"],
        help="Target model or 'all' to evaluate all 4 models."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT / "configs" / "data.yaml"),
        help="Path to dataset YAML (default: configs/data.yaml)."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val", "train"],
        help="Dataset split to evaluate on (default: test)."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: 'auto' (default), 'mps', 'cuda', '0', or 'cpu'."
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Validation batch size (default: 16)."
    )
    parser.add_argument(
        "--project",
        type=str,
        default=str(ROOT / "evaluation_results"),
        help="Output directory for validation curves and metrics."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_default_device() if args.device == "auto" else args.device
    data_path = Path(args.data)
    project_dir = Path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.is_file():
        fallback = ROOT / "dataset" / "data.yaml"
        if fallback.is_file():
            data_path = fallback
        else:
            raise FileNotFoundError(f"Dataset config not found at '{args.data}' or '{fallback}'")

    models_to_run = (
        MODELS if args.model == "all"
        else {args.model: MODELS[args.model]}
    )

    print("=" * 65)
    print("LIGHTWEIGHT YOLO QUANTITATIVE EVALUATION")
    print("=" * 65)
    print(f"Dataset Config : {data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path}")
    print(f"Split          : {args.split}")
    print(f"Device         : {device}")
    print(f"Output Project : {project_dir.relative_to(ROOT) if project_dir.is_relative_to(ROOT) else project_dir}")
    print("=" * 65)

    summary = []

    for name, ckpt_path in models_to_run.items():
        if not ckpt_path.is_file():
            fallback = ROOT / "models" / f"{name}_best.pt"
            if fallback.is_file():
                ckpt_path = fallback
            else:
                print(f"Checkpoint not found for {name}: {ckpt_path}")
                continue

        print(f"\nEvaluating {name} on {args.split} set...")
        model = YOLO(str(ckpt_path))

        metrics = model.val(
            data=str(data_path),
            split=args.split,
            imgsz=640,
            batch=args.batch,
            device=device,
            project=str(project_dir),
            name=f"{name}_eval",
            exist_ok=True,
            verbose=True
        )

        row = {
            "model": f"{name}_best.pt",
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
        }
        summary.append(row)
        print(f"Result for {name}: mAP@50={row['mAP50']:.4f}, mAP@50-95={row['mAP50_95']:.4f}")

    if summary:
        out_csv = project_dir / "latest_evaluation_summary.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "precision", "recall", "mAP50", "mAP50_95"])
            writer.writeheader()
            writer.writerows(summary)
        print("\n" + "=" * 65)
        print(f"Evaluation summary saved to: {out_csv.relative_to(ROOT) if out_csv.is_relative_to(ROOT) else out_csv}")
        print("=" * 65)


if __name__ == "__main__":
    main()

