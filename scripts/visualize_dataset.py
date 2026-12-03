import argparse
import os
import random
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "dataset"

CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "mobile",
    "bus",
    "motorcycle",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize Annotated Dataset Samples"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val", "test", "all"],
        help="Dataset split to visualize (default: train)."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=6,
        help="Number of samples to visualize per split (default: 6)."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib interactive window."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "results" / "figures"),
        help="Directory to save generated sample figures."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(42)

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        image_dir = BASE / "images" / split
        label_dir = BASE / "labels" / split

        if not image_dir.is_dir():
            print(f"Skipping {split}: {image_dir} does not exist.")
            continue

        images = sorted([
            f.name for f in image_dir.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        if not images:
            print(f"No images in {split}")
            continue

        sample_count = min(args.samples, len(images))
        samples = random.sample(images, sample_count)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for ax, image_name in zip(axes, samples):
            image_path = image_dir / image_name
            label_path = label_dir / (Path(image_name).stem + ".txt")

            image = cv2.imread(str(image_path))
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]

            if label_path.is_file():
                with label_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) != 5:
                            continue
                        class_id = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:])

                        x1 = int((cx - bw / 2) * width)
                        y1 = int((cy - bh / 2) * height)
                        x2 = int((cx + bw / 2) * width)
                        y2 = int((cy + bh / 2) * height)
                        label = CLASS_NAMES[class_id]

                        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(
                            image, label, (x1, max(20, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2
                        )

            ax.imshow(image)
            ax.set_title(image_name)
            ax.axis("off")

        # Hide any unused subplots
        for i in range(len(samples), len(axes)):
            axes[i].axis("off")

        plt.suptitle(f"COCO Dataset Samples - {split.upper()}", fontsize=16)
        plt.tight_layout()

        output_path = output_dir / f"dataset_samples_{split}.png"
        plt.savefig(str(output_path), dpi=200)
        print(f"Saved visualization: {output_path.relative_to(ROOT) if output_path.is_relative_to(ROOT) else output_path}")

        if args.show:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
