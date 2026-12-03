import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT / "results" / "tables" / "per_class_ap50.csv"
OUT_DIR = ROOT / "results" / "figures"

MODELS = ["YOLO11n", "YOLO11s", "YOLO26n", "YOLO26s"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def main():
    parser = argparse.ArgumentParser(description="Plot Per-Class AP50 Performance")
    parser.add_argument("--show", action="store_true", help="Display interactive plot window.")
    args = parser.parse_args()

    classes = []
    model_data = {m: [] for m in MODELS}

    with CSV_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            classes.append(row["Class"].capitalize())
            for m in MODELS:
                model_data[m].append(float(row[m]))

    x = range(len(classes))
    width = 0.20

    plt.figure(figsize=(11, 6))
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        positions = [v + (i - 1.5) * width for v in x]
        plt.bar(positions, model_data[model], width=width, label=model, color=color)

    plt.xticks(list(x), classes, fontsize=10)
    plt.ylabel("AP@50", fontsize=11)
    plt.xlabel("Object Class", fontsize=11)
    plt.title("Per-Class Detection Performance on Test Set", fontsize=13)
    plt.ylim(0, 0.85)
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.legend(frameon=True)
    plt.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "per_class_AP50.png"
    pdf_path = OUT_DIR / "per_class_AP50.pdf"

    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {png_path.relative_to(ROOT)} and {pdf_path.relative_to(ROOT)}")

    if args.show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
