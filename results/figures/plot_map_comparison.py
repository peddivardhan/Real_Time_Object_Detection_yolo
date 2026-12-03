import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT / "results" / "tables" / "final_test_results.csv"
OUT_DIR = ROOT / "results" / "figures"


def main():
    parser = argparse.ArgumentParser(description="Plot Test-Set Detection Performance Comparison")
    parser.add_argument("--show", action="store_true", help="Display interactive plot window.")
    args = parser.parse_args()

    models, map50, map50_95 = [], [], []
    with CSV_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            models.append(row["Model"])
            map50.append(float(row["mAP50"]))
            map50_95.append(float(row["mAP50-95"]))

    x = range(len(models))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar([i - width / 2 for i in x], map50, width=width, label="mAP@50", color="#1f77b4")
    plt.bar([i + width / 2 for i in x], map50_95, width=width, label="mAP@50–95", color="#aec7e8")

    plt.xticks(list(x), models, fontsize=10)
    plt.ylabel("Mean Average Precision", fontsize=11)
    plt.xlabel("Model Variant", fontsize=11)
    plt.title("Test-Set Detection Performance Comparison", fontsize=13)
    plt.ylim(0, 0.75)
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.legend(frameon=True)
    plt.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "mAP_comparison.png"
    pdf_path = OUT_DIR / "mAP_comparison.pdf"

    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {png_path.relative_to(ROOT)} and {pdf_path.relative_to(ROOT)}")

    if args.show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
