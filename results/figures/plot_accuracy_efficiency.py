import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT / "results" / "tables" / "final_test_results.csv"
OUT_DIR = ROOT / "results" / "figures"


def main():
    parser = argparse.ArgumentParser(description="Plot Accuracy vs GFLOPs Trade-off")
    parser.add_argument("--show", action="store_true", help="Display interactive plot window.")
    args = parser.parse_args()

    models, gflops, map50 = [], [], []
    with CSV_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            models.append(row["Model"])
            gflops.append(float(row["GFLOPs"]))
            map50.append(float(row["mAP50"]))

    plt.figure(figsize=(9, 6))
    plt.scatter(gflops, map50, s=120, color="#1f77b4")

    for model, g, m in zip(models, gflops, map50):
        plt.annotate(
            model,
            (g, m),
            xytext=(8, 8),
            textcoords="offset points",
            fontweight="bold"
        )

    plt.xlabel("Computational Complexity (GFLOPs)", fontsize=11)
    plt.ylabel("mAP@50", fontsize=11)
    plt.title("Accuracy–Computational Cost Trade-off", fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "accuracy_vs_gflops.png"
    pdf_path = OUT_DIR / "accuracy_vs_gflops.pdf"

    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {png_path.relative_to(ROOT)} and {pdf_path.relative_to(ROOT)}")

    if args.show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
