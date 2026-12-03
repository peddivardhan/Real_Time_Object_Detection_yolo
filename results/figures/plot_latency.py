import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT / "results" / "tables" / "final_test_results.csv"
OUT_DIR = ROOT / "results" / "figures"


def main():
    parser = argparse.ArgumentParser(description="Plot Inference Latency Benchmark")
    parser.add_argument("--show", action="store_true", help="Display interactive plot window.")
    args = parser.parse_args()

    models, latencies = [], []
    with CSV_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            models.append(row["Model"])
            latencies.append(float(row["Inference_ms"]))

    plt.figure(figsize=(9, 6))
    bars = plt.bar(models, latencies, color="#2ca02c", width=0.55)

    plt.ylabel("Inference Time (ms / image)", fontsize=11)
    plt.xlabel("Model Variant", fontsize=11)
    plt.title("Inference Latency on Apple M4 Evaluation Setup", fontsize=13)
    plt.ylim(0, max(latencies) + 4)
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, value in zip(bars, latencies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.3,
            f"{value:.1f} ms",
            ha="center",
            fontweight="bold"
        )

    plt.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "inference_latency.png"
    pdf_path = OUT_DIR / "inference_latency.pdf"

    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {png_path.relative_to(ROOT)} and {pdf_path.relative_to(ROOT)}")

    if args.show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()
