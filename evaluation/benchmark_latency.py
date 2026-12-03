import csv
import platform
import statistics
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "YOLO11n": ROOT / "models/yolo/yolo11n_best.pt",
    "YOLO11s": ROOT / "models/yolo/yolo11s_best.pt",
    "YOLO26n": ROOT / "models/yolo/yolo26n_best.pt",
    "YOLO26s": ROOT / "models/yolo/yolo26s_best.pt",
}

IMAGE = ROOT / "dataset/images/test"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OUTPUT = ROOT / "evaluation_results/recheck_2026_11_09/latency_benchmark.csv"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
IMAGE_SIZE = 640
WARMUP_RUNS = 20
TIMED_RUNS = 100


def synchronize():
    if DEVICE == "mps":
        torch.mps.synchronize()


def main():
    if not IMAGE.is_dir():
        raise FileNotFoundError(
            f"Test image directory not found: {IMAGE}\n"
            "Check dataset/data.yaml for the actual test image path."
        )

    images = sorted(
        p for p in IMAGE.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        raise RuntimeError(f"No images found under {IMAGE}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    print(f"Platform: {platform.platform()}")
    print(f"Device: {DEVICE}")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Warm-up runs: {WARMUP_RUNS}")
    print(f"Timed runs: {TIMED_RUNS}")
    print(f"Test images available: {len(images)}")
    print("Timing model prediction calls; preprocessing/postprocessing are included.")
    print("Camera capture and display are excluded.")

    for name, checkpoint in MODELS.items():
        if not checkpoint.is_file():
            print(f"SKIP {name}: checkpoint not found at {checkpoint}")
            continue

        print(f"\nBenchmarking {name}...")
        model = YOLO(str(checkpoint))
        sample = str(images[0])

        for _ in range(WARMUP_RUNS):
            model.predict(
                source=sample,
                imgsz=IMAGE_SIZE,
                device=DEVICE,
                verbose=False,
            )
        synchronize()

        timings_ms = []
        for i in range(TIMED_RUNS):
            sample = str(images[i % len(images)])
            synchronize()
            start = time.perf_counter()

            model.predict(
                source=sample,
                imgsz=IMAGE_SIZE,
                device=DEVICE,
                verbose=False,
            )

            synchronize()
            timings_ms.append((time.perf_counter() - start) * 1000)

        mean_ms = statistics.mean(timings_ms)
        median_ms = statistics.median(timings_ms)
        stdev_ms = statistics.stdev(timings_ms)
        fps = 1000 / mean_ms

        row = {
            "model": name,
            "device": DEVICE,
            "image_size": IMAGE_SIZE,
            "warmup_runs": WARMUP_RUNS,
            "timed_runs": TIMED_RUNS,
            "mean_latency_ms": round(mean_ms, 3),
            "median_latency_ms": round(median_ms, 3),
            "std_latency_ms": round(stdev_ms, 3),
            "throughput_fps": round(fps, 3),
        }
        rows.append(row)

        print(
            f"{name}: mean={mean_ms:.3f} ms | "
            f"median={median_ms:.3f} ms | "
            f"SD={stdev_ms:.3f} ms | FPS={fps:.2f}"
        )

        del model

    if rows:
        with OUTPUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        print(f"\nSaved benchmark: {OUTPUT}")


if __name__ == "__main__":
    main()
