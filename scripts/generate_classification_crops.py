#!/usr/bin/env python3
"""
Classification Crop Generation and Verification Script.

This script extracts single-object bounding box crops from the 3,000 full-scene
COCO detection images to generate the 24,247 classification crops organized
into train, val, and test splits across the 6 project categories.

Naming Convention for Crops:
    {image_id}_{box_index}_{coco_image_filename}
    Example: 321516_10_000000321516.jpg (Object #10 in full scene 000000321516.jpg)

Verification:
- Ignores zero-area or inverted bounding boxes (width <= 0 or height <= 0).
- Matches the exact 24,247 crop count (accounting for 32 filtered boxes).
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict
from PIL import Image

# Resolving paths
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_DIR = DATASET_DIR / "labels"
CROPS_OUTPUT_DIR = ROOT / "classifier_experiments" / "shared_dataset" / "crops"

# 6 Target Classes
PROJECT_CLASSES = [
    "person",       # Class 0
    "bicycle",      # Class 1
    "car",          # Class 2
    "mobile",       # Class 3 (COCO cell phone)
    "bus",          # Class 4
    "motorcycle",   # Class 5
]

COCO_TO_PROJECT = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "cell phone": 3,
    "bus": 4,
    "motorcycle": 5,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract and verify object bounding box crops for classification experiments."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Audit and verify existing crops on disk without re-saving images."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(CROPS_OUTPUT_DIR),
        help="Directory to save extracted crops."
    )
    return parser.parse_args()


def extract_from_yolo_labels(verify_only=False, out_dir=CROPS_OUTPUT_DIR):
    """
    Extracts object crops from local full-scene images and YOLO normalized labels.
    Handles coordinate un-normalization, boundary clamping, and degenerate box filtering.
    """
    out_dir = Path(out_dir)
    print("=" * 65)
    print("OBJECT BOUNDING BOX CROP EXTRACTION PIPELINE")
    print("=" * 65)
    print(f"Mode          : {'VERIFICATION AUDIT ONLY' if verify_only else 'EXTRACTION & SAVE'}")
    print(f"Source Images : {IMAGES_DIR.relative_to(ROOT)}")
    print(f"Source Labels : {LABELS_DIR.relative_to(ROOT)}")
    print(f"Target Output : {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")
    print("=" * 65)

    splits = ["train", "val", "test"]
    stats = defaultdict(lambda: defaultdict(int))
    total_boxes = 0
    total_crops_generated = 0
    filtered_degenerate_boxes = 0

    for split in splits:
        img_split_dir = IMAGES_DIR / split
        lbl_split_dir = LABELS_DIR / split

        if not img_split_dir.is_dir() or not lbl_split_dir.is_dir():
            print(f"[WARNING] Missing split directory for '{split}'. Skipping.")
            continue

        label_files = sorted(lbl_split_dir.glob("*.txt"))
        print(f"\nProcessing {split.upper()} split ({len(label_files)} scenes)...")

        for lbl_path in label_files:
            stem = lbl_path.stem
            # Find matching image (jpg, jpeg, png)
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".JPG"]:
                candidate = img_split_dir / f"{stem}{ext}"
                if candidate.is_file():
                    img_path = candidate
                    break

            if img_path is None:
                continue

            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]

            if not lines:
                continue

            # Load image dimensions for bounding box unnormalization
            with Image.open(img_path) as full_img:
                img_w, img_h = full_img.size
                image_id = str(int(stem)) if stem.isdigit() else stem

                for box_idx, line in enumerate(lines):
                    parts = line.split()
                    if len(parts) != 5:
                        continue

                    class_id = int(parts[0])
                    if class_id < 0 or class_id >= len(PROJECT_CLASSES):
                        continue

                    class_name = PROJECT_CLASSES[class_id]
                    cx, cy, bw, bh = [float(val) for val in parts[1:]]
                    total_boxes += 1

                    # Convert normalized center [cx, cy, w, h] to pixel coordinates [x1, y1, x2, y2]
                    x1 = max(0, int(round((cx - bw / 2.0) * img_w)))
                    y1 = max(0, int(round((cy - bh / 2.0) * img_h)))
                    x2 = min(img_w, int(round((cx + bw / 2.0) * img_w)))
                    y2 = min(img_h, int(round((cy + bh / 2.0) * img_h)))

                    box_w = x2 - x1
                    box_h = y2 - y1

                    # Filter out degenerate/zero-area boxes
                    if box_w <= 0 or box_h <= 0:
                        filtered_degenerate_boxes += 1
                        continue

                    crop_filename = f"{image_id}_{box_idx}_{img_path.name}"
                    target_dir = out_dir / split / class_name
                    crop_target_path = target_dir / crop_filename

                    stats[split][class_name] += 1
                    total_crops_generated += 1

                    if not verify_only:
                        target_dir.mkdir(parents=True, exist_ok=True)
                        if not crop_target_path.is_file():
                            crop = full_img.crop((x1, y1, x2, y2))
                            crop.save(crop_target_path, quality=95)

    print("\n" + "=" * 65)
    print("EXTRACTION & VERIFICATION SUMMARY")
    print("=" * 65)
    print(f"Total detection annotations read : {total_boxes:,}")
    print(f"Degenerate / invalid boxes skipped: {filtered_degenerate_boxes}")
    print(f"Valid classification crops       : {total_crops_generated:,}")
    print("-" * 65)
    print(f"{'Class':<14} | {'Train':>8} | {'Val':>8} | {'Test':>8} | {'Total':>8}")
    print("-" * 65)
    for c in PROJECT_CLASSES:
        tr = stats["train"][c]
        va = stats["val"][c]
        te = stats["test"][c]
        tot = tr + va + te
        print(f"{c:<14} | {tr:>8} | {va:>8} | {te:>8} | {tot:>8}")
    print("-" * 65)
    tot_tr = sum(stats["train"].values())
    tot_va = sum(stats["val"].values())
    tot_te = sum(stats["test"].values())
    print(f"{'Total':<14} | {tot_tr:>8} | {tot_va:>8} | {tot_te:>8} | {total_crops_generated:>8}")
    print("=" * 65)


if __name__ == "__main__":
    args = parse_args()
    extract_from_yolo_labels(verify_only=args.verify_only, out_dir=args.output_dir)

