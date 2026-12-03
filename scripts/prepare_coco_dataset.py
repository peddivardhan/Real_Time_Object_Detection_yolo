import json
import os
import urllib.request
from collections import defaultdict

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ============================================================
# CONFIGURATION
# ============================================================

ann_dir = ROOT / "classifier_experiments" / "shared_dataset" / "coco_source" / "annotations"
if not ann_dir.exists():
    ann_dir = ROOT / "dataset" / "coco_source" / "annotations"

ANNOTATIONS = str(ann_dir)

TRAIN_JSON = os.path.join(
    ANNOTATIONS, "instances_train2017.json"
)

VAL_JSON = os.path.join(
    ANNOTATIONS, "instances_val2017.json"
)

TRAIN_IDS_FILE = str(ROOT / "dataset" / "train_image_ids.json")
VAL_IDS_FILE = str(ROOT / "dataset" / "val_image_ids.json")
TEST_IDS_FILE = str(ROOT / "dataset" / "test_image_ids.json")

BASE_DIR = str(ROOT / "dataset")

# Final project classes
PROJECT_CLASSES = [
    "person",
    "bicycle",
    "car",
    "mobile",
    "bus",
    "motorcycle",
]

# COCO category names -> project class IDs
COCO_TO_PROJECT = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "cell phone": 3,   # COCO -> mobile
    "bus": 4,
    "motorcycle": 5,
}

# ============================================================
# DIRECTORIES
# ============================================================

for split in ["train", "val", "test"]:
    os.makedirs(
        os.path.join(BASE_DIR, "images", split),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(BASE_DIR, "labels", split),
        exist_ok=True
    )

# ============================================================
# LOAD SELECTED IDS
# ============================================================

with open(TRAIN_IDS_FILE, "r") as f:
    train_ids = set(json.load(f))

with open(VAL_IDS_FILE, "r") as f:
    val_ids = set(json.load(f))

with open(TEST_IDS_FILE, "r") as f:
    test_ids = set(json.load(f))

print("Selected images:")
print("Train:", len(train_ids))
print("Val:", len(val_ids))
print("Test:", len(test_ids))

# ============================================================
# CHECK OVERLAP
# ============================================================

assert not (train_ids & val_ids), "Train/Val overlap!"
assert not (train_ids & test_ids), "Train/Test overlap!"
assert not (val_ids & test_ids), "Val/Test overlap!"

print("Split overlap check: PASSED")

# ============================================================
# PROCESS COCO ANNOTATIONS
# ============================================================

def process_split(json_path, selected_ids, split):
    print()
    print("=" * 60)
    print(f"Processing {split.upper()}")
    print("=" * 60)

    print(f"Loading {json_path}...")

    with open(json_path, "r") as f:
        coco = json.load(f)

    # --------------------------------------------------------
    # Category mapping
    # --------------------------------------------------------

    category_map = {}

    for category in coco["categories"]:
        name = category["name"]

        if name in COCO_TO_PROJECT:
            category_map[category["id"]] = COCO_TO_PROJECT[name]

    # --------------------------------------------------------
    # Image metadata
    # --------------------------------------------------------

    images = {}

    for image in coco["images"]:
        image_id = image["id"]

        if image_id in selected_ids:
            images[image_id] = image

    print("Images selected:", len(images))

    # --------------------------------------------------------
    # Group annotations by image
    # --------------------------------------------------------

    annotations_by_image = defaultdict(list)

    for ann in coco["annotations"]:

        image_id = ann["image_id"]

        if image_id not in selected_ids:
            continue

        category_id = ann["category_id"]

        if category_id not in category_map:
            continue

        # Ignore invalid/zero-area boxes
        x, y, width, height = ann["bbox"]

        if width <= 0 or height <= 0:
            continue

        annotations_by_image[image_id].append(ann)

    # --------------------------------------------------------
    # Download + create YOLO labels
    # --------------------------------------------------------

    total_annotations = 0
    downloaded = 0
    skipped = 0

    for index, (image_id, image_info) in enumerate(
        images.items(), start=1
    ):

        file_name = image_info["file_name"]

        width = image_info["width"]
        height = image_info["height"]

        image_url = (
            "http://images.cocodataset.org/"
            f"train2017/{file_name}"
            if split == "train"
            else
            "http://images.cocodataset.org/"
            f"val2017/{file_name}"
        )

        image_path = os.path.join(
            BASE_DIR,
            "images",
            split,
            file_name
        )

        label_path = os.path.join(
            BASE_DIR,
            "labels",
            split,
            os.path.splitext(file_name)[0] + ".txt"
        )

        # ----------------------------------------------------
        # Download image
        # ----------------------------------------------------

        if not os.path.exists(image_path):

            try:
                urllib.request.urlretrieve(
                    image_url,
                    image_path
                )

                downloaded += 1

            except Exception as e:

                skipped += 1

                print(
                    f"\nDownload failed: {file_name}"
                )
                print(e)

                continue

        # ----------------------------------------------------
        # Create YOLO label
        # ----------------------------------------------------

        yolo_lines = []

        for ann in annotations_by_image[image_id]:

            category_id = ann["category_id"]

            class_id = category_map[category_id]

            x, y, box_width, box_height = ann["bbox"]

            # COCO xywh -> YOLO normalized center xywh
            center_x = x + box_width / 2
            center_y = y + box_height / 2

            center_x /= width
            center_y /= height

            box_width /= width
            box_height /= height

            # Clamp numerical floating point issues
            center_x = min(max(center_x, 0.0), 1.0)
            center_y = min(max(center_y, 0.0), 1.0)
            box_width = min(max(box_width, 0.0), 1.0)
            box_height = min(max(box_height, 0.0), 1.0)

            yolo_lines.append(
                f"{class_id} "
                f"{center_x:.6f} "
                f"{center_y:.6f} "
                f"{box_width:.6f} "
                f"{box_height:.6f}"
            )

            total_annotations += 1

        # Only save labels if there is at least one target object
        if yolo_lines:

            with open(label_path, "w") as f:
                f.write("\n".join(yolo_lines) + "\n")

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if index % 100 == 0 or index == len(images):

            print(
                f"\rProgress: {index}/{len(images)} "
                f"({index / len(images) * 100:.1f}%)",
                end=""
            )

    print()

    print(f"{split.upper()} complete")
    print("Images downloaded:", downloaded)
    print("Download failures:", skipped)
    print("Target annotations:", total_annotations)


# ============================================================
# RUN
# ============================================================

process_split(
    TRAIN_JSON,
    train_ids,
    "train"
)

process_split(
    VAL_JSON,
    val_ids,
    "val"
)

process_split(
    VAL_JSON,
    test_ids,
    "test"
)

# ============================================================
# CREATE data.yaml
# ============================================================

yaml_path = os.path.join(BASE_DIR, "data.yaml")

yaml_content = """# Ultralytics YOLO Dataset Configuration for 6-Class Real-Time Detection
path: dataset

train: images/train
val: images/val
test: images/test

names:
  0: person
  1: bicycle
  2: car
  3: mobile
  4: bus
  5: motorcycle
"""

with open(yaml_path, "w") as f:
    f.write(yaml_content)

print()
print("=" * 60)
print("DATASET PREPARATION COMPLETE")
print("=" * 60)
print()
print("Created:")
print("  dataset/images/train")
print("  dataset/images/val")
print("  dataset/images/test")
print("  dataset/labels/train")
print("  dataset/labels/val")
print("  dataset/labels/test")
print("  dataset/data.yaml")
print()
print("Classes:")
for i, name in enumerate(PROJECT_CLASSES):
    print(f"  {i}: {name}")
