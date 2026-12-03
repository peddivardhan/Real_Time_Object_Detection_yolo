import json
import random
from collections import defaultdict

SEED = 42
random.seed(SEED)

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANN_DIR = ROOT / "classifier_experiments" / "shared_dataset" / "coco_source" / "annotations"
if not ANN_DIR.exists():
    ANN_DIR = ROOT / "dataset" / "coco_source" / "annotations"

VAL_JSON = str(ANN_DIR / "instances_val2017.json")

VAL_IDS_FILE = str(ROOT / "dataset" / "val_image_ids.json")
TEST_IDS_FILE = str(ROOT / "dataset" / "test_image_ids.json")

TARGET_TEST = {
    "person": 150,
    "bicycle": 60,
    "car": 120,
    "mobile": 70,
    "bus": 70,
    "motorcycle": 60,
}

PROJECT_TO_COCO = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "mobile": "cell phone",
    "bus": "bus",
    "motorcycle": "motorcycle",
}

CLASSES = list(PROJECT_TO_COCO.keys())


# ------------------------------------------------------------
# Load COCO
# ------------------------------------------------------------

print("Loading COCO validation annotations...")

with open(VAL_JSON, "r") as f:
    coco = json.load(f)

category_ids = {
    cat["name"]: cat["id"]
    for cat in coco["categories"]
}

target_category_ids = {
    project: category_ids[coco_name]
    for project, coco_name in PROJECT_TO_COCO.items()
}

image_classes = defaultdict(set)

for ann in coco["annotations"]:
    for project_class, category_id in target_category_ids.items():
        if ann["category_id"] == category_id:
            image_classes[ann["image_id"]].add(project_class)


# ------------------------------------------------------------
# Load current split
# ------------------------------------------------------------

with open(VAL_IDS_FILE, "r") as f:
    val_ids = set(json.load(f))

with open(TEST_IDS_FILE, "r") as f:
    test_ids = set(json.load(f))

print(f"Current validation images: {len(val_ids)}")
print(f"Current test images: {len(test_ids)}")


def counts(ids):
    result = defaultdict(int)

    for image_id in ids:
        for cls in image_classes[image_id]:
            result[cls] += 1

    return result


def print_counts(title, ids):
    c = counts(ids)

    print(f"\n{title}")
    print(f"Total: {len(ids)}")

    for cls in CLASSES:
        print(f"  {cls}: {c[cls]}")


# ------------------------------------------------------------
# Find deficits
# ------------------------------------------------------------

test_counts = counts(test_ids)

print_counts("BEFORE", test_ids)

deficits = {
    cls: max(0, TARGET_TEST[cls] - test_counts[cls])
    for cls in CLASSES
}

print("\nTest deficits:")

for cls, deficit in deficits.items():
    print(f"  {cls}: {deficit}")


# ------------------------------------------------------------
# Candidate swaps
#
# We take an image from validation that contains the missing
# class and swap it with a test image containing the same class.
# This keeps both sets at exactly 300 images.
# ------------------------------------------------------------

for cls in CLASSES:

    while deficits[cls] > 0:

        # Candidates in validation containing this class.
        candidates = [
            image_id
            for image_id in val_ids
            if cls in image_classes[image_id]
        ]

        if not candidates:
            print(f"\nWARNING: No candidate available for {cls}")
            break

        # Prefer candidates containing multiple currently
        # deficient classes.
        def candidate_score(image_id):
            classes = image_classes[image_id]

            return sum(
                deficits[c]
                for c in classes
                if deficits[c] > 0
            )

        candidates.sort(
            key=candidate_score,
            reverse=True
        )

        replacement = candidates[0]

        # Find a test image that can safely be moved to validation.
        test_candidates = list(test_ids)
        random.shuffle(test_candidates)

        chosen_test_image = None

        for test_image in test_candidates:

            # Do not remove an image if doing so would make
            # another class fall below its required minimum.
            test_image_classes = image_classes[test_image]

            safe = True

            for c in test_image_classes:
                if test_counts[c] - 1 < TARGET_TEST[c]:
                    safe = False
                    break

            if safe:
                chosen_test_image = test_image
                break

        if chosen_test_image is None:
            print(
                f"\nCould not find safe swap for {cls}."
            )
            break

        # Perform swap.
        val_ids.remove(replacement)
        test_ids.remove(chosen_test_image)

        val_ids.add(chosen_test_image)
        test_ids.add(replacement)

        # Recalculate.
        test_counts = counts(test_ids)

        deficits = {
            c: max(
                0,
                TARGET_TEST[c] - test_counts[c]
            )
            for c in CLASSES
        }


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

with open(VAL_IDS_FILE, "w") as f:
    json.dump(sorted(val_ids), f, indent=2)

with open(TEST_IDS_FILE, "w") as f:
    json.dump(sorted(test_ids), f, indent=2)


# ------------------------------------------------------------
# Final report
# ------------------------------------------------------------

print_counts("FINAL VALIDATION", val_ids)
print_counts("FINAL TEST", test_ids)

print("\nOverlap:")
print("Validation ∩ Test:", len(val_ids & test_ids))

print("\nTarget verification:")

final_test_counts = counts(test_ids)

all_ok = True

for cls in CLASSES:
    actual = final_test_counts[cls]
    target = TARGET_TEST[cls]

    status = "OK" if actual >= target else "BELOW TARGET"

    if actual < target:
        all_ok = False

    print(
        f"  {cls}: {actual} / {target} -> {status}"
    )

print()

if all_ok:
    print("SUCCESS: Test-set minimums satisfied.")
else:
    print(
        "WARNING: Some test-set minimums are still below target."
    )

print("\nSaved:")
print(VAL_IDS_FILE)
print(TEST_IDS_FILE)
