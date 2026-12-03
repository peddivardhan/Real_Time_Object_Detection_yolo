import json
import random
from collections import defaultdict

SEED = 42
VAL_TARGET = 300
TEST_TARGET = 300

VAL_MIN = {
    "person": 150,
    "bicycle": 60,
    "car": 120,
    "mobile": 70,
    "bus": 70,
    "motorcycle": 60,
}

TEST_MIN = {
    "person": 150,
    "bicycle": 60,
    "car": 120,
    "mobile": 70,
    "bus": 70,
    "motorcycle": 60,
}

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANN_DIR = ROOT / "classifier_experiments" / "shared_dataset" / "coco_source" / "annotations"
if not ANN_DIR.exists():
    ANN_DIR = ROOT / "dataset" / "coco_source" / "annotations"

COCO_TRAIN_JSON = str(ANN_DIR / "instances_train2017.json")
COCO_VAL_JSON = str(ANN_DIR / "instances_val2017.json")

TRAIN_OUTPUT = str(ROOT / "dataset" / "train_image_ids.json")
VAL_OUTPUT = str(ROOT / "dataset" / "val_image_ids.json")
TEST_OUTPUT = str(ROOT / "dataset" / "test_image_ids.json")

PROJECT_TO_COCO = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "mobile": "cell phone",
    "bus": "bus",
    "motorcycle": "motorcycle",
}

PROJECT_CLASSES = list(PROJECT_TO_COCO.keys())


def load_coco(path):
    print(f"Loading {path}...")
    with open(path, "r") as f:
        return json.load(f)


def build_candidates(coco):
    categories = {
        cat["name"]: cat["id"]
        for cat in coco["categories"]
    }

    target_cat_ids = {
        project_name: categories[coco_name]
        for project_name, coco_name in PROJECT_TO_COCO.items()
    }

    image_classes = defaultdict(set)

    for ann in coco["annotations"]:
        for project_name, cat_id in target_cat_ids.items():
            if ann["category_id"] == cat_id:
                image_classes[ann["image_id"]].add(project_name)

    return image_classes


def select_train(image_classes):
    rng = random.Random(SEED)

    selected = set()
    class_counts = defaultdict(int)

    candidates = list(image_classes.items())
    rng.shuffle(candidates)

    # First satisfy rare-class minimums.
    while len(selected) < 2400:
        best_image = None
        best_score = -1

        for image_id, classes in candidates:
            if image_id in selected:
                continue

            score = sum(
                max(0, TRAIN_MIN[c] - class_counts[c])
                for c in classes
            )

            if score > best_score:
                best_score = score
                best_image = image_id

        if best_image is None:
            break

        selected.add(best_image)

        for c in image_classes[best_image]:
            class_counts[c] += 1

        if all(
            class_counts[c] >= TRAIN_MIN[c]
            for c in PROJECT_CLASSES
        ):
            break

    # Fill remaining images.
    remaining = [
        image_id for image_id, _ in candidates
        if image_id not in selected
    ]
    rng.shuffle(remaining)

    for image_id in remaining:
        if len(selected) >= 2400:
            break
        selected.add(image_id)

    return selected, class_counts


def greedy_split(pool, target_size, minimums, seed):
    rng = random.Random(seed)

    selected = set()
    counts = defaultdict(int)

    candidates = list(pool)
    rng.shuffle(candidates)

    while len(selected) < target_size:
        best_image = None
        best_score = -1

        for image_id in candidates:
            if image_id in selected:
                continue

            classes = image_classes_val[image_id]

            score = 0

            for c in classes:
                if counts[c] < minimums[c]:
                    score += minimums[c] - counts[c]

            # Small diversity bonus.
            score += 0.01 * len(classes)

            if score > best_score:
                best_score = score
                best_image = image_id

        if best_image is None:
            break

        selected.add(best_image)

        for c in image_classes_val[best_image]:
            counts[c] += 1

        if all(counts[c] >= minimums[c] for c in PROJECT_CLASSES):
            break

    remaining = [
        image_id for image_id in candidates
        if image_id not in selected
    ]
    rng.shuffle(remaining)

    for image_id in remaining:
        if len(selected) >= target_size:
            break
        selected.add(image_id)

    return selected, counts


def print_counts(name, selected, image_classes):
    counts = defaultdict(int)

    for image_id in selected:
        for c in image_classes[image_id]:
            counts[c] += 1

    print(f"\n{name}:")
    print(f"Total images: {len(selected)}")

    for c in PROJECT_CLASSES:
        print(f"  {c}: {counts[c]}")

    return counts


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

print("Loading COCO annotations...")

train_coco = load_coco(COCO_TRAIN_JSON)
val_coco = load_coco(COCO_VAL_JSON)

print("Building candidate image lists...")

image_classes_train = build_candidates(train_coco)
image_classes_val = build_candidates(val_coco)

print(f"Train candidate images: {len(image_classes_train)}")
print(f"Val candidate images: {len(image_classes_val)}")

# Train minimums
TRAIN_MIN = {
    "person": 1200,
    "bicycle": 500,
    "car": 700,
    "mobile": 500,
    "bus": 500,
    "motorcycle": 500,
}

# ------------------------------------------------------------
# TRAIN
# ------------------------------------------------------------

train_ids, train_counts = select_train(image_classes_train)

# ------------------------------------------------------------
# JOINT VAL + TEST SELECTION
# ------------------------------------------------------------

remaining_val = set(image_classes_val.keys())

print("\nSelecting validation set...")

val_ids, val_counts = greedy_split(
    remaining_val,
    VAL_TARGET,
    VAL_MIN,
    SEED + 1
)

remaining_for_test = remaining_val - val_ids

print("\nSelecting test set...")

test_ids, test_counts = greedy_split(
    remaining_for_test,
    TEST_TARGET,
    TEST_MIN,
    SEED + 2
)

# ------------------------------------------------------------
# SAVE
# ------------------------------------------------------------

with open(TRAIN_OUTPUT, "w") as f:
    json.dump(sorted(train_ids), f, indent=2)

with open(VAL_OUTPUT, "w") as f:
    json.dump(sorted(val_ids), f, indent=2)

with open(TEST_OUTPUT, "w") as f:
    json.dump(sorted(test_ids), f, indent=2)

# ------------------------------------------------------------
# REPORT
# ------------------------------------------------------------

print_counts("TRAIN", train_ids, image_classes_train)
print_counts("VALIDATION", val_ids, image_classes_val)
print_counts("TEST", test_ids, image_classes_val)

print("\nOverlap checks:")
print("Train ∩ Val:", len(train_ids & val_ids))
print("Train ∩ Test:", len(train_ids & test_ids))
print("Val ∩ Test:", len(val_ids & test_ids))

print("\nSaved:")
print(TRAIN_OUTPUT)
print(VAL_OUTPUT)
print(TEST_OUTPUT)