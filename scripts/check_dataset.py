import os
from collections import Counter

BASE = "dataset"

splits = ["train", "val", "test"]

CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "mobile",
    "bus",
    "motorcycle",
]

total_images = 0
total_labels = 0
total_objects = 0

global_class_counts = Counter()

print("=" * 65)
print("DATASET INTEGRITY CHECK")
print("=" * 65)

for split in splits:

    image_dir = os.path.join(BASE, "images", split)
    label_dir = os.path.join(BASE, "labels", split)

    images = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    labels = [
        f for f in os.listdir(label_dir)
        if f.endswith(".txt")
    ]

    image_stems = {
        os.path.splitext(f)[0]
        for f in images
    }

    label_stems = {
        os.path.splitext(f)[0]
        for f in labels
    }

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    class_counts = Counter()

    invalid_lines = 0
    invalid_values = 0
    empty_labels = 0

    for label_file in labels:

        path = os.path.join(label_dir, label_file)

        with open(path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            empty_labels += 1
            continue

        for line in lines:

            parts = line.split()

            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(parts[0])
                values = [float(x) for x in parts[1:]]
            except ValueError:
                invalid_lines += 1
                continue

            if class_id < 0 or class_id >= len(CLASS_NAMES):
                invalid_values += 1
                continue

            if any(x < 0 or x > 1 for x in values):
                invalid_values += 1
                continue

            class_counts[class_id] += 1
            global_class_counts[class_id] += 1

    print()
    print(f"--- {split.upper()} ---")
    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")
    print(f"Missing labels: {len(missing_labels)}")
    print(f"Orphan labels: {len(orphan_labels)}")
    print(f"Empty labels: {empty_labels}")
    print(f"Invalid lines: {invalid_lines}")
    print(f"Invalid values: {invalid_values}")

    print("Objects by class:")

    for class_id, name in enumerate(CLASS_NAMES):
        print(
            f"  {class_id}: {name:<12} "
            f"{class_counts[class_id]}"
        )

    total_images += len(images)
    total_labels += len(labels)
    total_objects += sum(class_counts.values())


print()
print("=" * 65)
print("OVERALL")
print("=" * 65)

print(f"Total images: {total_images}")
print(f"Total label files: {total_labels}")
print(f"Total objects: {total_objects}")

print()
print("Overall objects by class:")

for class_id, name in enumerate(CLASS_NAMES):
    print(
        f"  {class_id}: {name:<12} "
        f"{global_class_counts[class_id]}"
    )

print()
print("=" * 65)

if total_images == 3000:
    print("Image count check: PASSED")
else:
    print("Image count check: FAILED")

if total_labels == 3000:
    print("Label count check: PASSED")
else:
    print("Label count check: FAILED")

print("Integrity check complete.")
