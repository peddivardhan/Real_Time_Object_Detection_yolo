import json
import shutil
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "classifier_experiments" / "shared_dataset" / "coco_source"
SOURCE_IMAGES = SOURCE / "images"
ANNOTATIONS = SOURCE / "annotations"
DATASET = ROOT / "dataset"

SPLITS = {
    "train": "instances_train2017.json",
    "val": "instances_val2017.json",
    "test": "instances_val2017.json",
}

ID_FILES = {
    split: DATASET / f"{split}_image_ids.json"
    for split in SPLITS
}

CLASSES = [
    "person",
    "bicycle",
    "car",
    "mobile",
    "bus",
    "motorcycle",
]

CATEGORY_MAP = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "cell phone": 3,
    "bus": 4,
    "motorcycle": 5,
}


def main():
    print("Preparing YOLO dataset from existing local images.")
    print("Project:", ROOT)

    all_ids = {}
    for split, path in ID_FILES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing split file: {path}")
        all_ids[split] = set(json.loads(path.read_text(encoding="utf-8")))

    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = all_ids[first] & all_ids[second]
        if overlap:
            raise ValueError(f"Split overlap between {first} and {second}: {len(overlap)}")

    for split, annotation_filename in SPLITS.items():
        annotation_path = ANNOTATIONS / annotation_filename
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing annotations: {annotation_path}")

        print(f"\nLoading {split} annotations: {annotation_filename}")
        with annotation_path.open("r", encoding="utf-8") as file:
            coco = json.load(file)

        category_ids = {
            category["id"]: CATEGORY_MAP[category["name"]]
            for category in coco["categories"]
            if category["name"] in CATEGORY_MAP
        }

        metadata = {
            image["id"]: image
            for image in coco["images"]
            if image["id"] in all_ids[split]
        }

        missing_metadata = all_ids[split] - metadata.keys()
        if missing_metadata:
            raise ValueError(
                f"{split}: {len(missing_metadata)} selected IDs missing from annotations."
            )

        annotations_by_image = defaultdict(list)
        for annotation in coco["annotations"]:
            image_id = annotation["image_id"]
            category_id = annotation["category_id"]

            if image_id not in all_ids[split] or category_id not in category_ids:
                continue

            x, y, width, height = annotation["bbox"]
            if width <= 0 or height <= 0:
                continue

            annotations_by_image[image_id].append(annotation)

        source_split = SOURCE_IMAGES / split
        image_output = DATASET / "images" / split
        label_output = DATASET / "labels" / split

        if not source_split.is_dir():
            raise FileNotFoundError(f"Missing local image directory: {source_split}")

        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)

        copied = 0
        missing_images = []
        label_count = 0

        for image_id, image_info in metadata.items():
            filename = image_info["file_name"]
            source_image = source_split / filename
            destination_image = image_output / filename

            if not source_image.is_file():
                missing_images.append(filename)
                continue

            if source_image.resolve() != destination_image.resolve():
                shutil.copy2(source_image, destination_image)
            copied += 1

            image_width = image_info["width"]
            image_height = image_info["height"]
            lines = []

            for annotation in annotations_by_image[image_id]:
                class_id = category_ids[annotation["category_id"]]
                x, y, box_width, box_height = annotation["bbox"]

                center_x = (x + box_width / 2) / image_width
                center_y = (y + box_height / 2) / image_height
                normalized_width = box_width / image_width
                normalized_height = box_height / image_height

                lines.append(
                    f"{class_id} {center_x:.6f} {center_y:.6f} "
                    f"{normalized_width:.6f} {normalized_height:.6f}"
                )

            label_path = label_output / f"{Path(filename).stem}.txt"
            label_path.write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8"
            )
            label_count += len(lines)

        print(f"Images copied: {copied}")
        print(f"Images missing: {len(missing_images)}")
        print(f"Target bounding boxes: {label_count}")

        if missing_images:
            print("First missing filenames:", missing_images[:10])
            raise RuntimeError(f"{split}: local images are incomplete.")

    yaml_content = (
        f"path: {DATASET.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    )

    yaml_path = DATASET / "data.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")

    print("\nDataset configuration written:", yaml_path)
    print("Dataset preparation finished.")
    print("Original source images and annotations were not modified.")


if __name__ == "__main__":
    main()
