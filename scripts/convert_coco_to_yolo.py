#!/usr/bin/env python3
"""
Convert COCO format annotations to YOLO format.
Handles Roboflow exports that may be in COCO format.
"""
import json
import shutil
from pathlib import Path
from tqdm import tqdm

CLASS_MAP = {
    "seatbelt": 0, "Seatbelt": 0, "seat_belt": 0, "seat-belt": 0,
    "wearing_seatbelt": 0, "belt": 0, "wearing seatbelt": 0,
    "no_seatbelt": 1, "no-seatbelt": 1, "without_seatbelt": 1,
    "no_belt": 1, "not wearing seatbelt": 1, "without seatbelt": 1,
}

def convert_coco_to_yolo(coco_json_path, images_dir, output_images_dir, output_labels_dir):
    """Convert single COCO JSON to YOLO txt files."""
    with open(coco_json_path) as f:
        coco = json.load(f)

    # Build category mapping
    cat_id_to_name = {cat["id"]: cat["name"].lower().strip() for cat in coco["categories"]}
    cat_id_to_yolo = {}
    for cat_id, name in cat_id_to_name.items():
        mapped = CLASS_MAP.get(name, None)
        if mapped is not None:
            cat_id_to_yolo[cat_id] = mapped
        else:
            print(f"  WARNING: Unknown class '{name}' (id={cat_id}), skipping")

    # Build image lookup
    images = {img["id"]: img for img in coco["images"]}

    # Process annotations
    for ann in tqdm(coco["annotations"], desc="Converting annotations"):
        img_info = images[ann["image_id"]]
        img_w, img_h = img_info["width"], img_info["height"]

        if ann["category_id"] not in cat_id_to_yolo:
            continue

        class_id = cat_id_to_yolo[ann["category_id"]]
        bbox = ann["bbox"]  # COCO: [x, y, w, h] in pixels

        # Convert to YOLO: [x_center, y_center, w, h] normalized
        x_center = (bbox[0] + bbox[2] / 2) / img_w
        y_center = (bbox[1] + bbox[3] / 2) / img_h
        w = bbox[2] / img_w
        h = bbox[3] / img_h

        # Clamp
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        w = max(0, min(1, w))
        h = max(0, min(1, h))

        # Write label file
        label_path = output_labels_dir / f"{Path(img_info['file_name']).stem}.txt"
        with open(label_path, "a") as f:
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

    # Copy images
    for img in coco["images"]:
        src = images_dir / img["file_name"]
        dst = output_images_dir / img["file_name"]
        if src.exists():
            shutil.copy2(src, dst)

def main():
    raw_dir = Path("data/raw")
    yolo_dir = Path("data/yolo")
    yolo_images = yolo_dir / "images"
    yolo_labels = yolo_dir / "labels"
    yolo_images.mkdir(parents=True, exist_ok=True)
    yolo_labels.mkdir(parents=True, exist_ok=True)

    # Find all COCO JSON files in raw datasets
    for dataset_dir in raw_dir.iterdir():
        if not dataset_dir.is_dir():
            continue

        # Check for COCO format
        coco_files = list(dataset_dir.glob("**/*coco*.json")) + list(dataset_dir.glob("**/*_annotations*.json"))
        if not coco_files:
            continue

        for coco_json in coco_files:
            print(f"Converting {coco_json}...")
            # Find images directory
            images_dir = coco_json.parent
            for sub in ["train", "valid", "test", "images"]:
                if (coco_json.parent / sub).exists():
                    images_dir = coco_json.parent / sub
                    break

            convert_coco_to_yolo(coco_json, images_dir, yolo_images, yolo_labels)

    print(f"\nDone! YOLO data in {yolo_dir}")

if __name__ == "__main__":
    main()