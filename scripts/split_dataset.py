#!/usr/bin/env python3
"""
Create fixed stratified train/val/test split (80/10/10).
Saves split indices to data/splits.json for reproducibility.
"""
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

SEED = 42
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}

def get_image_class(label_path):
    """Get primary class from label file (first box)."""
    try:
        with open(label_path) as f:
            line = f.readline().strip()
            if line:
                return int(line.split()[0])
    except:
        pass
    return 0  # default

def main():
    random.seed(SEED)

    images_dir = Path("data/yolo/images")
    labels_dir = Path("data/yolo/labels")

    # Gather all images with their primary class
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpeg"))
    print(f"Found {len(image_files)} images")

    # Group by class for stratification
    by_class = defaultdict(list)
    for img_file in image_files:
        label_file = labels_dir / f"{img_file.stem}.txt"
        if label_file.exists():
            cls = get_image_class(label_file)
            by_class[cls].append(img_file)
        else:
            by_class[0].append(img_file)  # no label -> assume class 0

    # Stratified split
    splits = {"train": [], "val": [], "test": []}
    for cls, files in by_class.items():
        random.shuffle(files)
        n = len(files)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])

        splits["train"].extend(files[:n_train])
        splits["val"].extend(files[n_train:n_train + n_val])
        splits["test"].extend(files[n_train + n_val:])

    # Save split indices
    split_data = {
        "seed": SEED,
        "ratios": SPLIT_RATIOS,
        "splits": {k: [str(f.relative_to(images_dir)) for f in v] for k, v in splits.items()}
    }
    with open("data/splits.json", "w") as f:
        json.dump(split_data, f, indent=2)

    # Move files to split directories
    for split_name, files in splits.items():
        split_img_dir = images_dir / split_name
        split_lbl_dir = labels_dir / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_file in tqdm(files, desc=f"Moving {split_name}"):
            label_file = labels_dir / f"{img_file.stem}.txt"
            shutil.move(str(img_file), str(split_img_dir / img_file.name))
            if label_file.exists():
                shutil.move(str(label_file), str(split_lbl_dir / label_file.name))

    # Print stats
    for split_name, files in splits.items():
        class_counts = defaultdict(int)
        for img_file in files:
            label_file = labels_dir / split_name / f"{img_file.stem}.txt"
            if label_file.exists():
                cls = get_image_class(label_file)
                class_counts[cls] += 1
        print(f"{split_name}: {len(files)} images, class dist: {dict(class_counts)}")

    print(f"\nSplit saved to data/splits.json")

if __name__ == "__main__":
    main()