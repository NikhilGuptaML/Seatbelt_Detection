#!/usr/bin/env python3
"""
Merge multiple YOLO datasets, normalize class names, add dataset prefix to filenames.
"""
import yaml
import shutil
from pathlib import Path
from tqdm import tqdm

from constants import CLASS_MAP, TARGET_NAMES, glob_images


def merge_dataset(src_dir, dst_images, dst_labels, prefix):
    """Copy and rename files from one dataset to merged location."""
    src_images = src_dir / "images"
    src_labels = src_dir / "labels"

    if not src_images.exists():
        # Try alternate structure
        for sub in ["train", "valid", "test"]:
            if (src_dir / sub / "images").exists():
                src_images = src_dir / sub / "images"
                src_labels = src_dir / sub / "labels"
                break

    if not src_images.exists():
        print(f"  No images dir found in {src_dir}")
        return 0

    count = 0
    for img_file in glob_images(src_images):
        label_file = src_labels / f"{img_file.stem}.txt"
        if not label_file.exists():
            continue

        # New names with prefix
        new_stem = f"{prefix}_{img_file.stem}"
        new_img = dst_images / f"{new_stem}{img_file.suffix}"
        new_label = dst_labels / f"{new_stem}.txt"

        shutil.copy2(img_file, new_img)

        # Normalize label classes
        with open(label_file) as f_in, open(new_label, "w") as f_out:
            for line in f_in:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    if class_id in [0, 1]:
                        f_out.write(line)
                    else:
                        # Unknown class - skip
                        pass
        count += 1

    return count

def main():
    raw_dir = Path("data/raw")
    yolo_dir = Path("data/yolo")
    dst_images = yolo_dir / "images"
    dst_labels = yolo_dir / "labels"
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    # Clear existing
    for d in [dst_images, dst_labels]:
        for f in d.glob("*"):
            if f.is_file():
                f.unlink()

    total = 0
    for dataset_dir in sorted(raw_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue
        prefix = dataset_dir.name.replace("roboflow_", "rf")
        print(f"Merging {dataset_dir.name} with prefix '{prefix}'...")
        count = merge_dataset(dataset_dir, dst_images, dst_labels, prefix)
        print(f"  Added {count} images")
        total += count

    print(f"\nTotal merged images: {total}")
    print(f"Output: {dst_images}, {dst_labels}")

if __name__ == "__main__":
    main()