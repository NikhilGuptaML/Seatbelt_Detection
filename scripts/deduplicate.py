#!/usr/bin/env python3
"""
Remove near-duplicate images using perceptual hashing (pHash).
Only runs on TRAIN set - val/test are never modified.
"""
import json
from pathlib import Path
from imagededup.methods import PHash
from tqdm import tqdm

from constants import glob_images

MAX_DISTANCE_THRESHOLD = 10  # pHash Hamming distance (0-64, lower = stricter)

def main():
    train_images = Path("data/yolo/images/train")
    train_labels = Path("data/yolo/labels/train")

    if not train_images.exists():
        print("Train images not found. Run split_dataset.py first.")
        return

    print(f"Scanning {train_images} for duplicates...")

    # Initialize pHash
    phasher = PHash()

    # Generate hashes for all images using parallel encoding
    image_files = glob_images(train_images)
    print(f"Found {len(image_files)} images")

    # Use encode_images for parallel processing (much faster than one-by-one)
    encodings = phasher.encode_images(image_dir=str(train_images))
    print(f"Computed {len(encodings)} hashes")

    # Find duplicates using correct API parameter names
    duplicates = phasher.find_duplicates(
        encoding_map=encodings,
        max_distance_threshold=MAX_DISTANCE_THRESHOLD,
    )

    # Build removal list (keep lexicographically first filename, remove rest)
    to_remove = set()
    for img, dupes in duplicates.items():
        for dupe in dupes:
            if img < dupe:
                to_remove.add(dupe)
            else:
                to_remove.add(img)

    print(f"Found {len(to_remove)} duplicates to remove")

    # Remove files
    removed = []
    for img_name in to_remove:
        img_file = train_images / img_name
        label_file = train_labels / f"{Path(img_name).stem}.txt"

        removed.append({
            "image": img_name,
            "label": label_file.name if label_file.exists() else None
        })

        if img_file.exists():
            img_file.unlink()
        if label_file.exists():
            label_file.unlink()

    # Save log
    remaining_count = len(encodings) - len(removed)
    log = {
        "max_distance_threshold": MAX_DISTANCE_THRESHOLD,
        "total_images": len(encodings),
        "removed_count": len(removed),
        "remaining_count": remaining_count,
        "removed_files": removed
    }
    with open("data/dedup_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"Removed {len(removed)} duplicates")
    print(f"Remaining: {remaining_count} images")
    print(f"Log saved to data/dedup_log.json")

if __name__ == "__main__":
    main()