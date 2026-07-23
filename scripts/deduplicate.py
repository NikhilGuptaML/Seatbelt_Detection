#!/usr/bin/env python3
"""
Remove near-duplicate images using perceptual hashing (pHash).
Only runs on TRAIN set - val/test are never modified.
"""
import json
import shutil
from pathlib import Path
from imagededup.methods import PHash
from tqdm import tqdm

THRESHOLD = 0.85  # pHash similarity threshold (0-1, higher = more similar)

def main():
    train_images = Path("data/yolo/images/train")
    train_labels = Path("data/yolo/labels/train")

    if not train_images.exists():
        print("Train images not found. Run split_dataset.py first.")
        return

    print(f"Scanning {train_images} for duplicates...")

    # Initialize pHash
    phasher = PHash()

    # Generate hashes for all images
    image_files = list(train_images.glob("*.jpg")) + list(train_images.glob("*.png")) + list(train_images.glob("*.jpeg"))
    print(f"Found {len(image_files)} images")

    # Compute hashes
    encodings = {}
    for img_file in tqdm(image_files, desc="Computing hashes"):
        try:
            encodings[str(img_file)] = phasher.encode_image(str(img_file))
        except Exception as e:
            print(f"  Error hashing {img_file}: {e}")

    # Find duplicates
    duplicates = phasher.find_duplicates(encodings=encodings, threshold=THRESHOLD)

    # Build removal list (keep lexicographically first, remove rest)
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
    for img_path in to_remove:
        img_file = Path(img_path)
        label_file = train_labels / f"{img_file.stem}.txt"

        removed.append({
            "image": str(img_file.relative_to(train_images)),
            "label": str(label_file.relative_to(train_labels)) if label_file.exists() else None
        })

        if img_file.exists():
            img_file.unlink()
        if label_file.exists():
            label_file.unlink()

    # Save log
    log = {
        "threshold": THRESHOLD,
        "total_images": len(image_files),
        "removed_count": len(removed),
        "remaining_count": len(image_files) - len(removed),
        "removed_files": removed
    }
    with open("data/dedup_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"Removed {len(removed)} duplicates")
    print(f"Remaining: {log['remaining_count']} images")
    print(f"Log saved to data/dedup_log.json")

if __name__ == "__main__":
    main()