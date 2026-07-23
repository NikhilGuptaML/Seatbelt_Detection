#!/usr/bin/env python3
"""
Verify pipeline integrity: no data leakage, correct splits, class balance.
"""
from pathlib import Path
import json

def verify_splits():
    """Check that train/val/test are disjoint."""
    with open("data/splits.json") as f:
        splits = json.load(f)

    train_set = set(splits["splits"]["train"])
    val_set = set(splits["splits"]["val"])
    test_set = set(splits["splits"]["test"])

    print(f"Train: {len(train_set)}")
    print(f"Val: {len(val_set)}")
    print(f"Test: {len(test_set)}")

    # Check overlaps
    train_val = train_set & val_set
    train_test = train_set & test_set
    val_test = val_set & test_set

    if train_val:
        print(f"ERROR: Train/Val overlap: {len(train_val)} images")
    if train_test:
        print(f"ERROR: Train/Test overlap: {len(train_test)} images")
    if val_test:
        print(f"ERROR: Val/Test overlap: {len(val_test)} images")

    if not (train_val or train_test or val_test):
        print("✓ No data leakage between splits")

    # Check val/test not in augmented
    aug_dir = Path("data/augmented/images/train")
    if aug_dir.exists():
        aug_images = set(p.name for p in aug_dir.glob("*"))
        # Compare using just filenames (splits.json stores relative names)
        val_names = set(Path(f).name for f in splits["splits"]["val"])
        test_names = set(Path(f).name for f in splits["splits"]["test"])
        val_in_aug = val_names & aug_images
        test_in_aug = test_names & aug_images

        if val_in_aug:
            print(f"WARNING: {len(val_in_aug)} val images found in augmented train")
        if test_in_aug:
            print(f"WARNING: {len(test_in_aug)} test images found in augmented train")

        if not (val_in_aug or test_in_aug):
            print("✓ Val/Test not in augmented train set")
    else:
        print("⚠ Augmented directory not found, skipping leakage check")

def verify_classes():
    """Check class distribution in each split."""
    from collections import Counter

    def count_classes(label_dir):
        cnt = Counter()
        for f in label_dir.glob("*.txt"):
            with open(f) as lf:
                for line in lf:
                    cls = int(line.split()[0])
                    cnt[cls] += 1
        return cnt

    for split in ["train", "val", "test"]:
        lbl_dir = Path(f"data/yolo/labels/{split}")
        if lbl_dir.exists():
            cnt = count_classes(lbl_dir)
            total = sum(cnt.values())
            print(f"\n{split} class distribution:")
            for cls in [0, 1]:
                name = "seatbelt" if cls == 0 else "no_seatbelt"
                print(f"  {name}: {cnt[cls]} ({cnt[cls]/total*100:.1f}%)")

def main():
    print("=== Pipeline Verification ===\n")
    verify_splits()
    verify_classes()
    print("\n=== Done ===")

if __name__ == "__main__":
    main()