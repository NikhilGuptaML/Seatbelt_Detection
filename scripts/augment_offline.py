#!/usr/bin/env python3
"""
Offline augmentation using Albumentations.
Applies random 2-3 augmentations per image from configured categories.
Preserves YOLO label format (normalized xywh).
"""
import yaml
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import albumentations as A
from albumentations.core.composition import Compose
import random
import shutil

def load_augment_config(config_path):
    """Load and parse augment.yaml into Albumentations transforms."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Flatten all categories into list of (name, transform) tuples
    transforms = []
    for category in ["lightning", "blur", "camera_quality", "viewpoint", "weather_windshield", "occlusion"]:
        if category in config:
            for item in config[category]:
                for name, params in item.items():
                    cls = getattr(A, name)
                    clean_params = {}
                    for k, v in params.items():
                        if isinstance(v, list):
                            clean_params[k] = tuple(v) if len(v) == 2 else v
                        else:
                            clean_params[k] = v
                    transforms.append((name, cls(**clean_params)))

    return transforms, config.get("target_count_per_image", 5), config.get("seed", 42)

def apply_augmentation(image, bboxes, transforms, n_augs=2):
    """Apply n_augs random transforms to image and bboxes."""
    selected = random.sample(transforms, min(n_augs, len(transforms)))
    selected = [t[1] for t in selected]

    aug = Compose(
        selected,
        bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']),
        p=1.0
    )

    class_labels = [int(b[0]) for b in bboxes]
    bbox_data = [b[1:] for b in bboxes]  # xywh normalized

    try:
        result = aug(image=image, bboxes=bbox_data, class_labels=class_labels)
        new_bboxes = []
        for cls, bbox in zip(result['class_labels'], result['bboxes']):
            new_bboxes.append([cls] + list(bbox))
        return result['image'], new_bboxes
    except Exception as e:
        return image, bboxes

def main():
    random.seed(42)
    np.random.seed(42)

    config_path = "configs/augment.yaml"
    transforms, target_per_image, seed = load_augment_config(config_path)

    src_images = Path("data/yolo/images/train")
    src_labels = Path("data/yolo/labels/train")
    dst_images = Path("data/augmented/images/train")
    dst_labels = Path("data/augmented/labels/train")

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    image_files = list(src_images.glob("*.jpg")) + list(src_images.glob("*.png")) + list(src_images.glob("*.jpeg"))
    print(f"Augmenting {len(image_files)} images x {target_per_image} = {len(image_files) * target_per_image} total")

    # Copy originals first
    for img_file in tqdm(image_files, desc="Copying originals"):
        label_file = src_labels / f"{img_file.stem}.txt"
        shutil.copy2(img_file, dst_images / img_file.name)
        if label_file.exists():
            shutil.copy2(label_file, dst_labels / label_file.name)

    # Generate augmented versions
    for img_file in tqdm(image_files, desc="Augmenting"):
        label_file = src_labels / f"{img_file.stem}.txt"

        # Read image
        image = cv2.imread(str(img_file))
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Read labels
        bboxes = []
        if label_file.exists():
            with open(label_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        bboxes.append([float(p) for p in parts])

        # Generate augmented versions
        for i in range(target_per_image):
            aug_image, aug_bboxes = apply_augmentation(image, bboxes, transforms, n_augs=random.randint(2, 3))

            aug_name = f"{img_file.stem}_aug{i}{img_file.suffix}"
            cv2.imwrite(str(dst_images / aug_name), cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))

            with open(dst_labels / f"{img_file.stem}_aug{i}.txt", "w") as f:
                for bbox in aug_bboxes:
                    f.write(f"{int(bbox[0])} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f} {bbox[4]:.6f}\n")

    total = len(list(dst_images.glob("*")))
    print(f"\nDone! Total images in augmented train set: {total}")

if __name__ == "__main__":
    main()