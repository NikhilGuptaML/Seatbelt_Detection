# Seatbelt Detection YOLO11 Training Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete data pipeline and training workflow to train YOLO11m for seatbelt detection using 5 Roboflow datasets (~15k images) with offline + online augmentation strategy.

**Architecture:** Modular Python scripts for each pipeline phase (download → convert → merge → split → deduplicate → augment → train → evaluate/export). Ultralytics YOLO11 for training with Albumentations for offline augmentation. Fixed train/val/test split (80/10/10) created before any augmentation to prevent data leakage.

**Tech Stack:** Python 3.10+, ultralytics>=8.2.0, albumentations>=1.4.0, opencv-python, imagededup, roboflow, torch>=2.1.0, pyyaml, tqdm, tensorboard

## Global Constraints

- Single-class binary detection: class 0 = seatbelt, class 1 = no_seatbelt
- Val/Test sets NEVER augmented — created from original images only
- Roboflow API key via `ROBOFLOW_API_KEY` environment variable
- All scripts configurable via YAML configs in `configs/`
- Fixed random seeds for reproducibility
- Git commits after each task
- Target: mAP@50 ≥ 0.90, mAP@50:95 ≥ 0.65 on held-out test set

---

### Task 1: Project Scaffold & Configuration

**Files:**
- Create: `configs/dataset.yaml`
- Create: `configs/train.yaml`
- Create: `configs/augment.yaml`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `README.md`
- Create: `scripts/__init__.py`

**Interfaces:**
- Produces: Config files consumed by all subsequent tasks

```yaml
# configs/dataset.yaml
path: ../data/yolo
train: images/train
val: images/val
test: images/test
names:
  0: seatbelt
  1: no_seatbelt
nc: 2
```

```yaml
# configs/train.yaml
model: "yolo11m.pt"
task: "detect"
data: "configs/dataset.yaml"
epochs: 100
patience: 20
batch: 32
imgsz: 640
optimizer: "auto"
lr0: 0.01
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3
warmup_momentum: 0.8
warmup_bias_lr: 0.1
box: 7.5
cls: 0.5
dfl: 1.5
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 10.0
translate: 0.1
scale: 0.5
shear: 2.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.1
copy_paste: 0.1
erasing: 0.4
project: "runs/train"
name: "seatbelt_yolo11m"
save: true
save_period: 10
plots: true
val: true
seed: 42
deterministic: true
```

```yaml
# configs/augment.yaml
# Albumentations offline augmentation pipeline
# Applies random 2-3 augmentations per image
target_count_per_image: 5
seed: 42

lighting:
  - RandomBrightnessContrast:
      brightness_limit: 0.3
      contrast_limit: 0.3
      p: 0.5
  - RandomGamma:
      gamma_limit: (70, 130)
      p: 0.4
  - CLAHE:
      clip_limit: 4.0
      tile_grid_size: (8, 8)
      p: 0.3

blur:
  - MotionBlur:
      blur_limit: 7
      p: 0.3
  - GaussianBlur:
      blur_limit: 7
      p: 0.3
  - DefocusBlur:
      p: 0.2

camera_quality:
  - GaussNoise:
      var_limit: (10.0, 50.0)
      p: 0.4
  - ISONoise:
      color_shift: (0.01, 0.05)
      intensity: (0.1, 0.5)
      p: 0.3
  - ImageCompression:
      quality_lower: 30
      quality_upper: 90
      p: 0.4
  - Downscale:
      scale_min: 0.5
      scale_max: 0.9
      interpolation: 1
      p: 0.2

viewpoint:
  - Rotate:
      limit: 10
      p: 0.4
  - ShiftScaleRotate:
      shift_limit: 0.0625
      scale_limit: 0.1
      rotate_limit: 10
      p: 0.4
  - Perspective:
      scale: 0.05
      p: 0.2

weather_windshield:
  - RandomRain:
      slant_lower: -10
      slant_upper: 10
      drop_length: 20
      drop_width: 1
      drop_color: (200, 200, 200)
      blur_value: 3
      brightness_coefficient: 0.7
      p: 0.2
  - RandomFog:
      fog_coef_lower: 0.1
      fog_coef_upper: 0.4
      alpha_coef: 0.08
      p: 0.2
  - RandomSunFlare:
      flare_roi: (0, 0, 1, 0.5)
      angle_lower: 0
      angle_upper: 1
      num_flare_circles_lower: 6
      num_flare_circles_upper: 10
      p: 0.15
  - RandomShadow:
      num_shadows_lower: 1
      num_shadows_upper: 2
      shadow_dimension: 5
      p: 0.2

occlusion:
  - CoarseDropout:
      max_holes: 8
      max_height: 32
      max_width: 32
      min_holes: 1
      min_height: 8
      min_width: 8
      fill_value: 0
      p: 0.4
  - GridMask:
      num_grid: 3
      fill_value: 0
      rotate: 15
      mode: 0
      p: 0.2
```

```text
# requirements.txt
ultralytics>=8.2.0
torch>=2.1.0
torchvision>=0.16.0
albumentations>=1.4.0
opencv-python>=4.8.0
imagededup>=0.2.0
roboflow>=1.0.0
pyyaml>=6.0
tensorboard>=2.14.0
tqdm>=4.66.0
numpy>=1.24.0
Pillow>=10.0.0
```

```text
# .gitignore
__pycache__/
*.pyc
.env
data/raw/
data/yolo/
data/augmented/
models/
runs/
*.pt
*.onnx
*.engine
wandb/
.vscode/
.DS_Store
```

```markdown
# README.md
# Seatbelt Detection - YOLO11 Training Pipeline

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set Roboflow API key
export ROBOFLOW_API_KEY="your_key_here"

# 3. Run full pipeline
python scripts/download_roboflow.py
python scripts/merge_datasets.py
python scripts/split_dataset.py
python scripts/deduplicate.py
python scripts/augment_offline.py
python scripts/train.py
python scripts/eval_export.py
```

## Pipeline Stages
1. **Download** - Fetch 5 Roboflow datasets (~15k images)
2. **Merge** - Convert to YOLO, normalize labels, combine
3. **Split** - Fixed 80/10/10 stratified split (saved to splits.json)
4. **Deduplicate** - Remove near-duplicates via pHash
5. **Augment** - Offline Albumentations (5x per image)
6. **Train** - YOLO11m with online augmentation
7. **Export** - ONNX, TensorRT, metrics report
```

```python
# scripts/__init__.py
# Empty init for package
```

- [ ] **Step 1.1: Create configs/dataset.yaml**
```bash
mkdir -p configs
cat > configs/dataset.yaml << 'EOF'
path: ../data/yolo
train: images/train
val: images/val
test: images/test
names:
  0: seatbelt
  1: no_seatbelt
nc: 2
EOF
```

- [ ] **Step 1.2: Create configs/train.yaml**
```bash
cat > configs/train.yaml << 'EOF'
model: "yolo11m.pt"
task: "detect"
data: "configs/dataset.yaml"
epochs: 100
patience: 20
batch: 32
imgsz: 640
optimizer: "auto"
lr0: 0.01
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3
warmup_momentum: 0.8
warmup_bias_lr: 0.1
box: 7.5
cls: 0.5
dfl: 1.5
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 10.0
translate: 0.1
scale: 0.5
shear: 2.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.1
copy_paste: 0.1
erasing: 0.4
project: "runs/train"
name: "seatbelt_yolo11m"
save: true
save_period: 10
plots: true
val: true
seed: 42
deterministic: true
EOF
```

- [ ] **Step 1.3: Create configs/augment.yaml**
```bash
cat > configs/augment.yaml << 'EOF'
target_count_per_image: 5
seed: 42

lightning:
  - RandomBrightnessContrast:
      brightness_limit: 0.3
      contrast_limit: 0.3
      p: 0.5
  - RandomGamma:
      gamma_limit: [70, 130]
      p: 0.4
  - CLAHE:
      clip_limit: 4.0
      tile_grid_size: [8, 8]
      p: 0.3

blur:
  - MotionBlur:
      blur_limit: 7
      p: 0.3
  - GaussianBlur:
      blur_limit: 7
      p: 0.3
  - DefocusBlur:
      p: 0.2

camera_quality:
  - GaussNoise:
      var_limit: [10.0, 50.0]
      p: 0.4
  - ISONoise:
      color_shift: [0.01, 0.05]
      intensity: [0.1, 0.5]
      p: 0.3
  - ImageCompression:
      quality_lower: 30
      quality_upper: 90
      p: 0.4
  - Downscale:
      scale_min: 0.5
      scale_max: 0.9
      interpolation: 1
      p: 0.2

viewpoint:
  - Rotate:
      limit: 10
      p: 0.4
  - ShiftScaleRotate:
      shift_limit: 0.0625
      scale_limit: 0.1
      rotate_limit: 10
      p: 0.4
  - Perspective:
      scale: 0.05
      p: 0.2

weather_windshield:
  - RandomRain:
      slant_lower: -10
      slant_upper: 10
      drop_length: 20
      drop_width: 1
      drop_color: [200, 200, 200]
      blur_value: 3
      brightness_coefficient: 0.7
      p: 0.2
  - RandomFog:
      fog_coef_lower: 0.1
      fog_coef_upper: 0.4
      alpha_coef: 0.08
      p: 0.2
  - RandomSunFlare:
      flare_roi: [0, 0, 1, 0.5]
      angle_lower: 0
      angle_upper: 1
      num_flare_circles_lower: 6
      num_flare_circles_upper: 10
      p: 0.15
  - RandomShadow:
      num_shadows_lower: 1
      num_shadows_upper: 2
      shadow_dimension: 5
      p: 0.2

occlusion:
  - CoarseDropout:
      max_holes: 8
      max_height: 32
      max_width: 32
      min_holes: 1
      min_height: 8
      min_width: 8
      fill_value: 0
      p: 0.4
  - GridMask:
      num_grid: 3
      fill_value: 0
      rotate: 15
      mode: 0
      p: 0.2
EOF
```

- [ ] **Step 1.4: Create requirements.txt**
```bash
cat > requirements.txt << 'EOF'
ultralytics>=8.2.0
torch>=2.1.0
torchvision>=0.16.0
albumentations>=1.4.0
opencv-python>=4.8.0
imagededup>=0.2.0
roboflow>=1.0.0
pyyaml>=6.0
tensorboard>=2.14.0
tqdm>=4.66.0
numpy>=1.24.0
Pillow>=10.0.0
EOF
```

- [ ] **Step 1.5: Create .gitignore**
```bash
cat > .gitignore << 'EOF'
__pycache__/
*.pyc
.env
data/raw/
data/yolo/
data/augmented/
models/
runs/
*.pt
*.onnx
*.engine
wandb/
.vscode/
.DS_Store
EOF
```

- [ ] **Step 1.6: Create README.md**
```bash
cat > README.md << 'EOF'
# Seatbelt Detection - YOLO11 Training Pipeline

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set Roboflow API key
export ROBOFLOW_API_KEY="your_key_here"

# 3. Run full pipeline
python scripts/download_roboflow.py
python scripts/merge_datasets.py
python scripts/split_dataset.py
python scripts/deduplicate.py
python scripts/augment_offline.py
python scripts/train.py
python scripts/eval_export.py
```

## Pipeline Stages
1. **Download** - Fetch 5 Roboflow datasets (~15k images)
2. **Merge** - Convert to YOLO, normalize labels, combine
3. **Split** - Fixed 80/10/10 stratified split (saved to splits.json)
4. **Deduplicate** - Remove near-duplicates via pHash
5. **Augment** - Offline Albumentations (5x per image)
6. **Train** - YOLO11m with online augmentation
7. **Export** - ONNX, TensorRT, metrics report
EOF
```

- [ ] **Step 1.7: Create scripts/__init__.py**
```bash
mkdir -p scripts
touch scripts/__init__.py
```

- [ ] **Step 1.8: Commit scaffold**
```bash
git init
git add configs/ requirements.txt .gitignore README.md scripts/__init__.py
git commit -m "chore: scaffold project structure and configs"
```

---

### Task 2: Roboflow Download Script

**Files:**
- Create: `scripts/download_roboflow.py`

**Interfaces:**
- Consumes: `ROBOFLOW_API_KEY` env var, dataset configs
- Produces: `data/raw/roboflow_{1-5}/` with images + YOLO labels

```python
# scripts/download_roboflow.py
#!/usr/bin/env python3
"""
Download seatbelt datasets from Roboflow.
Requires ROBOFLOW_API_KEY environment variable.
"""
import os
import sys
import yaml
from pathlib import Path
from roboflow import Roboflow

# Dataset configurations - UPDATE THESE with your actual workspace/project/version
DATASETS = [
    {"workspace": "YOUR_WORKSPACE", "project": "seatbelt-dataset-1", "version": 1, "name": "roboflow_1"},
    {"workspace": "YOUR_WORKSPACE", "project": "seatbelt-dataset-2", "version": 1, "name": "roboflow_2"},
    {"workspace": "YOUR_WORKSPACE", "project": "seatbelt-dataset-3", "version": 1, "name": "roboflow_3"},
    {"workspace": "YOUR_WORKSPACE", "project": "seatbelt-dataset-4", "version": 1, "name": "roboflow_4"},
    {"workspace": "YOUR_WORKSPACE", "project": "seatbelt-dataset-5", "version": 1, "name": "roboflow_5"},
]

def download_dataset(rf, config, output_dir):
    """Download a single dataset in YOLO format."""
    print(f"Downloading {config['name']}...")
    project = rf.workspace(config["workspace"]).project(config["project"])
    version = project.version(config["version"])
    dataset = version.download("yolov11", location=str(output_dir / config["name"]))
    print(f"  Saved to {output_dir / config['name']}")
    return dataset

def main():
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("ERROR: ROBOFLOW_API_KEY environment variable not set")
        print("Get your key from https://app.roboflow.com/settings/api")
        sys.exit(1)

    rf = Roboflow(api_key=api_key)
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    for config in DATASETS:
        try:
            download_dataset(rf, config, output_dir)
        except Exception as e:
            print(f"  ERROR downloading {config['name']}: {e}")
            continue

    print("\nAll downloads complete!")
    print(f"Datasets saved to: {output_dir.absolute()}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2.1: Create scripts/download_roboflow.py with the code above**
- [ ] **Step 2.2: Run to verify syntax**
```bash
python scripts/download_roboflow.py --help 2>&1 | head -5
# Expected: shows usage or imports error (no API key set)
```
- [ ] **Step 2.3: Commit**
```bash
git add scripts/download_roboflow.py
git commit -m "feat: add Roboflow download script"
```

---

### Task 3: COCO to YOLO Converter

**Files:**
- Create: `scripts/convert_coco_to_yolo.py`

**Interfaces:**
- Consumes: `data/raw/roboflow_*/` (COCO format)
- Produces: `data/yolo/images/`, `data/yolo/labels/` with normalized YOLO labels

```python
# scripts/convert_coco_to_yolo.py
#!/usr/bin/env python3
"""
Convert COCO format annotations to YOLO format.
Handles Roboflow exports that may be in COCO format.
"""
import json
import os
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
            # Roboflow usually has images in same dir or subdir
            for sub in ["train", "valid", "test", "images"]:
                if (coco_json.parent / sub).exists():
                    images_dir = coco_json.parent / sub
                    break

            convert_coco_to_yolo(coco_json, images_dir, yolo_images, yolo_labels)

    print(f"\nDone! YOLO data in {yolo_dir}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 3.1: Create scripts/convert_coco_to_yolo.py**
- [ ] **Step 3.2: Test syntax**
```bash
python -m py_compile scripts/convert_coco_to_yolo.py
```
- [ ] **Step 3.3: Commit**
```bash
git add scripts/convert_coco_to_yolo.py
git commit -m "feat: add COCO to YOLO converter"
```

---

### Task 4: Dataset Merger & Label Normalizer

**Files:**
- Create: `scripts/merge_datasets.py`

**Interfaces:**
- Consumes: `data/yolo/images/`, `data/yolo/labels/` (from converter or direct YOLO downloads)
- Produces: Consolidated `data/yolo/images/` and `labels/` with normalized class names

```python
# scripts/merge_datasets.py
#!/usr/bin/env python3
"""
Merge multiple YOLO datasets, normalize class names, add dataset prefix to filenames.
"""
import yaml
import shutil
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

# Map source class names to target class IDs
CLASS_MAP = {
    "seatbelt": 0, "Seatbelt": 0, "seat_belt": 0, "seat-belt": 0,
    "wearing_seatbelt": 0, "belt": 0, "wearing seatbelt": 0,
    "no_seatbelt": 1, "no-seatbelt": 1, "without_seatbelt": 1,
    "no_belt": 1, "not wearing seatbelt": 1, "without seatbelt": 1,
}

TARGET_NAMES = {0: "seatbelt", 1: "no_seatbelt"}

def read_classes_yaml(dataset_dir):
    """Read classes.yaml or data.yaml to get class names."""
    for name in ["classes.yaml", "data.yaml", "dataset.yaml"]:
        p = dataset_dir / name
        if p.exists():
            with open(p) as f:
                data = yaml.safe_load(f)
                if "names" in data:
                    if isinstance(data["names"], list):
                        return {i: v for i, v in enumerate(data["names"])}
                    return data["names"]
    return {}

def normalize_labels(labels_dir, class_map):
    """Rewrite label files with normalized class IDs."""
    stats = defaultdict(int)
    for label_file in labels_dir.glob("*.txt"):
        lines = []
        with open(label_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    # Already normalized if 0 or 1
                    if class_id in [0, 1]:
                        lines.append(line)
                        stats[class_id] += 1
                    else:
                        # Try to map from dataset's class names
                        # This is a fallback - ideally we read classes.yaml
                        pass
        if lines:
            with open(label_file, "w") as f:
                f.writelines(lines)
    return stats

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
    for img_file in src_images.glob("*.jpg"):
        # Also check .png, .jpeg
        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            img_file = src_images / f"{img_file.stem}{ext}"
            if img_file.exists():
                break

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
                        # Unknown class - skip or map if we have class names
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
```

- [ ] **Step 4.1: Create scripts/merge_datasets.py**
- [ ] **Step 4.2: Test syntax**
```bash
python -m py_compile scripts/merge_datasets.py
```
- [ ] **Step 4.3: Commit**
```bash
git add scripts/merge_datasets.py
git commit -m "feat: add dataset merger and label normalizer"
```

---

### Task 5: Fixed Train/Val/Test Split

**Files:**
- Create: `scripts/split_dataset.py`

**Interfaces:**
- Consumes: `data/yolo/images/`, `data/yolo/labels/`
- Produces: `data/yolo/images/{train,val,test}/`, `data/yolo/labels/{train,val,test}/`, `data/splits.json`

```python
# scripts/split_dataset.py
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
```

- [ ] **Step 5.1: Create scripts/split_dataset.py**
- [ ] **Step 5.2: Test syntax**
```bash
python -m py_compile scripts/split_dataset.py
```
- [ ] **Step 5.3: Commit**
```bash
git add scripts/split_dataset.py
git commit -m "feat: add stratified train/val/test split"
```

---

### Task 6: Deduplication via pHash

**Files:**
- Create: `scripts/deduplicate.py`

**Interfaces:**
- Consumes: `data/yolo/images/train/`, `data/yolo/labels/train/`
- Produces: Cleaned train set, `data/dedup_log.json` with removed files

```python
# scripts/deduplicate.py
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

    # Build removal list (keep first, remove rest)
    to_remove = set()
    for img, dupes in duplicates.items():
        for dupe in dupes:
            # Keep lexicographically first (deterministic)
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
```

- [ ] **Step 6.1: Create scripts/deduplicate.py**
- [ ] **Step 6.2: Test syntax**
```bash
python -m py_compile scripts/deduplicate.py
```
- [ ] **Step 6.3: Commit**
```bash
git add scripts/deduplicate.py
git commit -m "feat: add pHash-based deduplication"
```

---

### Task 7: Offline Augmentation Pipeline

**Files:**
- Create: `scripts/augment_offline.py`

**Interfaces:**
- Consumes: `data/yolo/images/train/`, `data/yolo/labels/train/`, `configs/augment.yaml`
- Produces: `data/augmented/images/train/`, `data/augmented/labels/train/`

```python
# scripts/augment_offline.py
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
                    # Get the Albumentations class
                    cls = getattr(A, name)
                    # Convert params - handle special cases
                    clean_params = {}
                    for k, v in params.items():
                        if isinstance(v, list):
                            clean_params[k] = tuple(v) if len(v) == 2 else v
                        else:
                            clean_params[k] = v
                    transforms.append((name, cls(**clean_params)))

    return transforms, config.get("target_count_per_image", 5), config.get("seed", 42)

def build_augmentation_pipeline(transforms, seed):
    """Build a pipeline that randomly selects 2-3 transforms."""
    # We'll manually apply random selection in the loop
    return transforms

def apply_augmentation(image, bboxes, transforms, n_augs=2):
    """Apply n_augs random transforms to image and bboxes."""
    # Select random transforms
    selected = random.sample(transforms, min(n_augs, len(transforms)))
    selected = [t[1] for t in selected]

    # Build albumentations compose with bbox params
    aug = Compose(
        selected,
        bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']),
        p=1.0
    )

    class_labels = [int(b[0]) for b in bboxes]
    bbox_data = [b[1:] for b in bboxes]  # xywh normalized

    try:
        result = aug(image=image, bboxes=bbox_data, class_labels=class_labels)
        # Reconstruct bboxes with class labels
        new_bboxes = []
        for cls, bbox in zip(result['class_labels'], result['bboxes']):
            new_bboxes.append([cls] + list(bbox))
        return result['image'], new_bboxes
    except Exception as e:
        # Fallback: return original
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

            # Save
            aug_name = f"{img_file.stem}_aug{i}{img_file.suffix}"
            cv2.imwrite(str(dst_images / aug_name), cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))

            # Save labels
            with open(dst_labels / f"{img_file.stem}_aug{i}.txt", "w") as f:
                for bbox in aug_bboxes:
                    f.write(f"{int(bbox[0])} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f} {bbox[4]:.6f}\n")

    total = len(list(dst_images.glob("*")))
    print(f"\nDone! Total images in augmented train set: {total}")

if __name__ == "__main__":
    import shutil
    main()
```

- [ ] **Step 7.1: Create scripts/augment_offline.py**
- [ ] **Step 7.2: Test syntax**
```bash
python -m py_compile scripts/augment_offline.py
```
- [ ] **Step 7.3: Commit**
```bash
git add scripts/augment_offline.py
git commit -m "feat: add Albumentations offline augmentation pipeline"
```

---

### Task 8: Training Script

**Files:**
- Create: `scripts/train.py`

**Interfaces:**
- Consumes: `configs/train.yaml`, `configs/dataset.yaml`, augmented data
- Produces: `models/best.pt`, `models/last.pt`, training logs in `runs/train/`

```python
# scripts/train.py
#!/usr/bin/env python3
"""
Train YOLO11m on seatbelt detection dataset.
"""
import yaml
import torch
from pathlib import Path
from ultralytics import YOLO

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def main():
    # Set seeds for reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Load configs
    train_cfg = load_config("configs/train.yaml")
    data_cfg = load_config("configs/dataset.yaml")

    # Update data path to use augmented train set
    data_cfg = data_cfg.copy()
    data_cfg["train"] = "../data/augmented/images/train"
    # Val/test remain original
    data_cfg["val"] = "../data/yolo/images/val"
    data_cfg["test"] = "../data/yolo/images/test"

    # Write updated data config for training
    train_data_path = "configs/dataset_train.yaml"
    with open(train_data_path, "w") as f:
        yaml.dump(data_cfg, f)

    print("Starting YOLO11m training...")
    print(f"Train data: {data_cfg['train']}")
    print(f"Val data: {data_cfg['val']}")
    print(f"Test data: {data_cfg['test']}")

    # Initialize model
    model = YOLO(train_cfg["model"])

    # Train
    results = model.train(
        data=train_data_path,
        epochs=train_cfg["epochs"],
        patience=train_cfg["patience"],
        batch=train_cfg["batch"],
        imgsz=train_cfg["imgsz"],
        optimizer=train_cfg["optimizer"],
        lr0=train_cfg["lr0"],
        lrf=train_cfg["lrf"],
        momentum=train_cfg["momentum"],
        weight_decay=train_cfg["weight_decay"],
        warmup_epochs=train_cfg["warmup_epochs"],
        warmup_momentum=train_cfg["warmup_momentum"],
        warmup_bias_lr=train_cfg["warmup_bias_lr"],
        box=train_cfg["box"],
        cls=train_cfg["cls"],
        dfl=train_cfg["dfl"],
        hsv_h=train_cfg["hsv_h"],
        hsv_s=train_cfg["hsv_s"],
        hsv_v=train_cfg["hsv_v"],
        degrees=train_cfg["degrees"],
        translate=train_cfg["translate"],
        scale=train_cfg["scale"],
        shear=train_cfg["shear"],
        perspective=train_cfg["perspective"],
        flipud=train_cfg["flipud"],
        fliplr=train_cfg["fliplr"],
        mosaic=train_cfg["mosaic"],
        mixup=train_cfg["mixup"],
        copy_paste=train_cfg["copy_paste"],
        erasing=train_cfg["erasing"],
        project=train_cfg["project"],
        name=train_cfg["name"],
        save=train_cfg["save"],
        save_period=train_cfg["save_period"],
        plots=train_cfg["plots"],
        val=train_cfg["val"],
        seed=train_cfg["seed"],
        deterministic=train_cfg["deterministic"],
    )

    # Copy best model to models/
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    best_src = Path(train_cfg["project"]) / train_cfg["name"] / "weights" / "best.pt"
    last_src = Path(train_cfg["project"]) / train_cfg["name"] / "weights" / "last.pt"

    if best_src.exists():
        import shutil
        shutil.copy2(best_src, models_dir / "best.pt")
        print(f"Copied best.pt to {models_dir / 'best.pt'}")

    if last_src.exists():
        shutil.copy2(last_src, models_dir / "last.pt")
        print(f"Copied last.pt to {models_dir / 'last.pt'}")

    print("\nTraining complete!")
    print(f"Results saved to {train_cfg['project']}/{train_cfg['name']}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 8.1: Create scripts/train.py**
- [ ] **Step 8.2: Test syntax**
```bash
python -m py_compile scripts/train.py
```
- [ ] **Step 8.3: Commit**
```bash
git add scripts/train.py
git commit -m "feat: add YOLO11 training script"
```

---

### Task 9: Evaluation & Export Script

**Files:**
- Create: `scripts/eval_export.py`

**Interfaces:**
- Consumes: `models/best.pt`, `configs/dataset.yaml`
- Produces: ONNX export, TensorRT engine (optional), metrics JSON, test predictions

```python
# scripts/eval_export.py
#!/usr/bin/env python3
"""
Evaluate best model on test set, export to ONNX/TorchScript, generate metrics.
"""
import json
import yaml
from pathlib import Path
from ultralytics import YOLO

def main():
    model_path = "models/best.pt"
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return

    # Load model
    model = YOLO(model_path)

    # Load dataset config
    with open("configs/dataset.yaml") as f:
        data_cfg = yaml.safe_load(f)

    # Update paths to absolute
    data_cfg = data_cfg.copy()
    data_cfg["val"] = "../data/yolo/images/val"
    data_cfg["test"] = "../data/yolo/images/test"

    test_data_path = "configs/dataset_test.yaml"
    with open(test_data_path, "w") as f:
        yaml.dump(data_cfg, f)

    print("Evaluating on test set...")
    results = model.val(
        data=test_data_path,
        split="test",
        imgsz=640,
        batch=32,
        plots=True,
        save_json=True,
        project="runs/eval",
        name="test_eval",
    )

    # Extract metrics
    metrics = {
        "mAP50": float(results.box.map50),
        "mAP50-95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "f1": float(results.box.map50 * 2 * results.box.mr / (results.box.mp + results.box.mr)) if (results.box.mp + results.box.mr) > 0 else 0,
    }

    # Per-class metrics
    for i, name in enumerate(["seatbelt", "no_seatbelt"]):
        metrics[f"{name}_precision"] = float(results.box.ap_class_index[i]) if i < len(results.box.ap_class_index) else 0
        metrics[f"{name}_recall"] = float(results.box.ap[i]) if i < len(results.box.ap) else 0

    print("\nTest Set Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Save metrics
    with open("models/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Export ONNX
    print("\nExporting to ONNX...")
    onnx_path = model.export(
        format="onnx",
        imgsz=640,
        opset=12,
        simplify=True,
        dynamic=False,
    )
    print(f"ONNX model saved to: {onnx_path}")

    # Export TorchScript
    print("Exporting to TorchScript...")
    ts_path = model.export(format="torchscript", imgsz=640)
    print(f"TorchScript model saved to: {ts_path}")

    # Copy exports to models/
    import shutil
    for ext in [".onnx", ".torchscript"]:
        for src in Path(".").glob(f"*{ext}"):
            dst = Path("models") / src.name
            shutil.copy2(src, dst)
            print(f"Copied {src.name} to models/")

    print("\nEvaluation and export complete!")
    print(f"Metrics saved to models/test_metrics.json")

if __name__ == "__main__":
    main()
```

- [ ] **Step 9.1: Create scripts/eval_export.py**
- [ ] **Step 9.2: Test syntax**
```bash
python -m py_compile scripts/eval_export.py
```
- [ ] **Step 9.3: Commit**
```bash
git add scripts/eval_export.py
git commit -m "feat: add evaluation and export script"
```

---

### Task 10: Utility - Verify Pipeline

**Files:**
- Create: `scripts/verify_pipeline.py`

**Interfaces:**
- Consumes: All data directories
- Produces: Console report verifying no data leakage, correct splits

```python
# scripts/verify_pipeline.py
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
    aug_images = set(p.name for p in Path("data/augmented/images/train").glob("*"))
    val_in_aug = val_set & aug_images
    test_in_aug = test_set & aug_images

    if val_in_aug:
        print(f"WARNING: {len(val_in_aug)} val images found in augmented train")
    if test_in_aug:
        print(f"WARNING: {len(test_in_aug)} test images found in augmented train")

    if not (val_in_aug or test_in_aug):
        print("✓ Val/Test not in augmented train set")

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
```

- [ ] **Step 10.1: Create scripts/verify_pipeline.py**
- [ ] **Step 10.2: Test syntax**
```bash
python -m py_compile scripts/verify_pipeline.py
```
- [ ] **Step 10.3: Commit**
```bash
git add scripts/verify_pipeline.py
git commit -m "feat: add pipeline verification script"
```

---

### Task 11: Install Dependencies & Dry Run

**Files:** None (environment setup)

**Interfaces:** Verifies all scripts run without errors

```bash
# Run these commands to set up environment and verify
```

- [ ] **Step 11.1: Install dependencies**
```bash
pip install -r requirements.txt
```

- [ ] **Step 11.2: Verify all scripts compile**
```bash
python -m py_compile scripts/*.py
echo "All scripts compile OK"
```

- [ ] **Step 11.3: Run pipeline verification (dry run - no data yet)**
```bash
python scripts/verify_pipeline.py
# Expected: reports missing directories
```

- [ ] **Step 11.4: Commit requirements lock**
```bash
pip freeze > requirements.lock
git add requirements.lock
git commit -m "chore: add requirements lock file"
```

---

## Spec Coverage Check

| Spec Section | Tasks |
|--------------|-------|
| Project Scaffold | Task 1 |
| Download Roboflow | Task 2 |
| COCO → YOLO Convert | Task 3 |
| Merge & Normalize Labels | Task 4 |
| Fixed Split (80/10/10) | Task 5 |
| Deduplication (pHash) | Task 6 |
| Offline Augmentation (Albumentations) | Task 7 |
| Training (YOLO11m) | Task 8 |
| Evaluation & Export | Task 9 |
| Pipeline Verification | Task 10 |
| Dependencies & Dry Run | Task 11 |

All spec requirements covered. No gaps.

---

## Type Consistency Check

- All scripts use `Path` from `pathlib`
- Config loading via `yaml.safe_load` consistently
- Class IDs: 0 = seatbelt, 1 = no_seatbelt (consistent across all tasks)
- YOLO label format: `class_id x_center y_center width height` (normalized)
- Split ratios: 0.8/0.1/0.1 with seed 42
- Albumentations bbox format: 'yolo' with label_fields=['class_labels']

---

## Execution Handoff

**Plan complete and saved to:** `docs/superpowers/plans/2026-07-23-seatbelt-detection-implementation.md`

**Two execution options:**

1. **Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration
   - REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development`

2. **Inline Execution** - Execute tasks in this session using `executing-plans`, batch execution with checkpoints
   - REQUIRED SUB-SKILL: Use `superpowers:executing-plans`

**Which approach would you like?**