# Seatbelt Detection - YOLO11 Training Pipeline Design

**Date:** 2026-07-23  
**Status:** Approved for Implementation

---

## 1. Project Architecture & Structure

### Directory Structure
```
Seatbelt_Detection/
├── configs/
│   ├── dataset.yaml          # Dataset config for YOLO
│   ├── train.yaml            # Training hyperparameters
│   └── augment.yaml          # Albumentations offline augment config
├── data/
│   ├── raw/                  # Downloaded datasets (gitignored)
│   │   ├── roboflow_1/
│   │   ├── roboflow_2/
│   │   ├── roboflow_3/
│   │   ├── roboflow_4/
│   │   └── roboflow_5/
│   ├── yolo/                 # Converted to YOLO format
│   │   ├── images/{train,val,test}/
│   │   └── labels/{train,val,test}/
│   ├── augmented/            # Offline augmented images
│   │   ├── images/train/
│   │   └── labels/train/
│   └── splits.json           # Fixed train/val/test split indices
├── scripts/
│   ├── download_roboflow.py  # Roboflow API download
│   ├── convert_coco_to_yolo.py
│   ├── merge_datasets.py
│   ├── deduplicate.py        # pHash-based dedup
│   ├── augment_offline.py    # Albumentations pipeline
│   ├── split_dataset.py
│   └── train.py              # YOLO training script
├── models/                   # Trained weights (gitignored)
├── runs/                     # Training logs (gitignored)
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

### Key Design Decisions
- **Single-class binary detection**: Class 0 = `seatbelt`, Class 1 = `no_seatbelt`
- **Fixed train/val/test split (80/10/10)** created BEFORE any augmentation
- **Val/Test sets NEVER augmented** - ensures unbiased evaluation
- **Roboflow API key** via environment variable `ROBOFLOW_API_KEY`
- **Primary model**: YOLO11m (medium) - balance of accuracy/speed on 24GB+ GPU
- **YOLO11n/s/l/x** can be trained for comparison

---

## 2. Data Pipeline & Augmentation Strategy

### Phase 1: Roboflow Download (`download_roboflow.py`)
- Uses Roboflow API key from `ROBOFLOW_API_KEY` env var
- Downloads all 5 datasets (~15k images) in YOLO format directly
- Saves to `data/raw/roboflow_{1-5}/`
- Auto-converts COCO → YOLO if needed

### Phase 2: Merge & Label Normalization (`merge_datasets.py`)
**Class Mapping (configurable in `configs/dataset.yaml`):**
| Source Class Names | Target Class |
|---|---|
| `seatbelt`, `Seatbelt`, `seat_belt`, `seat-belt`, `wearing_seatbelt`, `belt` | 0 (seatbelt) |
| `no_seatbelt`, `no-seatbelt`, `without_seatbelt`, `no_belt` | 1 (no_seatbelt) |
| `person`, `driver`, `passenger` | Ignored (unless multi-task later) |

- Merges all datasets into `data/yolo/images/{train,val}/` and `labels/`
- Preserves original filenames with dataset prefix to avoid collisions

### Phase 3: Fixed Train/Val/Test Split (`split_dataset.py`)
- Stratified split by class (80/10/10)
- Saves split indices to `data/splits.json` for reproducibility
- **Val/Test NEVER augmented**

### Phase 4: Deduplication (`deduplicate.py`)
- Uses `imagededup` with perceptual hashing (pHash)
- Threshold: ~0.85 similarity
- Removes: exact duplicates, resized copies, crops, screenshots
- Runs on TRAIN set only (val/test untouched)
- Expected: ~16k → ~11-13k unique images
- Logs removed files to `data/dedup_log.json`

### Phase 5: Offline Augmentation (`augment_offline.py`)
**Albumentations Pipeline** - applies **random combination of 2-3 augmentations** per image:

| Category | Augmentations | Purpose |
|---|---|---|
| **Lighting** (most important) | `RandomBrightnessContrast`, `RandomGamma`, `CLAHE` | Cabin lighting variation |
| **Blur** | `MotionBlur`, `GaussianBlur`, `DefocusBlur` | Vehicle vibration |
| **Camera Quality** | `GaussNoise`, `ISONoise`, `ImageCompression(30-90)`, `Downscale` | Different camera sensors |
| **Viewpoint** | `Rotate(limit=10)`, `ShiftScaleRotate`, `Perspective(scale=0.05)` | Camera mounting variation |
| **Weather/Windshield** | `RandomRain`, `RandomFog`, `RandomSunFlare`, `RandomShadow` | Environmental conditions |
| **Occlusion** | `CoarseDropout(max_holes=8)`, `GridMask` | Seatbelt partially hidden |

- Target: ~4-5 augmented versions per original → ~50-65k train images
- Saves to `data/augmented/images/train/` and `labels/train/`

### Phase 6: Online YOLO Augmentation (in `train.py`)
Ultralytics built-in (enabled by default for YOLO11):
```yaml
mosaic: 1.0
mixup: 0.1
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 10.0
translate: 0.1
scale: 0.5
shear: 2.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5          # Set 0.0 if LHD/RHD matters
copy_paste: 0.1
erasing: 0.4
```

**Principle**: Offline = realistic domain shifts (lighting, weather, camera); Online = geometric diversity every epoch.

---

## 3. Training Configuration

### `configs/train.yaml`
```yaml
model: "yolo11m.pt"
task: "detect"
data: "configs/dataset.yaml"
epochs: 100
patience: 20
batch: 32              # Adjust for 24GB VRAM (try 48-64)
imgsz: 640             # Can try 896/1280 later
optimizer: "auto"      # AdamW for YOLO11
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
```

### `configs/dataset.yaml`
```yaml
path: ../data/yolo
train: images/train
val: images/val
test: images/test
names:
  0: seatbelt
  1: no_seatbelt
nc: 2
```

### Training Script (`scripts/train.py`)
- Loads config from `configs/train.yaml`
- Sets seeds for reproducibility
- Logs to TensorBoard/W&B
- Saves `best.pt` and `last.pt` to `models/`
- Runs validation on test set after training
- Exports ONNX/TorchScript for deployment

---

## 4. Validation & Testing Strategy

| Set | Source | Augmented? | Purpose |
|-----|--------|------------|---------|
| **Train** | Original + 4-5x offline aug + online aug | Yes | Training |
| **Val** | 10% original (stratified) | Never | Hyperparam tuning, early stopping |
| **Test** | 10% original (stratified, held-out) | Never | Final unbiased evaluation |

### Metrics Tracked
- **Primary**: mAP@50, mAP@50:95
- **Per-class**: Precision, Recall, F1-score
- **Confusion matrix**
- **Inference latency** (ms/img) on target hardware
- **Test-time augmentation (TTA)**: Flip + multi-scale for final benchmark

---

## 5. Deliverables & Timeline

| Phase | Scripts | Output | Est. Time |
|-------|---------|--------|-----------|
| 1. Download | `download_roboflow.py` | `data/raw/roboflow_*/` | ~30 min |
| 2. Convert/Merge | `convert_coco_to_yolo.py`, `merge_datasets.py` | `data/yolo/` | ~15 min |
| 3. Split | `split_dataset.py` | `data/splits.json` | ~2 min |
| 4. Deduplicate | `deduplicate.py` | `data/yolo/` (cleaned) | ~10 min |
| 5. Offline Aug | `augment_offline.py` | `data/augmented/` | ~30-60 min |
| 6. Train | `train.py` | `models/best.pt` | ~4-8 hrs |
| 7. Evaluate/Export | `eval_export.py` | ONNX, TensorRT, metrics | ~30 min |

**Total: ~6-10 hours** (mostly GPU training time)

---

## 6. Requirements

```text
# Core
ultralytics>=8.2.0
torch>=2.1.0
torchvision>=0.16.0

# Data processing
albumentations>=1.4.0
opencv-python>=4.8.0
imagededup>=0.2.0
fiftyone>=1.0.0  # Optional, for dataset visualization
roboflow>=1.0.0  # For API download

# Config & logging
pyyaml>=6.0
tensorboard>=2.14.0
wandb>=0.16.0  # Optional

# Utilities
tqdm>=4.66.0
numpy>=1.24.0
Pillow>=10.0.0
```

---

## 7. Success Criteria

- [ ] mAP@50 ≥ 0.90 on held-out test set
- [ ] mAP@50:95 ≥ 0.65
- [ ] Per-class recall ≥ 0.85 for both classes
- [ ] Inference < 20ms/img on target deployment hardware
- [ ] No data leakage (val/test never augmented, no train images in val/test)
- [ ] Reproducible: fixed seeds, saved splits, logged configs

---

## 8. Next Steps

1. Write implementation plan via `writing-plans` skill
2. Create `requirements.txt` and install dependencies
3. Set up Roboflow API key in environment
4. Execute pipeline phases sequentially
5. Iterate on training hyperparameters based on val metrics