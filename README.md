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