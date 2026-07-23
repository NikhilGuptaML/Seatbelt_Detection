# Seatbelt Detection — Site Implementation Guide

> **Project:** YOLO11m-based Seatbelt Detection System  
> **Model:** 2-class detector (`seatbelt` / `no_seatbelt`)  
> **Input:** 640×640 images  
> **Export Formats:** PyTorch (.pt), ONNX, TorchScript

---

## Table of Contents

1. [Hardware Requirements](#1-hardware-requirements)
2. [Software Setup](#2-software-setup)
3. [Data Preparation](#3-data-preparation)
4. [Training Pipeline](#4-training-pipeline)
5. [Model Files & What They Do](#5-model-files--what-they-do)
6. [Deployment Options](#6-deployment-options)
7. [Inference Code — Ready to Use](#7-inference-code--ready-to-use)
8. [Camera Integration](#8-camera-integration)
9. [Performance Tuning](#9-performance-tuning)
10. [Alerting & Logging](#10-alerting--logging)
11. [Retraining with Site Data](#11-retraining-with-site-data)
12. [Troubleshooting](#12-troubleshooting)
13. [Checklist — Go-Live](#13-checklist--go-live)

---

## 1. Hardware Requirements

### Training Machine

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | NVIDIA GTX 1080 (8 GB) | NVIDIA RTX 3090 / A100 (24+ GB) |
| RAM | 16 GB | 32 GB |
| Storage | 50 GB free | 100 GB SSD |
| CUDA | 11.8+ | 12.x |
| OS | Ubuntu 20.04 / Windows 10 | Ubuntu 22.04 |

### Inference / Edge Device

| Deployment Target | GPU | Expected FPS (640×640) |
|-------------------|-----|------------------------|
| NVIDIA Jetson Orin Nano | Integrated | ~25-30 FPS (TensorRT FP16) |
| NVIDIA Jetson AGX Orin | Integrated | ~60-80 FPS (TensorRT FP16) |
| Desktop RTX 3060 | 12 GB | ~90-120 FPS (TensorRT FP16) |
| CPU only (i7) | None | ~5-8 FPS (ONNX) |

> **Recommendation for site:** Use NVIDIA Jetson Orin series for edge deployment, or an NVIDIA GPU server if running centralized inference from IP cameras.

---

## 2. Software Setup

### Step 1 — Clone and set up environment

```bash
# Clone the repository
git clone <your-repo-url> Seatbelt_Detection
cd Seatbelt_Detection

# Create virtual environment
python -m venv .venv

# Activate (Linux/Mac)
source .venv/bin/activate

# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2 — Verify GPU availability

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

**Expected output:**
```
CUDA available: True
GPU: NVIDIA GeForce RTX 3090
```

### Step 3 — Set environment variables

```bash
# Linux/Mac
export ROBOFLOW_API_KEY="your_roboflow_api_key_here"

# Windows (PowerShell)
$env:ROBOFLOW_API_KEY = "your_roboflow_api_key_here"

# Windows (CMD)
set ROBOFLOW_API_KEY=your_roboflow_api_key_here
```

> **Important:** Get your Roboflow API key from https://app.roboflow.com/settings/api

---

## 3. Data Preparation

### 3.1 — Configure Roboflow Datasets

Before running the pipeline, update the workspace/project names in `scripts/download_roboflow.py`:

```python
DATASETS = [
    {"workspace": "your-actual-workspace", "project": "seatbelt-dataset-1", "version": 1, "name": "roboflow_1"},
    {"workspace": "your-actual-workspace", "project": "seatbelt-dataset-2", "version": 1, "name": "roboflow_2"},
    # ... update all 5 entries
]
```

### 3.2 — Adding Your Own Site-Specific Data

If you have images from your actual deployment cameras, add them to improve accuracy:

```
data/raw/site_data/
├── images/
│   ├── cam1_001.jpg
│   ├── cam1_002.jpg
│   └── ...
└── labels/
    ├── cam1_001.txt    ← YOLO format
    ├── cam1_002.txt
    └── ...
```

**YOLO label format** — each line in a `.txt` file:
```
<class_id> <x_center> <y_center> <width> <height>
```

| Class | ID | Example |
|-------|----|---------|
| Wearing seatbelt | `0` | `0 0.512 0.434 0.15 0.28` |
| Not wearing seatbelt | `1` | `1 0.489 0.401 0.18 0.31` |

> All coordinates are **normalized** (0.0 to 1.0), relative to image width/height.

### 3.3 — Labeling Tools

If you need to label site-specific images:

| Tool | Type | Cost |
|------|------|------|
| [Roboflow](https://roboflow.com) | Web-based | Free tier available |
| [CVAT](https://www.cvat.ai/) | Web/Self-hosted | Free & open-source |
| [Label Studio](https://labelstud.io/) | Web/Self-hosted | Free & open-source |
| [labelImg](https://github.com/HumanSignal/labelImg) | Desktop app | Free |

> Export annotations in **YOLO format** from any of these tools.

---

## 4. Training Pipeline

### Full Pipeline (Run in Order)

```bash
cd Seatbelt_Detection

# Step 1: Download datasets from Roboflow
python scripts/download_roboflow.py

# Step 2: Merge all datasets into unified YOLO format
python scripts/merge_datasets.py

# Step 3: Create train/val/test splits (80/10/10)
python scripts/split_dataset.py

# Step 4: Remove near-duplicate images
python scripts/deduplicate.py

# Step 5: Offline augmentation (5x per image)
python scripts/augment_offline.py

# Step 6: Train YOLO11m
python scripts/train.py

# Step 7: Evaluate and export model
python scripts/eval_export.py

# Step 8: Verify data integrity (optional but recommended)
python scripts/verify_pipeline.py
```

### Expected Training Time

| GPU | Estimated Time (100 epochs, ~15k images) |
|-----|------------------------------------------|
| RTX 3060 | ~4-6 hours |
| RTX 3090 | ~2-3 hours |
| A100 | ~1-1.5 hours |

### Training Output

After training completes, you'll find:

```
models/
├── best.pt              ← Best checkpoint (use this for deployment)
├── last.pt              ← Last checkpoint
├── best.onnx            ← ONNX export
├── best.torchscript     ← TorchScript export
└── test_metrics.json    ← Evaluation results

runs/train/seatbelt_yolo11m/
├── weights/
├── results.csv          ← Training metrics per epoch
├── confusion_matrix.png
├── PR_curve.png
├── F1_curve.png
└── results.png          ← Loss/metric plots
```

### Understanding Test Metrics

After `eval_export.py` runs, check `models/test_metrics.json`:

```json
{
  "mAP50": 0.92,          // Mean Average Precision @ IoU 0.5  → target: > 0.85
  "mAP50-95": 0.78,       // Mean AP across IoU 0.5-0.95      → target: > 0.65
  "precision": 0.89,      // Of all detections, % correct      → target: > 0.85
  "recall": 0.87,         // Of all ground truth, % found      → target: > 0.85
  "f1": 0.88,             // Harmonic mean of P and R          → target: > 0.85
  "seatbelt_precision": 0.91,
  "seatbelt_recall": 0.88,
  "no_seatbelt_precision": 0.86,
  "no_seatbelt_recall": 0.85
}
```

> **Key metric for safety applications:** `no_seatbelt_recall` — this is the rate at which violations are actually caught. A low recall means missed violations. Target **> 0.90** for production.

---

## 5. Model Files & What They Do

| File | Format | Size (approx.) | Use Case |
|------|--------|-----------------|----------|
| `best.pt` | PyTorch | ~40 MB | Development, fine-tuning, Python inference |
| `best.onnx` | ONNX | ~40 MB | Cross-platform deployment, ONNX Runtime |
| `best.torchscript` | TorchScript | ~40 MB | C++ deployment, mobile |
| TensorRT engine | `.engine` | ~20 MB | **Fastest** — NVIDIA GPU-specific |

### Generating TensorRT Engine (at deployment site)

TensorRT engines are GPU-specific — generate on the **same GPU** you'll run inference on:

```bash
# FP16 (recommended — 2x faster, minimal accuracy loss)
yolo export model=models/best.pt format=engine half=True imgsz=640

# INT8 (fastest, requires calibration data)
yolo export model=models/best.pt format=engine int8=True imgsz=640 data=configs/dataset.yaml
```

> **The `.engine` file is NOT portable between different GPU models.** Always generate it on the target machine.

---

## 6. Deployment Options

### Option A — Python + Ultralytics (Simplest)

Best for: prototyping, small-scale deployment

```bash
pip install ultralytics opencv-python
```

### Option B — ONNX Runtime (Cross-platform)

Best for: CPU deployment, Windows servers, mixed hardware

```bash
# CPU
pip install onnxruntime opencv-python

# GPU (NVIDIA)
pip install onnxruntime-gpu opencv-python
```

### Option C — TensorRT (Fastest, NVIDIA only)

Best for: edge devices (Jetson), high-throughput GPU servers

```bash
# On Jetson — TensorRT comes pre-installed with JetPack
pip install ultralytics

# On desktop — install TensorRT via NVIDIA's package manager
pip install tensorrt
```

### Option D — Docker Container

```dockerfile
FROM ultralytics/ultralytics:latest

WORKDIR /app
COPY models/best.pt /app/model.pt
COPY inference.py /app/

CMD ["python", "inference.py"]
```

---

## 7. Inference Code — Ready to Use

### 7.1 — Single Image Inference

Save as `inference_image.py` at your deployment site:

```python
#!/usr/bin/env python3
"""Single image seatbelt detection."""
from ultralytics import YOLO
import cv2
import json

# Load model (change path as needed)
model = YOLO("models/best.pt")  # or "models/best.onnx" or "best.engine"

CLASS_NAMES = {0: "seatbelt", 1: "no_seatbelt"}
CONFIDENCE_THRESHOLD = 0.5

def detect(image_path):
    """Run detection on a single image. Returns list of detections."""
    results = model(image_path, conf=CONFIDENCE_THRESHOLD, imgsz=640, verbose=False)

    detections = []
    for result in results:
        for box in result.boxes:
            det = {
                "class": CLASS_NAMES[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 3),
                "bbox": [round(float(c), 1) for c in box.xyxy[0].tolist()],  # [x1, y1, x2, y2]
            }
            detections.append(det)

    return detections

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    dets = detect(path)
    print(json.dumps(dets, indent=2))
    for d in dets:
        status = "✅ WEARING" if d["class"] == "seatbelt" else "❌ NOT WEARING"
        print(f"  {status} (confidence: {d['confidence']:.1%})")
```

**Usage:**
```bash
python inference_image.py path/to/photo.jpg
```

---

### 7.2 — Live Camera / Video Stream

Save as `inference_stream.py` at your deployment site:

```python
#!/usr/bin/env python3
"""
Live seatbelt detection from camera feed or video file.
Press 'q' to quit, 's' to save a screenshot.
"""
import cv2
import time
import json
import logging
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

# ─── Configuration ───────────────────────────────────────────
MODEL_PATH = "models/best.pt"          # Change to .engine for TensorRT
CAMERA_SOURCE = 0                       # 0 = webcam, or RTSP URL, or video file path
CONFIDENCE_THRESHOLD = 0.5
IMGSZ = 640
SAVE_VIOLATIONS = True                  # Save frames with no-seatbelt detections
VIOLATIONS_DIR = "violations"
LOG_FILE = "detections.log"
# ─────────────────────────────────────────────────────────────

CLASS_NAMES = {0: "seatbelt", 1: "no_seatbelt"}
COLORS = {
    "seatbelt": (0, 200, 0),      # Green
    "no_seatbelt": (0, 0, 255),   # Red
}

# Set up logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(CAMERA_SOURCE)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera source: {CAMERA_SOURCE}")
        return

    if SAVE_VIOLATIONS:
        Path(VIOLATIONS_DIR).mkdir(parents=True, exist_ok=True)

    print(f"Running seatbelt detection on: {CAMERA_SOURCE}")
    print(f"Model: {MODEL_PATH}")
    print(f"Press 'q' to quit\n")

    frame_count = 0
    fps_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Run detection
        results = model(frame, conf=CONFIDENCE_THRESHOLD, imgsz=IMGSZ, verbose=False)

        # Process results
        violation_found = False
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = CLASS_NAMES[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                color = COLORS[cls_name]

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{cls_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Log detections
                logging.info(f"class={cls_name} conf={conf:.3f} bbox=[{x1},{y1},{x2},{y2}]")

                if cls_name == "no_seatbelt":
                    violation_found = True

        # Save violation frame
        if violation_found and SAVE_VIOLATIONS:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            cv2.imwrite(f"{VIOLATIONS_DIR}/violation_{timestamp}.jpg", frame)
            logging.info(f"VIOLATION SAVED: violation_{timestamp}.jpg")

        # Calculate and display FPS
        elapsed = time.time() - fps_start
        if elapsed > 0:
            fps = frame_count / elapsed
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Seatbelt Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nProcessed {frame_count} frames in {elapsed:.1f}s ({fps:.1f} FPS)")

if __name__ == "__main__":
    main()
```

**Usage:**
```bash
# Webcam
python inference_stream.py

# RTSP IP camera (edit CAMERA_SOURCE in the file)
# CAMERA_SOURCE = "rtsp://admin:password@192.168.1.100:554/stream1"

# Video file (edit CAMERA_SOURCE in the file)
# CAMERA_SOURCE = "path/to/video.mp4"
```

---

### 7.3 — Batch Inference (Process Folder of Images)

Save as `inference_batch.py`:

```python
#!/usr/bin/env python3
"""Batch inference on a folder of images. Outputs CSV report."""
import csv
import sys
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = "models/best.pt"
CONFIDENCE_THRESHOLD = 0.5
CLASS_NAMES = {0: "seatbelt", 1: "no_seatbelt"}

def main():
    input_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("test_images")
    output_csv = sys.argv[2] if len(sys.argv) > 2 else "results.csv"

    if not input_dir.exists():
        print(f"Directory not found: {input_dir}")
        return

    model = YOLO(MODEL_PATH)
    image_files = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png")) + list(input_dir.glob("*.jpeg"))
    print(f"Processing {len(image_files)} images...")

    rows = []
    violation_count = 0

    for img_path in image_files:
        results = model(str(img_path), conf=CONFIDENCE_THRESHOLD, imgsz=640, verbose=False)
        has_violation = False

        for result in results:
            for box in result.boxes:
                cls_name = CLASS_NAMES[int(box.cls[0])]
                conf = float(box.conf[0])
                rows.append({
                    "image": img_path.name,
                    "class": cls_name,
                    "confidence": round(conf, 3),
                    "bbox": str([round(c, 1) for c in box.xyxy[0].tolist()]),
                })
                if cls_name == "no_seatbelt":
                    has_violation = True

        if has_violation:
            violation_count += 1

    # Write CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "class", "confidence", "bbox"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to {output_csv}")
    print(f"Total images: {len(image_files)}")
    print(f"Total detections: {len(rows)}")
    print(f"Images with violations: {violation_count}")

if __name__ == "__main__":
    main()
```

**Usage:**
```bash
python inference_batch.py /path/to/images results.csv
```

---

## 8. Camera Integration

### RTSP IP Camera Setup

Most industrial/security cameras support RTSP. Common URL formats:

```
# Hikvision
rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101

# Dahua
rtsp://admin:password@192.168.1.100:554/cam/realmonitor?channel=1&subtype=0

# Generic ONVIF
rtsp://admin:password@192.168.1.100:554/stream1
```

To use with the inference script, change the `CAMERA_SOURCE` variable:

```python
CAMERA_SOURCE = "rtsp://admin:password@192.168.1.100:554/stream1"
```

### Multi-Camera Setup

For monitoring multiple cameras simultaneously, run separate processes:

```bash
# Terminal 1
CAMERA_SOURCE="rtsp://192.168.1.101:554/stream1" python inference_stream.py

# Terminal 2
CAMERA_SOURCE="rtsp://192.168.1.102:554/stream1" python inference_stream.py
```

Or modify the script to accept camera configs from a YAML file for centralized management.

### Camera Placement Guidelines

For best detection accuracy:

| Factor | Recommendation |
|--------|----------------|
| **Angle** | Front or slight angle to capture the chest/shoulder area |
| **Distance** | 2-5 meters from the subject |
| **Resolution** | Minimum 720p, recommended 1080p |
| **Lighting** | Ensure consistent lighting; avoid direct backlight |
| **Mounting** | Fixed mount, aimed at driver/passenger seating area |
| **Frame rate** | Minimum 15 FPS capture, 25+ recommended |

---

## 9. Performance Tuning

### Confidence Threshold

Adjust `CONFIDENCE_THRESHOLD` based on your needs:

| Threshold | Effect |
|-----------|--------|
| `0.3` | More detections, more false positives |
| `0.5` | **Balanced (default)** |
| `0.7` | Fewer detections, fewer false positives |

> For safety applications, prefer **lower thresholds** (0.3–0.4) to catch more violations, then filter false positives through a secondary check.

### Speeding Up Inference

1. **Use TensorRT** (2-3x faster than PyTorch):
   ```bash
   yolo export model=models/best.pt format=engine half=True imgsz=640
   # Then use: MODEL_PATH = "models/best.engine"
   ```

2. **Reduce image size** (trade accuracy for speed):
   ```python
   results = model(frame, imgsz=416)  # Instead of 640
   ```

3. **Skip frames** (process every Nth frame):
   ```python
   if frame_count % 3 == 0:  # Process every 3rd frame
       results = model(frame, ...)
   ```

4. **Use FP16 inference** on GPU:
   ```python
   model = YOLO("models/best.pt")
   results = model(frame, half=True)  # FP16 on CUDA
   ```

---

## 10. Alerting & Logging

### Log Format

The streaming script writes to `detections.log`:

```
2026-07-23 14:30:15 | class=no_seatbelt conf=0.892 bbox=[120,80,340,290]
2026-07-23 14:30:15 | VIOLATION SAVED: violation_20260723_143015_123456.jpg
```

### Integrating Alerts

Add to the inference loop to trigger external alerts:

```python
import requests

def send_alert(violation_image_path, confidence):
    """Send alert when violation detected."""
    # Option 1: Webhook (Slack, Teams, custom API)
    requests.post("https://your-webhook-url.com/alert", json={
        "type": "seatbelt_violation",
        "confidence": confidence,
        "timestamp": datetime.now().isoformat(),
        "image": violation_image_path,
    })

    # Option 2: Email (using SMTP)
    # send_email(subject="Seatbelt Violation Detected", ...)

    # Option 3: Database logging
    # db.insert({"event": "violation", "confidence": confidence, ...})
```

### Violation Image Storage

Violation images are saved to the `violations/` directory with timestamps. Implement a cleanup policy:

```bash
# Delete violation images older than 30 days (Linux cron job)
find /path/to/violations/ -name "*.jpg" -mtime +30 -delete
```

---

## 11. Retraining with Site Data

Over time, collect and label site-specific images to improve accuracy:

### Step 1 — Collect Edge Cases

Save false positives and missed detections from production:
- Images where the model detected `no_seatbelt` incorrectly
- Images where the model missed an actual violation

### Step 2 — Label New Data

Use Roboflow or CVAT to label the new images with the same two classes.

### Step 3 — Fine-tune the Existing Model

```bash
# Fine-tune from existing best model (faster, preserves learned features)
yolo detect train \
    model=models/best.pt \
    data=configs/dataset.yaml \
    epochs=30 \
    imgsz=640 \
    batch=32 \
    lr0=0.001 \
    freeze=10 \
    project=runs/finetune \
    name=site_finetuned
```

Key parameters for fine-tuning:
- **`model=models/best.pt`** — Start from your trained weights, not from scratch
- **`epochs=30`** — Fewer epochs needed for fine-tuning
- **`lr0=0.001`** — Lower learning rate to avoid catastrophic forgetting
- **`freeze=10`** — Freeze first 10 layers to preserve general features

### Step 4 — Validate Before Deploying

```bash
yolo detect val model=runs/finetune/site_finetuned/weights/best.pt data=configs/dataset.yaml
```

Compare metrics against the baseline. Only deploy if metrics improve or stay equal.

---

## 12. Troubleshooting

### Common Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `CUDA out of memory` | Batch size too large | Reduce `batch` in `train.yaml` (try 16 or 8) |
| Low FPS on Jetson | Using PyTorch model | Export to TensorRT: `yolo export format=engine half=True` |
| Many false positives | Threshold too low | Increase `CONFIDENCE_THRESHOLD` to 0.6+ |
| Missed detections at night | Poor low-light data | Add night images to training set, retrain |
| Camera feed freezing | RTSP connection timeout | Add reconnection logic (see below) |
| `ModuleNotFoundError` | Missing dependency | Run `pip install -r requirements.txt` |
| `.engine` file not working | Different GPU architecture | Regenerate engine on the deployment GPU |

### RTSP Reconnection Logic

```python
import time

def robust_camera_loop(source, model):
    """Auto-reconnect on camera failure."""
    while True:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Cannot connect to {source}, retrying in 5s...")
            time.sleep(5)
            continue

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Lost camera feed, reconnecting...")
                cap.release()
                time.sleep(2)
                break  # Back to outer loop

            # ... your detection logic ...

        cap.release()
```

### Checking Model Health

```bash
# Quick validation
yolo detect predict model=models/best.pt source=test_images/ save=True

# Check exported model
python -c "from ultralytics import YOLO; m = YOLO('models/best.pt'); print(m.info())"
```

---

## 13. Checklist — Go-Live

Use this checklist before deploying to a live site:

### Pre-Deployment

- [ ] **Model trained** — `models/best.pt` exists with acceptable metrics
- [ ] **mAP50 > 0.85** — Check `models/test_metrics.json`
- [ ] **no_seatbelt recall > 0.85** — Critical for catching violations
- [ ] **TensorRT engine generated** on the target GPU (if using TensorRT)
- [ ] **Camera feeds tested** — Can connect and receive frames
- [ ] **Confidence threshold tuned** — Tested on sample site footage

### Infrastructure

- [ ] **GPU driver installed** on deployment machine
- [ ] **Python environment set up** with all dependencies
- [ ] **Storage provisioned** for violation images (estimate: ~50 KB/image × violations/day)
- [ ] **Logging configured** — `detections.log` path is writable
- [ ] **Network access** — Camera RTSP streams reachable from inference machine
- [ ] **Auto-restart** configured (systemd service or Docker with `restart: always`)

### Monitoring

- [ ] **Alert webhook tested** — Notifications arrive correctly
- [ ] **Log rotation set up** — Prevent disk fill-up
- [ ] **Violation image cleanup** scheduled (e.g., 30-day retention)
- [ ] **FPS monitoring** — Verify real-time performance under load
- [ ] **Baseline metrics recorded** — For future retraining comparison

### Documentation

- [ ] **Camera positions documented** with photos
- [ ] **Network diagram** showing camera → server → alert flow
- [ ] **Runbook created** with start/stop/restart procedures
- [ ] **Escalation contacts** listed for model issues

---

## Quick Reference Card

```
┌─────────────────────────────────────────────────────┐
│           SEATBELT DETECTION — QUICK REF            │
├─────────────────────────────────────────────────────┤
│                                                     │
│  Classes:  0 = seatbelt (wearing)                   │
│            1 = no_seatbelt (violation)              │
│                                                     │
│  Model:    models/best.pt (PyTorch)                 │
│            models/best.onnx (ONNX)                  │
│            best.engine (TensorRT - gen on device)   │
│                                                     │
│  Input:    640 × 640 px                             │
│  Conf:     0.5 (default)                            │
│                                                     │
│  Run:      python inference_stream.py               │
│  Test:     python inference_image.py photo.jpg      │
│  Batch:    python inference_batch.py folder/ out.csv │
│                                                     │
│  Retrain:  yolo train model=best.pt data=dataset.yaml│
│  Export:   yolo export model=best.pt format=engine   │
│                                                     │
│  Logs:     detections.log                           │
│  Alerts:   violations/ folder                       │
│                                                     │
└─────────────────────────────────────────────────────┘
```
