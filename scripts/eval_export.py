#!/usr/bin/env python3
"""
Evaluate best model on test set, export to ONNX/TorchScript, generate metrics.
"""
import json
import shutil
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

    # Update paths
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
        "f1": float(2 * results.box.mp * results.box.mr / (results.box.mp + results.box.mr)) if (results.box.mp + results.box.mr) > 0 else 0,
    }

    # Per-class metrics
    class_names = ["seatbelt", "no_seatbelt"]
    if hasattr(results.box, 'p') and hasattr(results.box, 'r'):
        per_class_p = results.box.p  # per-class precision array
        per_class_r = results.box.r  # per-class recall array
        for i, name in enumerate(class_names):
            metrics[f"{name}_precision"] = float(per_class_p[i]) if i < len(per_class_p) else 0
            metrics[f"{name}_recall"] = float(per_class_r[i]) if i < len(per_class_r) else 0
    else:
        for name in class_names:
            metrics[f"{name}_precision"] = 0
            metrics[f"{name}_recall"] = 0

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
    for ext in [".onnx", ".torchscript"]:
        for src in Path(".").glob(f"*{ext}"):
            dst = Path("models") / src.name
            shutil.copy2(src, dst)
            print(f"Copied {src.name} to models/")

    print("\nEvaluation and export complete!")
    print(f"Metrics saved to models/test_metrics.json")

if __name__ == "__main__":
    main()