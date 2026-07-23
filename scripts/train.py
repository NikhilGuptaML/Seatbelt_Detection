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