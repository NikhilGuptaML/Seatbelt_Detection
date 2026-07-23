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