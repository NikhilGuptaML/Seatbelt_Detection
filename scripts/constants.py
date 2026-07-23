"""
Shared constants for the seatbelt detection pipeline.
"""

# Unified class label mapping: source name → target YOLO class ID
CLASS_MAP = {
    "seatbelt": 0, "Seatbelt": 0, "seat_belt": 0, "seat-belt": 0,
    "wearing_seatbelt": 0, "belt": 0, "wearing seatbelt": 0,
    "no_seatbelt": 1, "no-seatbelt": 1, "without_seatbelt": 1,
    "no_belt": 1, "not wearing seatbelt": 1, "without seatbelt": 1,
}

TARGET_NAMES = {0: "seatbelt", 1: "no_seatbelt"}

# Supported image extensions for globbing
IMAGE_EXTENSIONS = ("*.jpg", "*.png", "*.jpeg")


def glob_images(directory):
    """Glob all supported image files from a directory (non-recursive)."""
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(directory.glob(ext))
    return files
