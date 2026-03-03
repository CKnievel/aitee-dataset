"""
trainYOLO.py – Train a YOLOv11 object-detection model on a custom dataset.

Workflow:
    1. Discover all images and their matching label files.
    2. Create an 80/20 train/val split (skipped if one already exists).
    3. Generate the required dataset YAML configuration.
    4. Launch the training run via the Ultralytics API.
"""

from __future__ import annotations

import logging
import os
import random
import shutil
from pathlib import Path

from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR / "Datensatz"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_DIR = DATASET_DIR / "labels"

SPLIT_DIR = DATASET_DIR / "split"
TRAIN_IMAGES_DIR = SPLIT_DIR / "images" / "train"
VAL_IMAGES_DIR = SPLIT_DIR / "images" / "val"
TRAIN_LABELS_DIR = SPLIT_DIR / "labels" / "train"
VAL_LABELS_DIR = SPLIT_DIR / "labels" / "val"

DATASET_YAML_PATH = DATASET_DIR / "dataset.yaml"

CLASS_NAMES: list[str] = [
    "E", "GND", "I", "p", "R", "V",
    "ident-i", "ident-i-dir", "ident-res", "ident-v", "ident-v-dir",
]

TRAIN_RATIO = 0.8
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Training hyper-parameters
MODEL_ARCHITECTURE = "yolo11l.yaml"   # explicit large architecture (no nano fallback)
PRETRAINED_WEIGHTS = "yolo11l.pt"     # official Ultralytics pre-trained weights
EPOCHS = 50
IMAGE_SIZE = 640
PROJECT_DIR = str(SCRIPT_DIR / "runs" / "detect")
RUN_NAME = "dataset_original_train_large"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _collect_image_filenames(directory: Path) -> list[str]:
    """Return a list of image filenames found in *directory*."""
    return [
        f.name
        for f in directory.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ]


def _copy_image_and_label(
    image_name: str,
    src_images: Path,
    src_labels: Path,
    dst_images: Path,
    dst_labels: Path,
) -> None:
    """Copy a single image (and its label, if present) to destination dirs."""
    label_name = Path(image_name).stem + ".txt"
    shutil.copy(src_images / image_name, dst_images / image_name)
    label_path = src_labels / label_name
    if label_path.exists():
        shutil.copy(label_path, dst_labels / label_name)


def create_train_val_split() -> None:
    """Split the dataset into training and validation sets (80/20).

    If the split directories already contain files the operation is skipped
    so that repeated runs remain deterministic.
    """
    # Ensure target directories exist
    for directory in (TRAIN_IMAGES_DIR, VAL_IMAGES_DIR, TRAIN_LABELS_DIR, VAL_LABELS_DIR):
        os.makedirs(directory, exist_ok=True)

    # Skip if a split already exists
    if any(TRAIN_IMAGES_DIR.iterdir()) or any(VAL_IMAGES_DIR.iterdir()):
        logger.info("Split directories already populated – reusing existing split.")
        return

    logger.info("Creating new train/val split …")
    image_files = _collect_image_filenames(IMAGES_DIR)
    random.shuffle(image_files)

    split_index = int(len(image_files) * TRAIN_RATIO)
    train_files = image_files[:split_index]
    val_files = image_files[split_index:]

    for name in train_files:
        _copy_image_and_label(name, IMAGES_DIR, LABELS_DIR, TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR)

    for name in val_files:
        _copy_image_and_label(name, IMAGES_DIR, LABELS_DIR, VAL_IMAGES_DIR, VAL_LABELS_DIR)

    logger.info("Split complete: %d train / %d val images.", len(train_files), len(val_files))


def generate_dataset_yaml() -> Path:
    """Write the Ultralytics dataset YAML and return its path."""
    with open(DATASET_YAML_PATH, "w", encoding="utf-8") as fh:
        fh.write(f"path: {DATASET_DIR.resolve()}\n")
        fh.write("train: split/images/train\n")
        fh.write("val: split/images/val\n")
        fh.write(f"nc: {len(CLASS_NAMES)}\n")
        fh.write(f"names: {CLASS_NAMES}\n")

    logger.info("Dataset YAML written to %s", DATASET_YAML_PATH)
    return DATASET_YAML_PATH


def train_model(dataset_yaml: Path) -> None:
    """Load pre-trained weights and start the YOLO training run.

    The architecture is loaded explicitly from MODEL_ARCHITECTURE (large YAML)
    before transferring the pre-trained weights.  This avoids the Ultralytics
    default behaviour of resolving the nano config first.
    """
    # Explicitly build from the large architecture, then load pre-trained weights
    model = YOLO(MODEL_ARCHITECTURE).load(PRETRAINED_WEIGHTS)

    logger.info(
        "Starting training – epochs=%d, imgsz=%d, arch=%s, weights=%s",
        EPOCHS, IMAGE_SIZE, MODEL_ARCHITECTURE, PRETRAINED_WEIGHTS,
    )

    model.train(
        data=str(dataset_yaml),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
    )

    logger.info("Training completed successfully.")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate dataset preparation and model training."""
    create_train_val_split()
    yaml_path = generate_dataset_yaml()
    train_model(yaml_path)


if __name__ == "__main__":
    main()
