"""Check a small balanced sample of cat and dog images."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers


ROOT = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = ROOT / "10_cats_vs_dogs.zip"
IMAGE_SIZE = (180, 180)
LABELS = {"cats": 0, "dogs": 1}
SPLITS = ("train", "validation")
DATA_PREFIX = "10_cats_vs_dogs/cats_and_dogs/"
IMAGE_PATTERN = re.compile(DATA_PREFIX + r"(train|validation)/(cats|dogs)/(cat|dog)\.(\d+)\.jpg")


@dataclass(frozen=True)
class Record:
    split: str
    label: int
    number: int
    info: ZipInfo


def index_images(archive):
    records = []
    names = set()
    for info in archive.infolist():
        if info.is_dir() or not info.filename.startswith(DATA_PREFIX):
            continue
        if not info.filename.lower().endswith(".jpg"):
            continue
        match = IMAGE_PATTERN.fullmatch(info.filename)
        if not match:
            raise ValueError("Unexpected dataset image path.")
        split, category, prefix, number = match.groups()
        if category != prefix + "s" or info.filename in names:
            raise ValueError("Inconsistent label or duplicate archive path.")
        names.add(info.filename)
        records.append(Record(split, LABELS[category], int(number), info))
    for split in SPLITS:
        for label in LABELS.values():
            if not any(record.split == split and record.label == label for record in records):
                raise ValueError("Both classes are required in each split.")
    return records


def group_counts(records):
    counts = Counter((record.split, record.label) for record in records)
    return {
        split: {name: counts[split, label] for name, label in LABELS.items()}
        for split in SPLITS
    }


def image_digest(archive, record):
    with archive.open(record.info) as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inspect_archive(archive):
    records = index_images(archive)
    by_signature = defaultdict(list)
    by_id = defaultdict(list)
    for record in records:
        by_signature[(record.info.CRC, record.info.file_size)].append(record)
        by_id[(record.label, record.number)].append(record)

    duplicate_groups = []
    for candidates in by_signature.values():
        if len(candidates) < 2:
            continue
        by_hash = defaultdict(list)
        for record in candidates:
            by_hash[image_digest(archive, record)].append(record)
        duplicate_groups.extend(group for group in by_hash.values() if len(group) > 1)

    cross_split = [group for group in duplicate_groups if len({r.split for r in group}) > 1]
    cross_class = [group for group in duplicate_groups if len({r.label for r in group}) > 1]
    shared_ids = [group for group in by_id.values() if len({r.split for r in group}) > 1]

    # Exclude every member of an exact duplicate group or a reused split ID.
    excluded = {r.info.filename for group in duplicate_groups + shared_ids for r in group}
    usable = [record for record in records if record.info.filename not in excluded]
    summary = {
        "indexed_images": len(records),
        "original_counts": group_counts(records),
        "usable_counts": group_counts(usable),
        "cross_split_filename_ids": len(shared_ids),
        "exact_duplicate_groups": len(duplicate_groups),
        "cross_split_exact_duplicate_groups": len(cross_split),
        "cross_class_exact_duplicate_groups": len(cross_class),
        "excluded_images": len(excluded),
        "custom_images_not_used": sum(
            i.filename.startswith("10_cats_vs_dogs/test_cat_dog/") and
            i.filename.lower().endswith(".jpg") for i in archive.infolist()
        ),
    }
    return usable, summary


def sample_records(records, split, per_class, seed):
    if per_class < 1:
        raise ValueError("Sample size must be positive.")
    rng = np.random.default_rng(seed)
    selected = []
    for label in LABELS.values():
        group = sorted((r for r in records if r.split == split and r.label == label),
                       key=lambda r: r.number)
        if len(group) < per_class:
            raise ValueError("Too few unique images for this sample.")
        selected.extend(group[i] for i in rng.permutation(len(group))[:per_class])
    return [selected[i] for i in rng.permutation(len(selected))]


def process(image):
    image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def read_batch(archive, records):
    images = []
    labels = []
    for record in records:
        with Image.open(io.BytesIO(archive.read(record.info))) as image:
            images.append(process(image))
        labels.append(record.label)
    return np.stack(images), np.asarray(labels, dtype=np.float32).reshape(-1, 1)


def convolutional_model(input_shape):
    inputs = tf.keras.Input(shape=input_shape)
    A1 = layers.Conv2D(32, 3, padding="valid", activation="relu")(inputs)
    P1 = layers.MaxPool2D(2)(A1)
    A2 = layers.Conv2D(64, 3, padding="valid", activation="relu")(P1)
    P2 = layers.MaxPool2D(2)(A2)
    A3 = layers.Conv2D(128, 3, padding="valid", activation="relu")(P2)
    P3 = layers.MaxPool2D(2)(A3)
    A4 = layers.Conv2D(256, 3, padding="valid", activation="relu")(P3)
    P4 = layers.MaxPool2D(2)(A4)
    A5 = layers.Conv2D(512, 3, padding="valid", activation="relu")(P4)
    F = layers.Flatten()(A5)
    x = layers.Dense(512, activation="relu")(F)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def binary_labels(probabilities):
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.shape[1] != 1:
        raise ValueError("Expected one sigmoid probability per image.")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Invalid probability.")
    return (probabilities[:, 0] >= 0.5).astype(np.int32)


def check(archive_path):
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    with ZipFile(archive_path) as archive:
        records, inventory = inspect_archive(archive)
        train_records = sample_records(records, "train", 4, 42)
        val_records = sample_records(records, "validation", 4, 43)
        train_hashes = {image_digest(archive, record) for record in train_records}
        val_hashes = {image_digest(archive, record) for record in val_records}
        if len(train_hashes) != len(train_records) or len(val_hashes) != len(val_records) or train_hashes & val_hashes:
            raise ValueError("Sample content is not distinct across splits.")
        x_train, y_train = read_batch(archive, train_records)
        x_val, y_val = read_batch(archive, val_records)

    for x, y in ((x_train, y_train), (x_val, y_val)):
        if x.shape != (8, 180, 180, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Invalid image batch.")
        if x.min() < 0 or x.max() > 1 or y.shape != (8, 1) or set(y.ravel()) != {0, 1}:
            raise ValueError("Invalid range or labels.")

    model = convolutional_model((180, 180, 3))
    if model.count_params() != 14414657:
        raise ValueError("Unexpected model parameter count.")
    train_loss, train_accuracy = model.train_on_batch(x_train, y_train)
    probabilities = model(x_val, training=False).numpy()
    predictions = binary_labels(probabilities)
    if not np.isfinite([train_loss, train_accuracy]).all() or predictions.shape != (8,):
        raise ValueError("Training or inference check failed.")

    report = {
        "inventory": inventory,
        "class_mapping": LABELS,
        "sample_seed": {"train": 42, "validation": 43},
        "train_sample": {"cats": 4, "dogs": 4},
        "validation_sample": {"cats": 4, "dogs": 4},
        "sample_hash_overlap": 0,
        "input_shape": list(x_train.shape[1:]),
        "normalization": "RGB float32 divided by 255 for both splits",
        "model_parameters": model.count_params(),
        "training_batches": 1,
        "training_loss": float(train_loss),
        "prediction_shape": list(probabilities.shape),
        "probabilities_finite": bool(np.isfinite(probabilities).all()),
        "prediction_labels": predictions.tolist(),
        "classification_threshold": 0.5,
        "full_training_reproduced": False,
        "independent_test_available": False,
        "tensorflow": tf.__version__,
    }
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "check.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--check", action="store_true", help="Run the bounded technical check (default).")
    args = parser.parse_args()
    check(args.archive)
