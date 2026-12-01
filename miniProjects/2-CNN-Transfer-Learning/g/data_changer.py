"""Dataset loading helpers for the CNN and transfer-learning project."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf

CLASS_NAMES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_split_dir(data_dir: Path, split: str) -> Path:
    """Find a split folder while tolerating common Kaggle extraction layouts."""
    candidates = [
        data_dir / split,
        data_dir / "raw" / split,
        data_dir / "raw" / "extracted" / split,
        data_dir / "raw" / "intel-image-classification" / split,
        data_dir / split / split,
    ]
    for candidate in candidates:
        if all((candidate / name).is_dir() for name in CLASS_NAMES):
            return candidate

    # The Kaggle ZIP commonly contains seg_train/seg_train/<class>/...
    for candidate in data_dir.rglob(split):
        if candidate.is_dir() and all((candidate / name).is_dir() for name in CLASS_NAMES):
            return candidate

    raise FileNotFoundError(
        f"Could not find {split}/<class> folders under {data_dir.resolve()}. "
        "Run the Dataset setup cell in the notebook first."
    )


def _collect_paths(
    split_dir: Path,
    seed: int,
    limit_per_class: Optional[int] = None,
):
    rng = np.random.default_rng(seed)
    all_paths: list[str] = []
    all_labels: list[int] = []
    counts: dict[str, int] = {}

    for label, class_name in enumerate(CLASS_NAMES):
        files = sorted(
            p for p in (split_dir / class_name).rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not files:
            raise FileNotFoundError(f"No image files found in {split_dir / class_name}")

        if limit_per_class is not None and len(files) > limit_per_class:
            chosen = rng.choice(len(files), size=limit_per_class, replace=False)
            files = [files[int(i)] for i in sorted(chosen)]

        counts[class_name] = len(files)
        all_paths.extend(str(p) for p in files)
        all_labels.extend([label] * len(files))

    return np.asarray(all_paths), np.asarray(all_labels, dtype=np.int32), counts


def _decode_resize(path, label, image_size: int):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False,
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [image_size, image_size], antialias=True)
    image = tf.cast(image, tf.float32)  # Keep the 0..255 range; model-specific preprocessing follows.
    return image, label


def _make_dataset(paths, labels, image_size, batch_size, training, seed):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        lambda path, label: _decode_resize(path, label, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=not training,
    )
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(1)
    return dataset


def build_datasets(
    data_dir: str | Path = "data",
    image_size: int = 128,
    batch_size: int = 32,
    validation_fraction: float = 0.15,
    seed: int = 12345,
    max_train_per_class: Optional[int] = 1000,
    max_test_per_class: Optional[int] = None,
):
    """Build deterministic class-stratified train/validation/test datasets.

    max_train_per_class is applied before the train/validation split. Set it to
    None to use the complete labelled training partition.
    """
    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("validation_fraction should be between 0.05 and 0.40")

    root = Path(data_dir)
    train_dir = _find_split_dir(root, "seg_train")
    test_dir = _find_split_dir(root, "seg_test")

    train_paths, train_labels, selected_counts = _collect_paths(
        train_dir, seed=seed, limit_per_class=max_train_per_class
    )

    rng = np.random.default_rng(seed)
    fit_paths: list[str] = []
    fit_labels: list[int] = []
    val_paths: list[str] = []
    val_labels: list[int] = []
    split_counts = {}

    for label, class_name in enumerate(CLASS_NAMES):
        class_indices = np.flatnonzero(train_labels == label)
        class_indices = rng.permutation(class_indices)
        n_val = max(1, int(round(len(class_indices) * validation_fraction)))
        val_indices = class_indices[:n_val]
        fit_indices = class_indices[n_val:]

        fit_paths.extend(train_paths[fit_indices].tolist())
        fit_labels.extend(train_labels[fit_indices].tolist())
        val_paths.extend(train_paths[val_indices].tolist())
        val_labels.extend(train_labels[val_indices].tolist())
        split_counts[class_name] = {
            "train": len(fit_indices),
            "validation": len(val_indices),
        }

    test_paths, test_labels, test_counts = _collect_paths(
        test_dir,
        seed=seed + 1,
        limit_per_class=max_test_per_class,
    )

    train_ds = _make_dataset(
        np.asarray(fit_paths), np.asarray(fit_labels, dtype=np.int32),
        image_size, batch_size, True, seed
    )
    val_ds = _make_dataset(
        np.asarray(val_paths), np.asarray(val_labels, dtype=np.int32),
        image_size, batch_size, False, seed
    )
    test_ds = _make_dataset(
        test_paths, test_labels, image_size, batch_size, False, seed
    )

    metadata = {
        "class_names": list(CLASS_NAMES),
        "train_directory": str(train_dir),
        "test_directory": str(test_dir),
        "selected_training_images_per_class": selected_counts,
        "split_counts_per_class": split_counts,
        "test_images_per_class": test_counts,
        "image_size": image_size,
        "batch_size": batch_size,
        "validation_fraction": validation_fraction,
        "seed": seed,
        "max_train_per_class": max_train_per_class,
    }
    return train_ds, val_ds, test_ds, metadata


def count_examples(dataset: tf.data.Dataset) -> int:
    """Count examples in a finite batched dataset."""
    return sum(int(tf.shape(labels)[0]) for _, labels in dataset)
