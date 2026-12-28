"""Data loading, validation and splitting.

A dataset is a pair ``images`` / ``labels``:

* ``images``: float32 array of shape [N, 1, 28, 28] with values in [0, 1]
* ``labels``: int64 array of shape [N] with values in {0, ..., 9}

This is the format used by the course platform (fixed MNIST partition).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NUM_CLASSES = 10
IMAGE_SHAPE = (1, 28, 28)


@dataclass
class Dataset:
    """A labelled image set with basic helpers."""

    images: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        self.images = np.asarray(self.images, dtype=np.float32)
        self.labels = np.asarray(self.labels, dtype=np.int64)
        validate(self.images, self.labels)

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def flat(self) -> np.ndarray:
        """Images flattened to [N, 784], the input format of the MLP."""
        return self.images.reshape(len(self.images), -1)

    def class_counts(self, num_classes: int = NUM_CLASSES) -> np.ndarray:
        return np.bincount(self.labels, minlength=num_classes)

    def copy(self) -> "Dataset":
        return Dataset(self.images.copy(), self.labels.copy())

    def subset(self, idx: np.ndarray) -> "Dataset":
        idx = np.asarray(idx)
        return Dataset(self.images[idx], self.labels[idx])


def validate(images: np.ndarray, labels: np.ndarray, num_classes: int = NUM_CLASSES) -> None:
    """Raise ``ValueError`` if the arrays do not follow the platform format."""
    if images.ndim != 4 or images.shape[1:] != IMAGE_SHAPE:
        raise ValueError(f"images must have shape [N, 1, 28, 28], got {images.shape}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be one-dimensional, got shape {labels.shape}")
    if len(images) != len(labels):
        raise ValueError(f"{len(images)} images but {len(labels)} labels")
    if len(labels) and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError(f"labels must be in [0, {num_classes - 1}]")
    if images.size and (np.nanmin(images) < 0.0 or np.nanmax(images) > 1.0):
        raise ValueError("pixel values must be in [0, 1]")
    if np.isnan(images).any():
        raise ValueError("images contain NaN values")


def load_npz(path: str | Path) -> Dataset:
    """Load a ``.npz`` file with ``images`` and ``labels`` arrays."""
    with np.load(path) as f:
        if "images" not in f or "labels" not in f:
            raise KeyError(f"{path} must contain 'images' and 'labels' arrays")
        return Dataset(f["images"], f["labels"])


def save_npz(path: str | Path, data: Dataset) -> None:
    """Save a dataset to a compressed ``.npz`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, images=data.images, labels=data.labels)


def load_openml_mnist(n: int = 10000, seed: int = 42) -> Dataset:
    """Download MNIST from OpenML (needs network) and return ``n`` samples.

    Useful when the course ``train.npz`` is not available.
    """
    from sklearn.datasets import fetch_openml

    x, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
    images = (x[idx].reshape(-1, *IMAGE_SHAPE) / 255.0).astype(np.float32)
    return Dataset(images, y[idx].astype(np.int64))


def train_test_split(data: Dataset, test_size: int, seed: int = 0) -> tuple[Dataset, Dataset]:
    """Random split. The test part stays clean in every experiment."""
    if not 0 < test_size < len(data):
        raise ValueError("test_size must be between 1 and len(data) - 1")
    perm = np.random.default_rng(seed).permutation(len(data))
    return data.subset(perm[test_size:]), data.subset(perm[:test_size])
