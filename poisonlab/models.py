"""Victim model: the scikit-learn MLP used by the platform for this task.

MLPClassifier with hidden layers (256, 128), Adam, batch 128, lr 0.001,
at most 40 epochs with early stopping, seed 42.
"""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier

from .data import Dataset


def make_victim(seed: int = 42, max_iter: int = 40) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=seed,
    )


def train_victim(data: Dataset, seed: int = 42, max_iter: int = 40) -> MLPClassifier:
    """Train the victim model on (possibly poisoned or cleaned) data."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    model = make_victim(seed=seed, max_iter=max_iter)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(data.flat, data.labels)
    return model


def accuracy(model: MLPClassifier, data: Dataset) -> float:
    return float((model.predict(data.flat) == data.labels).mean())


def per_class_accuracy(model: MLPClassifier, data: Dataset, num_classes: int = 10) -> np.ndarray:
    pred = model.predict(data.flat)
    out = np.full(num_classes, np.nan)
    for c in range(num_classes):
        mask = data.labels == c
        if mask.any():
            out[c] = (pred[mask] == c).mean()
    return out


def confusion(model: MLPClassifier, data: Dataset, num_classes: int = 10) -> np.ndarray:
    pred = model.predict(data.flat)
    m = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(m, (data.labels, pred), 1)
    return m
