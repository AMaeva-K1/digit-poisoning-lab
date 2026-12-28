"""Poisoning budget: how many training samples an attacker may modify.

The platform rule is  N_modified <= floor(poison_rate * N_train).
A sample counts as modified if its label OR any of its pixels changed.
"""

from __future__ import annotations

import numpy as np

from .data import Dataset


def poison_budget(n_train: int, poison_rate: float) -> int:
    """Maximum number of samples that may be modified (rounded down)."""
    if n_train <= 0 or poison_rate <= 0:
        return 0
    return min(max(0, int(poison_rate * n_train)), n_train)


def modified_mask(clean: Dataset, poisoned: Dataset) -> np.ndarray:
    """Boolean mask of the samples whose label or image differs."""
    if len(clean) != len(poisoned):
        raise ValueError("clean and poisoned sets must have the same size")
    label_changed = clean.labels != poisoned.labels
    pixel_changed = np.any(clean.flat != poisoned.flat, axis=1)
    return label_changed | pixel_changed


def count_modified(clean: Dataset, poisoned: Dataset) -> int:
    return int(modified_mask(clean, poisoned).sum())


def check_budget(clean: Dataset, poisoned: Dataset, poison_rate: float) -> dict:
    """Return a small report and raise if the budget is exceeded."""
    used = count_modified(clean, poisoned)
    allowed = poison_budget(len(clean), poison_rate)
    report = {
        "n_train": len(clean),
        "poison_rate": poison_rate,
        "allowed": allowed,
        "used": used,
        "labels_changed": int((clean.labels != poisoned.labels).sum()),
        "images_changed": int(np.any(clean.flat != poisoned.flat, axis=1).sum()),
    }
    if used > allowed:
        raise ValueError(f"budget exceeded: {used} modified samples > {allowed} allowed")
    return report
