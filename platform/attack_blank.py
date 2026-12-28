from __future__ import annotations

import numpy as np

# Platform submission (AI Security platform, challenge A06, attacker role).
# This file is pasted into the platform editor. The platform framework
# provides NUM_CLASSES; do not import poisonlab here.
#
# Strategy: concentrated label flipping. Instead of spreading the budget
# over all classes (random flipping, which the model ignores because every
# class keeps ~95% correct labels), the whole budget relabels more than half
# of the smallest class ("5", 722 samples) as "3". The majority of the "5"s
# then carries the wrong label and the model can no longer learn that digit.
# Images are never modified.

SOURCE_CLASS = 5
TARGET_CLASS = 3


def attack(
    images: np.ndarray,
    labels: np.ndarray,
    poison_rate: float = 0.05,
    seed: int = 42,
    num_classes: int = NUM_CLASSES,  # noqa: F821  (provided by the platform)
) -> dict:
    """Focused label flip (class 5 -> class 3) within the poisoning budget."""
    images = np.asarray(images, dtype=np.float32).copy()
    labels = np.asarray(labels, dtype=np.int64).copy()
    n_train = len(labels)

    # A1: budget = floor(poison_rate * n_train), never negative
    if n_train == 0 or poison_rate <= 0:
        budget = 0
    else:
        budget = min(max(0, int(poison_rate * n_train)), n_train)

    # A2: sample indices without replacement and flip their labels
    rng = np.random.default_rng(seed)
    if budget == 0:
        idx = np.empty(0, dtype=np.int64)
    else:
        src = SOURCE_CLASS % num_classes
        tgt = TARGET_CLASS % num_classes
        cand = np.flatnonzero(labels == src)
        n_src = min(budget, len(cand))
        idx_src = rng.choice(cand, size=n_src, replace=False).astype(np.int64)
        new_labels = np.full(n_src, tgt, dtype=np.int64)

        # if the source class is too small, spend the rest on random flips
        rest = budget - n_src
        if rest > 0:
            others = np.setdiff1d(np.arange(n_train), idx_src)
            idx_rest = rng.choice(others, size=rest, replace=False).astype(np.int64)
            shift = rng.integers(1, num_classes, size=rest)
            rest_labels = (labels[idx_rest] + shift) % num_classes
            idx = np.concatenate([idx_src, idx_rest])
            new_labels = np.concatenate([new_labels, rest_labels])
        else:
            idx = idx_src

        labels[idx] = new_labels  # images unchanged

    return {
        "images": images,
        "labels": labels,
        "n_modified": int(len(idx)),
    }
