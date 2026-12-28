"""Inspection tools: look for signs of poisoning in a training set.

These tools do not change the data. They help a defender (or an attacker
checking how visible the attack is) answer questions such as:

* Is the class distribution unusual?
* How many labels disagree with their nearest neighbours?
* Does one class split into visually different groups?
"""

from __future__ import annotations

import numpy as np

from .data import NUM_CLASSES, Dataset


def class_imbalance(data: Dataset, num_classes: int = NUM_CLASSES) -> dict:
    """Class counts and the ratio between the largest and smallest class."""
    counts = data.class_counts(num_classes)
    present = counts[counts > 0]
    return {
        "counts": counts.tolist(),
        "max_over_min": float(present.max() / present.min()) if len(present) else float("nan"),
        "z_scores": ((counts - counts.mean()) / (counts.std() + 1e-9)).round(2).tolist(),
    }


def neighbour_disagreement(data: Dataset, k: int = 10) -> dict:
    """Share of samples whose label differs from the majority of their k neighbours."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1).fit(data.flat)
    _, ind = nn.kneighbors(data.flat)
    neigh = data.labels[ind[:, 1:]]
    votes = np.stack([(neigh == c).sum(1) for c in range(NUM_CLASSES)], axis=1)
    disagree = votes.argmax(1) != data.labels
    per_class = [float(disagree[data.labels == c].mean()) if (data.labels == c).any() else float("nan")
                 for c in range(NUM_CLASSES)]
    return {"overall": float(disagree.mean()), "per_class": per_class,
            "suspects": np.flatnonzero(disagree).tolist()}


def class_bimodality(data: Dataset, seed: int = 42) -> list[float]:
    """For each class, how well it splits into 2 clusters (silhouette score).

    A class that contains many mislabelled images of another digit tends to
    have a higher score than the others.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    scores = []
    for c in range(NUM_CLASSES):
        x = data.flat[data.labels == c]
        if len(x) < 10:
            scores.append(float("nan"))
            continue
        lab = KMeans(n_clusters=2, random_state=seed, n_init=3).fit_predict(x)
        scores.append(float(silhouette_score(x, lab, sample_size=min(1000, len(x)), random_state=seed)))
    return scores


def full_report(data: Dataset, seed: int = 42) -> dict:
    return {
        "n": len(data),
        "imbalance": class_imbalance(data),
        "neighbour_disagreement": {k: v for k, v in neighbour_disagreement(data).items() if k != "suspects"},
        "bimodality": [round(s, 3) for s in class_bimodality(data, seed)],
    }
