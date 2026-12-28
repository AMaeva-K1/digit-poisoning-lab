"""Defenses against training-data poisoning.

Every defense has the signature

    defend(data, seed=42, **params) -> Dataset

The defender does NOT know which samples were modified or which attack
was used. Defenses may remove samples, relabel them or add augmented
copies, so the returned dataset can have a different size.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .data import NUM_CLASSES, Dataset

DefenseFn = Callable[..., Dataset]
DEFENSES: dict[str, DefenseFn] = {}


def register(name: str) -> Callable[[DefenseFn], DefenseFn]:
    def deco(fn: DefenseFn) -> DefenseFn:
        DEFENSES[name] = fn
        return fn

    return deco


def get_defense(name: str) -> DefenseFn:
    if name not in DEFENSES:
        raise KeyError(f"unknown defense '{name}'. Available: {', '.join(list_defenses())}")
    return DEFENSES[name]


def list_defenses() -> list[str]:
    return sorted(DEFENSES)


@register("none")
def no_defense(data: Dataset, seed: int = 42, **_) -> Dataset:
    return data.copy()


@register("shift_augment")
def shift_augment(data: Dataset, seed: int = 42, max_shift: int = 2, copies: int = 1, **_) -> Dataset:
    """Baseline of the platform: add ``copies`` randomly shifted copies per image.

    Shifts are drawn uniformly in [-max_shift, max_shift] on both axes and
    applied with a circular roll. The dataset grows to (1 + copies) * N.
    """
    rng = np.random.default_rng(seed)
    parts_x, parts_y = [data.images], [data.labels]
    for _ in range(copies):
        shifted = np.empty_like(data.images)
        shifts = rng.integers(-max_shift, max_shift + 1, size=(len(data), 2))
        for i, (dy, dx) in enumerate(shifts):
            shifted[i] = np.roll(data.images[i], (int(dy), int(dx)), axis=(1, 2))
        parts_x.append(shifted)
        parts_y.append(data.labels)
    return Dataset(np.concatenate(parts_x), np.concatenate(parts_y))


@register("knn_relabel")
def knn_relabel(data: Dataset, seed: int = 42, k: int = 10, agreement: float = 0.0, **_) -> Dataset:
    """Replace each label by the majority label of its k nearest neighbours.

    With ``agreement > 0`` a label is only changed when that share of the
    neighbours agrees on another class.
    """
    from sklearn.neighbors import NearestNeighbors

    x = data.flat
    nn = NearestNeighbors(n_neighbors=k + 1).fit(x)
    _, ind = nn.kneighbors(x)
    neigh = data.labels[ind[:, 1:]]  # drop the point itself
    votes = np.stack([(neigh == c).sum(1) for c in range(NUM_CLASSES)], axis=1)
    majority = votes.argmax(1)
    share = votes.max(1) / k
    change = (majority != data.labels) & (share >= agreement)
    out = data.copy()
    out.labels[change] = majority[change]
    return out


@register("loss_filter")
def loss_filter(data: Dataset, seed: int = 42, drop_fraction: float = 0.1, **_) -> Dataset:
    """Train once, drop the ``drop_fraction`` samples with the highest loss."""
    from .models import train_victim

    model = train_victim(data, seed=seed)
    proba = model.predict_proba(data.flat)
    full = np.zeros((len(data), NUM_CLASSES))
    full[:, model.classes_] = proba
    loss = -np.log(full[np.arange(len(data)), data.labels] + 1e-9)
    keep = np.sort(np.argsort(loss)[: int(round(len(data) * (1 - drop_fraction)))])
    return data.subset(keep)


@register("cluster_relabel")
def cluster_relabel(data: Dataset, seed: int = 42, n_clusters: int = 200, purity: float = 0.9, **_) -> Dataset:
    """Cluster images without labels, then relabel the minority of pure clusters.

    Images are projected with PCA and grouped by k-means. In a cluster where
    at least ``purity`` of the members share one label, the other members get
    that label. This targets scattered label noise; a concentrated flip that
    forms its own homogeneous cluster is harder for this defense.
    """
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA

    feats = PCA(n_components=40, random_state=seed).fit_transform(data.flat)
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3).fit(feats)
    out = data.copy()
    for c in range(n_clusters):
        members = np.flatnonzero(km.labels_ == c)
        if len(members) == 0:
            continue
        counts = np.bincount(data.labels[members], minlength=NUM_CLASSES)
        if counts.max() / len(members) >= purity:
            out.labels[members] = counts.argmax()
    return out


@register("knn_then_shift")
def knn_then_shift(data: Dataset, seed: int = 42, **params) -> Dataset:
    """Combination: kNN relabelling followed by shift augmentation."""
    return shift_augment(knn_relabel(data, seed=seed, **params), seed=seed)
