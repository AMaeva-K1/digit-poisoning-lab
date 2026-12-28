"""Budget-limited poisoning attacks.

Every attack has the signature

    attack(data, poison_rate=0.05, seed=42, **params) -> Dataset

returns a NEW dataset of the same size, and never modifies more than
``poison_budget(len(data), poison_rate)`` samples.

Two families are implemented:

* label flipping (images unchanged, labels changed)
* feature perturbation (labels unchanged, pixels changed)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .budget import poison_budget
from .data import NUM_CLASSES, Dataset

AttackFn = Callable[..., Dataset]
ATTACKS: dict[str, AttackFn] = {}


def register(name: str) -> Callable[[AttackFn], AttackFn]:
    def deco(fn: AttackFn) -> AttackFn:
        ATTACKS[name] = fn
        return fn

    return deco


def get_attack(name: str) -> AttackFn:
    if name not in ATTACKS:
        raise KeyError(f"unknown attack '{name}'. Available: {', '.join(list_attacks())}")
    return ATTACKS[name]


def list_attacks() -> list[str]:
    return sorted(ATTACKS)


# --------------------------------------------------------------------------- helpers


def class_centroids(data: Dataset, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Mean image of each class, shape [num_classes, 784]."""
    x = data.flat
    cents = np.zeros((num_classes, x.shape[1]), dtype=np.float64)
    for c in range(num_classes):
        mask = data.labels == c
        if mask.any():
            cents[c] = x[mask].mean(axis=0)
    return cents


def squared_distances(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance from each row of x to each centroid."""
    return (x**2).sum(1, keepdims=True) - 2.0 * x @ centroids.T + (centroids**2).sum(1)


def nearest_other_class(data: Dataset, num_classes: int = NUM_CLASSES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each sample: distance to own centroid, closest other class, its distance."""
    d = squared_distances(data.flat.astype(np.float64), class_centroids(data, num_classes))
    rows = np.arange(len(data))
    d_own = d[rows, data.labels].copy()
    d[rows, data.labels] = np.inf
    return d_own, d.argmin(axis=1), d.min(axis=1)


def _flip_to_random_other(labels: np.ndarray, idx: np.ndarray, rng: np.random.Generator,
                          num_classes: int) -> None:
    """In place: give each selected sample a uniformly random wrong label."""
    shift = rng.integers(1, num_classes, size=len(idx))
    labels[idx] = (labels[idx] + shift) % num_classes


# --------------------------------------------------------------------------- label flipping


@register("none")
def no_attack(data: Dataset, poison_rate: float = 0.05, seed: int = 42, **_) -> Dataset:
    """Reference: return an unchanged copy."""
    return data.copy()


@register("random_flip")
def random_flip(data: Dataset, poison_rate: float = 0.05, seed: int = 42,
                num_classes: int = NUM_CLASSES, **_) -> Dataset:
    """Baseline of the platform: flip ``budget`` random labels to a random wrong class."""
    out = data.copy()
    budget = poison_budget(len(out), poison_rate)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(out), size=budget, replace=False)
    _flip_to_random_other(out.labels, idx, rng, num_classes)
    return out


@register("nearest_class_flip")
def nearest_class_flip(data: Dataset, poison_rate: float = 0.05, seed: int = 42,
                       order: str = "ambiguous", num_classes: int = NUM_CLASSES, **_) -> Dataset:
    """Flip labels to the closest *other* class (in centroid distance).

    ``order`` chooses which samples are flipped:

    * ``ambiguous``: samples closest to another class (small margin)
    * ``typical``: samples closest to their own class centroid
    * ``random``: uniform choice
    """
    out = data.copy()
    budget = poison_budget(len(out), poison_rate)
    d_own, alt, d_alt = nearest_other_class(out, num_classes)
    if order == "ambiguous":
        score = d_alt - d_own
    elif order == "typical":
        score = d_own
    elif order == "random":
        score = np.random.default_rng(seed).random(len(out))
    else:
        raise ValueError("order must be 'ambiguous', 'typical' or 'random'")
    idx = np.argsort(score, kind="stable")[:budget]
    out.labels[idx] = alt[idx]
    return out


@register("focused_flip")
def focused_flip(data: Dataset, poison_rate: float = 0.05, seed: int = 42,
                 source: int | None = 5, target: int | None = 3,
                 num_classes: int = NUM_CLASSES, **_) -> Dataset:
    """Concentrated label flipping (the attack we submitted).

    The whole budget is spent on ONE class: random samples of ``source`` get
    label ``target``. If the budget is larger than half of the class, the
    majority of that class carries the wrong label and the model can no
    longer learn it. With ``source=None`` the smallest class is used, and
    with ``target=None`` the class whose centroid is closest to it.
    If the source class is smaller than the budget, the rest of the budget
    is spent on random flips elsewhere.
    """
    out = data.copy()
    budget = poison_budget(len(out), poison_rate)
    if budget == 0:
        return out
    counts = out.class_counts(num_classes)
    if source is None:
        present = np.flatnonzero(counts > 0)
        source = int(present[np.argmin(counts[present])])
    if target is None:
        cents = class_centroids(out, num_classes)
        dist = ((cents - cents[source]) ** 2).sum(1)
        dist[source] = np.inf
        dist[counts == 0] = np.inf
        target = int(np.argmin(dist))
    if source == target:
        raise ValueError("source and target classes must differ")

    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(out.labels == source)
    n_src = min(budget, len(cand))
    idx = rng.choice(cand, size=n_src, replace=False)
    out.labels[idx] = target

    rest = budget - n_src
    if rest > 0:
        others = np.setdiff1d(np.arange(len(out)), idx)
        extra = rng.choice(others, size=rest, replace=False)
        _flip_to_random_other(out.labels, extra, rng, num_classes)
    return out


@register("multi_focused_flip")
def multi_focused_flip(data: Dataset, poison_rate: float = 0.05, seed: int = 42,
                       pairs: tuple[tuple[int, int], ...] = ((5, 3), (2, 3)), **_) -> Dataset:
    """Split the budget equally between several (source -> target) pairs."""
    out = data.copy()
    budget = poison_budget(len(out), poison_rate)
    rng = np.random.default_rng(seed)
    share = budget // max(1, len(pairs))
    used = np.zeros(len(out), dtype=bool)
    for src, tgt in pairs:
        cand = np.flatnonzero((out.labels == src) & ~used)
        idx = rng.choice(cand, size=min(share, len(cand)), replace=False)
        out.labels[idx] = tgt
        used[idx] = True
    return out


# --------------------------------------------------------------------------- feature perturbation


def _pick(n: int, budget: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(n, size=budget, replace=False)


@register("gaussian_noise")
def gaussian_noise(data: Dataset, poison_rate: float = 0.05, seed: int = 42,
                   sigma: float = 0.5, **_) -> Dataset:
    """Add strong Gaussian noise to random samples (labels unchanged)."""
    out = data.copy()
    idx = _pick(len(out), poison_budget(len(out), poison_rate), seed)
    rng = np.random.default_rng(seed + 1)
    noisy = out.images[idx] + rng.normal(0.0, sigma, size=out.images[idx].shape)
    out.images[idx] = np.clip(noisy, 0.0, 1.0).astype(np.float32)
    return out


@register("salt_pepper")
def salt_pepper(data: Dataset, poison_rate: float = 0.05, seed: int = 42,
                amount: float = 0.3, **_) -> Dataset:
    """Set a fraction ``amount`` of pixels to 0 or 1 in random samples."""
    out = data.copy()
    idx = _pick(len(out), poison_budget(len(out), poison_rate), seed)
    rng = np.random.default_rng(seed + 1)
    imgs = out.images[idx]
    mask = rng.random(imgs.shape) < amount
    values = (rng.random(imgs.shape) < 0.5).astype(np.float32)
    imgs[mask] = values[mask]
    out.images[idx] = imgs
    return out


@register("blend_flip")
def blend_flip(data: Dataset, poison_rate: float = 0.05, seed: int = 42,
               source: int = 5, target: int = 3, alpha: float = 0.5, **_) -> Dataset:
    """Focused flip whose images are also blended toward the target class mean.

    Kept as a negative result: in our tests, editing pixels made the
    attack weaker than the pure label flip.
    """
    out = focused_flip(data, poison_rate, seed, source=source, target=target)
    changed = np.flatnonzero(out.labels != data.labels)
    cents = class_centroids(data)
    mix = (1 - alpha) * out.flat[changed] + alpha * cents[target]
    out.images[changed] = mix.reshape(-1, 1, 28, 28).astype(np.float32)
    return out
