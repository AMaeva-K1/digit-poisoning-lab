"""Figures for reports: accuracy chart, confusion matrix, image grid."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import Dataset


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def accuracy_chart(summary: dict, path: str | Path, title: str = "Accuracy on clean test data") -> None:
    """Grouped bars: one group per attack, one bar per defense."""
    plt = _plt()
    attacks = list(dict.fromkeys(k[0] for k in summary))
    defenses = list(dict.fromkeys(k[1] for k in summary))
    width = 0.8 / len(defenses)
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(attacks)), 3.6))
    for j, d in enumerate(defenses):
        means = [100 * summary[(a, d)]["acc_mean"] if (a, d) in summary else np.nan for a in attacks]
        stds = [100 * summary[(a, d)]["acc_std"] if (a, d) in summary else 0 for a in attacks]
        x = np.arange(len(attacks)) + (j - (len(defenses) - 1) / 2) * width
        ax.bar(x, means, width, yerr=stds, capsize=2, label=d)
    ax.set_xticks(np.arange(len(attacks)))
    ax.set_xticklabels(attacks, rotation=20, ha="right")
    ax.set_ylabel("accuracy (%)")
    lo = min(100 * v["acc_mean"] for v in summary.values())
    ax.set_ylim(max(0, lo - 5), 100)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=len(defenses))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def confusion_heatmap(matrix: np.ndarray, path: str | Path, title: str = "Confusion matrix") -> None:
    plt = _plt()
    norm = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            if norm[i, j] >= 0.05:
                ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def poisoned_examples(clean: Dataset, poisoned: Dataset, path: str | Path, n: int = 16) -> None:
    """Show modified samples with their original and new labels."""
    plt = _plt()
    changed = np.flatnonzero((clean.labels != poisoned.labels)
                             | np.any(clean.flat != poisoned.flat, axis=1))[:n]
    if len(changed) == 0:
        return
    cols = min(8, len(changed))
    rows = int(np.ceil(len(changed) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.2 * cols, 1.45 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), changed):
        ax.imshow(poisoned.images[i, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{clean.labels[i]}→{poisoned.labels[i]}", fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
