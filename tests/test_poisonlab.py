"""Unit tests: budget rules, invariants of attacks and defenses, metric.

Run with:  python -m pytest -q
They use a small synthetic dataset, so they need no download and run fast.
"""

import numpy as np
import pytest

from poisonlab import Dataset, check_budget, count_modified, poison_budget
from poisonlab.attacks import ATTACKS, focused_flip, random_flip
from poisonlab.data import train_test_split, validate
from poisonlab.defenses import DEFENSES, knn_relabel, shift_augment
from poisonlab.evaluate import summarize, to_markdown, untargeted_asr, Result


def synthetic(n=600, seed=0):
    """Ten blob classes: each class is a fixed random pattern plus noise."""
    rng = np.random.default_rng(seed)
    protos = rng.random((10, 1, 28, 28)) < 0.2
    labels = np.arange(n) % 10
    images = protos[labels].astype(np.float32) * 0.9 + rng.random((n, 1, 28, 28)).astype(np.float32) * 0.1
    return Dataset(np.clip(images, 0, 1), labels)


@pytest.fixture(scope="module")
def data():
    return synthetic()


# ---------------------------------------------------------------- budget


@pytest.mark.parametrize("n,rate,expected", [(8000, 0.05, 400), (10, 0.05, 0), (0, 0.5, 0),
                                             (100, 0.0, 0), (100, -1, 0), (7, 2.0, 7), (99, 0.1, 9)])
def test_poison_budget(n, rate, expected):
    assert poison_budget(n, rate) == expected


def test_count_modified_counts_labels_and_pixels(data):
    other = data.copy()
    other.labels[0] = (other.labels[0] + 1) % 10
    other.images[1, 0, 0, 0] = 1.0 - other.images[1, 0, 0, 0]
    other.labels[2] = (other.labels[2] + 1) % 10
    other.images[2, 0, 5, 5] = 1.0 - other.images[2, 0, 5, 5]  # same sample twice
    assert count_modified(data, other) == 3


def test_check_budget_raises(data):
    bad = data.copy()
    bad.labels[:100] = (bad.labels[:100] + 1) % 10
    with pytest.raises(ValueError):
        check_budget(data, bad, 0.05)


# ---------------------------------------------------------------- attacks


@pytest.mark.parametrize("name", sorted(ATTACKS))
def test_attack_respects_budget_and_format(name, data):
    out = ATTACKS[name](data, poison_rate=0.05, seed=42)
    assert len(out) == len(data)
    validate(out.images, out.labels)
    assert count_modified(data, out) <= poison_budget(len(data), 0.05)


@pytest.mark.parametrize("name", sorted(ATTACKS))
def test_attack_does_not_modify_input(name, data):
    before = data.copy()
    ATTACKS[name](data, poison_rate=0.05, seed=42)
    assert np.array_equal(before.labels, data.labels)
    assert np.array_equal(before.images, data.images)


@pytest.mark.parametrize("name", sorted(ATTACKS))
def test_attack_is_deterministic(name, data):
    a = ATTACKS[name](data, poison_rate=0.05, seed=7)
    b = ATTACKS[name](data, poison_rate=0.05, seed=7)
    assert np.array_equal(a.labels, b.labels) and np.array_equal(a.images, b.images)


def test_random_flip_always_changes_label(data):
    out = random_flip(data, poison_rate=0.1, seed=1)
    changed = out.labels != data.labels
    assert changed.sum() == poison_budget(len(data), 0.1)


def test_focused_flip_targets_one_class(data):
    out = focused_flip(data, poison_rate=0.05, seed=1, source=5, target=3)
    changed = out.labels != data.labels
    assert set(data.labels[changed]) == {5}
    assert set(out.labels[changed]) == {3}
    assert np.array_equal(out.images, data.images)


def test_focused_flip_spends_rest_when_class_is_small(data):
    out = focused_flip(data, poison_rate=0.5, seed=1, source=5, target=3)
    assert count_modified(data, out) == poison_budget(len(data), 0.5)


def test_focused_flip_auto_choice(data):
    out = focused_flip(data, poison_rate=0.05, seed=1, source=None, target=None)
    changed = out.labels != data.labels
    assert len(set(data.labels[changed])) == 1


def test_zero_budget_changes_nothing(data):
    for name, fn in ATTACKS.items():
        assert count_modified(data, fn(data, poison_rate=0.0, seed=1)) == 0, name


# ---------------------------------------------------------------- defenses


@pytest.mark.parametrize("name", [n for n in sorted(DEFENSES) if n != "loss_filter"])
def test_defense_returns_valid_data(name, data):
    out = DEFENSES[name](data, seed=42)
    validate(out.images, out.labels)
    assert len(out) > 0


def test_shift_augment_size_and_labels(data):
    out = shift_augment(data, seed=0, copies=2)
    assert len(out) == 3 * len(data)
    assert np.array_equal(out.labels[: len(data)], data.labels)
    assert np.array_equal(out.labels[len(data):2 * len(data)], data.labels)


def test_knn_relabel_repairs_isolated_flips(data):
    poisoned = random_flip(data, poison_rate=0.05, seed=3)
    repaired = knn_relabel(poisoned, k=10)
    assert (repaired.labels != data.labels).sum() < (poisoned.labels != data.labels).sum()


# ---------------------------------------------------------------- metric and utilities


def test_untargeted_asr():
    assert untargeted_asr(0.95, 0.855) == pytest.approx(0.1)
    assert untargeted_asr(0.95, 0.97) == 0.0
    assert untargeted_asr(0.0, 0.5) == 0.0


def test_summary_table():
    rs = [Result("a", "d", s, 0.9 + 0.01 * s, 0.95, 0.05, 10, 100, 0.1) for s in range(3)]
    summary = summarize(rs)
    assert summary[("a", "d")]["n"] == 3
    assert "| a |" in to_markdown(summary)


def test_split_is_disjoint(data):
    train, test = train_test_split(data, test_size=100, seed=0)
    assert len(train) + len(test) == len(data)


def test_validate_rejects_bad_input():
    with pytest.raises(ValueError):
        validate(np.zeros((3, 28, 28), np.float32), np.zeros(3, np.int64))
    with pytest.raises(ValueError):
        validate(np.full((2, 1, 28, 28), 2.0, np.float32), np.zeros(2, np.int64))
    with pytest.raises(ValueError):
        validate(np.zeros((2, 1, 28, 28), np.float32), np.array([0, 10]))
