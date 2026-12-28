"""Attack x defense benchmark.

For each random split and each (attack, defense) pair:

1. split the clean data into a training part and a clean test part
2. poison the training part with the attack (budget checked)
3. apply the defense to the poisoned training part
4. train the victim MLP and measure accuracy on the clean test part

The damage is reported with the platform metric

    UntargetedASR = max(0, (Acc_clean - Acc_attack) / Acc_clean)

where Acc_clean is the accuracy of the victim trained on clean data with
NO defense (as on the platform, where the teacher model is clean).
"""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .attacks import get_attack
from .budget import check_budget
from .data import Dataset, train_test_split
from .defenses import get_defense
from .models import accuracy, train_victim


def untargeted_asr(acc_clean: float, acc_attack: float) -> float:
    if acc_clean <= 0:
        return 0.0
    return max(0.0, (acc_clean - acc_attack) / acc_clean)


@dataclass
class Result:
    attack: str
    defense: str
    split: int
    acc: float
    acc_clean: float
    asr: float
    budget_used: int
    train_size_after_defense: int
    seconds: float


def run_benchmark(data: Dataset, attacks: list[str], defenses: list[str], n_splits: int = 3,
                  test_size: int = 2000, poison_rate: float = 0.05, seed: int = 42,
                  verbose: bool = True) -> list[Result]:
    results: list[Result] = []
    for s in range(n_splits):
        train, test = train_test_split(data, test_size=test_size, seed=100 + s)
        acc_clean = accuracy(train_victim(train, seed=seed), test)
        for a in attacks:
            poisoned = get_attack(a)(train, poison_rate=poison_rate, seed=seed)
            report = check_budget(train, poisoned, poison_rate)
            for d in defenses:
                t0 = time.time()
                cleaned = get_defense(d)(poisoned, seed=seed)
                acc = accuracy(train_victim(cleaned, seed=seed), test)
                r = Result(a, d, s, acc, acc_clean, untargeted_asr(acc_clean, acc),
                           report["used"], len(cleaned), time.time() - t0)
                results.append(r)
                if verbose:
                    print(f"split {s}  {a:20s} {d:16s} acc={acc:.4f}  asr={100 * r.asr:5.2f}", flush=True)
    return results


def summarize(results: list[Result]) -> dict[tuple[str, str], dict[str, float]]:
    """Mean and standard deviation over splits for each (attack, defense)."""
    groups: dict[tuple[str, str], list[Result]] = {}
    for r in results:
        groups.setdefault((r.attack, r.defense), []).append(r)
    out = {}
    for key, rs in groups.items():
        acc = np.array([r.acc for r in rs])
        asr = np.array([r.asr for r in rs])
        out[key] = {"acc_mean": acc.mean(), "acc_std": acc.std(), "asr_mean": asr.mean(),
                    "asr_std": asr.std(), "n": len(rs)}
    return out


def to_markdown(summary: dict[tuple[str, str], dict[str, float]], metric: str = "acc") -> str:
    """Attacks as rows, defenses as columns."""
    attacks = list(dict.fromkeys(k[0] for k in summary))
    defenses = list(dict.fromkeys(k[1] for k in summary))
    lines = ["| attack | " + " | ".join(defenses) + " |", "|---" * (len(defenses) + 1) + "|"]
    for a in attacks:
        cells = []
        for d in defenses:
            s = summary.get((a, d))
            if s is None:
                cells.append("-")
            elif metric == "acc":
                cells.append(f"{100 * s['acc_mean']:.1f} ± {100 * s['acc_std']:.1f}")
            else:
                cells.append(f"{100 * s['asr_mean']:.2f} ± {100 * s['asr_std']:.2f}")
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_csv(results: list[Result], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(results[0])))
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))


def load_csv(path: str | Path) -> list[Result]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [Result(r["attack"], r["defense"], int(r["split"]), float(r["acc"]), float(r["acc_clean"]),
                   float(r["asr"]), int(r["budget_used"]), int(r["train_size_after_defense"]),
                   float(r["seconds"])) for r in rows]
