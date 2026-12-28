"""Reproduce the figures of the report from a benchmark run.

    python scripts/make_figures.py --data path/to/train.npz --results results/ --out figures/

Produces:
  figures/accuracy.png            accuracy of every attack under every defense
  figures/confusion_clean.png     confusion matrix, model trained on clean data
  figures/confusion_focused.png   confusion matrix, model trained on focused-flip data
  figures/poisoned_examples.png   examples of relabelled training images
  figures/audit.json              audit of the clean and the poisoned training sets
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installing

from poisonlab import load_npz, train_test_split
from poisonlab.attacks import focused_flip
from poisonlab.audit import full_report
from poisonlab.evaluate import load_csv, summarize
from poisonlab.models import confusion, train_victim
from poisonlab.plots import accuracy_chart, confusion_heatmap, poisoned_examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = Path(args.results) / "results.csv"
    if csv_path.exists():
        accuracy_chart(summarize(load_csv(csv_path)), out / "accuracy.png")

    data = load_npz(args.data)
    train, test = train_test_split(data, test_size=2000, seed=100)
    poisoned = focused_flip(train, poison_rate=0.05, seed=args.seed)

    clean_model = train_victim(train, seed=args.seed)
    poison_model = train_victim(poisoned, seed=args.seed)
    confusion_heatmap(confusion(clean_model, test), out / "confusion_clean.png", "Trained on clean data")
    confusion_heatmap(confusion(poison_model, test), out / "confusion_focused.png", "Trained on focused flip 5→3")
    poisoned_examples(train, poisoned, out / "poisoned_examples.png", n=16)

    audit = {"clean": full_report(train, args.seed), "focused_flip": full_report(poisoned, args.seed)}
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    print(f"figures written to {out}/")


if __name__ == "__main__":
    main()
