"""Command-line interface.

    python -m poisonlab list
    python -m poisonlab attack   --data train.npz --attack focused_flip --out poisoned.npz
    python -m poisonlab defend   --data poisoned.npz --defense knn_relabel --out cleaned.npz
    python -m poisonlab audit    --data poisoned.npz
    python -m poisonlab evaluate --data train.npz --attacks random_flip focused_flip \
                                 --defenses none shift_augment --splits 3 --out results/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .attacks import get_attack, list_attacks
from .budget import check_budget
from .data import load_npz, load_openml_mnist, save_npz
from .defenses import get_defense, list_defenses


def _load(args) -> "object":
    if args.data == "openml":
        return load_openml_mnist(n=args.openml_size)
    return load_npz(args.data)


def _params(pairs: list[str] | None) -> dict:
    """Parse KEY=VALUE pairs; values are read as JSON when possible."""
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"bad --param '{p}', expected KEY=VALUE")
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def cmd_list(args) -> int:
    print("attacks :", ", ".join(list_attacks()))
    print("defenses:", ", ".join(list_defenses()))
    return 0


def cmd_attack(args) -> int:
    data = _load(args)
    poisoned = get_attack(args.attack)(data, poison_rate=args.rate, seed=args.seed, **_params(args.param))
    report = check_budget(data, poisoned, args.rate)
    save_npz(args.out, poisoned)
    print(json.dumps(report, indent=2))
    print(f"saved {args.out}")
    return 0


def cmd_defend(args) -> int:
    data = _load(args)
    cleaned = get_defense(args.defense)(data, seed=args.seed, **_params(args.param))
    save_npz(args.out, cleaned)
    print(f"{len(data)} samples in, {len(cleaned)} samples out; saved {args.out}")
    return 0


def cmd_audit(args) -> int:
    from .audit import full_report

    print(json.dumps(full_report(_load(args), seed=args.seed), indent=2))
    return 0


def cmd_evaluate(args) -> int:
    from .evaluate import run_benchmark, save_csv, summarize, to_markdown
    from .plots import accuracy_chart

    data = _load(args)
    results = run_benchmark(data, args.attacks, args.defenses, n_splits=args.splits,
                            test_size=args.test_size, poison_rate=args.rate, seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(results, out / "results.csv")
    summary = summarize(results)
    md = ("## Accuracy on clean test data (%)\n\n" + to_markdown(summary, "acc")
          + "\n\n## Untargeted ASR (%)\n\n" + to_markdown(summary, "asr") + "\n")
    (out / "summary.md").write_text(md)
    accuracy_chart(summary, out / "accuracy.png")
    print("\n" + md)
    print(f"results written to {out}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="poisonlab", description="Data poisoning lab for digit classification")
    p.add_argument("--version", action="version", version=f"poisonlab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, data_required=True):
        sp.add_argument("--data", required=data_required,
                        help="path to a .npz file with images/labels, or 'openml' to download MNIST")
        sp.add_argument("--openml-size", type=int, default=10000)
        sp.add_argument("--seed", type=int, default=42)

    sub.add_parser("list", help="list available attacks and defenses").set_defaults(fn=cmd_list)

    sp = sub.add_parser("attack", help="poison a dataset")
    common(sp)
    sp.add_argument("--attack", required=True, choices=list_attacks())
    sp.add_argument("--rate", type=float, default=0.05, help="poison rate (budget), default 0.05")
    sp.add_argument("--param", nargs="*", help="extra attack parameters, KEY=VALUE")
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_attack)

    sp = sub.add_parser("defend", help="clean a possibly poisoned dataset")
    common(sp)
    sp.add_argument("--defense", required=True, choices=list_defenses())
    sp.add_argument("--param", nargs="*", help="extra defense parameters, KEY=VALUE")
    sp.add_argument("--out", required=True)
    sp.set_defaults(fn=cmd_defend)

    sp = sub.add_parser("audit", help="look for signs of poisoning")
    common(sp)
    sp.set_defaults(fn=cmd_audit)

    sp = sub.add_parser("evaluate", help="run the attack x defense benchmark")
    common(sp)
    sp.add_argument("--attacks", nargs="+", default=["none", "random_flip", "focused_flip"])
    sp.add_argument("--defenses", nargs="+", default=["none", "shift_augment"])
    sp.add_argument("--splits", type=int, default=3)
    sp.add_argument("--test-size", type=int, default=2000)
    sp.add_argument("--rate", type=float, default=0.05)
    sp.add_argument("--out", default="results")
    sp.set_defaults(fn=cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
