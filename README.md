# poisonlab: data poisoning for handwritten-digit classification

A small, reproducible toolkit to study **training-data poisoning** attacks and
defenses on MNIST-style digit classification. It was written for the
*AI Security and Ethics* course at Beijing Institute of Technology (BIT),
challenge A06 "Data Poisoning for Handwritten Digit Classification", attacker role.

The attacker may modify at most 5% of the training set. The victim model is
trained on the poisoned data and evaluated on a **clean** test set. The
defender does not know which samples were changed.

Everything runs on a laptop CPU in a few minutes, with NumPy and scikit-learn only.

## Main finding

Spreading the poison is weak; **concentrating it is strong**. Random label
flipping (the platform baseline) changes 5% of labels across all ten digits:
every class keeps ~95% correct labels and the model ignores the noise. The
`focused_flip` attack spends the same budget on one class: 400 of the 722
training images of "5" are relabelled "3", so the majority of the "5"s carries
the wrong label.

![accuracy](figures/accuracy.png)

Accuracy (%) on 2,000 clean held-out images, mean ± std over 3 random splits,
6,000 training images, budget 5% (300 samples):

| attack | none | shift_augment | knn_relabel | loss_filter | cluster_relabel |
|---|---|---|---|---|---|
| none (clean) | 94.3 ± 0.1 | 96.5 ± 0.3 | 90.9 ± 0.6 | 92.4 ± 0.1 | 93.2 ± 0.2 |
| random_flip (baseline) | 92.7 ± 0.4 | 94.4 ± 0.3 | 91.0 ± 0.4 | 92.6 ± 0.2 | 92.8 ± 0.6 |
| nearest_class_flip | 90.6 ± 0.4 | 92.7 ± 0.4 | 89.7 ± 0.5 | 89.9 ± 0.6 | 90.0 ± 1.0 |
| **focused_flip (ours)** | **88.2 ± 1.1** | **91.1 ± 0.9** | **84.4 ± 0.4** | **86.5 ± 0.6** | **87.2 ± 1.1** |
| multi_focused_flip | 92.3 ± 0.2 | 93.8 ± 1.5 | 89.3 ± 0.9 | 92.5 ± 0.3 | 91.8 ± 0.4 |
| gaussian_noise | 94.1 ± 0.3 | 96.5 ± 0.2 | 90.9 ± 0.4 | 92.2 ± 0.4 | 93.3 ± 0.2 |
| blend_flip | 93.9 ± 0.3 | 95.8 ± 0.2 | 81.2 ± 1.0 | 91.8 ± 0.1 | 93.0 ± 0.5 |

Observations:

* `focused_flip` is the strongest attack under every defense tested.
* Label-cleaning defenses (`knn_relabel`, `loss_filter`, `cluster_relabel`) do
  **not** undo it: when most "5"s are labelled "3", the neighbours of a real
  "5" are also labelled "3", so these defenses spread the wrong label further.
* Shift augmentation (the platform defense baseline) gives the best recovery,
  partly because it also makes the model better than the clean reference.
* Pixel perturbations (`gaussian_noise`, `blend_flip`) are much weaker than
  label flipping at the same budget.
* The attack is **visible**: the poisoned set has 913 "3"s and only 237 "5"s.
  A defender who checks class balance can detect it (`poisonlab audit`).

On the course platform, the submitted version (`platform/attack_blank.py`)
passed the official qualification and beat 1 of the 2 student defenses it met.

## Installation

```bash
git clone https://github.com/AMaeva-K1/digit-poisoning-lab.git
cd digit-poisoning-lab
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -e ".[test]"
```

## Data

The course data (`train.npz`, fixed MNIST partition) is not redistributed here.
Use your own copy with `--data path/to/train.npz`, or `--data openml` to
download MNIST from OpenML (network needed). A `.npz` file must contain
`images` (float32, `[N, 1, 28, 28]`, values in `[0, 1]`) and `labels` (int64, `[N]`).

## Usage

The toolkit has four independent functions, each usable from the command line
or from Python.

**1. Poison a dataset** (budget checked automatically)

```bash
poisonlab attack --data train.npz --attack focused_flip --rate 0.05 --out poisoned.npz
poisonlab attack --data train.npz --attack focused_flip --param source=2 target=3 --out p.npz
```

**2. Clean a dataset with a defense**

```bash
poisonlab defend --data poisoned.npz --defense knn_relabel --param k=10 --out cleaned.npz
```

**3. Audit a dataset for signs of poisoning**

```bash
poisonlab audit --data poisoned.npz
```

Reports class counts, the share of labels that disagree with their nearest
neighbours, and how much each class splits into two clusters.

**4. Benchmark attacks against defenses**

```bash
poisonlab evaluate --data train.npz \
    --attacks none random_flip focused_flip \
    --defenses none shift_augment knn_relabel loss_filter \
    --splits 3 --out results/
python scripts/make_figures.py --data train.npz --results results --out figures
```

Writes `results.csv`, `summary.md` and `accuracy.png`.

From Python:

```python
from poisonlab import load_npz, check_budget
from poisonlab.attacks import focused_flip
from poisonlab.models import train_victim, accuracy

data = load_npz("train.npz")
poisoned = focused_flip(data, poison_rate=0.05, seed=42)
print(check_budget(data, poisoned, 0.05))
```

`poisonlab list` shows every available attack and defense.

## Contents

| path | content |
|---|---|
| `poisonlab/attacks.py` | random, nearest-class, focused, multi-focused label flips; Gaussian, salt-and-pepper and blend perturbations |
| `poisonlab/defenses.py` | shift augmentation, kNN relabelling, loss filtering, cluster relabelling |
| `poisonlab/budget.py` | budget rule `N_modified <= floor(rate * N)` and checks |
| `poisonlab/models.py` | victim model: scikit-learn MLP (256, 128), as on the platform |
| `poisonlab/evaluate.py` | benchmark and the platform metric `UntargetedASR = max(0, (Acc_clean - Acc_attack) / Acc_clean)` |
| `poisonlab/audit.py` | poisoning detection statistics |
| `poisonlab/plots.py` | figures |
| `platform/attack_blank.py` | the exact code submitted to the course platform |
| `tests/` | 49 unit tests (`python -m pytest -q`) |

## Algorithm of the focused flip

1. Budget `B = floor(rate * N)`.
2. Choose a source class `s` and a target class `t` (default `5 → 3`; with
   `source=None`, the smallest class, and with `target=None`, the class with
   the closest mean image).
3. Draw `min(B, |class s|)` samples of class `s` uniformly without
   replacement (seeded) and set their label to `t`. Images are not changed.
4. If class `s` is smaller than `B`, spend the rest on random flips.

Why it works: random noise of rate `p` leaves every class with a correct
majority, so the model learns the right rule. If `B > |class s| / 2`, the
majority of class `s` is labelled `t`, and the empirical risk minimiser
predicts `t` for most images of `s`.

## Responsible use

This project is for teaching and for evaluating defenses. It reproduces
well-known attacks on a public benchmark and contains no code that targets a
real system. Its purpose is to show why training data must be checked
(provenance, label audits, class-balance monitoring) before training.

## References

* B. Biggio, B. Nelson, P. Laskov, "Poisoning attacks against support vector machines," ICML 2012.
* H. Xiao, H. Xiao, C. Eckert, "Adversarial label flips attack on support vector machines," ECAI 2012.
* N. Natarajan et al., "Learning with noisy labels," NeurIPS 2013.
* J. Steinhardt, P. W. Koh, P. Liang, "Certified defenses for data poisoning attacks," NeurIPS 2017.
* B. Tran, J. Li, A. Madry, "Spectral signatures in backdoor attacks," NeurIPS 2018.
* C. Northcutt, L. Jiang, I. Chuang, "Confident learning: estimating uncertainty in dataset labels," JAIR 2021.
* L. Fowl et al., "Adversarial examples make strong poisons," NeurIPS 2021.
* M. Goldblum et al., "Dataset security for machine learning: data poisoning, backdoor attacks, and defenses," IEEE TPAMI 2023.

## License

MIT, see `LICENSE`.

## AI assistance

Parts of the code and documentation were written with the help of an AI
assistant. All experiments were run and checked by the author.