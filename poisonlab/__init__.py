"""poisonlab: a small, reproducible toolkit to study training-data poisoning
on handwritten-digit classification (MNIST-style 28x28 images).

The toolkit has four independent parts that can be used on their own:

* ``poisonlab.attacks``   -- budget-limited poisoning attacks
* ``poisonlab.defenses``  -- data cleaning / robust-training defenses
* ``poisonlab.evaluate``  -- attack x defense benchmark with the ASR metric
* ``poisonlab.audit``     -- inspection tools that look for signs of poisoning

Everything is NumPy + scikit-learn, runs on a laptop CPU and is seeded.
"""

from .data import Dataset, load_npz, save_npz, train_test_split
from .budget import poison_budget, count_modified, check_budget
from .attacks import ATTACKS, get_attack, list_attacks
from .defenses import DEFENSES, get_defense, list_defenses

__version__ = "1.0.0"

__all__ = [
    "Dataset",
    "load_npz",
    "save_npz",
    "train_test_split",
    "poison_budget",
    "count_modified",
    "check_budget",
    "ATTACKS",
    "get_attack",
    "list_attacks",
    "DEFENSES",
    "get_defense",
    "list_defenses",
    "__version__",
]
