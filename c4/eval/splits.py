"""Train/eval split of the solver-labeled test set.

During AZ/TD training, a fixed 1000-position "dev" subset (see
``c4.eval.testset.sample_balanced_subset``, called with the training run's
``seed`` -- 0 for every config in this project) is evaluated at every
``eval_every`` checkpoint. Reporting final numbers on that same subset would
be a selection-bias risk (hyperparameters/fixes were iterated while staring
at exactly those 1000 positions). "final" is everything else in
testset_v1.jsonl (the remaining ~4000 positions) and is what every M6
report script uses by default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

from c4.eval.testset import load_testset, sample_balanced_subset

DEV_SIZE = 1000
DEV_SEED = 0  # matches every training config's `seed: 0`, used for eval_subset_size sampling

Split = str  # "all" | "dev" | "final"


def split_dev_final(
    records: list[dict], dev_size: int = DEV_SIZE, seed: int = DEV_SEED
) -> tuple[list[dict], list[dict]]:
    """(dev, final): dev is the exact subset used for monitoring during
    training (deterministic given the same records/size/seed); final is
    every other record, in original order."""
    dev = sample_balanced_subset(records, dev_size, seed=seed)
    dev_keys = {r["moves"] for r in dev}
    final = [r for r in records if r["moves"] not in dev_keys]
    return dev, final


def load_split(
    testset_path: Union[str, Path],
    split: Split = "final",
    dev_size: int = DEV_SIZE,
    seed: int = DEV_SEED,
) -> list[dict]:
    """Load testset_path and return the requested split ("all", "dev", or
    "final")."""
    records = load_testset(Path(testset_path))
    if split == "all":
        return records
    if split not in ("dev", "final"):
        raise ValueError(f"unknown split: {split!r} (expected 'all', 'dev', or 'final')")
    dev, final = split_dev_final(records, dev_size=dev_size, seed=seed)
    return dev if split == "dev" else final
