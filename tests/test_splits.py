"""Tests for c4.eval.splits (the dev/final test-set partition)."""

from __future__ import annotations

from pathlib import Path

import pytest

from c4.eval.splits import DEV_SIZE, load_split, split_dev_final
from c4.eval.testset import load_testset

SMOKE_TESTSET = Path("data/testset_smoke.jsonl")


@pytest.fixture(scope="module")
def records():
    if not SMOKE_TESTSET.exists():
        pytest.skip(f"{SMOKE_TESTSET} not found")
    return load_testset(SMOKE_TESTSET)


def test_dev_final_partition_is_exact(records):
    dev, final = split_dev_final(records, dev_size=90, seed=0)
    dev_keys = {r["moves"] for r in dev}
    final_keys = {r["moves"] for r in final}
    assert len(dev) == 90
    assert not (dev_keys & final_keys)
    assert (dev_keys | final_keys) == {r["moves"] for r in records}


def test_split_is_deterministic(records):
    dev1, final1 = split_dev_final(records, dev_size=90, seed=0)
    dev2, final2 = split_dev_final(records, dev_size=90, seed=0)
    assert [r["moves"] for r in dev1] == [r["moves"] for r in dev2]
    assert [r["moves"] for r in final1] == [r["moves"] for r in final2]


def test_load_split_all_equals_full_testset():
    records = load_split(SMOKE_TESTSET, split="all")
    full = load_testset(SMOKE_TESTSET)
    assert len(records) == len(full)


def test_load_split_default_is_final_and_disjoint_from_dev():
    final = load_split(SMOKE_TESTSET, split="final", dev_size=90)
    dev = load_split(SMOKE_TESTSET, split="dev", dev_size=90)
    assert not ({r["moves"] for r in final} & {r["moves"] for r in dev})


def test_default_dev_size_constant():
    assert DEV_SIZE == 1000
