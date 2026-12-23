"""The record of which labelled brains choose settings and which judge them."""

from __future__ import annotations

from pathlib import Path

import yaml

import fastfuncstuff.benchmark as bench

SPLIT = yaml.safe_load((Path(bench.__file__).parent / "label_split.yaml").read_text())["datasets"]

# Settings were chosen on these before the split was drawn; they can never judge.
SPENT = {"Mindboggle101": {"Afterthought-1", "HLN-12-11", "MMRR-21-20"}}
# Two scans of one person must not sit on both sides.
SAME_PERSON = [("NKI-RS-22-3", "NKI-TRT-20-5"), ("NKI-RS-22-14", "NKI-TRT-20-14")]


def test_no_brain_both_chooses_and_judges():
    for name, d in SPLIT.items():
        tune, test = set(d["tune"]), set(d["test"])
        assert not tune & test, name
        assert len(tune) == len(d["tune"]) and len(test) == len(d["test"]), name
        assert len(tune) >= 4 and len(test) >= 4, name  # both sides stay diverse
        assert not SPENT.get(name, set()) & test, name
        for a, b in SAME_PERSON:
            assert not ({a, b} & tune and {a, b} & test), name


def test_pairs_are_drawn_from_brains_that_never_chose_a_setting():
    from fastfuncstuff.benchmark.checks.warp_pair import WarpPairCheck
    from fastfuncstuff.benchmark.label_split import may_judge

    cohort = [
        {"id": f"na{i:02d}", "image": f"{i}.nii.gz", "labels": f"{i}_seg.nii.gz"}
        for i in range(1, 17)
    ]
    units = WarpPairCheck().plan({"dataset_id": "NIREP16", "cohort": cohort}, None, 48)
    held = {b for b in SPLIT["NIREP"]["test"]}
    assert len(units) == len(held) * (len(held) - 1)
    assert all({k["src"], k["base"]} <= held for k, _ in units)
    assert not may_judge(["na05", "na01"]) and may_judge(["na05", "a brain nobody tuned on"])
