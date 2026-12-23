"""Reads ``label_split.yaml``: which labelled brains may judge a warp, and which chose it."""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from pathlib import Path


@cache
def brain_sides() -> dict[str, str]:
    """Brain id -> ``"tune"`` or ``"test"``."""
    import yaml

    text = (Path(__file__).parent / "label_split.yaml").read_text()
    split = yaml.safe_load(text)["datasets"]
    return {b: side for d in split.values() for side in ("tune", "test") for b in d[side]}


def may_judge(brains: Iterable[object]) -> bool:
    """Whether no setting can have been chosen on any of these. A brain the split does not
    name was never offered to the tuner."""
    sides = brain_sides()
    return all(sides.get(str(b)) != "tune" for b in brains)
