"""Single-run ICA recipes: registry, defaults and how the CLI reads them."""

from __future__ import annotations

import argparse

import pytest

from fastfuncstuff.decomposition.recipes import (
    DEFAULT_RECIPE,
    RECIPE_NAMES,
    _recipes,
    get_recipe,
)
from fastfuncstuff.decomposition.varnorm import THRESHOLD_KEEP_Z, THRESHOLD_SIGNAL_RANK


def test_names_tuple_matches_the_registry():
    # RECIPE_NAMES feeds argparse without importing varnorm; it must not drift.
    assert tuple(_recipes()) == RECIPE_NAMES
    assert DEFAULT_RECIPE in RECIPE_NAMES


def test_default_and_unknown():
    assert get_recipe(None).name == "melodic"
    with pytest.raises(ValueError, match="unknown ICA recipe"):
        get_recipe("spm")


def test_melodic_recipe_pieces():
    r = get_recipe("melodic")
    assert (r.varnorm_rank, r.varnorm_keep_z) == (THRESHOLD_SIGNAL_RANK, THRESHOLD_KEEP_Z)
    assert (r.sample_size, r.order) == ("resels", "pica")
    f = get_recipe("ffs")
    assert (f.varnorm_rank, f.sample_size, f.order) == (None, "acf", "auto")


def test_cli_divisor_follows_the_recipe_and_varnorm_rank_overrides_it():
    from fastfuncstuff.cli.ica import _resolve_single_run_recipe

    ns = argparse.Namespace(recipe="melodic", varnorm_rank=None)
    assert _resolve_single_run_recipe(ns) == (THRESHOLD_SIGNAL_RANK, THRESHOLD_KEEP_Z)
    assert _resolve_single_run_recipe(argparse.Namespace(recipe="ffs", varnorm_rank=None)) == (
        None,
        None,
    )
    assert _resolve_single_run_recipe(argparse.Namespace(recipe="melodic", varnorm_rank=0)) == (
        None,
        None,
    )
