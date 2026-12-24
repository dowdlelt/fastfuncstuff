"""Single-run ICA recipes: registry, defaults and how the CLI reads them."""

from __future__ import annotations

import argparse

import numpy as np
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


def test_a_two_component_run_finishes(tmp_path, monkeypatch):
    # The summary line printed three shares, so a run with an order of 2 died after its fit
    # (ds003469 sub-127, EPYC endless 12-24).
    import nibabel as nib
    from scipy.ndimage import gaussian_filter

    from fastfuncstuff.cli import ica

    rng = np.random.default_rng(0)
    t = np.stack([np.sin(np.arange(60) / 4), rng.laplace(size=60)])
    maps = rng.laplace(size=(12, 12, 10, 2))
    # smoothed in space: the CLI's smoothness estimate refuses white maps
    y = 100 + gaussian_filter(30 * maps @ t + rng.normal(size=(12, 12, 10, 60)), (1, 1, 1, 0))
    src = tmp_path / "bold.nii.gz"
    nib.save(nib.Nifti1Image(y.astype(np.float32), np.eye(4) * 3), src)
    argv = ["ffs_ica", "-input", str(src), "-no_auto_mask", "-tr", "2", "-num_comps", "2",
            "-prefix", str(tmp_path / "ica"), "-device", "cpu"]  # fmt: skip
    monkeypatch.setattr("sys.argv", argv)
    assert not ica.main()
