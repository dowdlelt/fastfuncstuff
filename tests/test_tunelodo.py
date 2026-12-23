"""Several cohorts in one study: surface measures, the shared settings, leave one out."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastfuncstuff.processing.tunelodo import ALL, _complete, _pair_scores, choose, leave_one_out
from fastfuncstuff.processing.tunestore import BASELINE, TrialStore


def _blobs(shift=0):
    lab = np.zeros((30, 34, 38), dtype=np.int32)
    lab[4:14, 5:20, 6 + shift : 20 + shift] = 1
    lab[16:28, 8:30, 10:30] = 5
    lab[20:24, 12:16, 12:16] = 7
    return lab


def test_surface_summary_matches_the_benchmark():
    from fastfuncstuff.benchmark.checks.warp_pair import boundary_distances
    from fastfuncstuff.processing.metrics import label_surface_summary

    a = _blobs()
    b = np.roll(_blobs(3), 1, axis=1)
    hd, sd = boundary_distances(a, b, np.array([1, 5, 7]), spacing=(1.5, 0.9, 0.8))
    got = label_surface_summary(torch.from_numpy(a), torch.from_numpy(b), (0.8, 0.9, 1.5))
    assert got["hd95"] == pytest.approx(hd.mean(), rel=1e-4)
    assert got["assd"] == pytest.approx(sd.mean(), rel=1e-4)
    assert got["avd"] == pytest.approx(0.0, abs=1e-6)  # moved, not resized


def test_volume_difference_counts_a_lost_label_fully():
    from fastfuncstuff.processing.metrics import label_surface_summary

    a = _blobs()
    b = np.where(a == 7, 0, a)
    got = label_surface_summary(torch.from_numpy(a), torch.from_numpy(b))
    assert got["avd"] == pytest.approx(1 / 3, abs=0.02)
    assert np.isfinite(got["hd95"])


def test_panel_stays_inside_each_dataset(tmp_path):
    from fastfuncstuff.processing.cohort import dataset_panel

    for d, n in (("A", 6), ("B", 3)):
        (tmp_path / d).mkdir()
        for i in range(n):
            for suffix in ("", "_seg"):
                (tmp_path / d / f"{d.lower()}{i}{suffix}.nii.gz").touch()
    pairs = dataset_panel([tmp_path / "A", tmp_path / "B"], per_dataset=4)
    assert [p.name.split("/")[0] for p in pairs] == ["A"] * 4 + ["B"] * 4
    for p in pairs:
        assert f"/{p.name[0]}/" in p.base and f"/{p.name[0]}/" in p.source and p.base != p.source
    with pytest.raises(ValueError, match="distinct"):
        dataset_panel([tmp_path / "A", tmp_path / "A"])
    (tmp_path / "B" / "SEALED").touch()
    with pytest.raises(ValueError, match="sealed"):
        dataset_panel([tmp_path / "A", tmp_path / "B"])


def test_pyramid_in_mm_is_the_default_at_1mm():
    from fastfuncstuff.cli import optiwarp as cli
    from fastfuncstuff.processing.formwarp import SynConfig
    from fastfuncstuff.processing.optiwarp import OptiwarpConfig
    from fastfuncstuff.processing.tunespec import config_in_voxel_units, render_command
    from fastfuncstuff.processing.tunewarp import _apply_config

    one = (1.0, 1.0, 1.0)
    for backend, cls, size in (("optiwarp_hs", OptiwarpConfig, 4.0), ("formwarp", SynConfig, 8.0)):
        cfg = cls()
        _apply_config(cfg, backend, config_in_voxel_units(backend, {"coarsest": size}, one))
        assert cfg == cls()
    fine = config_in_voxel_units("optiwarp_hs", {"coarsest": 8.0}, (0.7, 0.7, 0.7))["coarsest"]
    assert fine["shrink_factors"] == (11, 6, 3, 1)
    assert fine["iterations"] == (300, 300, 210, 120)

    # The printed command is the fit that ran.
    cmd = render_command("optiwarp_hs", "b", "s", "p", {"coarsest": 8.0}, voxdims=(0.7,) * 3)
    parsed = cli._build_config(cli.parse_args([*cmd[1:], "-verb", "0"]))
    assert parsed.shrink_factors == fine["shrink_factors"]
    assert parsed.smoothing_sigmas == pytest.approx(fine["smoothing_sigmas"], rel=1e-5)


def test_metric_knob_replaces_the_recipe_metric():
    from fastfuncstuff.processing.tunespec import RECIPES, render_command

    recipe = RECIPES["datasets_T1"]
    cmd = render_command("formwarp", "b", "s", "p", {"metric": "cc"}, recipe)
    assert cmd.count("-metric") == 1 and cmd[cmd.index("-metric") + 1] == "cc"


def test_spread_settings_are_fixed_in_advance_and_nested():
    from fastfuncstuff.processing.tunespec import RECIPES
    from fastfuncstuff.processing.tunewarp import spread_configs

    recipe = RECIPES["datasets_T1"]
    few = spread_configs(recipe, "optiwarp_hs", 8)
    many = spread_configs(recipe, "optiwarp_hs", 20)
    assert few[0] == {} and many[:8] == few  # a bigger study reuses the smaller one's fits
    assert len({repr(sorted(c.items())) for c in many}) == 20


def test_spread_settings_use_the_middle_of_each_ladder():
    from collections import Counter

    from fastfuncstuff.processing.tunespec import RECIPES, resolve_tunable
    from fastfuncstuff.processing.tunewarp import spread_configs

    recipe = RECIPES["datasets_T1"]
    drawn = [c for c in spread_configs(recipe, "optiwarp_demons", 24) if c]
    for p in resolve_tunable(recipe, "optiwarp_demons"):
        n = Counter(c[p.key] for c in drawn if p.key in c)
        # Farthest-point picks alone gave 0 of 24 to total_sigma 0.75 and 1.0 mm.
        assert min(n[v] for v in p.values) >= 4, (p.key, n)


def test_recipe_ladders_replace_the_general_ones_for_that_recipe_only():
    from fastfuncstuff.processing.tunespec import RECIPES, find_param, resolve_tunable
    from fastfuncstuff.processing.tunewarp import spread_configs

    recipe = RECIPES["datasets_T1"]
    for name in recipe.ladders:
        assert name in recipe.tune and find_param(name)  # a typo here would do nothing, silently
    for backend in ("optiwarp_hs", "optiwarp_demons", "optiwarp_lk", "optiwarp_gradient"):
        ladder = {p.key: p.values for p in resolve_tunable(recipe, backend)}["total_sigma"]
        # Presets come along whatever the ladder; everything drawn must stay on it.
        off = [
            c for c in spread_configs(recipe, backend, 24) if c.get("total_sigma", 1) not in ladder
        ]
        assert len(off) <= 1
    general = {p.key: p.values for p in resolve_tunable(RECIPES["MNI_T1"], "optiwarp_hs")}
    assert general["total_sigma"] == find_param("optiwarp.total_sigma").values


def test_match_sigma_reaches_the_engine_in_voxels():
    from fastfuncstuff.processing.optiwarp import OptiwarpConfig
    from fastfuncstuff.processing.tunespec import config_in_voxel_units

    assert hasattr(OptiwarpConfig(), "match_sigma")
    vox = config_in_voxel_units("optiwarp_hs", {"match_sigma": 6.0}, (0.5,) * 3)
    assert vox == {"match_sigma": pytest.approx(12.0)}


def _store(tmp_path, dice, margin=None, bending=None):
    """``dice[config][cohort]`` for two pairs per cohort, plus an affine-only row."""
    store = TrialStore(tmp_path / "trials.json")
    for cohort in next(iter(dice.values())):
        for k in range(2):
            pair = f"{cohort}/p{k}"
            store.add(BASELINE, pair, {}, [], scores={"dice": 0.6})
            for c, by in dice.items():
                store.add(
                    "formwarp",
                    pair,
                    {"grad_step": c},
                    [],
                    scores={"dice": 1 - by[cohort] + 0.001 * k},
                    margin=(margin or {}).get((c, cohort), 1.0),
                    warpqc={"bending_energy": (bending or {}).get(c, 1.0)},
                )
    return store


def test_held_out_dataset_has_no_say(tmp_path):
    dice = {
        0.1: {"A": 0.50, "B": 0.50, "C": 0.40},
        0.2: {"A": 0.40, "B": 0.40, "C": 0.60},
        0.3: {"A": 0.30, "B": 0.30, "C": 0.30},
    }
    # Folding on C must not count against 0.1 when C is the one held out.
    store = _store(tmp_path, dice, margin={(0.1, "C"): -1.0})
    rows = {r.held_out: r for r in leave_one_out(store, "formwarp", ["dice"])}
    c = rows["C"]
    assert c.label == "grad_step=0.1" and c.n_failed == 2
    assert 1 - c.scores["dice"]["chosen"] == pytest.approx(0.40, abs=1e-3)
    assert 1 - c.scores["dice"]["best"] == pytest.approx(0.60, abs=1e-3)
    assert c.scores["dice"]["affine"] == pytest.approx(0.6)
    assert rows["A"].label == "grad_step=0.2"  # 0.1 folds on C, which now votes
    assert set(rows) == {"A", "B", "C", ALL}


def test_a_tie_goes_to_the_smoother_warp(tmp_path):
    store = TrialStore(tmp_path / "t.json")
    for p in range(8):
        for c, bend in ((0.1, 50.0), (0.2, 1.0), (0.3, 1.0)):
            d = 0.9 if c == 0.3 else 0.5 + 0.01 * (-1) ** p * (c == 0.1)
            store.add(
                "formwarp",
                f"A/p{p}",
                {"grad_step": c},
                [],
                scores={"dice": d - 0.0005 * (c == 0.1)},
                margin=1.0,
                warpqc={"bending_energy": bend},
            )
    table = _complete(store.trials)
    pick = choose(table, _pair_scores(table, ["dice"]), ["A"])
    assert table[pick]["A/p0"].config == {"grad_step": 0.2}


def test_unfinished_settings_are_left_out(tmp_path):
    store = _store(tmp_path, {0.1: {"A": 0.5, "B": 0.5}, 0.2: {"A": 0.4, "B": 0.4}})
    store.add("formwarp", "A/p0", {"grad_step": 0.9}, [], scores={"dice": 0.0}, margin=1.0)
    rows = leave_one_out(store, "formwarp", ["dice"])
    assert all(r.label == "grad_step=0.1" for r in rows)


def test_whole_study_runs_on_native_grids(tmp_path, monkeypatch):
    """Affine-only and warped rows both carry labels from the source's own grid."""
    import nibabel as nib

    from fastfuncstuff.cli import tunewarp as cli
    from fastfuncstuff.processing import tunewarp as engine

    def brain(shape, centre):
        g = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
        r = sum(((x - c) / s) ** 2 for x, c, s in zip(g, centre, (9, 11, 8), strict=True)) ** 0.5
        return np.clip(1.2 - r, 0, None) * 100, (r < 0.6) + 2 * ((r >= 0.6) & (r < 1.0))

    for d in ("A", "B"):
        (tmp_path / d).mkdir()
        for i, shape in enumerate([(30, 34, 28), (32, 34, 26)]):
            img, lab = brain(shape, [n / 2 for n in shape])
            aff = np.diag([4.0, 4, 4, 1])
            aff[:3, 3] = [-2.0 * n for n in shape]
            nib.save(nib.Nifti1Image(img.astype("f4"), aff), tmp_path / d / f"s{i}.nii.gz")
            nib.save(nib.Nifti1Image(lab.astype("i2"), aff), tmp_path / d / f"s{i}_seg.nii.gz")

    monkeypatch.setitem(
        engine.DRIVERS,
        "formwarp",
        lambda base, source, *a: (source, tuple(torch.zeros_like(base) for _ in range(3)), []),
    )
    args = ["-type", "datasets_T1", "-search", "spread", "-allineate", "-device", "cpu"]
    args += ["-cohort", str(tmp_path / "A"), str(tmp_path / "B"), "-pairs", "1"]
    args += ["-backend", "formwarp", "-n_configs", "2", "-out", str(tmp_path / "o"), "-verb", "0"]
    assert cli.main(args) == 0
    store = TrialStore(tmp_path / "o" / "trials.json")
    for t in store.trials:  # an identity warp is the affine alone, so the rows must agree
        base = next(b for b in store.trials if b.backend == BASELINE and b.subject == t.subject)
        assert t.scores["dice"] == pytest.approx(base.scores["dice"]) and t.scores["dice"] < 0.2
    n = len(store.trials)
    assert cli.main(args) == 0 and len(TrialStore(store.path).trials) == n  # nothing refit


def test_datasets_recipe_default_row_is_the_tools_own_metric():
    # It forced lpa on formwarp, so "beats the default" compared against nobody's default.
    from fastfuncstuff.processing.formwarp import SynConfig
    from fastfuncstuff.processing.tunespec import BACKENDS, RECIPES, _metric_for

    assert _metric_for(BACKENDS["formwarp"], RECIPES["datasets_T1"]) == SynConfig().metric


def test_affine_only_labels_keep_codes_above_255():
    # Mindboggle's 2035 wrapped to 243, and its affine-only Dice read 0.
    from types import SimpleNamespace

    from fastfuncstuff.processing.tunewarp import _affine_only_labels

    lab = torch.full((4, 4, 4), 2035.0)
    ref = SimpleNamespace(brain=lab, transport_labels_through=lambda seg, field, aff: seg)
    assert _affine_only_labels(ref, lab, None).unique().tolist() == [2035]
