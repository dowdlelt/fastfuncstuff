"""ffs_qwarp -qwarp_recipe: a named bundle of settings that explicit flags still override."""

from fastfuncstuff.cli.qwarp import _recipe_value, parse_args
from fastfuncstuff.processing.warp import QWARP_RECIPES, QwarpConfig

BASE = ["-base", "b.nii.gz", "-source", "s.nii.gz", "-prefix", "out"]
# CLI dest -> QwarpConfig field, for every field a recipe can set
DESTS = {"patch_sweep": "patch_sweep", "gn_stop": "gn_stop_rule", "optimizer": "optimizer", "polish_grad": "polish_grad",
         "lev0": "lev0_schedule", "ball": "ball_constraint", "incor_afni": "incor_afni",
         "weight_afni": "weight_afni", "background_band": "background_band",
         "gn_target": "gn_target", "gn_iters": "gn_iters", "penalty_carry": "penalty_carry",
         "penfac": "penalty_factor", "noneg": "noneg"}  # fmt: skip


def _resolved(args):
    return {field: _recipe_value(args, dest, field) for dest, field in DESTS.items()}


def test_every_recipe_field_has_a_flag():
    assert {f for r in QWARP_RECIPES.values() for f in r} <= set(DESTS.values())


def _fields(name):
    return {f: QWARP_RECIPES[name].get(f, getattr(QwarpConfig(), f)) for f in DESTS.values()}


def test_default_recipe_is_qwarpconfig():
    assert _resolved(parse_args(BASE)) == _fields("default")
    assert not QWARP_RECIPES["default"]


def test_afni_recipe_sets_its_fields_and_flags_win():
    got = _resolved(parse_args([*BASE, "-qwarp_recipe", "afni"]))
    assert got == _fields("afni")
    assert got["gn_target"] == "cost" and got["patch_sweep"] == "afni"
    over = _resolved(parse_args([*BASE, "-qwarp_recipe", "afni", "-gn_target", "patch",
                                 "-background_band", "15"]))  # fmt: skip
    assert over["gn_target"] == "patch" and over["background_band"] == 15
    assert over["patch_sweep"] == "afni"  # the rest of the recipe stays


def test_batch_job_line_recipe_applies_over_top_level_defaults():
    """Batch mode re-parses each job line on top of the top-level namespace; a recipe
    on the job line must still take effect for flags the top level left unset."""
    top = parse_args(BASE)
    job = parse_args([*BASE, "-qwarp_recipe", "afni"], top)
    assert _recipe_value(job, "gn_target", "gn_target") == "cost"


def test_no_y_displacement_also_stops_z_as_in_3dqwarp(capsys):
    from fastfuncstuff.cli.qwarp import _build_config

    def flags(*extra):
        return _build_config(parse_args([*BASE, *extra]), (1.0, 1.0, 1.0)).warp_flags

    assert flags("-noYdis") == 2
    assert flags("-noYdis", "-qwarp_recipe", "afni") == 6
    assert "switches z off" in capsys.readouterr().out
    assert flags("-noXdis", "-noZdis", "-qwarp_recipe", "afni") == 5
