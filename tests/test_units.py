"""Lengths with units, and the mask margin that uses them."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastfuncstuff.processing.mask import grow_mask
from fastfuncstuff.units import Length, parse_length, voxdims_from_affine


def test_lengths_convert_to_the_grid():
    assert parse_length("3mm", "vox").voxels((1.5, 1.5, 1.5)) == pytest.approx(2.0)
    assert parse_length("2vox", "mm").voxels((0.7, 0.7, 0.7)) == 2.0
    assert parse_length("3", "vox").voxels((1.5, 1.5, 1.5)) == 3.0
    assert parse_length("3", "mm").voxels((1.5, 1.5, 1.5)) == pytest.approx(2.0)
    for bad in ("3cm", "mm", "-1mm", "1.2.3"):
        with pytest.raises(ValueError):
            parse_length(bad, "mm")


def test_voxdims_survive_an_oblique_affine():
    c, s = np.cos(0.4), np.sin(0.4)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    affine = np.eye(4)
    affine[:3, :3] = rot @ np.diag([-0.9, 0.9, 1.5])
    assert voxdims_from_affine(affine) == pytest.approx((0.9, 0.9, 1.5))


def test_margin_is_physical_along_each_axis():
    mask = torch.zeros(31, 31, 31, dtype=torch.bool)
    mask[15, 15, 15] = True
    grown = grow_mask(mask, Length(4.0, "mm"), (1.0, 1.0, 2.0))  # 2 mm slices along z
    assert grown[:, 15, 15].sum() == 5
    assert grown[15, 15, :].sum() == 9
    assert not grown[17, 17, 15]  # 4 mm through z and 2 mm along y is past 4 mm
    assert grow_mask(mask, Length(4.0, "vox"), (1.0, 1.0, 2.0))[:, 15, 15].sum() == 9
    assert torch.equal(grow_mask(mask, Length(0.0, "mm")), mask)
    edge = torch.zeros(6, 6, 6, dtype=torch.bool)
    edge[0, 0, 0] = True
    assert grow_mask(edge, Length(40.0, "mm")).all()


def test_both_warp_tools_reach_past_the_brain():
    import importlib

    from fastfuncstuff.cli_utils import warp_support

    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, 48)] * 3, indexing="ij")
    vol = ((z**2 + y**2 + x**2) < 0.25).float() * (100 + 10 * x)
    cpu = torch.device("cpu")
    for tool in ("optiwarp", "formwarp"):
        cli = importlib.import_module(f"fastfuncstuff.cli.{tool}")
        io = ["-base", "b.nii", "-source", "s.nii", "-prefix", "p", "-verb", "0", "-automask"]
        size = {}
        for margin in ("0", "4", "4mm", "2vox"):
            args = cli.parse_args([*io, "-automask_margin", margin])
            mask = warp_support(args, vol, vol, None, cpu, (2.0, 2.0, 2.0))[1]
            size[margin] = int(mask.sum())
        assert size["0"] < size["4"] == size["4mm"] == size["2vox"]
        default = warp_support(cli.parse_args(io), vol, vol, None, cpu, (2.0, 2.0, 2.0))[1]
        assert int(default.sum()) == size["4mm"]


def test_schedules_in_mm():
    from fastfuncstuff.units import parse_schedule, parse_shrink, parse_variance, to_patch

    fine = (0.7, 0.7, 0.7)
    assert parse_schedule("3x2x1x0", fine) == parse_schedule("3x2x1x0vox", fine) == (3, 2, 1, 0)
    assert parse_schedule("1.4,0.7mm", fine) == pytest.approx((2.0, 1.0))
    assert parse_shrink("8x4x2x1mm", fine) == (11, 6, 3, 1)
    assert parse_shrink("4x2x1mm", (2.0, 2.0, 2.0)) == (2, 1, 1)
    assert parse_variance("16x9x4", fine) == (16, 9, 4)
    assert parse_variance("1.4mm", fine) == pytest.approx(4.0)  # a sigma, squared
    assert to_patch(parse_length("13mm", "vox"), fine) == 19
    assert to_patch(parse_length("13", "vox"), fine) == 13


@pytest.mark.parametrize("tool", ["optiwarp", "formwarp"])
def test_mm_and_voxel_command_lines_agree_at_1mm(tool):
    """The same numbers in mm are the same fit at 1 mm, and twice the voxels at 0.5 mm."""
    import importlib

    cli = importlib.import_module(f"fastfuncstuff.cli.{tool}")
    io = ["-base", "b.nii", "-source", "s.nii", "-prefix", "p", "-verb", "0"]
    nums = {"-lpa_sigma": "3", "-cc_radius": "4", "-shrink": "4x2x1", "-smooth": "2x1x0"}
    if tool == "optiwarp":
        nums |= {"-total_sigma": "1", "-update_sigma": "1.5", "-max_step": "1"}
        nums |= {"-match_sigma": "3", "-lk_radius": "2", "-iters": "9x9x9"}
    else:
        nums |= {"-grad_step": "0.2", "-iters": "9x9x9"}

    def config(suffix, voxdims):
        argv = [x for k, v in nums.items() for x in (k, v + suffix * (k != "-iters"))]
        return cli._build_config(cli.parse_args([*io, *argv]), voxdims)

    half = (0.5, 0.5, 0.5)
    assert config("mm", (1, 1, 1)) == config("", (1, 1, 1)) == config("vox", half)
    fine = config("mm", half)
    assert fine.lpa_sigma == 6.0 and fine.cc_radius == 8
    assert fine.shrink_factors == (8, 4, 2) and fine.smoothing_sigmas == (4.0, 2.0, 0.0)


def test_qwarp_takes_lengths_in_mm():
    from fastfuncstuff.cli import qwarp as cli

    io = ["-base", "b.nii", "-source", "s.nii", "-prefix", "p", "-verb", "0"]
    nums = {"-minpatch": "25", "-blur": "3", "-maxdisp": "10", "-lpa_sigma": "4", "-cc_radius": "4"}

    def config(suffix, voxdims):
        argv = [x for k, v in nums.items() for x in (k, v + suffix)]
        return cli._build_config(cli.parse_args([*io, *argv]), voxdims)

    assert config("mm", (1, 1, 1)) == config("", (1, 1, 1)) == config("", (2, 2, 2))
    at_2mm = config("mm", (2, 2, 2))
    assert at_2mm.minpatch == 13 and at_2mm.blur_base == at_2mm.blur_source == 1.5
    assert at_2mm.maxdisp == 5 and at_2mm.lpa_sigma == 2 and at_2mm.cc_radius == 2
    median = cli._build_config(cli.parse_args([*io, "-blur", "-1", "3mm"]), (2, 2, 2))
    assert (median.blur_base, median.blur_source) == (-1, 1.5)  # AFNI's median filter, in voxels
