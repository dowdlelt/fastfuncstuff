"""Tests for the SyN engine (processing/formwarp.py).

Synthetic data only — we verify correctness, not speed: that the engine recovers a
known smooth deformation, that the field-inverse and axis-constraint primitives behave,
and that ``-noXdis`` zeros the X displacement end to end.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.testing import assert_close

from fastfuncstuff.processing.formwarp import (
    NO_X_DISP,
    NO_Z_DISP,
    SynChannel,
    SynConfig,
    _apply_axis_flags,
    _convergence_value,
    _invert_displacement_field_pair_batched,
    _local_cc_update,
    _smooth_image,
    _warp_level_from_full,
    formwarp,
    invert_displacement_field,
)

DEVICE = torch.device("cpu")


def _blobs(nz: int, ny: int, nx: int, shift=(0.0, 0.0, 0.0)) -> torch.Tensor:
    """A smooth two-blob phantom, optionally shifted by (dx, dy, dz) voxels."""
    dx, dy, dz = shift
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, dtype=torch.float32),
        torch.arange(ny, dtype=torch.float32),
        torch.arange(nx, dtype=torch.float32),
        indexing="ij",
    )

    def blob(cx, cy, cz, sx=6.0, sy=6.0, sz=5.0):
        return torch.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2 + ((zz - cz) / sz) ** 2))

    return blob(nx / 2 + dx, ny / 2 + dy, nz / 2 + dz) + 0.5 * blob(
        nx / 2 + 5 + dx, ny / 2 + 4 + dy, nz / 2 + 2 + dz
    )


def test_config_defaults_are_antsregistration_syn():
    """antsRegistrationSyN.sh's SyN stage, in ANTs' units: SyN[0.1,3,0], CC radius 4,
    -c [100x70x50x20,1e-6,10] -f 8x4x2x1 -s 3x2x1x0vox."""
    cfg = SynConfig()
    assert (cfg.metric, cfg.cc_radius) == ("cc", 4)
    assert (cfg.grad_step, cfg.update_var, cfg.total_var) == (0.1, 3.0, 0.0)
    assert cfg.iterations == (100, 70, 50, 20)
    assert cfg.shrink_factors == (8, 4, 2, 1)
    assert cfg.smoothing_sigmas == (3.0, 2.0, 1.0, 0.0)
    assert (cfg.convergence_threshold, cfg.convergence_window) == (1e-6, 10)
    assert cfg.fold_penalty == 0.0 and not cfg.restore_best


def test_legacy_style_is_the_pre_parity_engine():
    from dataclasses import replace

    from fastfuncstuff.processing.formwarp import LEGACY_SYN

    cfg = replace(SynConfig(), **LEGACY_SYN)
    assert cfg.shrink_factors == (4, 2, 1) and cfg.iterations == (300, 210, 120)
    assert cfg.update_var == 9.0  # the old sigma-3 default, now a variance
    assert (cfg.metric_gradient, cfg.inverter, cfg.update_rule) == (
        "exact",
        "fixed_point",
        "additive",
    )
    assert len(cfg.shrink_factors) == len(cfg.smoothing_sigmas) == len(cfg.iterations)


def test_apply_axis_flags_zeros_components():
    xd = torch.randn(4, 4, 4)
    yd = torch.randn(4, 4, 4)
    zd = torch.randn(4, 4, 4)
    nx, ny, nz = _apply_axis_flags(xd, yd, zd, NO_X_DISP | NO_Z_DISP)
    assert torch.count_nonzero(nx) == 0
    assert torch.count_nonzero(nz) == 0
    assert torch.equal(ny, yd)  # untouched axis preserved


def test_invert_displacement_field_roundtrip():
    """Composing a smooth field with its inverse returns ~identity."""
    nz, ny, nx = 16, 18, 20
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, dtype=torch.float32),
        torch.arange(ny, dtype=torch.float32),
        torch.arange(nx, dtype=torch.float32),
        indexing="ij",
    )
    # A gentle, smoothly varying displacement (well within the diffeomorphic regime).
    xd = 1.5 * torch.sin(xx / nx * 3.14159)
    yd = 1.0 * torch.cos(yy / ny * 3.14159)
    zd = 0.5 * torch.sin(zz / nz * 3.14159)

    ex, ey, ez = invert_displacement_field(xd, yd, zd, n_iter=20)

    # Residual of d(x + e(x)) + e(x) should be near zero away from the borders.
    from fastfuncstuff.processing.interp import trilinear_interpolate

    sx = (xx + ex).reshape(-1)
    sy = (yy + ey).reshape(-1)
    sz = (zz + ez).reshape(-1)
    dxe = trilinear_interpolate(xd, sx, sy, sz).reshape(nz, ny, nx)
    resid = (dxe + ex)[2:-2, 2:-2, 2:-2].abs().max().item()
    assert resid < 0.1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_paired_field_inversion_matches_independent_inversions(dtype):
    fields = tuple(
        tuple(torch.randn(9, 10, 11, dtype=dtype) * 0.15 for _ in range(3)) for _ in range(2)
    )
    expected = tuple(
        invert_displacement_field(*field, n_iter=5, return_step=True) for field in fields
    )
    first, second, step = _invert_displacement_field_pair_batched(fields[0], fields[1], n_iter=5)
    for expected_field, actual_field in zip(expected, (first, second), strict=True):
        for expected_axis, actual_axis in zip(expected_field[:3], actual_field, strict=True):
            torch.testing.assert_close(actual_axis, expected_axis, rtol=0.0, atol=0.0)
    # The reported final fixed-point step is the larger of the two fields' own.
    torch.testing.assert_close(step, torch.maximum(expected[0][3], expected[1][3]))


def test_inversion_step_reports_whether_the_fixed_point_converged():
    """The final sweep's correction separates a contracting field from a stuck one.

    This is what lets the SyN loop decline to build a symmetrization it would only
    throw away: outside the contraction radius the step plateaus instead of shrinking,
    so a large one means further sweeps would not have helped.
    """
    gentle = _field_with_gradient(1.0)
    steep = _field_with_gradient(6.0)

    *_, gentle_step = invert_displacement_field(*gentle, n_iter=8, return_step=True)
    *_, steep_step = invert_displacement_field(*steep, n_iter=8, return_step=True)
    assert float(gentle_step) < 0.01
    assert float(steep_step) > 0.5

    # Stuck means stuck: eight times the sweeps barely moves it.
    *_, steep_long = invert_displacement_field(*steep, n_iter=64, return_step=True)
    assert float(steep_long) > 0.5 * float(steep_step)


@pytest.mark.slow  # 16s
def test_formwarp_recovers_known_shift():
    """SyN reduces the fixed/moving mismatch by a large factor."""
    nz, ny, nx = 24, 28, 30
    fixed = _blobs(nz, ny, nx)
    moving = _blobs(nz, ny, nx, shift=(2.5, -1.5, 1.0))

    cfg = SynConfig(
        metric="cc",
        cc_radius=3,
        grad_step=0.4,
        shrink_factors=(2, 1),
        smoothing_sigmas=(1.0, 0.0),
        iterations=(25, 25),
        verb=0,
    )
    res = formwarp(fixed, moving, config=cfg, device=DEVICE)

    before = ((fixed - moving) ** 2).mean().item()
    after = ((fixed - res.warped) ** 2).mean().item()
    assert after < 0.1 * before  # at least a 10x reduction in residual

    # Shapes preserved; outputs are full-grid voxel-unit fields.
    assert tuple(res.warped.shape) == (nz, ny, nx)
    assert tuple(res.fwd[0].shape) == (nz, ny, nx)
    assert tuple(res.fixed_to_mid[0].shape) == (nz, ny, nx)


def test_convergence_value_trend():
    """Positive while cost falls; ~0/negative once it flattens or rises."""
    falling = [-(0.1 * i) for i in range(10)]  # strictly decreasing
    flat = [-1.0] * 10
    rising = [-1.0 + 0.05 * i for i in range(10)]
    assert _convergence_value(falling, 10) > 1e-3  # still improving
    assert abs(_convergence_value(flat, 10)) < 1e-9  # converged
    assert _convergence_value(rising, 10) < 0.0  # cost going up -> stop


@pytest.mark.slow
def test_formwarp_exhaustion_returns_best_not_last():
    """An aggressive step that overshoots must still return a good (best) warp.

    With early stopping off and a large step + many iters, the cost overshoots its
    optimum; best-state restoration must hand back the minimum-cost field, so the
    result is still well below baseline rather than the diverged tail.
    """
    nz, ny, nx = 22, 24, 26
    fixed = _blobs(nz, ny, nx)
    moving = _blobs(nz, ny, nx, shift=(2.5, -1.5, 1.0))

    cfg = SynConfig(
        metric="cc",
        cc_radius=3,
        grad_step=0.8,  # deliberately large -> overshoot
        shrink_factors=(1,),
        smoothing_sigmas=(0.0,),
        iterations=(120,),
        convergence_window=0,  # no early stop: run to exhaustion
        verb=0,
    )
    res = formwarp(fixed, moving, config=cfg, device=DEVICE)
    before = ((fixed - moving) ** 2).mean().item()
    after = ((fixed - res.warped) ** 2).mean().item()
    assert after < 0.2 * before  # best-restore kept it sane despite overshooting


def test_formwarp_noxdis_zeros_x_component():
    """With NO_X_DISP set, every emitted warp has a zero X component -- the inverse halves
    and the composed totals too, which are what the saved warp and the warped image are
    made of. The mismatch is diagonal, so an unrestricted update does carry X: under the
    ITK compose rule the update was composed onto the inverses before the flags applied,
    and a y-only distortion fit of an EPI leaked up to 3 mm along x and z."""
    nz, ny, nx = 20, 22, 24
    fixed = _blobs(nz, ny, nx)
    moving = _blobs(nz, ny, nx, shift=(1.5, 2.0, 1.5))

    cfg = SynConfig(
        metric="cc",
        cc_radius=3,
        grad_step=0.4,
        shrink_factors=(2, 1),
        smoothing_sigmas=(1.0, 0.0),
        iterations=(15, 15),
        warp_flags=NO_X_DISP,
        verb=0,
    )
    res = formwarp(fixed, moving, config=cfg, device=DEVICE)

    # Half-warps are pure SyN intermediates: their X component must be exactly zero.
    for name in ("fixed_to_mid", "moving_to_mid", "mid_to_fixed", "mid_to_moving", "fwd", "inv"):
        assert getattr(res, name)[0].abs().max().item() == 0.0, name
    # The Y half-warp should carry real deformation (the mismatch was along Y).
    assert res.moving_to_mid[1].abs().max().item() > 0.1


def test_data_coverage_mask_peels_only_a_clipped_fov():
    """All-true (and un-eroded) on a full volume; the zero wedge plus its resampling
    ramp is excluded when one is present."""
    from fastfuncstuff.processing.mask import data_coverage_mask

    full = _blobs(12, 14, 16) + 1.0  # strictly nonzero everywhere
    assert bool(data_coverage_mask(full, erode=2).all())  # no wedge => no peel

    clipped = full.clone()
    clipped[:, :, :4] = 0.0
    cov = data_coverage_mask(clipped, erode=1)
    assert not bool(cov[:, :, :5].any())  # wedge + one peeled ramp voxel
    assert bool(cov[2:-2, 2:-2, 6:-2].all())  # interior untouched

    raw = data_coverage_mask(clipped, erode=0)
    assert torch.equal(raw, clipped != 0)


def test_coverage_fill_beats_coverage_exclusion_on_a_clipped_wedge():
    """A source whose FoV was clipped must not have tissue dragged into the empty wedge.

    What makes this work is that the CC's *window statistics* are weighted, not just
    its outer sum. Weighting only the sum decides which windows count but not what goes
    into one, so every window within cc_radius of the boundary still averaged in the
    void and chased the tissue/nothing cliff. Accumulating the boxes under the weight
    means a boundary window measures only its covered part, and the cliff stops
    existing as far as the metric is concerned.
    """
    from fastfuncstuff.processing.mask import data_coverage_mask

    nz, ny, nx = 20, 32, 28
    fixed = _blobs(nz, ny, nx) + 0.2
    moving = _blobs(nz, ny, nx, shift=(0.0, 1.5, 0.0)) + 0.2
    cut = 14  # the source lost everything below y < cut
    moving[:, :cut, :] = 0.0

    cfg = SynConfig(
        metric="cc",
        cc_radius=3,
        grad_step=0.4,
        shrink_factors=(2, 1),
        smoothing_sigmas=(1.0, 0.0),
        iterations=(25, 25),
        verb=0,
    )
    cover = data_coverage_mask(moving, erode=1)

    free = formwarp(fixed, moving, config=cfg, device=DEVICE)
    excl = formwarp(fixed, moving, mask=cover.float(), config=cfg, device=DEVICE)
    fill = formwarp(fixed, moving, moving_cover=cover, config=cfg, device=DEVICE)

    # Displacement reaching down the clipped axis, in the band just above the cut.
    def stretch(res) -> float:
        return res.fwd[1][:, : cut + 4, :].abs().max().item()

    assert stretch(excl) < 0.3 * stretch(free)
    assert stretch(fill) < 0.3 * stretch(free)
    # No tissue dragged into the wedge, and the output keeps honest zeros there
    # (the fill is for the metric only -- it must never reach the warped image).
    assert fill.warped[:, : cut - 2, :].abs().max() < 0.1 * free.warped[:, : cut - 2, :].max()
    # The shared-support region is registered at least as well, not worse.
    resid = lambda w: ((fixed - w)[:, cut + 2 :, :] ** 2).mean().item()  # noqa: E731
    assert resid(fill.warped) <= resid(free.warped)


def test_cli_timeseries_5d_and_folder_match(tmp_path):
    """CLI timeseries mode (4D -source): per-volume SyN writes a 4D warped series
    plus a warp series in both -warp_format modes, and the two formats agree."""
    import numpy as np

    nib = pytest.importorskip("nibabel")
    from fastfuncstuff.cli.formwarp import main as fmain
    from fastfuncstuff.processing.io import load_warp_series

    nz, ny, nx = 16, 18, 14
    base = _blobs(nz, ny, nx)
    src = torch.stack(
        [_blobs(nz, ny, nx, shift=(0.0, s, 0.0)) for s in (0.0, 1.5, -1.0)], dim=-1
    )  # (nz,ny,nx,T)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    bpath = tmp_path / "base.nii.gz"
    spath = tmp_path / "src.nii.gz"
    # save_image wants (nz,ny,nx[,T]); NIfTI on-disk is (nx,ny,nz[,T]).
    nib.save(nib.Nifti1Image(base.permute(2, 1, 0).numpy(), affine), bpath)
    nib.save(nib.Nifti1Image(src.permute(2, 1, 0, 3).numpy(), affine), spath)

    common = [
        "-base",
        str(bpath),
        "-source",
        str(spath),
        "-metric",
        "cc",
        "-shrink",
        "2x1",
        "-smooth",
        "1x0",
        "-iters",
        "4x3",
        "-save_warp",
        "-device",
        "cpu",
        "-verb",
        "0",
    ]
    assert fmain([*common, "-prefix", str(tmp_path / "out5.nii.gz"), "-warp_format", "5d"]) == 0
    assert fmain([*common, "-prefix", str(tmp_path / "outF.nii.gz"), "-warp_format", "folder"]) == 0

    f5 = tmp_path / "out5_WARP.nii.gz"
    assert f5.exists()
    # 4D warped series was written.
    assert nib.load(str(tmp_path / "out5.nii.gz")).shape == (nx, ny, nz, 3)

    x5, y5, z5, _, n5 = load_warp_series(f5)
    xf, yf, zf, _, nf = load_warp_series(str(tmp_path / "outF_WARP"))
    assert n5 == nf == 3
    torch.testing.assert_close(y5, yf)
    torch.testing.assert_close(x5, xf)


def test_cli_matrix_estimates_on_the_source_grid(tmp_path):
    """-matrix inverts the source->base affine and pulls the base onto the SOURCE grid.

    The source is then never resampled, and every output carries the source's grid and
    header -- the warp lives in source space and is applied to the source *before* the
    affine, i.e. ``ffs_nwarp -nwarp 'matrix.aff12.1D out_WARP.nii'``.
    """
    import numpy as np

    nib = pytest.importorskip("nibabel")
    from fastfuncstuff.cli.formwarp import main as fmain
    from fastfuncstuff.processing.affine import (
        apply_affine_interp,
        save_matrix_1D,
        voxel_matrix_to_dicom,
    )

    # Deliberately different grids, so "which grid did it use" is unambiguous.
    nz, ny, nx = 16, 20, 18
    snz, sny, snx = 14, 18, 16
    base = _blobs(nz, ny, nx) + 0.2
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    src_affine = np.diag([2.0, 2.0, 2.0, 1.0])

    m_b2s = torch.eye(4)  # base voxel -> source voxel (a pure shift here)
    m_b2s[1, 3] = 1.0
    source = apply_affine_interp(
        base, torch.linalg.inv(m_b2s.double()).float(), output_shape=(snz, sny, snx)
    )

    bp, sp, mp = tmp_path / "b.nii.gz", tmp_path / "s.nii.gz", tmp_path / "m.aff12.1D"
    nib.save(nib.Nifti1Image(base.permute(2, 1, 0).numpy(), affine), bp)
    nib.save(nib.Nifti1Image(source.permute(2, 1, 0).numpy(), src_affine), sp)
    save_matrix_1D(voxel_matrix_to_dicom(m_b2s, affine, src_affine), mp)

    out = tmp_path / "out.nii.gz"
    rc = fmain(
        [
            *("-base", str(bp), "-source", str(sp), "-matrix", str(mp)),
            *("-prefix", str(out), "-save_warp", "-shrink", "2x1"),
            *("-smooth", "1x0", "-iters", "4x3", "-device", "cpu", "-verb", "0"),
        ]
    )
    assert rc == 0
    # Outputs are on the SOURCE grid, not the base's -- the whole point of -matrix.
    assert nib.load(str(out)).shape == (snx, sny, snz)
    assert nib.load(str(tmp_path / "out_WARP.nii.gz")).shape == (snx, sny, snz, 3)


def test_cli_allineate_is_allineate_then_warp_with_an_afni_order_chain(tmp_path):
    """-allineate = ffs_allineate, then the warp on the base grid, in one call.

    Everything lands on the BASE grid, and the WARP composes the AFNI way,
    'WARP aff': warping the affine-only image with the WARP alone (the two-step
    workflow) must give the main output, which is that chain applied to the
    original source. A warp solved on the source grid -- or a chain taken the
    other way round -- reads the field ~3 voxels off and fails this.
    """
    import numpy as np

    nib = pytest.importorskip("nibabel")
    from fastfuncstuff.cli.formwarp import main as fmain
    from fastfuncstuff.processing.nwarpforge import nwarpforge

    # Two blobs; in the source the pair is shifted 5 voxels (the affine's job) and
    # the second blob alone moves another 2.5 voxels in x (the warp's job), so a
    # warp read in the wrong place -- 5 voxels off -- shows.
    nz, ny, nx = 28, 32, 32
    zz, yy, xx = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) for n in (nz, ny, nx)), indexing="ij"
    )

    def blob(cx, cy, cz, s=3.0):
        return torch.exp(-(((xx - cx) / s) ** 2 + ((yy - cy) / s) ** 2 + ((zz - cz) / s) ** 2))

    base = blob(13, 16, 12) + 0.8 * blob(19, 16, 15) + 0.2
    source = blob(13, 16, 17) + 0.8 * blob(21.5, 16, 20) + 0.2
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    bp, sp = tmp_path / "b.nii.gz", tmp_path / "s.nii.gz"
    nib.save(nib.Nifti1Image(base.permute(2, 1, 0).numpy(), affine), bp)
    nib.save(nib.Nifti1Image(source.permute(2, 1, 0).numpy(), affine), sp)

    out = tmp_path / "out.nii.gz"
    rc = fmain(
        [
            *("-base", str(bp), "-source", str(sp), "-prefix", str(out)),
            *("-allineate", "-allineate_opts", "-rigid -cost ls -superfast"),
            *("-shrink", "2x1", "-smooth", "1x0", "-iters", "40x30"),
            *("-final_interp", "linear", "-device", "cpu", "-verb", "0"),
        ]
    )
    assert rc == 0
    warp, al, mat = (
        tmp_path / "out_WARP.nii.gz",
        tmp_path / "out_al.nii.gz",
        tmp_path / "out_al.aff12.1D",
    )
    assert mat.exists()
    assert nib.load(str(out)).shape == (nx, ny, nz)
    assert nib.load(str(al)).shape == (nx, ny, nz)
    assert nib.load(str(warp)).shape == (nx, ny, nz, 3)
    assert not (tmp_path / "out_in_base.nii.gz").exists()

    inner = (slice(3, -3), slice(3, -3), slice(3, -3))
    got = np.asarray(nib.load(str(out)).dataobj).transpose(2, 1, 0)

    # Each step helps: source < affine only < affine + warp.
    def r(img):
        return np.corrcoef(img[inner].ravel(), base.numpy()[inner].ravel())[0, 1]

    al_img = np.asarray(nib.load(str(al)).dataobj).transpose(2, 1, 0)
    assert r(source.numpy()) < r(al_img) < r(got)

    # The two-step workflow, by hand: the WARP alone on the affine-only image.
    two = tmp_path / "two.nii.gz"
    nwarpforge(str(al), [str(warp)], str(two), master_path=str(bp), interp="linear",
               device=torch.device("cpu"), verb=0, auto_pad=False)  # fmt: skip
    ref = np.asarray(nib.load(str(two)).dataobj).transpose(2, 1, 0)
    # Inside the affine-only image's coverage, away from its edge: the two-step
    # route resamples a zero-filled border once more, which only the edge sees.
    from scipy.ndimage import binary_erosion

    covered = binary_erosion(np.asarray(nib.load(str(al)).dataobj).transpose(2, 1, 0) != 0,
                             iterations=2)  # fmt: skip
    # Measured: 0.05 of the range for this chain, 0.31 with the order flipped.
    assert np.abs(got - ref)[covered].max() < 0.1 * float(base.max())


def test_cli_warp_prefix_names_the_warp_independently(tmp_path):
    """-warp_prefix renames only the warp family, not the warped image.

    The autoproc naming split needs this: the warped image is tagged with the one
    lane that produced it (``...src-max_nl``) while the warp it saves is shared by
    every lane and stays lane-free (``..._nl_WARP``)."""
    import numpy as np

    nib = pytest.importorskip("nibabel")
    from fastfuncstuff.cli.formwarp import main as fmain

    nz, ny, nx = 14, 16, 12
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    bpath, spath = tmp_path / "base.nii.gz", tmp_path / "src.nii.gz"
    nib.save(nib.Nifti1Image(_blobs(nz, ny, nx).permute(2, 1, 0).numpy(), affine), bpath)
    nib.save(
        nib.Nifti1Image(_blobs(nz, ny, nx, shift=(0.0, 1.0, 0.0)).permute(2, 1, 0).numpy(), affine),
        spath,
    )

    rc = fmain(
        [
            "-base",
            str(bpath),
            "-source",
            str(spath),
            "-prefix",
            str(tmp_path / "x.src-max_nl.nii.gz"),
            "-warp_prefix",
            str(tmp_path / "x_nl"),
            "-save_warp",
            "-shrink",
            "2x1",
            "-smooth",
            "1x0",
            "-iters",
            "4x3",
            "-device",
            "cpu",
            "-verb",
            "0",
        ]
    )
    assert rc == 0
    assert (tmp_path / "x.src-max_nl.nii.gz").exists()
    assert (tmp_path / "x_nl_WARP.nii.gz").exists()
    assert not (tmp_path / "x.src-max_nl_WARP.nii.gz").exists()


def _field_with_gradient(scale: float, n: int = 24) -> tuple[torch.Tensor, ...]:
    """A smooth displacement field whose ``max|grad d|`` scales with ``scale``.

    One period of a sinusoid across the volume, so the gradient magnitude is set by
    the amplitude alone — which is the quantity that decides whether the fixed-point
    inverter contracts.
    """
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, dtype=torch.float32),) * 3, indexing="ij")
    k = 2 * torch.pi / n
    return (
        scale * torch.sin(k * xx),
        scale * torch.sin(k * yy),
        scale * torch.sin(k * zz),
    )


def test_fixed_point_inversion_stops_converging_outside_the_contraction_regime():
    """More sweeps do not rescue an inverse once ``max|grad d| > 1``.

    This is the property the SyN loop has to respect: it re-derives both half-fields
    from their inverses every iteration, so a field the inverter cannot handle is
    silently replaced by garbage. Bounding ``det(J)`` away from zero is what keeps us
    on the left-hand side of this.
    """
    from fastfuncstuff.processing.formwarp import _grad3, jacobian_determinant

    def residual(field, inverse) -> float:
        n = field[0].shape[0]
        grid = torch.meshgrid(*(torch.arange(n, dtype=torch.float32),) * 3, indexing="ij")
        from fastfuncstuff.processing.formwarp import _warp_diff

        parts = [inv + _warp_diff(d, *inverse, grid) for d, inv in zip(field, inverse, strict=True)]
        return float(torch.sqrt(sum(p * p for p in parts))[2:-2, 2:-2, 2:-2].max())

    gentle = _field_with_gradient(1.0)
    assert float(jacobian_determinant(*gentle).min()) > 0.3
    assert residual(gentle, invert_displacement_field(*gentle, n_iter=8)) < 0.05

    # Past contraction the residual is large and, crucially, flat in n_iter: it is not
    # an "iterate harder" problem, so only a determinant bound can prevent it.
    steep = _field_with_gradient(6.0)
    assert max(float(torch.sqrt(sum(c**2 for c in _grad3(f))).max()) for f in steep) > 1.0
    at_8 = residual(steep, invert_displacement_field(*steep, n_iter=8))
    at_64 = residual(steep, invert_displacement_field(*steep, n_iter=64))
    assert at_8 > 1.0
    assert at_64 > 0.5 * at_8


def test_fold_guard_refuses_a_step_it_cannot_damp_rather_than_folding():
    """A step that cannot be damped legal leaves a legal field untouched.

    Accepting the least-folded candidate instead writes a fold that no later iteration
    can undo, and ``fold_aware_best`` then rejects every subsequent iterate -- the level
    keeps whatever it held before the fold and silently stops making progress.
    """
    from fastfuncstuff.processing.formwarp import (
        _additive_step_with_fold_guard,
        jacobian_determinant,
    )

    prev = tuple(torch.zeros(20, 20, 20) for _ in range(3))
    prev_jac = jacobian_determinant(*prev)
    assert float(prev_jac.min()) == pytest.approx(1.0)

    # A gross, spatially sharp update -- compressive, so it folds rather than merely
    # expanding (det = 1 + d(dx)/dx, so the gradient has to go below -1).
    ramp = torch.zeros(20, 20, 20)
    ramp[:, :, 10:] = -12.0
    update = (ramp, torch.zeros_like(ramp), torch.zeros_like(ramp))

    # Given enough rounds the local damping does fix this, and the step is taken.
    generous = SynConfig(fold_guard=0.5, guard_refuses=True)
    kept, jac, damped, refused = _additive_step_with_fold_guard(
        prev, update, 0.0, generous, prev_jac
    )
    assert damped > 0 and not refused
    assert float(jac.min()) >= generous.jac_floor

    # Starved of rounds it cannot, and then the step is dropped rather than folded.
    config = SynConfig(fold_guard=0.5, fold_damp_rounds=2, guard_refuses=True)
    kept, jac, damped, refused = _additive_step_with_fold_guard(prev, update, 0.0, config, prev_jac)
    assert damped == 2 and refused
    assert float(jac.min()) >= config.jac_floor
    for kept_axis, prev_axis in zip(kept, prev, strict=True):
        assert torch.equal(kept_axis, prev_axis)


def test_fold_guard_lets_an_inherited_fold_be_climbed_out_of_but_not_deepened():
    """A level that inherited a fold must still be able to step towards fixing it.

    The guard compares total folding against what came in, not against zero, which is
    what keeps it satisfiable from any starting state. Comparing against an absolute
    bound instead makes every step illegal by definition once the field is under it,
    and freezes the level -- the failure mode this replaced.
    """
    from fastfuncstuff.processing.formwarp import (
        _additive_step_with_fold_guard,
        jacobian_determinant,
    )

    config = SynConfig(fold_guard=0.5, fold_damp_rounds=2, guard_refuses=True)
    ramp = torch.zeros(20, 20, 20)
    ramp[:, :, 10:] = -12.0
    prev = (ramp, torch.zeros_like(ramp), torch.zeros_like(ramp))
    prev_jac = jacobian_determinant(*prev)
    assert float(prev_jac.min()) < 0.0  # inherited already folded

    # Towards identity: still folded afterwards, but less so, so it is taken.
    better = (-0.5 * ramp, torch.zeros_like(ramp), torch.zeros_like(ramp))
    kept, jac, _damped, refused = _additive_step_with_fold_guard(
        prev, better, 0.0, config, prev_jac
    )
    assert not refused
    assert float(jac.min()) > float(prev_jac.min())
    assert not all(torch.equal(k, p) for k, p in zip(kept, prev, strict=True))

    # Deeper into the fold: refused, exactly as it would be from a clean field.
    worse = (ramp.clone(), torch.zeros_like(ramp), torch.zeros_like(ramp))
    kept, _jac, _damped, refused = _additive_step_with_fold_guard(
        prev, worse, 0.0, config, prev_jac
    )
    assert refused
    for kept_axis, prev_axis in zip(kept, prev, strict=True):
        assert torch.equal(kept_axis, prev_axis)


def test_fold_guard_is_off_by_default_and_the_soft_penalty_is_legacy_only():
    """ANTs has no fold control beyond its smoothing, so neither is on by default; the
    legacy engine discouraged folds with the soft penalty rather than forbidding them
    (the hard guard fought 47,788 voxels of legitimate compression on NIREP na02->na01
    to prevent 13 actual folds)."""
    from fastfuncstuff.processing.formwarp import LEGACY_SYN, _additive_step_with_fold_guard

    assert SynConfig().fold_guard == 0.0 and SynConfig().fold_penalty == 0.0
    assert LEGACY_SYN["fold_penalty"] > 0.0
    config = SynConfig(fold_penalty=LEGACY_SYN["fold_penalty"])

    # With the guard off the step is taken verbatim, folds and all.
    prev = tuple(torch.zeros(20, 20, 20) for _ in range(3))
    ramp = torch.zeros(20, 20, 20)
    ramp[:, :, 10:] = -12.0
    update = (ramp, torch.zeros_like(ramp), torch.zeros_like(ramp))
    kept, jac, damped, refused = _additive_step_with_fold_guard(
        prev, update, 0.0, config, torch.ones_like(ramp)
    )
    assert damped == 0 and not refused
    assert float(jac.min()) < 0.0
    torch.testing.assert_close(kept[0], ramp)


def test_fold_penalty_charges_a_fold_and_not_ordinary_compression():
    """Its deadband is the point: shrinking a structure is anatomy, inverting is not."""
    from fastfuncstuff.processing.formwarp import _fold_penalty, jacobian_determinant

    config = SynConfig(fold_penalty=0.033333)

    def field(slope):
        x = torch.zeros(16, 16, 16)
        x[:, :, 8:] = slope
        return (x, torch.zeros_like(x), torch.zeros_like(x))

    # A steep but non-inverting compression: det(J) small and positive.
    compressed = field(-1.9)
    assert 0.0 < float(jacobian_determinant(*compressed).min()) < 0.1
    assert float(_fold_penalty(compressed, config)) == pytest.approx(0.0, abs=1e-6)

    # An inverting one: charged.
    folded = field(-6.0)
    assert float(jacobian_determinant(*folded).min()) < 0.0
    assert float(_fold_penalty(folded, config)) > 0.0


@pytest.mark.parametrize("invert_floor", [0.3, 0.5])
def test_syn_level_never_returns_a_field_the_inverter_cannot_handle(invert_floor):
    """End to end: every half-warp comes back above the invertibility floor.

    The regression this pins is a level that reported a fold-free *step* while the
    symmetrization round trip it performed afterwards — unguarded, and never
    re-checked — had already driven the field negative.
    """
    from fastfuncstuff.processing.formwarp import jacobian_determinant

    fixed = _blobs(24, 26, 24)
    moving = _blobs(24, 26, 24, shift=(3.0, -2.0, 1.5))
    config = SynConfig(
        shrink_factors=(2, 1),
        smoothing_sigmas=(1.0, 0.0),
        iterations=(30, 30),
        invert_floor=invert_floor,
        verb=0,
    )
    res = formwarp(fixed, moving, config=config, device=DEVICE)

    for name, half in (
        ("fixed_to_mid", res.fixed_to_mid),
        ("moving_to_mid", res.moving_to_mid),
        ("mid_to_fixed", res.mid_to_fixed),
        ("mid_to_moving", res.mid_to_moving),
    ):
        assert float(jacobian_determinant(*half).min()) > 0.0, f"{name} folded"
    assert all(not lev.fold_fallback for lev in res.levels)


def test_fold_guard_leaves_an_improving_step_alone():
    """No damping when the step does not make the determinant worse.

    Reproduces what wedges the finest level. ``prev`` holds a one-voxel dip that the
    step is already improving; the guard should notice the step is harmless and take
    it. Instead it damps, because its exit test asks "is anything below the floor"
    rather than "did this step push anything down" -- and a global ``min()`` over
    millions of voxels can only answer the first.

    Measured on NIREP na02->na01 at shrink=1: three offending voxels out of 19.7M, an
    undamped step that *raised* min det(J) from 0.2889 to 0.2956, and the guard running
    all six rounds on both half-fields for 120 consecutive iterations while the warp
    advanced 0.2 voxels in total.
    """
    from fastfuncstuff.processing.formwarp import (
        _additive_step_with_fold_guard,
        jacobian_determinant,
    )

    config = SynConfig(fold_guard=0.5)
    # An inherited fold the local damping cannot reach: det(J) = -0.5 in a few voxels.
    prev_x = torch.zeros(20, 20, 20)
    prev_x[9:11, 9:11, 10] = -3.0
    prev = (prev_x, torch.zeros_like(prev_x), torch.zeros_like(prev_x))
    prev_jac = jacobian_determinant(*prev)
    assert float(prev_jac.min()) < 0.0

    update = (-0.05 * prev_x, torch.zeros_like(prev_x), torch.zeros_like(prev_x))
    _kept, jac, damped, refused = _additive_step_with_fold_guard(
        prev, update, 0.0, config, prev_jac
    )
    assert float(jac.min()) >= float(prev_jac.min())
    assert not refused
    assert damped == 0, "an improving step should not be damped at all"


def test_per_level_regularization_broadcasts_and_is_length_checked():
    """A scalar applies to every level; a sequence must match the pyramid."""
    from fastfuncstuff.processing.formwarp import _per_level

    assert _per_level(3.0, 3, "update_var") == (3.0, 3.0, 3.0)
    assert _per_level((4.0, 3.0, 2.0), 3, "update_var") == (4.0, 3.0, 2.0)
    with pytest.raises(ValueError, match="2 values but there are 3 levels"):
        _per_level((4.0, 3.0), 3, "update_var")


def test_per_level_regularization_reaches_each_level():
    """Each level is handed its own sigma, not the whole spec."""
    import fastfuncstuff.processing.formwarp as fw

    seen = []
    original = fw._syn_level

    def record(
        fixed,
        moving,
        weight,
        fields,
        n_iter,
        config,
        level_tag="",
        guard=None,
        recorder=None,
        full_images=None,
        **_,
    ):
        seen.append((level_tag, config.update_var, config.total_var))
        return original(fixed, moving, weight, fields, n_iter, config, level_tag, guard)

    fw._syn_level = record
    try:
        formwarp(
            _blobs(16, 18, 16),
            _blobs(16, 18, 16, shift=(1.0, 0.0, 0.0)),
            config=SynConfig(
                shrink_factors=(2, 1),
                smoothing_sigmas=(1.0, 0.0),
                iterations=(3, 3),
                update_var=(4.0, 2.0),
                total_var=(1.0, 0.0),
                verb=0,
            ),
            device=DEVICE,
        )
    finally:
        fw._syn_level = original

    assert [(t, u, v) for t, u, v in seen] == [("L1", 4.0, 1.0), ("L2", 2.0, 0.0)]


@pytest.mark.parametrize("amplitude", [0.4, 3.0, 12.0])
def test_sparse_fold_penalty_matches_the_dense_form(amplitude):
    """The penalty is evaluated only where it owes; that must change nothing.

    The deadband makes the gradient extremely sparse -- at the finest level on a real
    pair, a mean of 106 voxels out of 19.7M -- so it is built on 3x3x3 patches around
    the offenders rather than densely, which measured 236 ms -> 50 ms. Exactness is the
    whole premise, and the trap is the volume face: gathering with clamped indices
    (replicate padding) halves the derivative there, and on a field whose extremes sit
    at the edges that silently drops most of the penalty.
    """
    from fastfuncstuff.processing.cost import _separable_smooth_3d
    from fastfuncstuff.processing.formwarp import _EPS, _fold_penalty
    from fastfuncstuff.processing.penalty import compute_jacobian_energy, penalty_energy

    config = SynConfig(fold_penalty=0.033333)

    def dense(fields):
        je, se = compute_jacobian_energy(*fields)
        total = penalty_energy(je, se).sum()
        return config.fold_penalty * total.clamp(min=_EPS) ** 0.25 * (total > 0)

    torch.manual_seed(0)
    field = [_separable_smooth_3d(torch.randn(20, 22, 24), 2.0) for _ in range(3)]
    field = [c / c.abs().max() * amplitude for c in field]

    leaves_d = [t.detach().requires_grad_(True) for t in field]
    leaves_s = [t.detach().requires_grad_(True) for t in field]
    value_d = dense(tuple(leaves_d))
    value_s = _fold_penalty(tuple(leaves_s), config)
    torch.testing.assert_close(value_s, value_d, rtol=1e-5, atol=1e-7)

    # Gradients too, and for every field -- the zero case must still reach all three
    # leaves or autograd rejects the unused ones.
    grad_d = torch.autograd.grad(value_d, leaves_d)
    grad_s = torch.autograd.grad(value_s, leaves_s)
    for one, other in zip(grad_s, grad_d, strict=True):
        torch.testing.assert_close(one, other, rtol=1e-4, atol=1e-7)


def test_fold_penalty_face_voxels_are_not_half_counted():
    """A fold sitting on the volume face must be charged exactly as the dense form does.

    This is the specific trap in evaluating the penalty sparsely: gathering a 3x3x3
    patch with clamped indices is replicate padding, whose central difference across the
    face is half the one-sided difference the dense path uses there. On a field whose
    extremes sit at the edges that silently drops most of the penalty -- it was an 11x
    error in the total when first written.
    """
    from fastfuncstuff.processing.formwarp import _EPS, _fold_penalty, _pad_linear1
    from fastfuncstuff.processing.penalty import compute_jacobian_energy, penalty_energy

    config = SynConfig(fold_penalty=0.033333)
    ramp = torch.zeros(12, 12, 12)
    ramp[:, :, 1:] = -6.0  # the jump is right against the x face
    face = (ramp, torch.zeros_like(ramp), torch.zeros_like(ramp))

    je, se = compute_jacobian_energy(*face)
    total = penalty_energy(je, se).sum()
    dense = config.fold_penalty * total.clamp(min=_EPS) ** 0.25 * (total > 0)
    assert float(dense) > 0.0
    assert int((penalty_energy(je, se)[:, :, 0] > 0).sum()) > 0, "no fold on the face"

    torch.testing.assert_close(_fold_penalty(face, config), dense, rtol=1e-5, atol=1e-7)

    # The pad is linear extrapolation, not replication: that is what makes a face
    # voxel's central difference equal the one-sided difference used densely.
    v = torch.tensor([1.0, 2.0, 4.0]).reshape(1, 1, 3).expand(3, 3, 3).contiguous()
    padded = _pad_linear1(v)
    assert padded.shape == (5, 5, 5)
    torch.testing.assert_close(padded[2, 2, 0], torch.tensor(0.0))  # 2*1 - 2


def test_damping_mask_is_the_same_computed_on_a_box(monkeypatch):
    """Restricting the dilate-and-blur to the offenders' neighbourhood changes nothing.

    Dilate-then-smooth reaches (pool radius + Gaussian radius) voxels, so outside a box
    that far from any offending voxel the mask is identically zero -- computing it there
    was a max_pool3d and a separable blur over the whole volume for a few hundred
    voxels. The face and empty cases are the ones worth pinning: a box clipped at the
    volume edge, and no box at all.
    """
    import torch.nn.functional as F

    import fastfuncstuff.processing.formwarp as fw
    from fastfuncstuff.processing.cost import _separable_smooth_3d
    from fastfuncstuff.processing.formwarp import _fold_damping_mask

    def dense(jac, floor, strength, radius=1.0):
        bad = (jac < floor).to(jac.dtype)[None, None]
        core = F.max_pool3d(bad, kernel_size=5, stride=1, padding=2)[0, 0]
        return (strength * _separable_smooth_3d(core, radius, kernel_type="gauss")).clamp(0.0, 1.0)

    # The sparse path is gated on volume size (the syncs it costs do not pay below a
    # few million voxels), so a test-sized volume would silently take the dense path and
    # check nothing. Force it.
    monkeypatch.setattr(fw, "_SPARSE_GUARD_MIN_VOXELS", 0)

    torch.manual_seed(0)
    cases = {
        "scattered": torch.rand(24, 26, 28),
        "one voxel": torch.ones(24, 26, 28).index_put_(
            (torch.tensor([5]), torch.tensor([6]), torch.tensor([7])), torch.tensor([-1.0])
        ),
        "on the face": torch.ones(24, 26, 28).index_put_(
            (torch.tensor([0]), torch.tensor([0]), torch.tensor([0])), torch.tensor([-1.0])
        ),
        "nothing bad": torch.ones(24, 26, 28),
    }
    # One ULP, not bit-equality: a sub-volume's blur vectorises differently from the whole
    # volume's. "on the face" differed by 6e-8 at 0.49 in 131 voxels on an M4 with torch 2.14.
    for name, jac in cases.items():
        torch.testing.assert_close(
            _fold_damping_mask(jac, 0.3, 0.5), dense(jac, 0.3, 0.5), rtol=1e-6, atol=1e-6, msg=name
        )


@pytest.mark.parametrize(
    "changed",
    [
        (slice(8, 20), slice(9, 21), slice(10, 22)),  # interior
        (slice(0, 12), slice(9, 21), slice(10, 22)),  # against the near face
        (slice(18, 30), slice(20, 32), slice(22, 34)),  # against the far face
        (slice(15, 16), slice(16, 17), slice(17, 18)),  # a single voxel
    ],
)
def test_jacobian_refreshed_in_matches_a_full_recompute(changed):
    """Splicing a locally recomputed determinant must equal recomputing all of it.

    The contract is that the region bounds every voxel whose *determinant* changed, so
    it is the bounding box of the changed field grown by one -- the difference stencil
    reaches that far. The subtlety is that a sub-volume's own edge gets a one-sided
    difference, so the recompute has to read one voxel wider than it writes and throw
    that row away; where the region already sits on a face there is nothing to widen
    into and the one-sided difference is the correct one anyway.
    """
    from fastfuncstuff.processing.cost import _separable_smooth_3d
    from fastfuncstuff.processing.formwarp import (
        _jacobian_refreshed_in,
        _sparse_region,
        jacobian_determinant,
    )

    torch.manual_seed(0)
    field = [_separable_smooth_3d(torch.randn(30, 32, 34), 3.0) * 2.0 for _ in range(3)]
    base = jacobian_determinant(*field)

    moved = [c.clone() for c in field]
    moved[0][changed] += 0.7
    flag = torch.zeros_like(field[0], dtype=torch.bool)
    flag[changed] = True
    region = _sparse_region(flag, 1)
    assert region is not None

    torch.testing.assert_close(
        _jacobian_refreshed_in(tuple(moved), base, region),
        jacobian_determinant(*moved),
        rtol=0.0,
        atol=0.0,
    )


def test_sparse_region_pads_clips_and_reports_emptiness():
    from fastfuncstuff.processing.formwarp import _sparse_region

    flag = torch.zeros(10, 11, 12, dtype=torch.bool)
    assert _sparse_region(flag, 2) is None

    flag[5, 6, 7] = True
    assert _sparse_region(flag, 2) == (slice(3, 8), slice(4, 9), slice(5, 10))

    flag.zero_()
    flag[0, 10, 11] = True  # clipped at both ends
    assert _sparse_region(flag, 3) == (slice(0, 4), slice(7, 11), slice(8, 12))


@pytest.mark.parametrize(
    "shape", [(5, 6, 7), (2, 2, 2), (1, 5, 6), (4, 1, 6), (4, 5, 1), (1, 1, 1)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_fold_patches_match_padded_gather(shape, dtype):
    from fastfuncstuff.processing.formwarp import _gather_linear1_patches, _pad_linear1

    g = torch.Generator().manual_seed(419)
    source = torch.randn(shape, generator=g, dtype=dtype)
    # Every centre includes every face/edge/corner, plus the interior.
    centres = torch.cartesian_prod(*(torch.arange(n) for n in shape))
    actual = _gather_linear1_patches(source, centres)
    pad = _pad_linear1(source)
    step = torch.arange(3)
    offsets = torch.stack(torch.meshgrid(step, step, step, indexing="ij"), -1).reshape(27, 3)
    neighbours = centres[:, None, :] + offsets
    expected = pad[neighbours[..., 0], neighbours[..., 1], neighbours[..., 2]].reshape(-1, 3, 3, 3)
    bits = torch.int32 if dtype == torch.float32 else torch.int64
    assert torch.equal(actual.view(bits), expected.view(bits))
    # The independent singleton-axis expectation is constant, not a zero-filled halo.
    for axis, n in enumerate(shape):
        if n == 1:
            torch.testing.assert_close(
                actual.select(axis + 1, 0), actual.select(axis + 1, 2), rtol=0, atol=0
            )


def test_direct_fold_patch_gradients_match_padding():
    from fastfuncstuff.processing.formwarp import _gather_linear1_patches, _pad_linear1

    g = torch.Generator().manual_seed(832)
    source = torch.randn(5, 6, 7, generator=g, dtype=torch.float64)
    centres = torch.tensor([[0, 0, 0], [4, 5, 6], [0, 3, 4], [2, 0, 6], [2, 3, 4]])
    weights = torch.randn(5, 3, 3, 3, generator=g, dtype=torch.float64)
    direct = source.clone().requires_grad_()
    padded = source.clone().requires_grad_()
    actual = _gather_linear1_patches(direct, centres)
    full = _pad_linear1(padded)
    step = torch.arange(3)
    offsets = torch.stack(torch.meshgrid(step, step, step, indexing="ij"), -1).reshape(27, 3)
    nbr = centres[:, None, :] + offsets
    expected = full[nbr[..., 0], nbr[..., 1], nbr[..., 2]].reshape(-1, 3, 3, 3)
    a = torch.autograd.grad((actual * weights).sum(), direct)[0]
    b = torch.autograd.grad((expected * weights).sum(), padded)[0]
    torch.testing.assert_close(a, b, rtol=1e-14, atol=1e-14)


def test_direct_fold_patches_handle_strided_and_empty_inputs():
    from fastfuncstuff.processing.formwarp import _gather_linear1_patches, _pad_linear1

    source = torch.randn(6, 5, 4, generator=torch.Generator().manual_seed(71)).transpose(0, 2)
    centres = torch.tensor([[0, 0, 0], [3, 4, 5], [1, 2, 3]])
    pad = _pad_linear1(source)
    step = torch.arange(3)
    off = torch.stack(torch.meshgrid(step, step, step, indexing="ij"), -1).reshape(27, 3)
    nbr = centres[:, None] + off
    expected = pad[nbr[..., 0], nbr[..., 1], nbr[..., 2]].reshape(-1, 3, 3, 3)
    actual = _gather_linear1_patches(source, centres)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert _gather_linear1_patches(source, centres[:0]).shape == (0, 3, 3, 3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_fold_penalty_matches_previous_padded_path(monkeypatch, dtype):
    import fastfuncstuff.processing.formwarp as fw

    g = torch.Generator().manual_seed(19)
    source = [torch.randn(5, 6, 7, generator=g, dtype=dtype) * 2 for _ in range(3)]
    direct = [f.clone().requires_grad_() for f in source]
    padded = [f.clone().requires_grad_() for f in source]
    actual = fw._fold_penalty(tuple(direct), SynConfig(fold_penalty=0.033333))

    def padded_gather(field, centres):
        full = fw._pad_linear1(field)
        step = torch.arange(3, device=centres.device)
        off = torch.stack(torch.meshgrid(step, step, step, indexing="ij"), -1).reshape(27, 3)
        nbr = centres[:, None] + off
        return full[nbr[..., 0], nbr[..., 1], nbr[..., 2]].reshape(-1, 3, 3, 3)

    monkeypatch.setattr(fw, "_gather_linear1_patches", padded_gather)
    expected = fw._fold_penalty(tuple(padded), SynConfig(fold_penalty=0.033333))
    assert actual.item() > 0
    bits = torch.int32 if dtype == torch.float32 else torch.int64
    assert torch.equal(actual.view(bits), expected.view(bits))
    grad_a = torch.autograd.grad(actual, direct)
    grad_b = torch.autograd.grad(expected, padded)
    tolerance = 1e-6 if dtype == torch.float32 else 1e-12
    for a, b in zip(grad_a, grad_b, strict=True):
        torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)


def _patience_run(jac_floor: float, best_patience: int):
    fixed = _blobs(20, 22, 20)
    moving = _blobs(20, 22, 20, shift=(2.5, -1.5, 1.0))
    from fastfuncstuff.processing.formwarp import LEGACY_SYN

    config = SynConfig(
        **{**LEGACY_SYN, "shrink_factors": (1,), "smoothing_sigmas": (0.0,), "iterations": (40,)},
        # Keep the raw-cost trend from ever firing, so only patience can stop the level.
        convergence_window=5,
        convergence_threshold=-1e9,
        jac_floor=jac_floor,
        best_patience=best_patience,
        verb=0,
    )
    return formwarp(fixed, moving, config=config, device=DEVICE)


def test_best_patience_stops_once_the_kept_iterate_stands_and_returns_the_same_warp():
    """The regression: iterates past ``jac_floor`` kept lowering the raw cost, so the trend
    stop never fired and a level ran its whole cap after its last keepable iterate (90 of
    120 full-resolution iterations on an MNI fit). A floor just under 1 makes every
    compressing iterate illegal, which reproduces that shape on a phantom."""
    full = _patience_run(jac_floor=0.97, best_patience=0)
    lev = full.levels[0]
    assert lev.iters_run == 40 and lev.best_iter < 40 - 6, "phantom no longer over-runs"
    assert lev.illegal_iters > 0

    cut = _patience_run(jac_floor=0.97, best_patience=5)
    clev = cut.levels[0]
    assert clev.patience_stopped
    assert clev.iters_run == clev.best_iter + 5 + 1
    assert clev.best_iter == lev.best_iter
    for a, b in zip(full.fwd + full.inv, cut.fwd + cut.inv, strict=True):
        assert torch.equal(a, b)


def test_best_patience_does_not_stop_a_level_with_no_legal_iterate():
    """With nothing legal yet there is no kept iterate to wait on; the level must keep
    going (and fall back to the best illegal iterate), as before patience existed."""
    res = _patience_run(jac_floor=1.5, best_patience=3)
    lev = res.levels[0]
    assert lev.fold_fallback and not lev.patience_stopped
    assert lev.iters_run == 40


# --- ANTs (ITK SyN) parity options ---------------------------------------------------


def test_local_cc_update_is_ants_centre_window_derivative():
    """Against a direct per-voxel evaluation of ANTs' formula on in-bounds windows."""
    import numpy as np

    from fastfuncstuff.processing.formwarp import _local_cc_update

    g = torch.Generator().manual_seed(0)
    shape, r = (6, 7, 8), 2
    f = torch.rand(shape, generator=g, dtype=torch.float64)
    m = 0.6 * f + 0.4 * torch.rand(shape, generator=g, dtype=torch.float64)
    cost, uf, um = _local_cc_update(f, m, torch.ones(shape, dtype=torch.float64), r)

    F, M = f.numpy(), m.numpy()
    exp_m = np.zeros((3, *shape))
    exp_f = np.zeros((3, *shape))
    r2s = []

    def cdiff(v, k, j, i):
        out = []
        for ax, idx in ((2, i), (1, j), (0, k)):
            n = v.shape[ax]
            if idx == n - 1:  # ITK's image extent is open at the top, closed at the bottom
                out.append(0.0)
                continue
            sl_hi = [k, j, i]
            sl_lo = [k, j, i]
            sl_hi[ax] += 1
            sl_lo[ax] = max(idx - 1, 0)
            out.append(0.5 * (v[tuple(sl_hi)] - v[tuple(sl_lo)]))
        return out

    for k in range(shape[0]):
        for j in range(shape[1]):
            for i in range(shape[2]):
                win = (slice(max(k - r, 0), k + r + 1), slice(max(j - r, 0), j + r + 1),
                       slice(max(i - r, 0), i + r + 1))  # fmt: skip
                a, b = F[win].ravel(), M[win].ravel()
                sff = ((a - a.mean()) ** 2).sum()
                smm = ((b - b.mean()) ** 2).sum()
                sfm = ((a - a.mean()) * (b - b.mean())).sum()
                r2s.append(sfm * sfm / (sff * smm))
                fa, ma = F[k, j, i] - a.mean(), M[k, j, i] - b.mean()
                cm = 2 * sfm / (sff * smm) * (fa - sfm / smm * ma)
                cf = 2 * sfm / (sff * smm) * (ma - sfm / sff * fa)
                exp_m[:, k, j, i] = cm * np.array(cdiff(M, k, j, i))
                exp_f[:, k, j, i] = cf * np.array(cdiff(F, k, j, i))

    assert float(cost) == pytest.approx(-np.mean(r2s), rel=1e-10)
    np.testing.assert_allclose(torch.stack(um).numpy(), exp_m, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(torch.stack(uf).numpy(), exp_f, rtol=1e-8, atol=1e-12)


def test_itk_inverter_reaches_its_tolerance_and_warm_start_helps():
    from fastfuncstuff.processing.formwarp import _invert_field_itk, _sample_field_zeros

    n = 24
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, dtype=torch.float32),) * 3, indexing="ij")
    bump = torch.exp(-(((xx - 12) ** 2 + (yy - 12) ** 2 + (zz - 12) ** 2) / 30.0))
    d = (2.0 * bump, -1.0 * bump, 0.5 * bump)
    e = _invert_field_itk(d, None)
    s = _sample_field_zeros(d, *e)
    resid = torch.sqrt(sum((ec + sc) ** 2 for ec, sc in zip(e, s, strict=True)))
    assert float(resid.max()) <= 0.1
    # Starting from the answer, one sweep is enough to confirm it.
    again = _invert_field_itk(d, e, max_iter=1)
    assert max(float((a - b).abs().max()) for a, b in zip(again, e, strict=True)) < 0.05


def test_compose_update_identities():
    from fastfuncstuff.processing.formwarp import _compose_update

    g = torch.Generator().manual_seed(1)
    w = tuple(torch.randn(5, 6, 7, generator=g) * 0.3 for _ in range(3))
    zero = tuple(torch.zeros(5, 6, 7) for _ in range(3))
    assert all(torch.equal(a, b) for a, b in zip(_compose_update(zero, w), w, strict=True))
    # grid_sample at the grid points themselves: exact to float32 rounding (measured 1.8e-7).
    assert all(
        torch.allclose(a, b, atol=1e-6) for a, b in zip(_compose_update(w, zero), w, strict=True)
    )


def test_ants_parity_options_recover_a_known_shift():
    nz, ny, nx = 24, 28, 30
    fixed = _blobs(nz, ny, nx)
    moving = _blobs(nz, ny, nx, shift=(2.5, -1.5, 1.0))
    base = dict(metric="cc", cc_radius=3, grad_step=0.4, shrink_factors=(2, 1),
                smoothing_sigmas=(1.0, 0.0), iterations=(25, 25), verb=0, fold_penalty=0.0,
                metric_gradient="local", step_norm="per_half", inverter="itk")  # fmt: skip
    before = ((fixed - moving) ** 2).mean().item()
    for extra in ({}, {"update_rule": "compose", "pin_boundary": True, "restore_best": False}):
        res = formwarp(fixed, moving, config=SynConfig(**base, **extra), device=DEVICE)
        assert ((fixed - res.warped) ** 2).mean().item() < 0.1 * before, extra


def test_compose_needs_the_itk_inverter_and_local_needs_cc():
    fixed = _blobs(8, 8, 8)
    bad_configs = (
        {"update_rule": "compose", "inverter": "fixed_point"},
        {"metric_gradient": "local", "metric": "lpa"},
    )
    for bad in bad_configs:
        cfg = SynConfig(
            shrink_factors=(1,), smoothing_sigmas=(0.0,), iterations=(2,), verb=0, **bad
        )
        with pytest.raises(ValueError):
            formwarp(fixed, fixed, config=cfg, device=DEVICE)


def test_itk_convergence_rule_reproduces_values_ants_logged():
    """antsRegistration 2.6.2 --verbose, SyN level 1 on NIREP na16 -> na09."""
    from fastfuncstuff.processing.formwarp import _convergence_value_itk

    costs = [-0.9229865616005, -0.9352954357143, -0.9457278091161, -0.9541868123502,
             -0.9607977710501, -0.9655545575694, -0.9690932685600, -0.9718242223448,
             -0.9737197689329, -0.9750670069224, -0.9761224189108, -0.9770690239435,
             -0.9779700489066, -0.9787069160454, -0.9788276503336]  # fmt: skip
    assert _convergence_value_itk(costs[:9], 10) == float("inf")
    # A least-squares line would be off by 57%.
    assert _convergence_value_itk(costs[:10], 10) == pytest.approx(3.319450560794e-03, rel=1e-5)
    assert _convergence_value_itk(costs[:15], 10) == pytest.approx(5.469584820331e-04, rel=1e-5)


def test_itk_convergence_value_of_a_flat_level_is_not_zero():
    """ITK's last point sits 1e-4 inside its interval, so even a constant profile has a
    slope: 3.2e-5 over the step number. At the usual 1e-6 threshold that alone keeps a
    level going past step 30, and leaving it out stopped ours up to 10 steps early."""
    from fastfuncstuff.processing.formwarp import _convergence_value_itk

    for n in (20, 54):
        assert _convergence_value_itk([-0.9915] * n, 10) * n == pytest.approx(3.18e-5, rel=5e-3)


def test_itk_pyramid_grid_is_centred_at_spacing_f_and_fields_rescale():
    from fastfuncstuff.processing.formwarp import (
        _itk_field_between,
        _itk_level_shape,
        _itk_to_level,
    )

    full = (17, 22, 13)
    zz, yy, xx = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) for n in full), indexing="ij"
    )
    lvl = _itk_to_level(xx, (4, 4, 4))
    assert tuple(lvl.shape) == _itk_level_shape(full, (4, 4, 4)) == (4, 5, 3)
    # Centred, 4 voxels apart: x = 6 + 4 * (i - 1) for nx 13 -> 3 samples.
    torch.testing.assert_close(lvl[0, 0], torch.tensor([2.0, 6.0, 10.0]))
    # A uniform shift of 1 level-4 voxel is 4 full voxels, and 2 at level 2.
    one = tuple(torch.ones(_itk_level_shape(full, (4, 4, 4))) for _ in range(3))
    assert torch.allclose(
        _itk_field_between(one, (4, 4, 4), (1, 1, 1), full)[0], torch.full(full, 4.0)
    )
    assert torch.allclose(
        _itk_field_between(one, (4, 4, 4), (2, 2, 2), full)[1], torch.full((8, 11, 6), 2.0)
    )


def test_discrete_gaussian_is_itks_gaussian_operator():
    """exp(-t) I_n(t), normalised; checked against scipy's ive at variance 3 (ITK
    GaussianOperator, max error 0.001, gives 13 taps with centre 0.2431)."""
    from scipy.special import ive

    from fastfuncstuff.processing.formwarp import _discrete_gaussian_kernel

    k = _discrete_gaussian_kernel(3.0, torch.device("cpu"), torch.float64)
    assert k.numel() == 13
    assert float(k.sum()) == pytest.approx(1.0, abs=1e-12)
    raw = torch.tensor([ive(abs(n), 3.0) for n in range(-6, 7)], dtype=torch.float64)
    torch.testing.assert_close(k, raw / raw.sum(), rtol=1e-12, atol=1e-14)
    assert float(k[6]) == pytest.approx(0.24313, abs=1e-5)


def test_full_resolution_level_sampling_matches_the_shrunk_image_at_identity():
    from fastfuncstuff.processing.formwarp import _itk_to_level, _warp_level_from_full

    g = torch.Generator().manual_seed(2)
    full = torch.rand(17, 22, 13, generator=g)
    lvl = _itk_to_level(full, (4, 4, 4))
    zero = torch.zeros_like(lvl)
    torch.testing.assert_close(_warp_level_from_full(full, zero, zero, zero, (4, 4, 4)), lvl)
    # A one-level-voxel shift in x reads the full image four voxels along.
    one = torch.ones_like(lvl)
    shifted = _warp_level_from_full(full, one, zero, zero, (4, 4, 4))
    torch.testing.assert_close(shifted[..., :-1], lvl[..., 1:])


def test_cli_style_sets_the_defaults_and_explicit_flags_win():
    from fastfuncstuff.cli.formwarp import _style_knobs, parse_args
    from fastfuncstuff.processing.formwarp import LEGACY_SYN

    base = ["-base", "b", "-source", "s", "-prefix", "o"]
    assert _style_knobs(parse_args(base)) == {}  # SynConfig's own (ANTs) defaults
    assert _style_knobs(parse_args([*base, "-style", "legacy"])) == LEGACY_SYN
    knobs = _style_knobs(
        parse_args(
            [*base, "-style", "legacy", "-update_var", "4", "-keep", "last", "-iters", "5x5x5"]
        )
    )
    assert knobs["update_var"] == 4.0 and knobs["restore_best"] is False
    assert knobs["iterations"] == (5, 5, 5) and knobs["inverter"] == "fixed_point"
    # ANTs' per-level variance spelling.
    assert _style_knobs(parse_args([*base, "-update_var", "16x9x4x3"]))["update_var"] == (
        16.0,
        9.0,
        4.0,
        3.0,
    )


def test_local_cc_update_stays_bounded_on_flat_bright_patches():
    """Float32 cancellation on a flat bright patch can yield vff < 0 while vmm > 0.

    Previously ``abs(vff * vmm) > thr * scale^2`` passed while ``clamp(min=tiny)``
    forced the denominator to ~1e-38, blowing cost up to ~-1e13 on real T1w images.
    """
    from fastfuncstuff.processing.formwarp import _local_cc_update

    torch.manual_seed(0)
    f = torch.full((24, 24, 24), 1000.1, dtype=torch.float32)
    m = 500.0 + 300.0 * torch.randn(24, 24, 24, dtype=torch.float32)
    w = torch.ones_like(f)

    cost_cpu, uf_cpu, um_cpu = _local_cc_update(f, m, w, radius=4)
    assert -1.01 <= float(cost_cpu) <= 0.0
    assert all(torch.isfinite(u).all() for u in (*uf_cpu, *um_cpu))


def test_recursive_gaussian_is_itks_filter_and_not_a_gaussian():
    """Against SimpleITK 2.5.2's RecursiveGaussianImageFilter on an impulse (float32)."""
    from fastfuncstuff.processing.formwarp import _recursive_gaussian_kernel, _smooth_image

    itk = {
        1.0: [0.400101, 0.2426204, 0.05411057, 0.004285851, -0.0001952958, -0.0005836652],
        2.0: [0.2000397, 0.1765549, 0.1213037, 0.06494286, 0.02705382, 0.008695136],
        3.0: [0.1333608, 0.1261591, 0.1067959, 0.08086973, 0.05481479, 0.03325951],
    }
    for sigma, want in itk.items():
        k = _recursive_gaussian_kernel(sigma, torch.device("cpu"), torch.float64)
        mid = k.numel() // 2
        assert_close(k[mid : mid + 6], torch.tensor(want, dtype=torch.float64), rtol=0, atol=1e-7)
        assert_close(k, k.flip(0))
    # the edge value goes on for ever: a constant stays constant
    flat = torch.full((9, 11, 30), 3.0)
    assert_close(_smooth_image(flat, 2.0, "recursive"), flat, rtol=1e-6, atol=0)


def test_itk_inversion_does_not_stop_on_the_step_limit():
    """SyN's step is capped at 0.1 voxel, the inverter's own tolerance, so the first
    inversion begins exactly on it. ANTs takes the second sweep."""
    from fastfuncstuff.processing.formwarp import _invert_field_itk

    shape = (12, 12, 12)
    d = tuple(torch.zeros(shape) for _ in range(3))
    d[0][3:9, 3:9, 3:9] = 0.1
    e = _invert_field_itk(d, None)
    # one sweep: 0.75 of an update capped at 0.75 of the largest, -0.05625; the second adds
    # half of one capped at half of what is left
    assert float(e[0][6, 6, 6]) == pytest.approx(-0.0671875, rel=1e-5)


@pytest.mark.parametrize("metric", ["mse", "mi"])
def test_ants_force_is_the_slope_of_the_metric_in_the_moving_voxel(metric):
    """ITK's dense derivative, before the image gradient: minus d(cost)/d(m_i), up to the
    1/N that mean squares leaves out."""
    from fastfuncstuff.processing.ants_metrics import _force

    g = torch.Generator().manual_seed(1)
    f = torch.rand((6, 7, 8), generator=g, dtype=torch.float64)
    m = (0.7 * f + 0.3 * torch.rand((6, 7, 8), generator=g, dtype=torch.float64)) ** 2
    inside = torch.ones_like(f)
    value, coef = _force(f, m, inside, metric, 16)
    h = 1e-6
    lo, hi = m.min(), m.max()
    # voxels that do not set the histogram's range, and sit clear of a bin edge
    picks = [i for i in range(0, m.numel(), 23) if lo < m.view(-1)[i] < hi]
    for i in picks:
        up, dn = m.clone(), m.clone()
        up.view(-1)[i] += h
        dn.view(-1)[i] -= h
        slope = (_force(f, up, inside, metric, 16)[0] - _force(f, dn, inside, metric, 16)[0]) / (
            2 * h
        )
        scale = f.numel() if metric == "mse" else 1
        assert float(coef.view(-1)[i]) == pytest.approx(-float(slope) * scale, rel=1e-4, abs=1e-9)
    # identical images: mean squares is at its minimum, mutual information at its best
    best, _ = _force(f, f, inside, metric, 16)
    assert float(best) < float(value)


def test_demons_force_uses_the_fixed_gradient_and_ignores_tiny_differences():
    from fastfuncstuff.processing.ants_metrics import ants_update
    from fastfuncstuff.processing.formwarp import _itk_gradient

    f = torch.linspace(0, 1, 10)[None, None].expand(8, 9, 10).clone()
    m = f + 0.05
    m[:, :, 6:] = f[:, :, 6:] + 0.0005
    _, _, um = ants_update(f, m, torch.ones_like(f), "demons", _itk_gradient)
    diff, grad = -0.05, 1 / 9
    assert float(um[0][4, 4, 3]) == pytest.approx(diff * grad / (diff**2 + grad**2), rel=1e-4)
    assert float(um[0][4, 4, 7].abs()) == 0.0


def test_several_metrics_share_the_force_and_the_first_one_decides():
    from fastfuncstuff.processing.ants_metrics import combine_updates

    g = torch.Generator().manual_seed(2)
    u = [tuple(torch.randn((5, 5, 5), generator=g) for _ in range(3)) for _ in range(4)]
    a = (torch.tensor(-0.9), u[0], u[1])
    # the same direction in other units adds nothing: only the size differs
    b = (torch.tensor(7.0), tuple(100 * c for c in u[0]), tuple(100 * c for c in u[1]))
    cost, uf, um = combine_updates([a, b], [1.0, 1.0])
    assert float(cost) == pytest.approx(-0.9)
    for got, want in ((uf, u[0]), (um, u[1])):
        cos = sum((x * y).sum() for x, y in zip(got, want, strict=True))
        cos = cos / (sum((x**2).sum() for x in got) * sum((x**2).sum() for x in want)).sqrt()
        assert float(cos) == pytest.approx(1.0, abs=1e-6)
    # weights are shares: (3, 1) and (0.75, 0.25) are one setting
    c = (torch.tensor(0.0), u[2], u[3])
    for x, y in zip(
        combine_updates([a, c], [3.0, 1.0])[1],
        combine_updates([a, c], [0.75, 0.25])[1],
        strict=True,
    ):
        assert_close(x, y)


def test_histogram_matching_is_itks_filter():
    """Against SimpleITK's HistogramMatchingImageFilter (256 levels, 12 points, at mean)."""
    import numpy as np

    from fastfuncstuff.processing.ants_metrics import _match_histogram

    x = np.linspace(0, 1, 6 * 7 * 8).reshape(6, 7, 8)
    src = (x**2 + 0.05 * np.random.default_rng(3).random(x.shape)).astype(np.float32)
    ref = (np.sqrt(x) * 3 + 1).astype(np.float32)
    want = [1.003617, 1.256536, 1.268973, 1.706972, 2.171899, 2.964546, 3.23209, 3.537379,
            3.78246, 4.0]  # fmt: skip
    got = _match_histogram(torch.from_numpy(src), torch.from_numpy(ref)).reshape(-1)[::37]
    assert_close(got, torch.tensor(want), rtol=1e-5, atol=1e-5)


def test_ants_metrics_recover_a_shift_and_axis_weights_hold_an_axis():
    fixed, moving = _blobs(24, 28, 30), _blobs(24, 28, 30, shift=(2.5, -1.5, 1.0))
    for metric in ("mse", "mi", "demons"):
        cfg = SynConfig(metric=metric, shrink_factors=(2, 1), smoothing_sigmas=(1.0, 0.0),
                        iterations=(60, 30), verb=0)  # fmt: skip
        res = formwarp(fixed, moving, config=cfg, device=torch.device("cpu"))
        before = float(((moving - fixed) ** 2).mean())
        assert float(((res.warped - fixed) ** 2).mean()) < 0.25 * before, metric
    cfg = SynConfig(axis_weight=(0.0, 1.0, 1.0), shrink_factors=(2,), smoothing_sigmas=(1.0,),
                    iterations=(10,), verb=0)  # fmt: skip
    res = formwarp(fixed, moving, config=cfg, device=torch.device("cpu"))
    assert float(res.fwd[0].abs().max()) == 0.0
    assert float(res.fwd[1].abs().max()) > 0.0


def test_a_second_identical_pair_changes_nothing():
    fixed, moving = _blobs(24, 28, 30), _blobs(24, 28, 30, shift=(2.5, -1.5, 1.0))
    cfg = SynConfig(shrink_factors=(2,), smoothing_sigmas=(1.0,), iterations=(8,), verb=0)
    one = formwarp(fixed, moving, config=cfg, device=torch.device("cpu"))
    two = formwarp(fixed, moving, config=cfg, device=torch.device("cpu"),
                   channels=[SynChannel(fixed, moving, weight=2.0)])  # fmt: skip
    for a, b in zip(one.fwd, two.fwd, strict=True):
        assert_close(a, b, rtol=0, atol=1e-4)


def test_axis_factors_are_ants_shrink_factors_per_dimension():
    """Each level goes towards cubic: the finest axis takes the factor, the rest what lands
    nearest that size, the smaller of two equals."""
    from fastfuncstuff.processing.formwarp import _axis_factors

    assert _axis_factors(4, None) == (4, 4, 4)
    assert _axis_factors(4, (2.0, 2.0, 5.0)) == (2, 4, 4)  # (z, y, x): 10 is nearer 8 than 5
    assert _axis_factors(3, (1.0, 2.0, 1.0)) == (3, 1, 3)  # y: 2 and 4 are equally near 3
    assert _axis_factors(1, (1.0, 3.0, 1.0)) == (1, 1, 1)


def test_uneven_voxels_pull_per_mm_not_per_voxel():
    """The force is a gradient per mm turned into voxels of the level, so an axis three
    times as long gets a ninth of the pull for the same voxel gradient."""
    fixed, moving = _blobs(24, 28, 30), _blobs(24, 28, 30, shift=(1.5, 0.0, 1.5))
    cfg = SynConfig(metric="mse", shrink_factors=(1,), smoothing_sigmas=(0.0,), iterations=(1,),
                    update_var=0.0, metric_gradient="local", verb=0)  # fmt: skip
    cube, tall = (
        formwarp(fixed, moving, config=cfg, device=DEVICE, spacing=s).moving_to_mid
        for s in ((2.0, 2.0, 2.0), (2.0, 2.0, 6.0))
    )
    at = tuple(int(i) for i in torch.nonzero(cube[0].abs() == cube[0].abs().max())[0])
    ratio = (tall[2][at] / tall[0][at]) / (cube[2][at] / cube[0][at])
    assert float(ratio) == pytest.approx(1 / 9, rel=2e-2)  # the inversion bends it 0.6%


def test_a_metric_mask_moves_with_its_image():
    """The part of the moving image outside its mask stays out of the fit wherever the warp
    has taken it, so what it holds cannot change the answer."""
    from fastfuncstuff.processing.formwarp import _warp_mask

    mask = torch.zeros(12, 12, 12)
    mask[:, :, 6:] = 1.0
    shape = (6, 6, 6)
    still = tuple(torch.zeros(shape) for _ in range(3))
    moved = (torch.full(shape, 1.0), torch.zeros(shape), torch.zeros(shape))  # 2 voxels in x
    assert _warp_mask(mask, still, (2, 2, 2))[3, 3].tolist() == [False] * 3 + [True] * 3
    # and beyond the last voxel there is nothing
    assert _warp_mask(mask, moved, (2, 2, 2))[3, 3].tolist() == [False] * 2 + [True] * 3 + [False]

    fixed, moving = _blobs(24, 28, 30), _blobs(24, 28, 30, shift=(1.5, -1.0, 1.0))
    keep = torch.ones(24, 28, 30)
    keep[:, :, 24:] = 0.0
    spoiled = moving.clone()
    spoiled[:, :, 26:] += 0.7 * torch.rand(24, 28, 4, generator=torch.Generator().manual_seed(0))
    cfg = SynConfig(metric="mse", shrink_factors=(1,), smoothing_sigmas=(0.0,), iterations=(8,),
                    verb=0)  # fmt: skip
    a, b = (
        formwarp(fixed, v / v.max(), config=cfg, device=DEVICE, moving_mask=keep).fwd[0]
        for v in (moving, torch.minimum(spoiled, moving.max()))
    )
    assert float(a.abs().max()) > 0.3
    assert_close(a, b, rtol=0, atol=1e-5)


def test_a_level_with_no_iterations_is_passed_through():
    """ANTs' quick recipe ends in x0: the warp of the level above, on the full grid."""
    fixed, moving = _blobs(24, 28, 30), _blobs(24, 28, 30, shift=(2.0, 0.0, 0.0))
    kw = {"smoothing_sigmas": (1.0, 0.0), "shrink_factors": (2, 1), "verb": 0}
    res = formwarp(fixed, moving, config=SynConfig(iterations=(15, 0), **kw), device=DEVICE)
    assert float(((res.warped - fixed) ** 2).mean()) < 0.5 * float(((moving - fixed) ** 2).mean())
    assert [s.iters_run for s in res.levels] == [15, 0]


def test_style_ants_leaves_out_what_ants_does_not_have(tmp_path, monkeypatch):
    """Same engine, but the field-of-view protection belongs to our own style."""
    import nibabel as nib
    import numpy as np

    from fastfuncstuff.cli import formwarp as cli

    seen = {}

    def spy(*_, **kw):
        seen[style] = kw["moving_cover"] is not None
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "formwarp", spy)
    fixed, moving = _blobs(24, 28, 30) + 0.2, _blobs(24, 28, 30) + 0.2
    moving[:5] = 0.0  # slices the source never acquired
    for name, v in (("base", fixed), ("src", moving)):
        nib.save(nib.Nifti1Image(v.permute(2, 1, 0).numpy(), np.eye(4)), tmp_path / f"{name}.nii")
    for style in ("ffs", "ants"):
        with pytest.raises(KeyboardInterrupt):
            cli.main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "src.nii"),
                      "-prefix", str(tmp_path / "o"), "-style", style, "-device", "cpu"])  # fmt: skip
    assert seen == {"ffs": True, "ants": False}


def test_the_compiled_level_warp_is_grid_samples():
    """Uneven factors, an axis of one voxel, and points past the edge."""
    g = torch.Generator().manual_seed(1)
    for full, level, factors in (
        ((13, 16, 18), (6, 4, 9), (2, 4, 2)),
        ((1, 16, 18), (1, 8, 6), (1, 2, 3)),
    ):
        img = torch.rand(full, generator=g, dtype=torch.float64)
        d = [3.0 * torch.randn(level, generator=g, dtype=torch.float64) for _ in range(3)]
        slow = _warp_level_from_full(img, *(c.clone().requires_grad_() for c in d), factors)
        fast = _warp_level_from_full(img, *d, factors)
        assert float((slow == 0).double().mean()) > 0.01  # some did leave the image
        assert_close(fast, slow.detach(), rtol=0, atol=1e-12)


def test_mutual_information_is_the_same_compiled_and_scattered():
    """The CPU runs a compiled kernel and a GPU tensor operations; both are run here on
    images that are mostly background, with part of them masked off."""
    from fastfuncstuff.processing.ants_metrics import _mattes_by_scatter
    from fastfuncstuff.processing.numba_kernels import mattes_force_cpu, mattes_histogram_cpu

    g = torch.Generator().manual_seed(2)
    f = (torch.rand(9, 10, 11, generator=g, dtype=torch.float64) - 0.6).clamp(min=0) / 0.4
    m = (0.7 * f + 0.3 * torch.rand(9, 10, 11, generator=g, dtype=torch.float64)) * (f > 0)
    inside = (torch.rand(9, 10, 11, generator=g) > 0.2).double()
    scale = (0.0, 1.0 / 28, 0.0, 1.0 / 28)
    joint = mattes_histogram_cpu(f, m, inside, scale, 32)
    other, force = _mattes_by_scatter(f, m, inside, scale, 32)
    assert_close(joint, other, rtol=0, atol=1e-10)
    assert float(joint.sum()) == pytest.approx(float(inside.sum()))
    table = torch.rand(32, 32, generator=g, dtype=torch.float64)
    assert_close(mattes_force_cpu(f, m, inside, scale, table), force(table), rtol=0, atol=1e-12)


def test_an_image_ends_half_a_voxel_past_its_last_one():
    """ITK's rule, on the compiled path and the differentiable one."""
    ramp = torch.arange(1.0, 7.0).view(1, 1, 6).expand(4, 5, 6).contiguous()
    zero = torch.zeros(4, 5, 6)
    for step, want in ((-0.3, 1.0), (-0.7, 0.0), (0.5, 1.5), (5.3, 6.0), (5.6, 0.0)):
        for leaf in (False, True):
            xd = torch.full((4, 5, 6), step).requires_grad_(leaf)
            got = _warp_level_from_full(ramp, xd, zero, zero, (1, 1, 1)).detach()
            assert float(got[1, 1, 0]) == pytest.approx(want), (step, leaf)


def test_b_spline_smoothing_recovers_a_shift():
    fixed, moving = _blobs(24, 28, 30), _blobs(24, 28, 30, shift=(1.5, -1.0, 1.0))
    before = float(((moving - fixed) ** 2).mean())
    for knots in (6.0, (6, 6, 6)):  # coarser, and the edges hold every control point
        cfg = SynConfig(metric="cc", shrink_factors=(2, 1), smoothing_sigmas=(1.0, 0.0),
                        iterations=(25, 15), update_knots=knots, verb=0)  # fmt: skip
        res = formwarp(fixed, moving, config=cfg, device=DEVICE)
        assert float(((res.warped - fixed) ** 2).mean()) < 0.1 * before
    with pytest.raises(ValueError, match="compose"):
        cfg.update_rule = "additive"
        formwarp(fixed, moving, config=cfg, device=DEVICE)


def test_knots_on_the_command_line():
    from fastfuncstuff.cli.formwarp import _knots

    assert _knots("26mm", (2.0, 2.0, 2.0)) == 13.0
    assert _knots("13", (2.0, 2.0, 2.0)) == _knots("13vox", (2.0, 2.0, 2.0)) == 13.0
    assert _knots("7x8x7", None) == (7, 8, 7)
    with pytest.raises(ValueError, match="lattice"):
        _knots("7x8", None)


def _turned(x_deg, z_deg):
    a, b = np.deg2rad(x_deg), np.deg2rad(z_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return rx @ rz


SAGITTAL = np.array([[0.0, 0, -1], [1, 0, 0], [0, -1, 0]])


def test_only_a_grid_itk_sees_askew_counts_as_tilted():
    from fastfuncstuff.processing.formwarp import _tilt

    straight = np.diag([-1.0, 1, 1])
    assert _tilt(None, (1, 1, 5)) is None
    assert _tilt(straight, (2, 2, 5)) is None
    assert _tilt(SAGITTAL, None) is None and _tilt(SAGITTAL, (1, 1, 1)) is None
    assert _tilt(SAGITTAL, (1, 1, 1.2)) is not None  # the sizes go with the wrong axes
    assert _tilt(_turned(20, 0), None) is not None


def test_itk_measures_a_tilted_vector_by_the_wrong_sizes():
    """One voxel along i of a sagittal 1 x 1 x 5 mm grid is 1 mm along the scanner's y,
    which ITK divides by the size of axis j; one along k is 5 mm of x, over that of i."""
    from fastfuncstuff.processing.formwarp import _peak_length, _ruler, _tilt

    def length(xyz, axes, sizes):
        d = tuple(torch.full((3, 3, 3), float(c)) for c in xyz)
        return _peak_length(d, _ruler(_tilt(axes, sizes)))

    assert length((1, 0, 0), SAGITTAL, (1, 1, 5)) == pytest.approx(1.0)
    assert length((0, 0, 1), SAGITTAL, (1, 1, 5)) == pytest.approx(5.0)
    assert length((0, 1, 0), SAGITTAL, (1, 1, 5)) == pytest.approx(0.2)
    # cubic voxels: a length is a length, however the head lies
    assert length((1, 2, 2), _turned(33, 12), (2, 2, 2)) == pytest.approx(3.0)


@pytest.mark.parametrize("sizes", [(1.0, 1.0, 1.0), (2.0, 2.0, 2.4), (1.0, 1.0, 5.0)])
def test_tilted_gradient_routes_agree_and_keep_a_slope(sizes, monkeypatch):
    """The compiled one once raced between threads, differently on every call."""
    from fastfuncstuff.processing.formwarp import _tilt, _tilted_gradient

    tilt = _tilt(_turned(35, 4), sizes)
    vol = torch.randn(17, 18, 19, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    got = [torch.stack(_tilted_gradient(vol, tilt)) for _ in range(5)]
    z, y, x = torch.meshgrid(*(torch.arange(n).double() for n in vol.shape), indexing="ij")
    ramp = torch.stack(_tilted_gradient(3 * x - 2 * y + z, tilt))[:, 4:-4, 4:-4, 4:-4]
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    want = torch.stack(_tilted_gradient(vol, tilt))
    for g in got:
        torch.testing.assert_close(g, want, atol=1e-10, rtol=0)
    slope = torch.tensor([3.0, -2.0, 1.0], dtype=torch.float64).view(3, 1, 1, 1)
    torch.testing.assert_close(ramp, slope.expand_as(ramp), atol=1e-10, rtol=0)


def test_axis_weights_follow_the_scanner_with_its_axes():
    """ANTs' -g: on a sagittal scan the scanner's x runs along k."""
    from fastfuncstuff.processing.formwarp import _weigh_axes

    u = tuple(torch.full((2, 2, 2), float(v)) for v in (1, 2, 3))
    assert [float(c[0, 0, 0]) for c in _weigh_axes(u, (0.5, 1, 1), None, None)] == [0.5, 2, 3]
    got = _weigh_axes(u, (0.5, 1, 1), SAGITTAL, (1.0, 1.0, 5.0))
    assert [float(c[0, 0, 0]) for c in got] == pytest.approx([1, 2, 1.5])


@pytest.mark.parametrize("metric", ["cc", "mse"])
def test_a_tilted_grid_recovers_the_shift_and_a_straight_one_is_untouched(metric):
    fixed, moving = _blobs(24, 28, 30), _blobs(24, 28, 30, shift=(1.5, -1.0, 1.0))
    cfg = SynConfig(metric=metric, shrink_factors=(2, 1), smoothing_sigmas=(1.0, 0.0),
                    iterations=(20, 15), verb=0)  # fmt: skip
    sizes = (2.0, 2.0, 2.4)
    plain = formwarp(fixed, moving, config=cfg, device=DEVICE, spacing=sizes).warped
    same = formwarp(fixed, moving, config=cfg, device=DEVICE, spacing=sizes, axes=np.eye(3)).warped
    torch.testing.assert_close(same, plain, rtol=0, atol=0)
    axes = _turned(30, 5)
    tilted = formwarp(fixed, moving, config=cfg, device=DEVICE, spacing=sizes, axes=axes).warped
    before = float(((moving - fixed) ** 2).mean())
    assert float(((tilted - fixed) ** 2).mean()) < 0.1 * before
    assert float((tilted - plain).abs().max()) > 1e-4


@pytest.mark.parametrize("radius", [2, 4])
def test_a_window_with_nothing_in_one_image_pulls_on_neither(radius):
    # ANTs calls a window flat under 2e-16. Window sums kept by adding a voxel and taking
    # one off carry the bright side's rounding (1e-14) into the empty one, which then pulled.
    g = torch.Generator().manual_seed(5)
    f, m = (torch.rand(20, 24, 40, generator=g, dtype=torch.float64) ** 4 for _ in range(2))
    f[..., 14:] = 0.0
    empty = 14 + radius
    _, uf, um = _local_cc_update(f, m, torch.ones_like(f), radius)
    for part in (*uf, *um):
        assert part[..., empty:].abs().max() == 0.0
    assert max(float(v[..., :14].abs().max()) for v in um) > 1e-3


def test_a_faint_force_still_takes_the_full_step():
    # A step is the force over its own peak, however small that is. One hot voxel leaves the
    # rest of the image at a thousandth of full scale, and a 1e-6 floor under the peak then
    # all but stopped the fit (and shortened BSplineSyN's later steps on ordinary images).
    fixed, moving = _blobs(20, 22, 24), _blobs(20, 22, 24, shift=(0.0, 1.0, 1.5))
    cfg = SynConfig(
        metric="mse", shrink_factors=(1,), smoothing_sigmas=(0.0,), iterations=(6,), verb=0
    )

    def moved(hot: float) -> float:
        for v in (fixed, moving):
            v[0, 0, 0] = hot
        fit = formwarp(fixed, moving, config=cfg, device=torch.device("cpu"))
        return float(torch.stack(fit.fwd).abs().max())

    assert moved(2000.0) > 0.9 * moved(1.0) > 0.3


def _brain_with_ringing():
    """A blob in an empty background, and the same moved, dipping below zero at its rim as
    a sharp interpolation leaves it."""
    n, g = 40, torch.Generator().manual_seed(5)
    zz, yy, xx = torch.meshgrid(*[torch.arange(float(n))] * 3, indexing="ij")
    texture = _smooth_image(torch.randn(n, n, n, generator=g), 1.5)

    def brain(shift):
        r = ((xx - 20 - shift) ** 2 + (yy - 20) ** 2 + (zz - 20) ** 2).sqrt()
        v = (r < 10) * (100 + 400 * torch.roll(texture, round(shift), 2))
        return v - 6.0 * ((r >= 10) & (r < 11))

    return brain(0).clamp(min=0), brain(1)


def test_ringing_below_zero_does_not_make_the_background_uneven(monkeypatch):
    # Scaled to [0, 1] an empty background was 0.03, which float32 cannot resample to the
    # flatness ANTs tests for: GPUs were 0.3 mm from ANTs on wsinc5-aligned sources.
    # Plain torch in float32 is what CUDA runs.
    f, m = _brain_with_ringing()
    config = SynConfig(
        shrink_factors=(2,), smoothing_sigmas=(1.0,), iterations=(6,), cc_radius=2, verb=0
    )
    compiled = formwarp(f, m, config=config, device=torch.device("cpu"))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    plain = formwarp(f, m, config=config, device=torch.device("cpu"))
    costs = [torch.tensor(r.levels[0].cost_trace) for r in (compiled, plain)]
    assert_close(costs[1], costs[0], rtol=1e-5, atol=0)
    assert_close(torch.stack(plain.fwd), torch.stack(compiled.fwd), rtol=0, atol=1e-3)


@pytest.mark.parametrize("plain", [False, True])
def test_an_offset_image_keeps_its_offset_outside_too(plain, monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: plain)
    v = _smooth_image(torch.rand(12, 14, 16, generator=torch.Generator().manual_seed(0)), 1.0)
    away = tuple(torch.full((6, 7, 8), s) for s in (3.0, -2.0, 0.4))  # some points leave the grid
    want = _warp_level_from_full(v, *away, (2, 2, 2))
    assert (want == 0).any() and (want > 0).any()
    got = _warp_level_from_full(v - 0.25, *away, (2, 2, 2), -0.25)
    assert_close(got, want - 0.25, rtol=0, atol=1e-6)
