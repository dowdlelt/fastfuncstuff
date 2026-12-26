"""Tests for fastfuncstuff.processing.warp module.

Covers helper/utility functions, dataclasses, and algorithmic components
that can be tested in isolation without NIfTI files.
"""

import math
import os

import pytest
import torch
from torch import Tensor

from fastfuncstuff.processing.warp import (
    PatchSpec,
    QwarpConfig,
    WarpState,
    _autobox,
    _blur_for_patch,
    _box_sums,
    _checkerboard_phases,
    _compute_hfactor,
    _compute_support_padding,
    _crop_padding,
    _dedup_last_wins,
    _filter_patches,
    _generate_patch_grid,
    _get_basis_config,
    _gn_normal_eqs_3d,
    _gn_normal_eqs_local,
    _gn_steepest_descent_images,
    _gn_steepest_descent_images_broadcast,
    _make_kernel_1d,
    _maybe_compile,
    _pad_volume,
    _pad_volume_faces,
)

DEVICE = torch.device("cpu")


@pytest.mark.parametrize("n_dims", [1, 2, 3])
def test_gn_steepest_descent_images_matches_direction_major_cat(n_dims):
    torch.manual_seed(41)
    g = torch.randn(n_dims, 4, 35, device=DEVICE)
    hw = torch.rand(n_dims, 1, 1, device=DEVICE)
    bt = torch.randn(35, 4, device=DEVICE)
    expected = torch.cat(
        [(hw[axis] * g[axis]).unsqueeze(-1) * bt for axis in range(n_dims)], dim=-1
    )
    actual = _gn_steepest_descent_images_broadcast(g, hw, bt)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _unchunked_normal_eqs_3d(w, g, hw, bt, omega, wsum, base_hat):
    """The pre-chunking form of :func:`_gn_normal_eqs_3d`, held whole."""
    mw = (omega * w).sum(-1, keepdim=True) / wsum
    sw = ((omega * w * w).sum(-1, keepdim=True) / wsum - mw * mw).clamp_min(1e-12).sqrt()
    res = base_hat - (w - mw) / sw
    dw = _gn_steepest_descent_images(g, hw, bt)
    mdw = (omega.unsqueeze(-1) * dw).sum(1, keepdim=True) / wsum.unsqueeze(-1)
    jn = (dw - mdw) / sw.unsqueeze(-1)
    jnw = jn * omega.unsqueeze(-1)
    return torch.einsum("bvn,bvm->bnm", jnw, jn), torch.einsum("bvn,bv->bn", jnw, res)


def _unchunked_normal_eqs_local(w, g, hw, bt, omega, base_hat, kernel, dims):
    """The pre-chunking form of :func:`_gn_normal_eqs_local`, held whole."""
    from fastfuncstuff.processing.cost import _batched_separable_smooth_3d

    b, v = w.shape
    nzh, nyh, nxh = dims

    def sm(flat):
        return _batched_separable_smooth_3d(flat.reshape(b, 1, nzh, nyh, nxh), kernel).reshape(b, v)

    sw = sm(omega).clamp_min(1e-10)
    mw = sm(omega * w) / sw
    sd = (sm(omega * w * w) / sw - mw * mw).clamp_min(1e-10).sqrt()
    res = base_hat - (w - mw) / sd
    dw = _gn_steepest_descent_images(g, hw, bt)
    jn = dw / sd.unsqueeze(-1)
    jnw = jn * omega.unsqueeze(-1)
    return torch.einsum("bvn,bvm->bnm", jnw, jn), torch.einsum("bvn,bv->bn", jnw, res)


@pytest.mark.parametrize("chunk", [1, 37, 10**9])
def test_gn_normal_eqs_chunking_matches_whole_tensor(monkeypatch, chunk):
    """Splitting the steepest-descent images over voxels changes nothing.

    The chunking exists because those columns carry a parameter axis on top of
    the volume and blew a 16 GB card apart at 0.7 mm; a chunk size of one voxel
    is the degenerate end of the same loop, so it has to give the same answer as
    holding them whole.
    """
    import fastfuncstuff.processing.warp as warp_mod

    monkeypatch.setattr(warp_mod, "gn_normal_eqs_voxel_chunk", lambda *a, **k: chunk)
    torch.manual_seed(7)
    dims = (5, 6, 7)
    b, v, d, nb = 3, dims[0] * dims[1] * dims[2], 3, 8
    w = torch.rand(b, v, device=DEVICE)
    g = torch.rand(d, b, v, device=DEVICE)
    hw = torch.rand(d, 1, 1, device=DEVICE)
    bt = torch.rand(v, nb, device=DEVICE)
    omega = torch.rand(b, v, device=DEVICE)
    wsum = omega.sum(-1, keepdim=True)
    base_hat = torch.rand(b, v, device=DEVICE)
    kernel = _make_kernel_1d("gaussian", 1.0, DEVICE)

    hmat, grad = _gn_normal_eqs_3d(w, g, hw, bt, omega, wsum, base_hat)
    exp_h, exp_g = _unchunked_normal_eqs_3d(w, g, hw, bt, omega, wsum, base_hat)
    torch.testing.assert_close(hmat, exp_h, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(grad, exp_g, atol=1e-4, rtol=1e-4)

    hmat, grad = _gn_normal_eqs_local(w, g, hw, bt, omega, base_hat, kernel, dims)
    exp_h, exp_g = _unchunked_normal_eqs_local(w, g, hw, bt, omega, base_hat, kernel, dims)
    torch.testing.assert_close(hmat, exp_h, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(grad, exp_g, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# QwarpConfig dataclass
# ---------------------------------------------------------------------------


class TestQwarpConfig:
    def test_defaults(self):
        cfg = QwarpConfig()
        assert cfg.minpatch == 25
        assert cfg.blur_base == pytest.approx(2.345)
        assert cfg.blur_source == pytest.approx(2.345)
        assert cfg.pblur_base == 0.0
        assert cfg.pblur_source == 0.0
        assert cfg.use_quintic is False
        assert cfg.use_lite is True
        assert cfg.cost_method == "pearclp"
        assert cfg.penalty_factor == 0.033  # matches AFNI Hpen_fbase
        assert cfg.penalty_first_level == 3  # matches AFNI Hpen_first_lev
        assert cfg.shrink == pytest.approx(0.749999)
        assert cfg.max_level == 666
        assert cfg.start_level == 0
        assert cfg.warp_flags == 0
        assert cfg.axis_weights == (1.0, 1.0, 1.0)
        assert cfg.verb == 1
        assert cfg.batch_optimizer_lr == pytest.approx(0.008)
        assert cfg.batch_optimizer_iters == 60
        assert cfg.hfactor_q == 1.0
        assert cfg.maxdisp == 0.0
        assert cfg.lpa_sigma == 4.0
        assert cfg.lpa_kernel == "gauss"
        assert cfg.level_stop_tol == 0.0
        assert cfg.compile is False
        assert cfg.pyramid_factor == 1
        assert cfg.reject_worse_levels is False

    def test_interlevel_warp_is_not_smoothed(self, monkeypatch):
        """AFNI composes patch updates without blurring the displacement field."""
        import fastfuncstuff.processing.warp as warp_mod
        import fastfuncstuff.processing.weight as weight_mod

        def fail_smoothing(*args, **kwargs):
            raise AssertionError("qwarp smoothed the accumulated warp between levels")

        monkeypatch.setattr(weight_mod, "_gaussian_smooth_3d", fail_smoothing)
        base = torch.rand(20, 20, 20) + 0.1
        weight = torch.ones_like(base)
        warp_mod.qwarp(
            base,
            base.clone(),
            weight=weight,
            mask=weight.byte(),
            config=QwarpConfig(
                blur_base=0.0,
                blur_source=0.0,
                minpatch=9,
                max_level=1,
                batch_optimizer_iters_lev0=1,
                gn_iters=1,
                verb=0,
            ),
            device=torch.device("cpu"),
            pad=False,
        )

    @pytest.mark.parametrize("pblur", [0.0, 0.09])
    def test_gn_source_gradient_follows_the_source(self, monkeypatch, pblur):
        """GN's cached source gradient is rebuilt when -pblur re-blurs the source.

        It used to be built once from the level-0 blur and kept for every level, so
        the normal equations differentiated an image the cost was not scoring.
        """
        import fastfuncstuff.processing.warp as warp_mod

        taken: list[Tensor] = []
        real = torch.gradient

        def counting(t, *a, **k):
            taken.append(t)
            return real(t, *a, **k)

        monkeypatch.setattr(torch, "gradient", counting)
        g = torch.Generator().manual_seed(0)
        base = torch.rand(24, 24, 24, generator=g) + 0.1
        log: list[dict] = []
        warp_mod.qwarp(
            base,
            (base + 0.05 * torch.rand(24, 24, 24, generator=g)).clamp_min(0),
            weight=torch.ones_like(base),
            mask=torch.ones_like(base).byte(),
            config=QwarpConfig(
                blur_base=0.0, blur_source=0.0, pblur_source=pblur, minpatch=11, max_level=2,
                gn_iters=1, verb=0,
            ),
            device=torch.device("cpu"),
            pad=False,
            level_log=log,
        )  # fmt: skip
        levels = len(log)
        assert levels >= 2
        sources = {id(t) for t in taken if t.shape == base.shape}
        # level_log starts at level 1; the global level 0 blurs (and solves) once more.
        assert len(sources) == (levels + 1 if pblur > 0 else 1)

    def test_custom_values(self):
        cfg = QwarpConfig(
            minpatch=9,
            use_quintic=True,
            cost_method="lpa",
            warp_flags=3,
            axis_weights=(0.5, 1.0, 0.5),
        )
        assert cfg.minpatch == 9
        assert cfg.use_quintic is True
        assert cfg.cost_method == "lpa"
        assert cfg.warp_flags == 3
        assert cfg.axis_weights == (0.5, 1.0, 0.5)


class TestRegistrationBlur:
    def test_progressive_fwhm_matches_afni_quadrature(self, monkeypatch):
        import fastfuncstuff.processing.weight as weight_mod

        seen = []

        def fake_gaussian(vol, sigma, afni=False):
            seen.append(sigma)
            return vol + 1

        monkeypatch.setattr(weight_mod, "_gaussian_smooth_3d", fake_gaussian)
        vol = torch.zeros(9, 16, 25)
        out = _blur_for_patch(vol, 2.0, 0.1, (8, 27, 64))
        progressive = 0.1 * (8 * 27 * 64) ** (1 / 3)
        expected_fwhm = math.hypot(2.0, progressive)
        assert seen == [pytest.approx(expected_fwhm / 2.355)]
        torch.testing.assert_close(out, vol + 1)

    def test_negative_fixed_blur_selects_median_filter(self, monkeypatch):
        import fastfuncstuff.processing.weight as weight_mod

        seen = []

        def fake_median(vol, radius):
            seen.append(radius)
            return vol + 1

        monkeypatch.setattr(weight_mod, "_median_filter_ball", fake_median)
        vol = torch.zeros(5, 5, 5)
        out = _blur_for_patch(vol, -2.0, 0.0, (5, 5, 5))
        assert seen == [pytest.approx(2.0)]
        torch.testing.assert_close(out, vol + 1)


# ---------------------------------------------------------------------------
# WarpState dataclass
# ---------------------------------------------------------------------------


class TestWarpState:
    def test_defaults(self):
        ws = WarpState()
        assert ws.nx == 0
        assert ws.ny == 0
        assert ws.nz == 0
        assert ws.cost == pytest.approx(666.666)
        assert ws.patches_done == 0
        assert ws.patches_skipped == 0
        assert ws.xd.numel() == 0
        assert ws.yd.numel() == 0
        assert ws.zd.numel() == 0

    def test_independent_defaults(self):
        """Each instance should get its own tensor (not shared mutable default)."""
        ws1 = WarpState()
        ws2 = WarpState()
        assert ws1.xd is not ws2.xd

    def test_packed_warp_channels_are_writable_views(self):
        ws = WarpState()
        fields = [torch.full((2, 3, 4), value) for value in (1.0, 2.0, 3.0)]
        ws.set_warp(*fields)

        packed = ws.packed_warp()
        ws.yd[0, 0, 0] = 7

        assert packed.data_ptr() == ws.packed_warp().data_ptr()
        assert packed[1, 0, 0, 0] == 7

    def test_packed_warp_repairs_whole_field_replacement(self):
        ws = WarpState()
        ws.set_warp(*(torch.zeros(2, 3, 4) for _ in range(3)))
        ws.xd = torch.ones(2, 3, 4)

        packed = ws.packed_warp()

        torch.testing.assert_close(packed[0], ws.xd)
        assert packed[0].data_ptr() == ws.xd.data_ptr()


# ---------------------------------------------------------------------------
# PatchSpec dataclass
# ---------------------------------------------------------------------------


class TestComputeSupportPadding:
    def test_reuses_existing_blank_margin(self):
        base = torch.zeros(64, 64, 64)
        base[16:48, 16:48, 16:48] = 100.0

        assert _compute_support_padding(base) == (3, 3, 3, 3, 3, 3)

    def test_adds_only_edge_margin_shortfall(self):
        base = torch.zeros(64, 64, 64)
        base[16:48, 16:48, :32] = 100.0

        # round(0.1234 * 64) + 1 == 9. Tissue touches x-, while all other
        # faces already have at least the requested blank margin.
        assert _compute_support_padding(base) == (9, 3, 3, 3, 3, 3)

    def test_asymmetric_pad_crop_roundtrip(self):
        vol = torch.randn(8, 10, 12)
        padding = (1, 2, 3, 4, 5, 6)

        padded = _pad_volume_faces(vol, padding)
        recovered = _crop_padding(padded, padding, tuple(vol.shape))

        assert padded.shape == (19, 17, 15)
        torch.testing.assert_close(recovered, vol, atol=0, rtol=0)

    # ---------------------------------------------------------------------------

    def test_margin_crops_faces_that_already_have_more_air(self):
        base = torch.zeros(64, 64, 64)
        base[16:48, 16:48, 16:48] = 100.0

        # Support runs 16..47 on every axis, so each face has 16 blank voxels.
        # Asking for 5 gives back -11: crop, not pad.
        assert _compute_support_padding(base, minimum_xyz=(1, 1, 1), margin_xyz=(5, 5, 5)) == (
            -11,
            -11,
            -11,
            -11,
            -11,
            -11,
        )
        # A margin wider than the air still pads, and the displacement floor
        # still wins where it is larger than the margin asked for.
        assert _compute_support_padding(base, minimum_xyz=(1, 1, 1), margin_xyz=(20, 20, 20)) == (
            4,
            4,
            4,
            4,
            4,
            4,
        )
        assert _compute_support_padding(base, minimum_xyz=(20, 1, 1), margin_xyz=(5, 5, 5)) == (
            4,
            4,
            -11,
            -11,
            -11,
            -11,
        )

    def test_negative_padding_round_trips_the_retained_region(self):
        """A cropped face comes back zero-filled, and the kept voxels survive."""
        vol = torch.randn(8, 10, 12)
        padding = (-2, 3, -1, -1, 4, -3)

        cropped = _pad_volume_faces(vol, padding)
        recovered = _crop_padding(cropped, padding, tuple(vol.shape))

        assert cropped.shape == (9, 8, 13)
        assert recovered.shape == vol.shape
        # z gained 4 slices at the front and lost 3 at the back, so z 0..4
        # survive; y lost one slice a side; x lost two at the front.
        torch.testing.assert_close(recovered[0:5, 1:9, 2:12], vol[0:5, 1:9, 2:12], atol=0, rtol=0)
        assert float(recovered[5:].abs().sum()) == 0.0
        assert float(recovered[:, :1].abs().sum()) == 0.0
        assert float(recovered[:, 9:].abs().sum()) == 0.0
        assert float(recovered[..., :2].abs().sum()) == 0.0

    def test_initial_warp_minimum_can_enlarge_margin(self):
        base = torch.zeros(64, 64, 64)
        base[16:48, 16:48, 16:48] = 100.0

        assert _compute_support_padding(base, minimum_xyz=(20, 15, 10)) == (4, 4, 3, 3, 3, 3)

    def test_initial_warp_ignores_air_outlier(self):
        base = torch.zeros(64, 64, 64)
        base[16:48, 16:48, 16:48] = 100.0
        xd = torch.zeros_like(base)
        xd[20, 20, 20] = 20.0
        xd[0, 0, 0] = 100.0
        zero = torch.zeros_like(base)

        padding = _compute_support_padding(base, initial_warp=(xd, zero, zero))

        assert padding == (7, 7, 3, 3, 3, 3)


# ---------------------------------------------------------------------------
# _pad_volume / _unpad_volume
# ---------------------------------------------------------------------------


class TestPadVolume:
    def test_shape(self):
        vol = torch.randn(8, 10, 12)
        padded = _pad_volume(vol, 2, 3, 4)
        assert padded.shape == (8 + 2 * 4, 10 + 2 * 3, 12 + 2 * 2)

    def test_zero_padding_values(self):
        """Padded region should be zero."""
        vol = torch.ones(4, 4, 4)
        padded = _pad_volume(vol, 2, 2, 2)
        # Corners should be zero
        assert padded[0, 0, 0].item() == 0.0
        assert padded[-1, -1, -1].item() == 0.0

    def test_interior_preserved(self):
        """Interior should match original volume."""
        vol = torch.randn(5, 6, 7)
        px, py, pz = 3, 2, 4
        padded = _pad_volume(vol, px, py, pz)
        interior = padded[pz : pz + 5, py : py + 6, px : px + 7]
        assert torch.allclose(interior, vol)

    def test_zero_padding(self):
        """Zero pad amounts should return identical tensor."""
        vol = torch.randn(4, 5, 6)
        padded = _pad_volume(vol, 0, 0, 0)
        assert padded.shape == vol.shape
        assert torch.allclose(padded, vol)

    def test_roundtrip(self):
        """Padding then cropping should recover original."""
        vol = torch.randn(8, 10, 12)
        px, py, pz = 3, 4, 5
        padded = _pad_volume(vol, px, py, pz)
        recovered = padded[pz : pz + 8, py : py + 10, px : px + 12]
        assert torch.allclose(recovered, vol)


# ---------------------------------------------------------------------------
# _generate_patch_grid
# ---------------------------------------------------------------------------


class TestGeneratePatchGrid:
    def test_single_patch(self):
        """When window covers the entire range, should produce one patch."""
        patches = _generate_patch_grid(
            ibbb=0,
            ittt=9,
            jbbb=0,
            jttt=9,
            kbbb=0,
            kttt=9,
            xwid=10,
            ywid=10,
            zwid=10,
            xdel=5,
            ydel=5,
            zdel=5,
        )
        assert len(patches) == 1
        p = patches[0]
        assert p.ibot == 0
        assert p.itop == 9
        assert p.jbot == 0
        assert p.jtop == 9
        assert p.kbot == 0
        assert p.ktop == 9

    def test_multiple_patches(self):
        """Multiple patches with 50% overlap."""
        patches = _generate_patch_grid(
            ibbb=0,
            ittt=19,
            jbbb=0,
            jttt=19,
            kbbb=0,
            kttt=19,
            xwid=11,
            ywid=11,
            zwid=11,
            xdel=5,
            ydel=5,
            zdel=5,
        )
        assert len(patches) > 1
        # All patches should be within bounds
        for p in patches:
            assert p.ibot >= 0
            assert p.itop <= 19
            assert p.jbot >= 0
            assert p.jtop <= 19
            assert p.kbot >= 0
            assert p.ktop <= 19

    def test_patch_width(self):
        """Each patch should have the specified width."""
        patches = _generate_patch_grid(
            ibbb=0,
            ittt=29,
            jbbb=0,
            jttt=29,
            kbbb=0,
            kttt=29,
            xwid=9,
            ywid=9,
            zwid=9,
            xdel=4,
            ydel=4,
            zdel=4,
        )
        for p in patches:
            assert p.itop - p.ibot + 1 == 9
            assert p.jtop - p.jbot + 1 == 9
            assert p.ktop - p.kbot + 1 == 9

    def test_grid_indices_increment(self):
        """Grid indices (gi, gj, gk) should form a 3D grid."""
        patches = _generate_patch_grid(
            ibbb=0,
            ittt=29,
            jbbb=0,
            jttt=29,
            kbbb=0,
            kttt=29,
            xwid=9,
            ywid=9,
            zwid=9,
            xdel=4,
            ydel=4,
            zdel=4,
        )
        gi_vals = sorted(set(p.gi for p in patches))
        gj_vals = sorted(set(p.gj for p in patches))
        gk_vals = sorted(set(p.gk for p in patches))
        # Grid indices start at 0 and are contiguous
        assert gi_vals == list(range(len(gi_vals)))
        assert gj_vals == list(range(len(gj_vals)))
        assert gk_vals == list(range(len(gk_vals)))


# ---------------------------------------------------------------------------
# _checkerboard_phases
# ---------------------------------------------------------------------------


class TestCheckerboardPhases:
    def test_eight_phases(self):
        """Should produce exactly 8 phases."""
        patches = _generate_patch_grid(
            ibbb=0,
            ittt=29,
            jbbb=0,
            jttt=29,
            kbbb=0,
            kttt=29,
            xwid=9,
            ywid=9,
            zwid=9,
            xdel=4,
            ydel=4,
            zdel=4,
        )
        phases = _checkerboard_phases(patches)
        assert len(phases) == 8

    def test_all_patches_assigned(self):
        """Every patch should appear in exactly one phase."""
        patches = _generate_patch_grid(
            ibbb=0,
            ittt=29,
            jbbb=0,
            jttt=29,
            kbbb=0,
            kttt=29,
            xwid=9,
            ywid=9,
            zwid=9,
            xdel=4,
            ydel=4,
            zdel=4,
        )
        phases = _checkerboard_phases(patches)
        total = sum(len(ph) for ph in phases)
        assert total == len(patches)

    def test_phase_assignment_correct(self):
        """Check that checkerboard index formula is correct."""
        patches = [
            PatchSpec(0, 8, 0, 8, 0, 8, gi=0, gj=0, gk=0),
            PatchSpec(0, 8, 0, 8, 0, 8, gi=1, gj=0, gk=0),
            PatchSpec(0, 8, 0, 8, 0, 8, gi=0, gj=1, gk=0),
            PatchSpec(0, 8, 0, 8, 0, 8, gi=0, gj=0, gk=1),
            PatchSpec(0, 8, 0, 8, 0, 8, gi=1, gj=1, gk=1),
        ]
        phases = _checkerboard_phases(patches)
        # (0,0,0) -> phase 0
        assert patches[0] in phases[0]
        # (1,0,0) -> phase 4
        assert patches[1] in phases[4]
        # (0,1,0) -> phase 2
        assert patches[2] in phases[2]
        # (0,0,1) -> phase 1
        assert patches[3] in phases[1]
        # (1,1,1) -> phase 7
        assert patches[4] in phases[7]

    def test_empty_input(self):
        phases = _checkerboard_phases([])
        assert len(phases) == 8
        assert all(len(ph) == 0 for ph in phases)


# ---------------------------------------------------------------------------
# _filter_patches
# ---------------------------------------------------------------------------


class TestFilterPatches:
    def test_box_sums_preserve_small_values_after_a_large_prefix(self):
        vol = torch.ones(12, 12, 12)
        vol[:6] = 1e8
        bounds = torch.tensor([[6, 11, 6, 11, 6, 11], [0, 11, 0, 11, 0, 11]])
        sums = _box_sums(vol, bounds)
        expected = torch.stack([vol[6:, 6:, 6:].double().sum(), vol.double().sum()])
        assert sums.dtype == torch.float64
        torch.testing.assert_close(sums, expected, rtol=0, atol=0)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
    def test_mps_filter_and_box_sums_match_cpu(self):
        weight = torch.rand(20, 20, 20)
        mask = (weight > 0.2).to(torch.uint8)
        mask[:5, :5, :5] = 0
        patches = [
            PatchSpec(0, 4, 0, 4, 0, 4, 0, 0, 0),
            PatchSpec(6, 14, 6, 14, 6, 14, 1, 1, 1),
        ]
        expected = _filter_patches(patches, weight, mask, 20, 20, 20)
        actual = _filter_patches(patches, weight.to("mps"), mask.to("mps"), 20, 20, 20)
        assert actual == expected
        bounds = torch.tensor([[6, 14, 6, 14, 6, 14]])
        sums = _box_sums(weight.to("mps"), bounds.to("mps"))
        assert sums.device.type == "cpu"
        assert sums.dtype == torch.float64
        torch.testing.assert_close(sums, _box_sums(weight, bounds), rtol=0, atol=0)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
    def test_mps_refinement_with_penalty(self, monkeypatch):
        import fastfuncstuff.processing.warp as warp_module
        from fastfuncstuff.processing.warp import qwarp

        penalty_sum_devices = []
        original_box_sums = warp_module._box_sums

        def record_box_sums(vol, bounds):
            if vol.is_floating_point():
                penalty_sum_devices.append(vol.device.type)
            return original_box_sums(vol, bounds)

        monkeypatch.setattr(warp_module, "_box_sums", record_box_sums)
        base = torch.rand(16, 16, 16)
        config = QwarpConfig(
            minpatch=7,
            max_level=1,
            penalty_first_level=1,
            gn_iters=1,
            gn_iters_coarse=1,
            final_interp="linear",
            verb=0,
        )
        warped, *fields = qwarp(
            base,
            base.roll(1, dims=2),
            weight=torch.ones_like(base),
            mask=torch.ones_like(base, dtype=torch.uint8),
            config=config,
            device=torch.device("mps"),
            pad=False,
        )
        assert all(t.device.type == "mps" and torch.isfinite(t).all() for t in [warped, *fields])
        assert "mps" in penalty_sum_devices

    def test_all_valid(self):
        """Patches with full weight/mask should pass."""
        nx, ny, nz = 20, 20, 20
        weight = torch.ones(nz, ny, nx)
        mask = torch.ones(nz, ny, nx, dtype=torch.uint8)
        patches = [
            PatchSpec(ibot=0, itop=8, jbot=0, jtop=8, kbot=0, ktop=8, gi=0, gj=0, gk=0),
            PatchSpec(ibot=5, itop=13, jbot=5, jtop=13, kbot=5, ktop=13, gi=1, gj=1, gk=1),
        ]
        valid = _filter_patches(patches, weight, mask, nx, ny, nz)
        assert len(valid) == 2

    def test_tiny_patch_filtered(self):
        """Patches smaller than 5x5x5 should be filtered out."""
        nx, ny, nz = 20, 20, 20
        weight = torch.ones(nz, ny, nx)
        mask = torch.ones(nz, ny, nx, dtype=torch.uint8)
        patches = [
            PatchSpec(ibot=0, itop=3, jbot=0, jtop=3, kbot=0, ktop=3, gi=0, gj=0, gk=0),
        ]
        valid = _filter_patches(patches, weight, mask, nx, ny, nz)
        assert len(valid) == 0

    def test_low_mask_coverage_filtered(self):
        """Patches with <33.3% mask coverage should be filtered."""
        nx, ny, nz = 20, 20, 20
        weight = torch.ones(nz, ny, nx)
        mask = torch.zeros(nz, ny, nx, dtype=torch.uint8)
        # Only a tiny corner is masked
        mask[0, 0, 0] = 1
        patches = [
            PatchSpec(ibot=0, itop=8, jbot=0, jtop=8, kbot=0, ktop=8, gi=0, gj=0, gk=0),
        ]
        valid = _filter_patches(patches, weight, mask, nx, ny, nz)
        assert len(valid) == 0

    def test_low_weight_filtered(self):
        """Patches with low weight sum should be filtered."""
        nx, ny, nz = 20, 20, 20
        weight = torch.ones(nz, ny, nx) * 0.01
        mask = torch.ones(nz, ny, nx, dtype=torch.uint8)
        # Most weight is outside the patch
        weight[10:, 10:, 10:] = 100.0
        patches = [
            PatchSpec(ibot=0, itop=8, jbot=0, jtop=8, kbot=0, ktop=8, gi=0, gj=0, gk=0),
        ]
        valid = _filter_patches(patches, weight, mask, nx, ny, nz)
        assert len(valid) == 0

    def test_mixed(self):
        """Mix of valid and invalid patches."""
        nx, ny, nz = 20, 20, 20
        weight = torch.ones(nz, ny, nx)
        mask = torch.ones(nz, ny, nx, dtype=torch.uint8)
        # Zero out mask for one region
        mask[:5, :5, :5] = 0
        patches = [
            # This patch has no mask coverage
            PatchSpec(ibot=0, itop=4, jbot=0, jtop=4, kbot=0, ktop=4, gi=0, gj=0, gk=0),
            # This patch has full coverage
            PatchSpec(ibot=6, itop=14, jbot=6, jtop=14, kbot=6, ktop=14, gi=1, gj=1, gk=1),
        ]
        valid = _filter_patches(patches, weight, mask, nx, ny, nz)
        assert len(valid) == 1
        assert valid[0].ibot == 6


# ---------------------------------------------------------------------------
# _compute_hfactor
# ---------------------------------------------------------------------------


class TestComputeHfactor:
    # Signature: _compute_hfactor(patch_size, level-0 patch size, hfactor_q).

    def test_at_reference_width(self):
        assert _compute_hfactor(25, 25, 0.5) == pytest.approx(1.0)

    def test_above_reference_width_clamps_to_one(self):
        assert _compute_hfactor(50, 25, 0.5) == pytest.approx(1.0)

    def test_hfactor_q_1(self):
        """With hfactor_q=1.0, always returns 1.0 (disabled)."""
        assert _compute_hfactor(10, 25, 1.0) == pytest.approx(1.0)

    def test_hfactor_q_too_small(self):
        """With hfactor_q < 0.1, returns 1.0."""
        assert _compute_hfactor(10, 25, 0.05) == pytest.approx(1.0)

    def test_finer_patch_smaller_hfactor(self):
        h10 = _compute_hfactor(10, 25, 0.5)
        h5 = _compute_hfactor(5, 25, 0.5)
        assert h10 < 1.0
        assert h5 < h10

    def test_known_value(self):
        """Check AFNI's psize / level-0 psize0 formula."""
        patch_size = 10
        patch_size_lev0 = 25
        hfactor_q = 0.5
        prat = patch_size / patch_size_lev0
        alpha = math.log(hfactor_q) / math.log(0.1)
        expected = prat**alpha
        assert _compute_hfactor(patch_size, patch_size_lev0, hfactor_q) == pytest.approx(expected)

    def test_level_one_uses_level_zero_reference(self):
        """AFNI already scales level 1 by its ratio to the global patch."""
        lev0, lev1, q = 100, 75, 0.5
        alpha = math.log(q) / math.log(0.1)
        assert _compute_hfactor(lev1, lev0, q) == pytest.approx((lev1 / lev0) ** alpha)


# ---------------------------------------------------------------------------
# _get_basis_config
# ---------------------------------------------------------------------------


class TestGetBasisConfig:
    def test_cubic_lite(self):
        basis, hw, pmax = _get_basis_config("cubic_lite", 9, 9, 9, DEVICE)
        assert basis.ndim == 2  # (n_basis, n_voxels)
        assert basis.shape[1] == 9 * 9 * 9
        assert pmax == pytest.approx(0.0421)
        assert len(hw) == 3

    def test_cubic(self):
        basis, hw, pmax = _get_basis_config("cubic", 9, 9, 9, DEVICE)
        assert basis.shape[1] == 9 * 9 * 9
        assert pmax == pytest.approx(0.0280)

    def test_quintic_lite(self):
        basis, hw, pmax = _get_basis_config("quintic_lite", 9, 9, 9, DEVICE)
        assert basis.shape[1] == 9 * 9 * 9
        assert pmax == pytest.approx(0.0267)

    def test_quintic(self):
        basis, hw, pmax = _get_basis_config("quintic", 9, 9, 9, DEVICE)
        assert basis.shape[1] == 9 * 9 * 9
        assert pmax == pytest.approx(0.0099)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown basis type"):
            _get_basis_config("banana", 9, 9, 9, DEVICE)

    def test_hfactor_scales_param_max(self):
        _, _, pmax_full = _get_basis_config("cubic_lite", 9, 9, 9, DEVICE, hfactor=1.0)
        _, _, pmax_half = _get_basis_config("cubic_lite", 9, 9, 9, DEVICE, hfactor=0.5)
        assert pmax_half == pytest.approx(pmax_full * 0.5)


# ---------------------------------------------------------------------------
# _maybe_compile
# ---------------------------------------------------------------------------


class TestMaybeCompile:
    def test_cpu_returns_original(self):
        """On CPU, should always return the original function."""
        fn = lambda x: x
        result = _maybe_compile(fn, "test_fn", torch.device("cpu"), do_compile=True)
        assert result is fn

    def test_compile_false_returns_original(self):
        fn = lambda x: x
        result = _maybe_compile(fn, "test_fn2", torch.device("cpu"), do_compile=False)
        assert result is fn


# ---------------------------------------------------------------------------
# _autobox
# ---------------------------------------------------------------------------


class TestAutobox:
    def test_all_nonzero(self):
        weight = torch.ones(8, 10, 12)
        imin, imax, jmin, jmax, kmin, kmax = _autobox(weight)
        assert imin == 0
        assert imax == 11  # nx-1
        assert jmin == 0
        assert jmax == 9
        assert kmin == 0
        assert kmax == 7

    def test_all_zero(self):
        """All-zero weight should return full volume bounds."""
        weight = torch.zeros(8, 10, 12)
        imin, imax, jmin, jmax, kmin, kmax = _autobox(weight)
        assert imin == 0
        assert imax == 11
        assert jmin == 0
        assert jmax == 9
        assert kmin == 0
        assert kmax == 7

    def test_partial_nonzero(self):
        """Bounding box should tightly wrap the nonzero region."""
        weight = torch.zeros(16, 16, 16)
        weight[3:7, 4:10, 2:8] = 1.0
        imin, imax, jmin, jmax, kmin, kmax = _autobox(weight)
        assert imin == 2
        assert imax == 7
        assert jmin == 4
        assert jmax == 9
        assert kmin == 3
        assert kmax == 6

    def test_single_voxel(self):
        weight = torch.zeros(8, 10, 12)
        weight[3, 5, 7] = 1.0
        imin, imax, jmin, jmax, kmin, kmax = _autobox(weight)
        assert imin == 7
        assert imax == 7
        assert jmin == 5
        assert jmax == 5
        assert kmin == 3
        assert kmax == 3


# ---------------------------------------------------------------------------
# Integration-style: patch grid + checkerboard + filter pipeline
# ---------------------------------------------------------------------------


class TestPatchPipeline:
    def test_grid_to_phases_roundtrip(self):
        """Generate patches, assign to phases, verify count matches."""
        patches = _generate_patch_grid(
            ibbb=1,
            ittt=30,
            jbbb=1,
            jttt=30,
            kbbb=1,
            kttt=30,
            xwid=11,
            ywid=11,
            zwid=11,
            xdel=5,
            ydel=5,
            zdel=5,
        )
        phases = _checkerboard_phases(patches)
        total_in_phases = sum(len(ph) for ph in phases)
        assert total_in_phases == len(patches)

    def test_checkerboard_separates_adjacent(self):
        """Adjacent patches (step=xdel) should land in different phases."""
        patches = _generate_patch_grid(
            ibbb=0,
            ittt=31,
            jbbb=0,
            jttt=31,
            kbbb=0,
            kttt=31,
            xwid=9,
            ywid=9,
            zwid=9,
            xdel=4,
            ydel=4,
            zdel=4,
        )
        phases = _checkerboard_phases(patches)
        # Build lookup: grid index -> phase
        grid_to_phase = {}
        for ph_idx, phase in enumerate(phases):
            for p in phase:
                grid_to_phase[(p.gi, p.gj, p.gk)] = ph_idx
        # Adjacent grid neighbors (differ by 1 in any axis) should be in different phases
        for key, ph in grid_to_phase.items():
            for d in range(3):
                neighbor = list(key)
                neighbor[d] += 1
                neighbor = tuple(neighbor)
                if neighbor in grid_to_phase:
                    assert grid_to_phase[neighbor] != ph, (
                        f"Adjacent patches {key} and {neighbor} in same phase {ph}"
                    )

    def test_filter_then_checkerboard(self):
        """Filtering first, then checkerboarding should still partition."""
        nx, ny, nz = 32, 32, 32
        weight = torch.ones(nz, ny, nx)
        mask = torch.ones(nz, ny, nx, dtype=torch.uint8)
        patches = _generate_patch_grid(
            ibbb=1,
            ittt=30,
            jbbb=1,
            jttt=30,
            kbbb=1,
            kttt=30,
            xwid=9,
            ywid=9,
            zwid=9,
            xdel=4,
            ydel=4,
            zdel=4,
        )
        valid = _filter_patches(patches, weight, mask, nx, ny, nz)
        phases = _checkerboard_phases(valid)
        total = sum(len(ph) for ph in phases)
        assert total == len(valid)
        assert total > 0


class TestPatchWriteBackDedup:
    """Patches in a phase overlap by a voxel, so write-backs must be deduplicated.

    The checkerboard is often described as partitioning into non-overlapping sets, but
    the sweep steps ``(width-1)//2``: same-parity patches are ``width-1`` apart and so
    share the plane where they abut. A raw scatter through the patch index is then an
    ``index_put_`` with duplicate targets, whose winner is unspecified -- that made two
    identical qwarp runs differ by tenths of a voxel.
    """

    def test_dedup_keeps_the_last_writer(self):
        dst = torch.tensor([5, 3, 5, 9, 3, 5])
        keep_dst, keep_src = _dedup_last_wins(dst)
        assert keep_dst.tolist() == [3, 5, 9]
        # last occurrence of each target: 3->index 4, 5->index 5, 9->index 3
        assert keep_src.tolist() == [4, 5, 3]

        values = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        out = torch.zeros(10)
        out[keep_dst] = values[keep_src]
        assert out[3] == 50.0 and out[5] == 60.0 and out[9] == 40.0

    def test_dedup_is_a_noop_on_disjoint_targets(self):
        dst = torch.tensor([4, 0, 7, 2])
        keep_dst, keep_src = _dedup_last_wins(dst)
        assert keep_dst.tolist() == [0, 2, 4, 7]
        assert dst[keep_src].tolist() == keep_dst.tolist()

    def test_phase_patches_really_do_overlap(self):
        """Guard: if the lattice ever becomes disjoint, the dedup is dead code."""
        patches = _generate_patch_grid(
            ibbb=1,
            ittt=30,
            jbbb=1,
            jttt=30,
            kbbb=1,
            kttt=30,
            xwid=9,
            ywid=9,
            zwid=9,
            xdel=4,
            ydel=4,
            zdel=4,
        )
        phases = _checkerboard_phases(patches)
        overlapping = 0
        for phase in phases:
            seen = set()
            for p in phase:
                vox = {
                    (k, j, i)
                    for k in range(p.kbot, p.ktop + 1)
                    for j in range(p.jbot, p.jtop + 1)
                    for i in range(p.ibot, p.itop + 1)
                }
                overlapping += len(seen & vox)
                seen |= vox
        assert overlapping > 0, "patches within a phase are disjoint -- dedup unnecessary?"

    @pytest.mark.gpu
    @pytest.mark.slow
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="the script calls .cuda()")
    def test_qwarp_batch_is_deterministic_when_asked(self):
        """-deterministic must make the batched multi-volume fit bit-reproducible.

        Default CUDA runs are NOT reproducible, by design (see add_deterministic_arg):
        cuBLAS GEMM selection, index_add and cuDNN all drift, so asserting equality
        without the switch fails for reasons unrelated to qwarp. The write-back dedup
        this once guarded end to end is unit-tested above on CPU. cuBLAS reads its
        workspace variable at initialisation, which an earlier GPU test in the session
        may already have done -- hence a fresh interpreter.
        """
        import subprocess
        import sys
        import textwrap

        from fastfuncstuff.cli_utils import CUBLAS_DETERMINISM_ENV, CUBLAS_DETERMINISM_VALUE

        script = textwrap.dedent(
            """
            import torch
            from fastfuncstuff.processing.interp import warp_image
            from fastfuncstuff.processing.warp import QwarpConfig, qwarp_batch

            torch.use_deterministic_algorithms(True, warn_only=True)
            nz, ny, nx = 8, 20, 20
            g = torch.Generator().manual_seed(4)
            base = torch.rand(nz, ny, nx, generator=g)
            base = torch.nn.functional.avg_pool3d(base[None, None], 3, 1, 1)[0, 0] + 0.05
            zz, yy, xx = torch.meshgrid(
                torch.linspace(0, 1, nz), torch.linspace(0, 1, ny), torch.linspace(0, 1, nx),
                indexing="ij",
            )
            w = 1.2 * torch.sin(2 * torch.pi * xx) * torch.sin(torch.pi * yy) * torch.sin(torch.pi * zz)
            z0 = torch.zeros_like(w)
            sources = torch.stack(
                [warp_image(base, z0, -s * w, z0, mode="linear") for s in (0.8, 1.0)]
            )
            base, sources = base.cuda(), sources.cuda()
            cfg = QwarpConfig(minpatch=9, cost_method="lpa", verb=0)
            a = qwarp_batch(base, sources, config=cfg)
            b = qwarp_batch(base, sources, config=cfg)
            assert all(torch.equal(fa, fb) for fa, fb in zip(a[1:], b[1:], strict=True))
            """
        )
        env = {**os.environ, CUBLAS_DETERMINISM_ENV: CUBLAS_DETERMINISM_VALUE}
        proc = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True
        )
        assert proc.returncode == 0, f"qwarp_batch is not reproducible:\n{proc.stderr[-2000:]}"

    def test_qwarp_cpu_level_zero_uses_resident_batched_optimizer(self, monkeypatch):
        """CPU level zero must not cross into SciPy/Powell for every evaluation."""
        import fastfuncstuff.processing.warp as warp_mod

        def fail_serial(*args, **kwargs):
            raise AssertionError("serial level-zero optimizer was called")

        monkeypatch.setattr(warp_mod, "_improve_warp_serial", fail_serial)
        base = torch.rand(12, 12, 12) + 0.1
        cfg = QwarpConfig(
            minpatch=9,
            max_level=0,
            cost_method="pearson",
            batch_optimizer_iters_lev0=1,
            verb=0,
        )
        warp_mod.qwarp(base, base.clone(), config=cfg, device=torch.device("cpu"), pad=False)

    def test_qwarp_rejects_mismatched_initial_warp_with_explicit_padding(self):
        """A caller-provided plan must not bypass initial-warp geometry checks."""
        from fastfuncstuff.processing.warp import qwarp

        base = torch.rand(12, 12, 12) + 0.1
        wrong = torch.zeros(10, 12, 12)
        zero = torch.zeros_like(wrong)

        with pytest.raises(ValueError, match="initial warp components"):
            qwarp(
                base,
                base.clone(),
                initial_warp=(wrong, zero, zero),
                padding=(3, 3, 3, 3, 3, 3),
                device=torch.device("cpu"),
            )

    def test_level_zero_rollback_preserves_initial_warp(self, monkeypatch):
        """The global pass must not discard a better optiwarp/iniwarp hand-off."""
        import fastfuncstuff.processing.warp as warp_mod

        base = torch.rand(12, 12, 12) + 0.1
        zero = torch.zeros_like(base)

        def worsen(*args, **kwargs):
            state = args[4]
            state.xd = torch.full_like(state.xd, 4.0)
            state.warped_source = torch.zeros_like(state.warped_source)

        monkeypatch.setattr(warp_mod, "_improve_warp_batched", worsen)
        _, xd, yd, zd = warp_mod.qwarp(
            base,
            base.clone(),
            initial_warp=(zero, zero, zero),
            config=QwarpConfig(
                blur_base=0.0,
                blur_source=0.0,
                max_level=0,
                reject_worse_levels=True,
                batch_optimizer_iters_lev0=1,
                verb=0,
            ),
            device=torch.device("cpu"),
            pad=False,
        )

        torch.testing.assert_close(xd, zero)
        torch.testing.assert_close(yd, zero)
        torch.testing.assert_close(zd, zero)

    def test_level_zero_rollback_still_runs_finer_levels(self, monkeypatch):
        """A rejected global pass must not skip the patch polish of the hand-off."""
        import fastfuncstuff.processing.warp as warp_mod

        base = torch.rand(24, 24, 24) + 0.1
        zero = torch.zeros_like(base)
        levels_seen: list[int] = []

        def worsen_level_zero_only(*args, **kwargs):
            state = args[4]
            levels_seen.append(state.last_level)
            if state.last_level == 0:
                state.xd = torch.full_like(state.xd, 4.0)
                state.warped_source = torch.zeros_like(state.warped_source)

        monkeypatch.setattr(warp_mod, "_improve_warp_batched", worsen_level_zero_only)
        _, xd, _, _ = warp_mod.qwarp(
            base,
            base.clone(),
            initial_warp=(zero, zero, zero),
            config=QwarpConfig(
                blur_base=0.0,
                blur_source=0.0,
                max_level=1,
                minpatch=5,
                reject_worse_levels=True,
                batch_optimizer_iters_lev0=1,
                verb=0,
            ),
            device=torch.device("cpu"),
            pad=False,
        )

        assert 1 in levels_seen, "level 1 never ran after the level-0 rollback"
        torch.testing.assert_close(xd, zero)

    # ---------------------------------------------------------------------------
    # WarpState mutation patterns
    # ---------------------------------------------------------------------------

    """Opt-in coarse-to-fine resolution pyramid (config.pyramid_factor)."""


class TestPyramid:
    def _base_and_source(self):
        from fastfuncstuff.processing.interp import warp_image_linear

        torch.manual_seed(0)
        b = torch.rand(24, 26, 24)
        for _ in range(4):
            b = (
                b
                + torch.roll(b, 1, 0)
                + torch.roll(b, -1, 0)
                + torch.roll(b, 1, 1)
                + torch.roll(b, -1, 1)
                + torch.roll(b, 1, 2)
                + torch.roll(b, -1, 2)
            ) / 7.0
        zz, yy, xx = torch.meshgrid(
            *[torch.arange(n, dtype=torch.float32) for n in b.shape], indexing="ij"
        )
        s = warp_image_linear(
            b,
            1.5 * torch.sin(2 * math.pi * yy / b.shape[1]),
            1.0 * torch.cos(2 * math.pi * zz / b.shape[0]),
            0.8 * torch.sin(2 * math.pi * xx / b.shape[2]),
        )
        return b, s

    def test_default_off(self):
        assert QwarpConfig().pyramid_factor == 1

    @pytest.mark.gpu
    @pytest.mark.slow
    def test_pyramid_runs_and_improves(self):
        # GPU-first project: exercise the full multi-level path on CUDA (fast),
        # and only a tiny smoke on CPU so the suite isn't pegged for seconds.
        from fastfuncstuff.processing.warp import _global_correlation, qwarp

        dev = torch.device("cuda")
        max_level = 5 if dev.type == "cuda" else 1
        b, s = self._base_and_source()
        b, s = b.to(dev), s.to(dev)
        cfg = QwarpConfig(verb=0, minpatch=11, max_level=max_level, pyramid_factor=2)
        w, xd, yd, zd = qwarp(b, s, config=cfg, device=dev)
        assert torch.isfinite(w).all()
        # _global_correlation returns negated correlation (lower = better)
        ones = torch.ones_like(b)
        c_raw = _global_correlation(b, s, ones, None, None)
        c_warp = _global_correlation(b, w, ones, None, None)
        assert c_warp < c_raw, f"pyramid warp did not improve: {c_warp:.4f} vs raw {c_raw:.4f}"


class TestLevelDumper:
    """Per-level dump: -save_intermediates (folder) / -partial_warps (files) /
    -partials (concatenated 4D movie)."""

    def _dumper(self, tmp_path, **kw):
        from fastfuncstuff.cli.qwarp import _LevelDumper

        return _LevelDumper(str(tmp_path / "p"), None, None, 8, 8, 8, **kw)

    def test_folder_mode_writes_warp_and_image(self, tmp_path):
        v = torch.zeros(8, 8, 8)
        d = self._dumper(tmp_path, folder=True, warp_files=False, movie=False)
        d(0, v, v, v, v)
        assert (tmp_path / "p_levels" / "p_lev00.nii.gz").exists()
        assert (tmp_path / "p_levels" / "p_WARP_lev00.nii.gz").exists()

    def test_partial_warps_beside_prefix(self, tmp_path):
        v = torch.zeros(8, 8, 8)
        d = self._dumper(tmp_path, folder=False, warp_files=True, movie=False)
        d(1, v, v, v, v)
        assert (tmp_path / "p_WARP_lev01.nii.gz").exists()
        assert not (tmp_path / "p_lev01.nii.gz").exists()

    def test_partials_movie_is_one_4d_file(self, tmp_path):
        import nibabel as nib

        d = self._dumper(tmp_path, folder=False, warp_files=False, movie=True)
        for lev in range(3):
            d(
                lev,
                torch.zeros(8, 8, 8),
                torch.zeros(8, 8, 8),
                torch.zeros(8, 8, 8),
                torch.full((8, 8, 8), float(lev)),
            )
        d.finalize()
        out = tmp_path / "p_partials.nii.gz"
        assert out.exists()
        # one 4D file with a frame per level (no per-level files written)
        assert nib.load(str(out)).shape == (8, 8, 8, 3)
        assert not (tmp_path / "p_lev00.nii.gz").exists()


class TestWarpStateMutation:
    def test_warp_fields_independent(self):
        """Modifying one state's warp should not affect another."""
        ws1 = WarpState()
        ws2 = WarpState()
        ws1.xd = torch.ones(3, 3, 3)
        assert ws2.xd.numel() == 0

    def test_state_with_dimensions(self):
        ws = WarpState(nx=16, ny=16, nz=8)
        ws.xd = torch.zeros(8, 16, 16)
        ws.yd = torch.zeros(8, 16, 16)
        ws.zd = torch.zeros(8, 16, 16)
        ws.warped_source = torch.randn(8, 16, 16)
        assert ws.xd.shape == (8, 16, 16)
        assert ws.cost == pytest.approx(666.666)


@pytest.mark.gpu
class TestGaussNewtonPatchOptimizer:
    """GN replaces Adam's backward pass with normal equations built directly.

    Measured on a real 193^3 T1->MNI fit: backward was 58% of runtime and Adam
    needed ~24 evaluations per patch group. GN reaches AFNI-equivalent alignment in
    13.1s against Adam's 35.0s and 3dQwarp's 543s.
    """

    def _pair(self, n=24):
        import numpy as np
        import torch

        z, y, x = np.mgrid[0:n, 0:n, 0:n]
        c = n // 2

        def blob(cx, r, amp=100.0):
            return (
                amp * np.exp(-(((x - cx) ** 2 + (y - c) ** 2 + (z - c) ** 2) / (2 * r**2)))
            ).astype(np.float32)

        base = torch.from_numpy(blob(c, n / 5) + blob(c - n / 5, n / 12, 40.0))
        moving = torch.from_numpy(blob(c + 1.5, n / 4.5) + blob(c - n / 5 + 1.5, n / 12, 40.0))
        return base, moving

    def _run(self, **kw):
        import torch

        from fastfuncstuff.processing.warp import QwarpConfig, qwarp

        base, moving = self._pair()
        cfg = QwarpConfig(verb=0, cost_method="pearclp", minpatch=9, **kw)
        return qwarp(base, moving, config=cfg, device=torch.device("cuda"))

    def test_gauss_newton_improves_the_alignment(self):
        import torch

        from fastfuncstuff.processing.metrics import MetricInputs, evaluate_metrics

        base, moving = self._pair()
        warped, *_ = self._run(optimizer="gn")
        warped = warped.cpu()
        before = evaluate_metrics(MetricInputs(base=base, moving=moving), ["ls"])["ls"]
        after = evaluate_metrics(MetricInputs(base=base, moving=warped), ["ls"])["ls"]
        assert after < before
        assert torch.isfinite(warped).all()

    def test_lands_near_the_adam_answer(self):
        """Different route, same destination -- within a tolerance, since the two
        optimisers do genuinely converge to different local points."""
        from fastfuncstuff.processing.metrics import MetricInputs, evaluate_metrics

        base, _ = self._pair()
        adam = self._run()[0].cpu()
        gn = self._run(optimizer="gn")[0].cpu()
        a = evaluate_metrics(MetricInputs(base=base, moving=adam), ["ls"])["ls"]
        g = evaluate_metrics(MetricInputs(base=base, moving=gn), ["ls"])["ls"]
        assert abs(a - g) < 0.15, f"GN diverged from Adam: {g:.4f} vs {a:.4f}"

    def test_produces_a_sound_warp(self):
        from fastfuncstuff.processing.mask import automask
        from fastfuncstuff.processing.warpqc import regularity_verdict, warp_regularity

        base, _ = self._pair()
        _, xd, yd, zd = self._run(optimizer="gn")
        off = [(a - b) // 2 for a, b in zip(xd.shape, base.shape, strict=True)]
        sl = tuple(slice(o, o + s) for o, s in zip(off, base.shape, strict=True))
        qc = warp_regularity(xd[sl], yd[sl], zd[sl], mask=automask(base))
        assert regularity_verdict(qc)[0] != "fail"

    def test_is_deterministic(self):
        import torch

        a = self._run(optimizer="gn")[0]
        b = self._run(optimizer="gn")[0]
        assert torch.equal(a, b)

    def test_falls_back_to_adam_for_costs_without_a_surrogate(self, monkeypatch):
        """The descriptor costs have no least-squares residual, so GN cannot apply
        -- and asking for it must not silently produce a different (or broken)
        answer. lpa and lncc DO have one, via locally normalised residuals; see
        TestGaussNewtonLocalCosts."""
        import torch

        # mind smooths through conv3d; cuDNN's default algorithms drift run to run,
        # which would fail the equality below on two identical Adam fits.
        monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)

        from fastfuncstuff.processing.warp import QwarpConfig, qwarp

        base, moving = self._pair()
        dev = torch.device("cuda")
        plain = qwarp(
            base, moving, config=QwarpConfig(verb=0, cost_method="mind", minpatch=9), device=dev
        )[0]
        asked = qwarp(
            base,
            moving,
            config=QwarpConfig(verb=0, cost_method="mind", minpatch=9, optimizer="gn"),
            device=dev,
        )[0]
        assert torch.equal(plain, asked)

    def test_gn_is_the_default(self):
        """GN was opt-in "until the benchmark says otherwise". It said otherwise.

        On the benchmark's anat->MNI lpa fit, switching the default took the qwarp
        step from 140.8 s to 22.7 s while r against AFNI's anatQQ went 0.8302 ->
        0.8305 -- faster *and* slightly better. Adam needs a backward pass per step
        and ran ~60 iterations per level; GN builds (JtJ, Jtr) from the
        steepest-descent images with no backward and converges in ~8.

        Safe as a default because it is not universal: where no least-squares
        surrogate exists the code falls back to Adam unchanged, which
        test_falls_back_to_adam_for_costs_without_a_surrogate pins.
        """
        from fastfuncstuff.processing.warp import QwarpConfig

        assert QwarpConfig().optimizer == "gn"


@pytest.mark.gpu
class TestGaussNewtonLocalCosts:
    """The local-Pearson costs get GN through a locally normalised residual.

    lpa has no residual form of its own -- AFNI aggregates z*|z| over Fisher-z
    transformed local correlations -- but minimising the squared difference of
    locally normalised patches maximises local correlation, which points the same
    way. Measured on a real 193^3 fit: lpa Adam 96.7s -> GN 15.9s, with GN slightly
    *better* on ls, mi and lncc.
    """

    def _pair(self, n=24):
        import numpy as np
        import torch

        z, y, x = np.mgrid[0:n, 0:n, 0:n]
        c = n // 2

        def blob(cx, r, amp=100.0):
            return (
                amp * np.exp(-(((x - cx) ** 2 + (y - c) ** 2 + (z - c) ** 2) / (2 * r**2)))
            ).astype(np.float32)

        return (
            torch.from_numpy(blob(c, n / 5) + blob(c - n / 5, n / 12, 40.0)),
            torch.from_numpy(blob(c + 1.5, n / 4.5) + blob(c - n / 5 + 1.5, n / 12, 40.0)),
        )

    def _run(self, cost, **kw):
        import torch

        from fastfuncstuff.processing.warp import QwarpConfig, qwarp

        base, moving = self._pair()
        out = qwarp(
            base,
            moving,
            config=QwarpConfig(verb=0, cost_method=cost, minpatch=9, **kw),
            device=torch.device("cuda"),
        )
        # qwarp returns device tensors; every assertion here compares against the
        # CPU inputs, and evaluate_metrics refuses a mixed-device pair.
        return tuple(t.cpu() for t in out)

    @pytest.mark.parametrize("cost", ["lpa", "lncc"])
    def test_local_gn_improves_alignment(self, cost):
        from fastfuncstuff.processing.metrics import MetricInputs, evaluate_metrics

        base, moving = self._pair()
        warped, *_ = self._run(cost, optimizer="gn")
        before = evaluate_metrics(MetricInputs(base=base, moving=moving), ["ls"])["ls"]
        after = evaluate_metrics(MetricInputs(base=base, moving=warped), ["ls"])["ls"]
        assert after < before

    @pytest.mark.parametrize("cost", ["lpa", "lncc"])
    def test_local_gn_tracks_the_adam_answer(self, cost):
        from fastfuncstuff.processing.metrics import MetricInputs, evaluate_metrics

        base, _ = self._pair()
        a = evaluate_metrics(MetricInputs(base=base, moving=self._run(cost)[0]), ["ls"])["ls"]
        g = evaluate_metrics(
            MetricInputs(base=base, moving=self._run(cost, optimizer="gn")[0]), ["ls"]
        )["ls"]
        assert abs(a - g) < 0.15, f"{cost}: GN {g:.4f} vs Adam {a:.4f}"

    def test_lpc_takes_the_gauss_newton_path(self):
        """lpc used to fall back to Adam: a sum-of-squares residual between
        normalised patches can only pull them together, and lpc wants them
        anti-correlated. Negating base_hat moves the least-squares minimum to
        correlation -1, so the surrogate points the right way and lpc no longer
        has to decline the fast route. See TestGaussNewtonForLpc for the
        quality evidence."""
        import torch

        adam = self._run("lpc", optimizer="adam")[0]
        default = self._run("lpc")[0]
        # It used to be the same tensor, because the request was declined.
        assert not torch.equal(adam, default)

    def test_local_gn_produces_a_sound_warp(self):
        from fastfuncstuff.processing.mask import automask
        from fastfuncstuff.processing.warpqc import regularity_verdict, warp_regularity

        base, _ = self._pair()
        _, xd, yd, zd = self._run("lpa", optimizer="gn")
        off = [(a - b) // 2 for a, b in zip(xd.shape, base.shape, strict=True)]
        sl = tuple(slice(o, o + s) for o, s in zip(off, base.shape, strict=True))
        qc = warp_regularity(xd[sl], yd[sl], zd[sl], mask=automask(base))
        assert regularity_verdict(qc)[0] != "fail"

    """Gauss-Newton to travel, a short Adam pass to close the surrogate's gap.
class TestHybridOptimizer:

    GN optimises a least-squares stand-in; Adam optimises the reported cost. On a
    real 193^3 fit that difference was worth ls 0.3384 against 0.2977 on pearclp.
    The hybrid spends a few autograd steps to recover it: lpa 94.8s -> 29.0s at
    Adam's exact quality (0.3543 vs 0.3541), pearclp 35.5s -> 26.8s at 0.3019.
    """

    def _pair(self, n=24):
        import numpy as np
        import torch

        z, y, x = np.mgrid[0:n, 0:n, 0:n]
        c = n // 2

        def blob(cx, r, amp=100.0):
            return (
                amp * np.exp(-(((x - cx) ** 2 + (y - c) ** 2 + (z - c) ** 2) / (2 * r**2)))
            ).astype(np.float32)

        return (
            torch.from_numpy(blob(c, n / 5) + blob(c - n / 5, n / 12, 40.0)),
            torch.from_numpy(blob(c + 1.5, n / 4.5) + blob(c - n / 5 + 1.5, n / 12, 40.0)),
        )

    def test_polish_warm_starts_rather_than_restarting(self):
        """A polish that began from zeros would throw away GN's work and just be a
        short (and therefore bad) Adam run."""
        import torch

        from fastfuncstuff.processing.optimizer import optimize_warp_params_batched

        target = torch.tensor([[0.3, -0.2]])

        def cost(p):
            return ((p - target) ** 2).sum(dim=1)

        cold, _, _ = optimize_warp_params_batched(
            cost, 1, 2, 1.0, torch.device("cpu"), max_iter=2, lr=0.01
        )
        warm, _, _ = optimize_warp_params_batched(
            cost, 1, 2, 1.0, torch.device("cpu"), max_iter=2, lr=0.01, init=target.clone()
        )
        assert float(cost(warm)) < float(cost(cold))

    @pytest.mark.parametrize("analytic", [False, True])
    def test_returned_point_is_the_one_that_was_scored(self, analytic):
        """The point used to be saved after the Adam step, under the cost from before
        it: a polish handed the exact optimum came back one step away from it."""
        import torch

        from fastfuncstuff.processing.optimizer import optimize_warp_params_batched

        good = torch.tensor([[0.5, 0.5], [0.1, -0.4]])

        def cost(p):
            return ((p - good) ** 2).sum(dim=1)

        out, costs, _ = optimize_warp_params_batched(
            cost, 2, 2, 1.0, torch.device("cpu"), max_iter=3, lr=0.5, init=good.clone(),
            value_and_grad_fn=(lambda p: (cost(p), 2 * (p - good) + 1e-3)) if analytic else None,
        )  # fmt: skip
        assert torch.equal(out, good)
        torch.testing.assert_close(cost(out), costs)

    def test_last_step_of_the_budget_is_scored(self):
        """One step from zero lands nearer the target; it must not be thrown away."""
        import torch

        from fastfuncstuff.processing.optimizer import optimize_warp_params_batched

        def cost(p):
            return ((p - 0.5) ** 2).sum(dim=1)

        out, costs, _ = optimize_warp_params_batched(
            cost, 1, 2, 1.0, torch.device("cpu"), max_iter=1, lr=0.1
        )
        torch.testing.assert_close(out, torch.full((1, 2), 0.1))
        torch.testing.assert_close(cost(out), costs)

    def test_polish_keeps_to_the_ball_not_the_box(self):
        """AFNI's ball lets one coefficient go well past the box limit; a polish that
        clamped to the box cut a Gauss-Newton answer back on its first step."""
        import torch

        from fastfuncstuff.processing.optimizer import optimize_warp_params_batched

        def cost(p):
            return ((p - torch.tensor([[1.0, 0.0]])) ** 2).sum(dim=1)

        out, _, _ = optimize_warp_params_batched(
            cost, 1, 2, 0.04, torch.device("cpu"), max_iter=20, lr=0.02,
            init=torch.tensor([[0.08, 0.0]]), ball_radius=0.11,
        )  # fmt: skip
        assert float(out.norm()) <= 0.11 + 1e-6
        assert float(out[0, 0]) > 0.1


class TestGnScheduleResolution:
    """Which optimizer schedule a cost resolves to.

    This was an end-to-end bit-equality assertion, which cannot work: the GN
    path is nondeterministic (the same spread that made -deterministic necessary
    for allineate A/Bs), so two identical runs differ in the last digits. The
    rule itself is what matters and it is worth testing directly -- no GPU, no
    flake.
    """

    @staticmethod
    def _resolve(cost, optimizer="gn"):
        from fastfuncstuff.processing.warp import resolve_gn_schedule

        return resolve_gn_schedule(cost, optimizer)

    @pytest.mark.parametrize("cost", ["lpa", "lpa_alt", "lncc", "lpc"])
    def test_local_costs_take_the_local_surrogate(self, cost):
        assert self._resolve(cost).gn_local
        assert self._resolve(cost).use_gn

    @pytest.mark.parametrize("cost", ["pearson", "pearclp", "ncc"])
    def test_plain_correlations_take_the_global_surrogate(self, cost):
        schedule = self._resolve(cost)
        assert schedule.gn_global and not schedule.gn_local
        assert schedule.use_gn

    @pytest.mark.parametrize("cost", ["mi", "nmi", "hel", "crM"])
    def test_costs_without_a_residual_form_still_fall_back(self, cost):
        schedule = self._resolve(cost)
        assert not schedule.use_gn and not schedule.use_hybrid

    def test_only_lpc_flips_the_residual_sign(self):
        """The sign is the whole mechanism: lpc's optimum is anti-correlation,
        so its least-squares minimum has to sit at correlation -1."""
        assert self._resolve("lpc").gn_sign == -1.0
        for cost in ("lpa", "lncc", "pearclp", "pearson"):
            assert self._resolve(cost).gn_sign == 1.0

    def test_lpc_takes_the_hybrid_schedule_on_a_bare_gn_request(self):
        """Its surrogate leaves a wider gap than lpa's, so the Adam polish is
        not optional for lpc -- both spellings select the same path."""
        assert self._resolve("lpc", "gn").use_hybrid
        assert self._resolve("lpc", "hybrid").use_hybrid

    @pytest.mark.parametrize("cost", ["lpa", "lncc", "pearclp"])
    def test_other_costs_only_polish_when_asked(self, cost):
        assert not self._resolve(cost, "gn").use_hybrid
        assert self._resolve(cost, "hybrid").use_hybrid

    def test_adam_never_engages_the_gauss_newton_machinery(self):
        for cost in ("lpc", "lpa", "pearclp"):
            schedule = self._resolve(cost, "adam")
            assert not schedule.use_gn and not schedule.use_hybrid


@pytest.mark.gpu
class TestGaussNewtonForLpc:
    """lpc reaches the Gauss-Newton path through a sign-flipped residual.

    lpc's optimum is per-blok *anti*-correlation -- the whole point for
    inverted-contrast EPI<->T1 -- so the ordinary ``base_hat - w_hat`` residual
    pulls the patches together and points the surrogate backwards. Negating
    base_hat puts the least-squares minimum at correlation -1 instead, which is
    where lpc wants to be.
    """

    N = 48

    def _known_warp_pair(self):
        """base, and an inverted-contrast copy displaced by a known field."""
        import numpy as np
        import torch
        import torch.nn.functional as F

        n = self.N
        z, y, x = np.mgrid[0:n, 0:n, 0:n]
        c = n / 2

        def blob(cx, cy, cz, r, amp):
            return amp * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * r**2)))

        struct = (
            blob(c, c, c, n / 5, 100.0)
            + blob(c - n / 5, c, c, n / 12, 60.0)
            + blob(c + n / 6, c + n / 7, c, n / 14, 80.0)
        )
        base = torch.from_numpy(struct.astype(np.float32))

        amp = 2.5
        dx = amp * np.sin(2 * np.pi * z / n) * np.cos(2 * np.pi * y / n)
        dy = amp * np.sin(2 * np.pi * x / n) * np.cos(2 * np.pi * z / n)
        dz = amp * np.sin(2 * np.pi * y / n) * np.cos(2 * np.pi * x / n)
        gz, gy, gx = np.mgrid[0:n, 0:n, 0:n]
        grid = torch.stack(
            [
                torch.from_numpy(2 * (gx + dx) / (n - 1) - 1),
                torch.from_numpy(2 * (gy + dy) / (n - 1) - 1),
                torch.from_numpy(2 * (gz + dz) / (n - 1) - 1),
            ],
            dim=-1,
        ).float()[None]
        moved = F.grid_sample(base[None, None], grid, align_corners=True, padding_mode="border")[
            0, 0
        ]
        return base, moved.max() - moved  # inverted contrast

    @staticmethod
    def _lpc(base, moving):
        from fastfuncstuff.processing.cost_blok import assign_bloks, lpc_cost

        blokset = assign_bloks(tuple(base.shape), (1.0, 1.0, 1.0), "tohd", blokrad=6.54321)
        return float(lpc_cost(base, moving, None, blokset))  # higher is better

    def test_anti_correlation_is_what_lpc_wants(self):
        """The premise of the sign flip, asserted directly: for inverted
        contrast the aligned pair scores best, and for matched contrast it
        scores worst."""
        import torch

        base, _ = self._known_warp_pair()
        inverted = base.max() - base
        misaligned = torch.roll(inverted, shifts=(4, 4), dims=(0, 1))
        assert self._lpc(base, inverted) > self._lpc(base, misaligned)
        assert self._lpc(base, base) < self._lpc(base, torch.roll(base, shifts=(4, 4), dims=(0, 1)))

    def test_lpc_no_longer_falls_back_to_adam(self):
        import torch

        from fastfuncstuff.processing.warp import QwarpConfig, qwarp

        base, moving = self._known_warp_pair()
        before = self._lpc(base, moving)
        warped, *_ = qwarp(
            base,
            moving,
            config=QwarpConfig(verb=0, cost_method="lpc", minpatch=13),
            device=torch.device("cuda"),
        )
        after = self._lpc(base, warped.cpu())
        assert after > before, f"lpc got worse: {before:.3f} -> {after:.3f}"
        assert torch.isfinite(warped).all()

    def test_at_least_matches_adam(self):
        """The surrogate steers, the true cost decides -- so the GN route must
        not land behind the optimiser it replaces."""
        import torch

        from fastfuncstuff.processing.warp import QwarpConfig, qwarp

        base, moving = self._known_warp_pair()
        device = torch.device("cuda")

        def run(optimizer):
            warped, *_ = qwarp(
                base,
                moving,
                config=QwarpConfig(verb=0, cost_method="lpc", minpatch=13, optimizer=optimizer),
                device=device,
            )
            return self._lpc(base, warped.cpu())

        assert run("gn") >= run("adam") * 0.95


def test_global_correlation_of_a_constant_image_is_zero():
    """One-pass variance cancelled to rounding noise on a constant image and read
    as a cost of +-500 by summation order, so a zeroed warp could beat the
    incumbent on one BLAS and lose on another (failed on a generic-path MKL)."""
    from fastfuncstuff.processing.warp import _auto_clip, _global_correlation

    g = torch.Generator().manual_seed(3)
    base = torch.rand(12, 12, 12, generator=g) + 0.1
    weight = (torch.rand(12, 12, 12, generator=g) > 0.3).float()
    clip = _auto_clip(base.reshape(-1), weight.reshape(-1))
    assert _global_correlation(base, base, weight, clip, clip) == pytest.approx(-1.0, abs=1e-5)
    for const in (0.0, 0.5, 7.0):
        flat = torch.full_like(base, const)
        assert _global_correlation(base, flat, weight, clip, clip) == 0.0
        assert _global_correlation(base, flat, weight, None, None) == 0.0


@pytest.mark.parametrize(
    "basis,widths,expected",
    [
        ("cubic_lite", (15, 17, 15), False),
        ("cubic_lite", (13, 19, 15), True),
        ("quintic_lite", (17, 17, 17), True),
        ("quintic", (19, 21, 19), False),
        ("cubic", (25, 31, 1), False),  # a 2-D volume's single slice is not a patch side
    ],
)
def test_ball_applies_on_afni_patch_widths(basis, widths, expected):
    from fastfuncstuff.processing.warp import _ball_applies

    assert _ball_applies(basis, widths) is expected


@pytest.mark.parametrize(
    "schedule,expected",
    [
        ("ffs", [(12, None), (24, None), (30, None)]),
        ("afni", [(3, None), (12, None), (24, 0.0790), (30, 0.1111), (81, 0.0611)]),
    ],
)
def test_level0_schedule_bases_and_bounds(monkeypatch, schedule, expected):
    """-lev0 afni: 3dQwarp's level-0 bases, the last three under its ball."""
    import fastfuncstuff.processing.warp as warp_mod

    seen = []
    real = warp_mod.optimize_warp_params_gauss_newton

    def spy(*a, **k):
        seen.append((a[3], k.get("ball_radius")))
        return real(*a, **k)

    monkeypatch.setattr(warp_mod, "optimize_warp_params_gauss_newton", spy)
    g = torch.Generator().manual_seed(0)
    base = torch.rand(24, 24, 24, generator=g) + 0.1
    warp_mod.qwarp(
        base,
        base + 0.05 * torch.rand(24, 24, 24, generator=g),
        weight=torch.ones_like(base),
        mask=torch.ones_like(base).byte(),
        config=QwarpConfig(blur_base=0.0, blur_source=0.0, max_level=0, gn_iters=1,
                           lev0_schedule=schedule, verb=0),
        device=torch.device("cpu"),
        pad=False,
    )  # fmt: skip
    assert seen == expected


def test_afni_sweep_axis_stretches_and_pulls_back_like_3dqwarp():
    from fastfuncstuff.processing.warp import _afni_sweep_axis

    # 1..183, width 103, step 51: the second patch ends at 154, inside 183 - 103//4,
    # so AFNI makes another, which would cross 183 and is pulled back to 81..183.
    assert _afni_sweep_axis(1, 183, 103, 51, False) == [
        (1, 103, False),
        (52, 154, False),
        (81, 183, True),
    ]
    # Box 8..177 at width 99, step 49: the second patch ends at 155 >= 177 - 24, so it
    # is stretched to the edge -- two patches, AFNI's count -- and nothing snaps.
    assert _afni_sweep_axis(8, 177, 99, 49, False) == [(8, 106, False), (57, 177, False)]
    # Even levels sweep from the top, mirrored.
    assert _afni_sweep_axis(8, 177, 99, 49, True) == [(79, 177, False), (8, 128, False)]
    assert _afni_sweep_axis(1, 183, 103, 51, True) == [
        (81, 183, False),
        (30, 132, False),
        (1, 103, True),
    ]
    assert _afni_sweep_axis(0, 0, 1, 1, False) == [(0, 0, False)]  # 2-D: one slice


@pytest.mark.slow  # 13s
def test_afni_sweep_phases_never_overlap_beyond_a_seam():
    """The point of the AFNI sweep: patches solved in one batch must not overlap by more
    than the voxel where same-parity neighbours abut, or the later write erases the
    earlier one. Snapped patches are what break that under the ffs sweep."""
    from fastfuncstuff.processing.warp import (
        _checkerboard_phases,
        _generate_patch_grid,
        _generate_patch_grid_afni,
    )

    def overlap(a, b):
        return [min(a[1], b[1]) - max(a[0], b[0]) + 1 for a, b in
                (((a.ibot, a.itop), (b.ibot, b.itop)), ((a.jbot, a.jtop), (b.jbot, b.jtop)),
                 ((a.kbot, a.ktop), (b.kbot, b.ktop)))]  # fmt: skip

    def worst(phases):
        w = 0
        for ph in phases:
            for i, a in enumerate(ph):
                for b in ph[i + 1 :]:
                    o = overlap(a, b)
                    if min(o) > 0:
                        w = max(w, max(x for x in o if x > 0) if min(o) > 1 else 1)
        return w

    ffs_worst = 0
    for ext, wid in ((183, 103), (175, 77), (160, 41), (140, 25), (121, 13), (97, 9)):
        step = (wid - 1) // 2
        lo, hi = 1, ext
        for reverse in (False, True):
            ps = _generate_patch_grid_afni(lo, hi, lo, hi - 7, lo, hi - 3, wid, wid, wid,
                                           step, step, step, reverse)  # fmt: skip
            phases = _checkerboard_phases(ps)
            assert sum(map(len, phases)) == len(ps)
            assert worst(phases) <= 1, (ext, wid, reverse)
            # every voxel of the box is covered
            for axis in ("i", "j", "k"):
                top = max(getattr(p, f"{axis}top") for p in ps)
                bot = min(getattr(p, f"{axis}bot") for p in ps)
                assert bot == lo and top == {"i": hi, "j": hi - 7, "k": hi - 3}[axis]
        ffs_worst = max(ffs_worst, worst(_checkerboard_phases(
            _generate_patch_grid(lo, hi, lo, hi, lo, hi, wid, wid, wid, step, step, step))))  # fmt: skip
    assert ffs_worst > 1  # the defect the AFNI sweep removes


def test_qwarp_afni_patch_sweep_runs_and_aligns():
    """End to end on the CPU: stretched patches of several shapes and snapped phases all
    go through the batched solver, and the alignment improves."""
    import numpy as np
    import torch

    from fastfuncstuff.processing.metrics import MetricInputs, evaluate_metrics
    from fastfuncstuff.processing.warp import QwarpConfig, qwarp

    n = 37  # odd extents make the sweep stretch and snap at several levels
    z, y, x = np.mgrid[0:n, 0 : n + 4, 0 : n - 2].astype(np.float32)
    c = n / 2

    def blob(cx, r, amp=100.0):
        return (amp * np.exp(-(((x - cx) ** 2 + (y - c) ** 2 + (z - c) ** 2) / (2 * r**2)))).astype(
            np.float32
        )

    base = torch.from_numpy(blob(c, n / 5) + blob(c - n / 5, n / 12, 40.0))
    moving = torch.from_numpy(blob(c + 1.5, n / 4.5) + blob(c - n / 5 + 1.5, n / 12, 40.0))
    cfg = QwarpConfig(verb=0, cost_method="pearclp", minpatch=9, patch_sweep="afni")
    warped, *_ = qwarp(base, moving, config=cfg, device=torch.device("cpu"))
    before = evaluate_metrics(MetricInputs(base=base, moving=moving), ["ls"])["ls"]
    after = evaluate_metrics(MetricInputs(base=base, moving=warped.cpu()), ["ls"])["ls"]
    assert torch.isfinite(warped).all() and after < before


def test_hybrid_polish_maxlev_polishes_only_coarse_levels(monkeypatch):
    """-polish_maxlev: the Adam polish runs at levels 0..LEV only; finer levels get
    Gauss-Newton alone (the polish is the hybrid's cost, the coarse levels its gain)."""
    import numpy as np
    import torch

    import fastfuncstuff.processing.warp as warp_mod
    from fastfuncstuff.processing.warp import QwarpConfig, qwarp

    n = 33
    z, y, x = np.mgrid[0:n, 0:n, 0:n].astype(np.float32)
    c = n / 2
    base = torch.from_numpy(100 * np.exp(-((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) / 50))
    moving = torch.from_numpy(100 * np.exp(-((x - c - 1) ** 2 + (y - c) ** 2 + (z - c) ** 2) / 60))

    real = warp_mod.optimize_warp_params_batched
    calls = []

    def counting(*a, **k):
        calls.append(k.get("init") is not None)  # the polish warm-starts from GN
        return real(*a, **k)

    monkeypatch.setattr(warp_mod, "optimize_warp_params_batched", counting)

    def polishes(maxlev):
        calls.clear()
        cfg = QwarpConfig(verb=0, cost_method="pearclp", minpatch=9, optimizer="hybrid",
                          hybrid_polish_maxlev=maxlev)  # fmt: skip
        warped, *_ = qwarp(base, moving, config=cfg, device=torch.device("cpu"))
        assert torch.isfinite(warped).all()
        return sum(calls)

    every, capped, none_after_0 = polishes(None), polishes(1), polishes(0)
    assert every > capped > none_after_0 >= 1


def test_hybrid_analytic_polish_runs_and_aligns():
    """-polish_grad analytic end to end on the CPU (Numba compose with the gradient
    riding along, closed-form pearclp derivative, autograd penalty fallback)."""
    import numpy as np
    import torch

    from fastfuncstuff.processing.metrics import MetricInputs, evaluate_metrics
    from fastfuncstuff.processing.warp import QwarpConfig, qwarp

    n = 33
    z, y, x = np.mgrid[0:n, 0:n, 0:n].astype(np.float32)
    c = n / 2
    base = torch.from_numpy(100 * np.exp(-((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) / 50))
    moving = torch.from_numpy(
        100 * np.exp(-((x - c - 1.5) ** 2 + (y - c) ** 2 + (z - c) ** 2) / 60)
    )
    cfg = QwarpConfig(verb=0, cost_method="pearclp", minpatch=9, optimizer="hybrid",
                      polish_grad="analytic", incor_afni=True)  # fmt: skip
    warped, *_ = qwarp(base, moving, config=cfg, device=torch.device("cpu"))
    before = evaluate_metrics(MetricInputs(base=base, moving=moving), ["ls"])["ls"]
    after = evaluate_metrics(MetricInputs(base=base, moving=warped.cpu()), ["ls"])["ls"]
    assert torch.isfinite(warped).all() and after < before
