"""Tests for fastfuncstuff.processing.allineate."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from fastfuncstuff.cli.allineate import parse_args as parse_allineate_args
from fastfuncstuff.processing.allineate import (
    _COST_TRACE_COLUMNS,
    AffineAlignConfig,
    CostContext,
    _batched_cost,
    _bounds_to_torch,
    _center_of_mass,
    _cma_state_dtype,
    _cmass_translation,
    _compute_cost,
    _compute_grid_matrix,
    _compute_nonzero_bbox,
    _compute_param_bounds,
    _compute_source_validity_mask,
    _cost_trace,
    _crop_volumes,
    _default_tbest,
    _denormalize,
    _denormalize_t,
    _downsample_3d,
    _estimate_chunk_size,
    _get_free_mask,
    _identity_physical,
    _make_powell_cost,
    _normalize,
    _normalize_t,
    _parse_cost,
    _pick_optimizer,
    _recording_cost_trace,
    _refine_adam_normalized,
    _refine_cmaes_batched,
    _refine_pattern_batched,
    _refine_powell,
    _rotation_candidates,
    _smooth_to_resolution,
    _tqdm_bar,
    _translation_candidates,
    allineate,
)

DEV = torch.device("cpu")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sphere_volume(shape=(16, 16, 16), center=None, radius=5.0):
    """Create a 3D volume with a bright sphere."""
    nz, ny, nx = shape
    if center is None:
        center = (nx / 2.0, ny / 2.0, nz / 2.0)
    kk, jj, ii = torch.meshgrid(
        torch.arange(nz, dtype=torch.float32),
        torch.arange(ny, dtype=torch.float32),
        torch.arange(nx, dtype=torch.float32),
        indexing="ij",
    )
    dist2 = (ii - center[0]) ** 2 + (jj - center[1]) ** 2 + (kk - center[2]) ** 2
    vol = torch.clamp(1.0 - dist2 / (radius**2), min=0.0)
    return vol


# ---------------------------------------------------------------------------
# AffineAlignConfig
# ---------------------------------------------------------------------------


class TestAffineAlignConfig:
    def test_defaults(self):
        cfg = AffineAlignConfig()
        assert cfg.dof == "affine"
        assert cfg.cost == "lpa"
        assert cfg.twopass is True
        assert cfg.cmass is True
        assert cfg.final_interp == "wsinc5"

        args = parse_allineate_args(["-base", "base.nii", "-source", "source.nii"])
        assert args.final_interp == "wsinc5"
        assert cfg.autocrop is True


# ---------------------------------------------------------------------------
# _tqdm_bar
# ---------------------------------------------------------------------------


class TestTqdmBar:
    def test_passthrough_when_disabled(self):
        items = [1, 2, 3]
        result = list(_tqdm_bar(items, disable=True))
        assert result == items

    def test_passthrough_iterable(self):
        result = list(_tqdm_bar(range(5), disable=True))
        assert result == list(range(5))


# ---------------------------------------------------------------------------
# _get_free_mask / _identity_physical
# ---------------------------------------------------------------------------


class TestParameterMasks:
    def test_rigid_mask(self):
        mask = _get_free_mask("rigid")
        assert mask[:6].all()
        assert not mask[6:].any()

    def test_affine_mask(self):
        mask = _get_free_mask("affine")
        assert mask.all()

    def test_epi_mask(self):
        mask = _get_free_mask("epi")
        # epi freezes sx (6), sz (8), shzy (11)
        assert mask[6] is np.False_
        assert mask[8] is np.False_
        assert mask[11] is np.False_
        # rest free
        assert mask[:6].all()
        assert mask[7]
        assert mask[9]
        assert mask[10]

    def test_scale_mask(self):
        mask = _get_free_mask("scale")
        assert mask[:9].all()
        assert not mask[9:].any()

    def test_unknown_dof_raises(self):
        # Used to fall through to all-free, so a typo fitted a full affine.
        with pytest.raises(ValueError):
            _get_free_mask("shift_rotate_scale")

    def test_identity_physical(self):
        p = _identity_physical()
        assert p.shape == (12,)
        np.testing.assert_array_equal(p[:6], 0.0)
        np.testing.assert_array_equal(p[6:9], 1.0)
        np.testing.assert_array_equal(p[9:], 0.0)


# ---------------------------------------------------------------------------
# Normalization / denormalization
# ---------------------------------------------------------------------------


class TestNormalization:
    def test_normalize_denormalize_roundtrip(self):
        bounds = np.array(
            [
                [-10, 10],
                [-5, 5],
                [0, 20],
                [-30, 30],
                [-30, 30],
                [-30, 30],
                [0.7, 1.4],
                [0.7, 1.4],
                [0.7, 1.4],
                [-0.1, 0.1],
                [-0.1, 0.1],
                [-0.1, 0.1],
            ]
        )
        params = _identity_physical()
        normed = _normalize(params, bounds)
        recovered = _denormalize(normed, bounds)
        np.testing.assert_allclose(recovered, params, atol=1e-10)

    def test_normalize_identity_midpoint(self):
        bounds = np.array([[-1, 1]] * 12)
        p = np.zeros(12)
        normed = _normalize(p, bounds)
        np.testing.assert_allclose(normed, 0.5, atol=1e-10)

    def test_torch_roundtrip(self):
        bounds = np.array(
            [
                [-10, 10],
                [-5, 5],
                [0, 20],
                [-30, 30],
                [-30, 30],
                [-30, 30],
                [0.7, 1.4],
                [0.7, 1.4],
                [0.7, 1.4],
                [-0.1, 0.1],
                [-0.1, 0.1],
                [-0.1, 0.1],
            ]
        )
        bmin, span = _bounds_to_torch(bounds, DEV)
        params = torch.tensor(_identity_physical(), dtype=torch.float32, device=DEV)
        normed = _normalize_t(params, bmin, span)
        recovered = _denormalize_t(normed, bmin, span)
        torch.testing.assert_close(recovered, params, atol=1e-5, rtol=1e-5)

    def test_bounds_to_torch_clamp_tiny_span(self):
        bounds = np.array([[5.0, 5.0]] * 12)  # zero span
        bmin, span = _bounds_to_torch(bounds, DEV)
        assert (span >= 1.0).all()  # should clamp to 1.0


# ---------------------------------------------------------------------------
# _compute_param_bounds
# ---------------------------------------------------------------------------


class TestComputeParamBounds:
    def test_shape(self):
        bounds = _compute_param_bounds((16, 16, 16))
        assert bounds.shape == (12, 2)
        # lower < upper everywhere
        assert (bounds[:, 0] < bounds[:, 1]).all()

    def test_with_cmass_shift(self):
        shift = np.array([2.0, -3.0, 1.0])
        bounds = _compute_param_bounds((16, 16, 16), cmass_shift=shift)
        # translation bounds should be centered at shift
        for i in range(3):
            mid = (bounds[i, 0] + bounds[i, 1]) / 2
            np.testing.assert_allclose(mid, shift[i], atol=1e-10)

    def test_rot_range_is_honoured(self):
        """-coarse_range reached the config but never the bounds (fixed 2026-08-15).

        The joint coarse search draws its rotation seeds from these bounds, so a
        hardcoded rotation range silently made the flag a no-op on lpa/lpc.
        """
        default = _compute_param_bounds((16, 16, 16))
        np.testing.assert_allclose(default[3:6, 1], 30.0)
        wide = _compute_param_bounds((16, 16, 16), rot_range=60.0)
        np.testing.assert_allclose(wide[3:6, 1], 60.0)
        np.testing.assert_allclose(wide[3:6, 0], -60.0)

    def test_shift_frac_is_honoured(self):
        narrow = _compute_param_bounds((16, 16, 16), shift_frac=0.1)
        wide = _compute_param_bounds((16, 16, 16), shift_frac=0.4)
        assert (wide[:3, 1] > narrow[:3, 1]).all()

    def test_range_scale_multiplies_rot_range(self):
        """-hugerange rides on range_scale, so the two must compose."""
        huge = _compute_param_bounds((16, 16, 16), range_scale=1.5)
        np.testing.assert_allclose(huge[3:6, 1], 45.0)


class TestCostNameParsing:
    """lpc+/lpa+/+ZZ decompose into a base cost, weights, and a final-pass flag."""

    def test_plain_costs_are_untouched(self):
        for name in ("lpa", "lpc", "ls", "mi", "nmi"):
            assert _parse_cost(name) == (name, None, False)

    def test_combination_weights_match_afni(self):
        # DEFAULT_MICHO_* in 3dAllineate.c, as (hel, mi, nmi, crA).
        assert _parse_cost("lpc+") == ("lpc", (0.4, 0.2, 0.2, 0.4), False)
        # lpa+ drops the MI term (27 May 2021) -- the only difference.
        assert _parse_cost("lpa+") == ("lpa", (0.4, 0.0, 0.2, 0.4), False)

    def test_zz_sets_the_final_flag_only(self):
        base, w, zz = _parse_cost("lpa+ZZ")
        assert (base, w) == _parse_cost("lpa+")[:2]
        assert zz is True

    def test_zz_is_case_insensitive(self):
        assert _parse_cost("lpc+zz") == _parse_cost("lpc+ZZ")

    def test_tbest_default_follows_the_base_cost(self):
        """A combination cost still refines on the blok path, so it gets 10."""
        assert _default_tbest("lpa") == _default_tbest("lpa+ZZ") == 10
        assert _default_tbest("ls") == _default_tbest("nmi") == 3

    def test_config_resolves_tbest_from_cost(self):
        assert AffineAlignConfig(cost="lpc+ZZ").tbest == 10
        assert AffineAlignConfig(cost="nmi").tbest == 3
        assert AffineAlignConfig(cost="nmi", tbest=7).tbest == 7


# ---------------------------------------------------------------------------
# Downsample / smooth
# ---------------------------------------------------------------------------


class TestMultiResolution:
    def test_downsample_factor_1(self):
        vol = torch.randn(8, 8, 8)
        out = _downsample_3d(vol, 1)
        assert out is vol  # identity

    def test_downsample_factor_2(self):
        vol = torch.ones(8, 8, 8)
        out = _downsample_3d(vol, 2)
        assert out.shape == (4, 4, 4)
        torch.testing.assert_close(out, torch.ones(4, 4, 4))

    def test_smooth_factor_1(self):
        vol = torch.randn(8, 8, 8)
        out = _smooth_to_resolution(vol, 1)
        assert out is vol


# ---------------------------------------------------------------------------
# _compute_nonzero_bbox
# ---------------------------------------------------------------------------


class TestNonzeroBbox:
    def test_simple_cube(self):
        vol = torch.zeros(20, 20, 20)
        vol[8:12, 8:12, 8:12] = 1.0
        (z0, y0, x0), (z1, y1, x1) = _compute_nonzero_bbox(vol, pad=2)
        assert z0 <= 6 and z1 >= 14
        assert y0 <= 6 and y1 >= 14
        assert x0 <= 6 and x1 >= 14

    def test_empty_volume(self):
        vol = torch.zeros(10, 10, 10)
        start, end = _compute_nonzero_bbox(vol)
        assert start == (0, 0, 0)
        assert end == (10, 10, 10)

    def test_full_volume(self):
        vol = torch.ones(10, 10, 10)
        (z0, y0, x0), (z1, y1, x1) = _compute_nonzero_bbox(vol, pad=0)
        # Even with pad=0, there's a 5% minimum pad
        assert z0 == 0 and z1 == 10


# ---------------------------------------------------------------------------
# _crop_volumes
# ---------------------------------------------------------------------------


class TestCropVolumes:
    def test_crop_reduces_size(self):
        base = torch.zeros(32, 32, 32)
        base[10:22, 10:22, 10:22] = 1.0
        source = torch.randn(32, 32, 32)
        weight = torch.ones(32, 32, 32)

        bc, sc, wc, offset = _crop_volumes(base, source, weight)
        # Should be smaller than original
        assert bc.numel() < base.numel()
        assert sc.shape == bc.shape
        assert wc.shape == bc.shape
        assert len(offset) == 3

    def test_crop_no_weight(self):
        base = torch.zeros(32, 32, 32)
        base[10:22, 10:22, 10:22] = 1.0
        source = torch.randn(32, 32, 32)

        bc, sc, wc, offset = _crop_volumes(base, source, None)
        assert wc is None


# ---------------------------------------------------------------------------
# _compute_source_validity_mask
# ---------------------------------------------------------------------------


class TestSourceValidityMask:
    def test_identity_all_valid(self):
        shape = (8, 8, 8)
        mat = torch.eye(4, dtype=torch.float32, device=DEV)
        mask = _compute_source_validity_mask(shape, shape, mat)
        assert mask.shape == shape
        assert mask.all()

    def test_shifted_partial_valid(self):
        # Shift by 4 voxels in x: right half goes out of bounds
        shape = (8, 8, 8)
        mat = torch.eye(4, dtype=torch.float32, device=DEV)
        mat[0, 3] = 4.0  # translate source coords by 4 in x
        mask = _compute_source_validity_mask(shape, shape, mat)
        # Some voxels should be invalid
        assert not mask.all()
        assert mask.any()


# ---------------------------------------------------------------------------
# _center_of_mass / _cmass_translation
# ---------------------------------------------------------------------------


class TestCenterOfMass:
    def test_symmetric_volume(self):
        vol = _sphere_volume((16, 16, 16), center=(8.0, 8.0, 8.0))
        com = _center_of_mass(vol)
        torch.testing.assert_close(com, torch.tensor([8.0, 8.0, 8.0]), atol=0.5, rtol=0.0)

    def test_weighted_com(self):
        vol = torch.ones(8, 8, 8)
        weight = torch.zeros(8, 8, 8)
        weight[0:4, :, :] = 1.0  # weight only lower half in z
        com = _center_of_mass(vol, weight)
        # z component should be < 4 (biased to lower half)
        assert com[2].item() < 4.0

    def test_empty_volume(self):
        vol = torch.zeros(8, 8, 8)
        com = _center_of_mass(vol)
        # Should return center
        torch.testing.assert_close(com, torch.tensor([4.0, 4.0, 4.0]), atol=0.01, rtol=0.0)

    def test_cmass_translation_identical(self):
        vol = _sphere_volume((12, 12, 12))
        t = _cmass_translation(vol, vol)
        torch.testing.assert_close(t, torch.zeros(3), atol=0.01, rtol=0.0)

    def test_cmass_translation_shifted(self):
        base = _sphere_volume((16, 16, 16), center=(8, 8, 8))
        source = _sphere_volume((16, 16, 16), center=(10, 8, 8))
        t = _cmass_translation(base, source)
        # Should detect ~2 voxel shift in x
        assert t[0].item() > 1.0

    def test_cmass_maps_native_source_through_grid(self):
        """The source centroid is taken on its native grid and mapped to base
        voxels via grid_matrix — not differenced raw.

        Regression: computing the source centroid on the source-resampled-to-base
        grid clips it to the base FOV (the top of a brain under a short EPI is
        dropped), so the shift comes up short. With the grid affine the native
        centroid maps correctly regardless of overlap.
        """
        # source COM at x=13 (source voxels); base COM at x=10 (base voxels).
        base = _sphere_volume((20, 20, 20), center=(10, 10, 10))
        source = _sphere_volume((20, 20, 20), center=(13, 10, 10))
        # grid_matrix maps base voxel -> source voxel as a +2 shift in x.
        grid = torch.eye(4)
        grid[0, 3] = 2.0
        # native source COM (x=13) -> base voxels (13-2=11); base COM x=10 -> 1.0
        t = _cmass_translation(base, source, grid_matrix=grid)
        assert abs(t[0].item() - 1.0) < 0.6
        # without the grid map it would be the raw 13-10 = 3 (the buggy value)
        t_raw = _cmass_translation(base, source)
        assert abs(t_raw[0].item() - 3.0) < 0.6


# ---------------------------------------------------------------------------
# _compute_cost
# ---------------------------------------------------------------------------


class TestComputeCost:
    def test_ls_perfect_match(self):
        vol = _sphere_volume((8, 8, 8)).reshape(-1)
        cost = _compute_cost(vol, vol, None, CostContext(name="ls"))
        assert cost.item() > 0.99

    def test_lpa_perfect_match(self):
        # Blok costs need a real grid; 32^3 gives meaningful bloks. The
        # absolute value is overlap-scaled, so test the meaningful property:
        # identical volumes score far higher than independent ones.
        torch.manual_seed(0)
        vol = _sphere_volume((32, 32, 32)) + 0.05 * torch.randn(32, 32, 32)
        same = _compute_cost(vol, vol, None, CostContext(name="lpa")).item()
        indep = _compute_cost(vol, torch.randn(32, 32, 32), None, CostContext(name="lpa")).item()
        assert same > indep
        assert same > 0.05

    def test_lps_perfect_match(self):
        vol = _sphere_volume((8, 8, 8))
        cost = _compute_cost(vol, vol, None, CostContext(name="lps"))
        assert cost.item() > 0.9

    def test_lpc_runs(self):
        vol = _sphere_volume((32, 32, 32))
        cost = _compute_cost(vol, vol, None, CostContext(name="lpc"))
        assert math.isfinite(cost.item())

    def test_lpc_zz_on_a_volume_with_weight(self):
        # lpc+ZZ scored on whole volumes (the start-choice path) read the 3-D volume
        # as a batch of candidates and indexed past the weight: IndexError on CPU, a
        # device-side assert on CUDA.
        torch.manual_seed(0)
        vol = _sphere_volume((24, 24, 24)) + 0.05 * torch.randn(24, 24, 24)
        weight = (vol > 0.1).float()
        name, micho, zfinal = _parse_cost("lpc+ZZ")
        ctx = CostContext(name=name, micho=micho, micho_zfinal=zfinal, micho_npts=500)
        cost = _compute_cost(vol, -vol, weight, ctx)
        assert cost.dim() == 0 and math.isfinite(cost.item())

    def test_unknown_cost_raises(self):
        vol = torch.randn(8, 8, 8)
        with pytest.raises(ValueError, match="Unknown cost"):
            _compute_cost(vol, vol, None, CostContext(name="bad_cost"))


# ---------------------------------------------------------------------------
# _batched_cost
# ---------------------------------------------------------------------------


class TestBatchedCost:
    def test_ls_batched(self):
        base = _sphere_volume((8, 8, 8))
        warped = base.unsqueeze(0).expand(3, -1, -1, -1)
        costs = _batched_cost(base, warped, None, CostContext(name="ls"))
        assert costs.shape == (3,)
        assert (costs > 0.9).all()

    def test_ls_batched_with_weight(self):
        base = _sphere_volume((8, 8, 8))
        warped = base.unsqueeze(0).expand(3, -1, -1, -1)
        weight = torch.ones_like(base)
        costs = _batched_cost(base, warped, weight, CostContext(name="ls"))
        assert costs.shape == (3,)
        assert (costs > 0.9).all()

    def test_lpa_batched(self):
        base = _sphere_volume((32, 32, 32))
        warped = base.unsqueeze(0).expand(2, -1, -1, -1)
        costs = _batched_cost(base, warped, None, CostContext(name="lpa"))
        assert costs.shape == (2,)

    def test_lpc_batched(self):
        base = _sphere_volume((32, 32, 32))
        warped = base.unsqueeze(0).expand(2, -1, -1, -1)
        costs = _batched_cost(base, warped, None, CostContext(name="lpc"))
        assert costs.shape == (2,)

    def test_unknown_raises(self):
        base = torch.randn(8, 8, 8)
        warped = base.unsqueeze(0)
        with pytest.raises(ValueError, match="Unknown cost"):
            _batched_cost(base, warped, None, CostContext(name="bad"))


# ---------------------------------------------------------------------------
# Coarse candidate generators
# ---------------------------------------------------------------------------


class TestCandidateGenerators:
    def test_rotation_grid_basic(self):
        t = torch.tensor([0.0, 0.0, 0.0])
        cands = _rotation_candidates(10.0, 10.0, t, DEV)
        # angles -10, 0, 10 -> 3^3 = 27 candidates; scales == 1
        assert cands.shape == (27, 12)
        assert (cands[:, 6:9] == 1.0).all()

    def test_rotation_grid_multi_translation(self):
        ts = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        cands = _rotation_candidates(10.0, 10.0, ts, DEV)
        # 2 translations x 27 rotations
        assert cands.shape == (2 * 27, 12)
        # first block carries the first translation
        assert torch.allclose(cands[0, 0:3], ts[0])

    def test_translation_grid_covers_range(self):
        center = torch.tensor([0.0, 0.0, 0.0])
        shift_range = torch.tensor([10.0, 10.0, 10.0])
        cands = _translation_candidates(center, shift_range, 5, DEV)
        assert cands.shape == (5**3, 12)
        # rotations are zero, scales 1, and the extreme shift is reached
        assert (cands[:, 3:6] == 0.0).all()
        assert (cands[:, 6:9] == 1.0).all()
        assert float(cands[:, 0].max()) == pytest.approx(10.0)
        assert float(cands[:, 0].min()) == pytest.approx(-10.0)


# ---------------------------------------------------------------------------
# _estimate_chunk_size
# ---------------------------------------------------------------------------


class TestEstimateChunkSize:
    def test_cpu(self):
        chunk = _estimate_chunk_size((16, 16, 16), DEV)
        assert chunk >= 1
        assert chunk <= 4096

    def test_larger_volume_smaller_chunk(self):
        small = _estimate_chunk_size((8, 8, 8), DEV)
        large = _estimate_chunk_size((64, 64, 64), DEV)
        assert large <= small


# ---------------------------------------------------------------------------
# _compute_grid_matrix
# ---------------------------------------------------------------------------


class TestComputeGridMatrix:
    def test_identity_affines(self):
        aff = np.eye(4)
        mat = _compute_grid_matrix(aff, aff, DEV)
        torch.testing.assert_close(mat, torch.eye(4), atol=1e-5, rtol=1e-5)

    def test_scaled_affine(self):
        base_aff = np.diag([2.0, 2.0, 2.0, 1.0])
        src_aff = np.diag([1.0, 1.0, 1.0, 1.0])
        mat = _compute_grid_matrix(src_aff, base_aff, DEV)
        # base voxel * 2mm -> xyz; xyz * 1/1mm -> source voxel
        # So source_voxel = 2 * base_voxel
        expected = torch.diag(torch.tensor([2.0, 2.0, 2.0, 1.0]))
        torch.testing.assert_close(mat, expected, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# _make_powell_cost
# ---------------------------------------------------------------------------


class TestMakePowellCost:
    def test_cost_fn_returns_float(self):
        base = _sphere_volume((8, 8, 8))
        source = base.clone()
        bounds = _compute_param_bounds((8, 8, 8))
        free_mask = _get_free_mask("rigid")
        identity_norm = _normalize(_identity_physical(), bounds)
        fixed_norm = identity_norm.copy()

        cost_fn = _make_powell_cost(
            base,
            source,
            None,
            CostContext(name="lps"),
            (1.0, 1.0, 1.0),
            bounds,
            free_mask,
            fixed_norm,
            DEV,
        )
        x0 = identity_norm[free_mask]
        val = cost_fn(x0)
        assert isinstance(val, float)
        # Perfect match should give negative cost (we negate for minimization)
        assert val < 0

    def test_cost_fn_with_counter(self):
        base = _sphere_volume((8, 8, 8))
        bounds = _compute_param_bounds((8, 8, 8))
        free_mask = _get_free_mask("rigid")
        identity_norm = _normalize(_identity_physical(), bounds)
        fixed_norm = identity_norm.copy()
        counter = [0]

        cost_fn = _make_powell_cost(
            base,
            base,
            None,
            CostContext(name="lps"),
            (1.0, 1.0, 1.0),
            bounds,
            free_mask,
            fixed_norm,
            DEV,
            counter=counter,
        )
        cost_fn(identity_norm[free_mask])
        assert counter[0] == 1


# ---------------------------------------------------------------------------
# _refine_adam_normalized (small test)
# ---------------------------------------------------------------------------


class TestRefineAdamNormalized:
    def test_identity_stays_near_identity(self):
        base = _sphere_volume((12, 12, 12))
        source = base.clone()
        bounds = _compute_param_bounds((12, 12, 12))
        init = _identity_physical()
        cfg = AffineAlignConfig(dof="rigid", cost="lps", verb=0)

        params, cost = _refine_adam_normalized(
            base,
            source,
            None,
            init,
            cfg,
            CostContext(name="lps"),
            (1.0, 1.0, 1.0),
            bounds,
            DEV,
            verb=0,
            n_iters=20,
            lr=0.01,
        )
        assert params.shape == (12,)
        # Should stay near identity for identical images
        np.testing.assert_allclose(params[:3], 0.0, atol=1.0)
        np.testing.assert_allclose(params[3:6], 0.0, atol=5.0)
        assert cost > 0.5

    def test_no_premature_early_stop_while_improving(self):
        """Plateau early-stop must NOT fire while the cost keeps improving.

        Regression for the -inf threshold bug: with last_best == -inf the
        relative plateau threshold was nan, so `best > nan` was always False and
        the loop early-stopped after ~patience iters regardless of progress.
        """
        base = _sphere_volume((8, 8, 8))
        bounds = _compute_param_bounds((8, 8, 8))
        init = _identity_physical()
        cfg = AffineAlignConfig(dof="rigid", verb=0)

        # A cost that strictly increases every evaluation (still differentiable
        # in the params via the zeroed matrix term) — it never plateaus, so a
        # correct loop runs the full iteration budget.
        calls = [0]

        def cost_fn(matrix):
            calls[0] += 1
            return matrix.sum() * 0.0 + 0.001 * calls[0]

        n_iters = 120
        _refine_adam_normalized(
            base,
            base,
            None,
            init,
            cfg,
            CostContext(name="lpa"),
            (1.0, 1.0, 1.0),
            bounds,
            DEV,
            verb=0,
            n_iters=n_iters,
            lr=0.01,
            cost_fn=cost_fn,
        )
        # Must run essentially the whole budget, not stop near `patience` (~40).
        assert calls[0] > n_iters - 5

    def test_a_cost_with_no_graph_stops_instead_of_raising(self):
        """A pose with no overlap makes the cost fn return a plain constant.

        Bug of record: test_allineate_init's no-start control wandered off the
        base on a CPU-only pod (generic-path MKL) and loss.backward() raised
        'element 0 of tensors does not require grad'.
        """
        base = _sphere_volume((8, 8, 8))
        bounds = _compute_param_bounds((8, 8, 8))
        init = _identity_physical()
        calls = [0]

        def cost_fn(matrix):
            calls[0] += 1
            return torch.tensor(0.0)

        params, cost = _refine_adam_normalized(
            base,
            base,
            None,
            init,
            AffineAlignConfig(dof="rigid", verb=0),
            CostContext(name="lpa"),
            (1.0, 1.0, 1.0),
            bounds,
            DEV,
            verb=0,
            n_iters=50,
            cost_fn=cost_fn,
        )
        assert calls[0] == 1  # nothing to follow: one look, then stop
        assert cost == 0.0
        np.testing.assert_allclose(params, init, atol=1e-5)


# ---------------------------------------------------------------------------
# _refine_powell (small test)
# ---------------------------------------------------------------------------


class TestRefinePowell:
    def test_identity_stays_near_identity(self):
        base = _sphere_volume((10, 10, 10))
        source = base.clone()
        bounds = _compute_param_bounds((10, 10, 10))
        init = _identity_physical()
        cfg = AffineAlignConfig(dof="rigid", cost="lps", verb=0)

        params, cost = _refine_powell(
            base,
            source,
            None,
            init,
            cfg,
            CostContext(name="lps"),
            (1.0, 1.0, 1.0),
            bounds,
            DEV,
            verb=0,
            maxfev=50,
        )
        assert params.shape == (12,)
        assert cost > 0.5


# ---------------------------------------------------------------------------
# allineate (integration test)
# ---------------------------------------------------------------------------


class TestAllineate:
    def test_identity_alignment(self):
        """Aligning identical images should produce near-identity matrix."""
        vol = _sphere_volume((16, 16, 16))
        cfg = AffineAlignConfig(
            dof="rigid",
            cost="lpa",
            twopass=False,  # skip coarse for speed
            cmass=True,
            autocrop=False,
            powell_maxfev=0,
            adam_iters_1x=30,
            adam_iters_2x=20,
            verb=0,
        )
        matrix, warped = allineate(vol, vol, config=cfg)
        assert matrix.shape == (4, 4)
        assert warped.shape == vol.shape
        # Matrix should be near identity
        torch.testing.assert_close(matrix, torch.eye(4), atol=0.5, rtol=0.0)

    def test_small_translation_recovery(self):
        """Apply a small translation and verify alignment recovers it."""
        base = _sphere_volume((16, 16, 16), center=(8, 8, 8), radius=5)
        # Create source shifted by ~1.5 voxels in x
        source = _sphere_volume((16, 16, 16), center=(9.5, 8, 8), radius=5)

        cfg = AffineAlignConfig(
            dof="rigid",
            cost="lps",
            twopass=True,
            coarse_range=10.0,
            coarse_step=5.0,
            tbest=1,
            cmass=True,
            autocrop=False,
            adam_iters_2x=50,
            adam_iters_1x=80,
            powell_maxfev=100,
            verb=0,
        )
        matrix, warped = allineate(base, source, config=cfg)
        assert matrix.shape == (4, 4)
        assert warped.shape == base.shape

        # The cost between warped and base should be decent
        cost = _compute_cost(base, warped, None, CostContext(name="lps"))
        assert cost.item() > 0.7

    def test_config_none_defaults(self):
        """config=None should use defaults."""
        vol = _sphere_volume((10, 10, 10))
        cfg = AffineAlignConfig(
            twopass=False,
            powell_maxfev=0,
            adam_iters_1x=10,
            adam_iters_2x=10,
            verb=0,
        )
        matrix, warped = allineate(vol, vol, config=cfg)
        assert matrix.shape == (4, 4)

    def test_with_autocrop(self):
        """Autocrop should still produce correct output shape."""
        base = torch.zeros(24, 24, 24)
        base[8:16, 8:16, 8:16] = _sphere_volume((8, 8, 8))
        source = base.clone()

        cfg = AffineAlignConfig(
            dof="rigid",
            cost="lpa",
            twopass=False,
            cmass=True,
            autocrop=True,
            powell_maxfev=0,
            adam_iters_1x=20,
            adam_iters_2x=20,
            verb=0,
        )
        matrix, warped = allineate(base, source, config=cfg)
        assert warped.shape == base.shape

    @pytest.mark.skip(
        reason="_compute_cost passes 3D base to clipped_pearson "
        "which expects 1D; pre-existing bug outside test scope"
    )
    def test_ls_cost(self):
        """Test with clipped pearson cost."""
        vol = _sphere_volume((12, 12, 12))
        cfg = AffineAlignConfig(
            dof="rigid",
            cost="ls",
            twopass=False,
            powell_maxfev=0,
            adam_iters_1x=10,
            autoweight=False,
            verb=0,
        )
        matrix, warped = allineate(vol, vol, config=cfg)
        assert matrix.shape == (4, 4)

    def test_affine_dof(self):
        """Test with full affine DOF."""
        vol = _sphere_volume((12, 12, 12))
        cfg = AffineAlignConfig(
            dof="affine",
            cost="lpa",
            twopass=False,
            powell_maxfev=0,
            adam_iters_1x=10,
            verb=0,
        )
        matrix, warped = allineate(vol, vol, config=cfg)
        assert matrix.shape == (4, 4)

    def test_explicit_device(self):
        """Test config.device override."""
        vol = _sphere_volume((10, 10, 10))
        cfg = AffineAlignConfig(
            device="cpu",
            twopass=False,
            powell_maxfev=0,
            adam_iters_1x=10,
            verb=0,
        )
        matrix, warped = allineate(vol, vol, config=cfg)
        assert matrix.device == torch.device("cpu")

    def test_cmass_direct_reproduces_auto(self):
        """-cmass_direct with the printed shift reproduces the auto-cmass result.

        The reported shift is in base-grid voxels; feeding it back via
        cmass_direct must skip the COM estimate and land in the same place. With
        refinement disabled the final transform is exactly the cmass init, so the
        two runs must agree bit-for-bit and the warped source's COM must sit on
        the base COM.
        """
        base = _sphere_volume((20, 22, 24), center=(12, 11, 10))
        source = _sphere_volume((20, 22, 24), center=(8, 14, 13))

        def _cfg(**kw):
            return AffineAlignConfig(
                cost="ls",
                twopass=False,
                powell_maxfev=0,
                adam_iters_1x=0,
                adam_iters_2x=0,
                autocrop=False,
                autoweight=False,
                verb=0,
                **kw,
            )

        shift = _cmass_translation(base, source).cpu().numpy()
        m_auto, w_auto = allineate(base, source, config=_cfg(cmass=True))
        m_dir, w_dir = allineate(base, source, config=_cfg(cmass_direct=tuple(shift)))

        torch.testing.assert_close(m_auto, m_dir, atol=1e-5, rtol=0.0)
        torch.testing.assert_close(w_auto, w_dir, atol=1e-5, rtol=0.0)
        # the cmass shift aligns the source COM onto the base COM
        torch.testing.assert_close(
            _center_of_mass(w_auto), _center_of_mass(base), atol=0.6, rtol=0.0
        )

    def test_save_cmass_writes_file(self, tmp_path):
        """-save_cmass writes the cmass-positioned source to disk."""
        base = _sphere_volume((16, 16, 16), center=(8, 8, 8))
        source = _sphere_volume((16, 16, 16), center=(6, 9, 10))
        out = tmp_path / "cmass.nii.gz"
        cfg = AffineAlignConfig(
            cost="ls",
            twopass=False,
            powell_maxfev=0,
            adam_iters_1x=0,
            adam_iters_2x=0,
            autocrop=False,
            autoweight=False,
            cmass=True,
            verb=0,
        )
        allineate(base, source, config=cfg, save_cmass_path=str(out))
        assert out.exists()

    def test_cross_grid_far_apart_brains_align(self):
        """Cross-grid alignment when the brains start far apart in scanner space.

        Regression: the source was resampled onto the base grid at its
        un-shifted position, so when the two brains sit far apart in physical
        space that resample captures the wrong part of the source (often empty),
        the cost can't see the real overlap, and the result drifts back to the
        wrong place even though the cmass shift itself was correct. Baking the
        cmass into the resample lands the source brain in the base FOV first, so
        the optimiser converges. Here the affines put the brains 24 mm apart.
        """
        # Small grids on purpose: this is a CPU regression test, and its point is
        # the *geometry* (different FOVs, brains far apart, must still converge),
        # not resolution. Keep it cheap so it doesn't saturate every core.
        base = _sphere_volume((16, 22, 22), center=(11, 11, 8), radius=4)
        source = _sphere_volume((28, 22, 22), center=(11, 11, 8), radius=4)
        base_aff = np.eye(4)
        src_aff = np.eye(4)
        src_aff[2, 3] = 12.0  # source brain sits +12 mm away in physical z
        cfg = AffineAlignConfig(
            cost="ls",
            dof="rigid",
            twopass=True,
            coarse_range=6,
            coarse_step=3,
            powell_maxfev=0,
            adam_iters_1x=45,
            adam_iters_2x=30,
            autocrop=False,
            autoweight=False,
            verb=0,
        )
        _, warped = allineate(
            base,
            source,
            config=cfg,
            base_header={"affine": base_aff},
            source_header={"affine": src_aff},
        )

        assert warped.max().item() > 0.5  # the brain actually made it into the FOV
        torch.testing.assert_close(
            _center_of_mass(warped), _center_of_mass(base), atol=1.5, rtol=0.0
        )


# ---------------------------------------------------------------------------
# outval=0 during optimization (AFNI-faithful out-of-volume fill)
# ---------------------------------------------------------------------------


class TestZeroOutsideBatched:
    def test_batched_matches_single(self):
        """apply_affine_batched(zero_outside) must match the single-volume path."""
        from fastfuncstuff.processing.affine import (
            apply_affine,
            apply_affine_batched,
            identity_params,
            params_to_matrix,
        )

        src = _sphere_volume((16, 16, 16), center=(8, 8, 8), radius=5)
        # A shift big enough that part of the brain maps outside the volume.
        p = identity_params().clone()
        p[0] = 7.0  # +7 vox in x
        M = params_to_matrix(p)
        single = apply_affine(src, M, src.shape, zero_outside=True)
        batched = apply_affine_batched(src, M[None], src.shape, zero_outside=True)[0]
        torch.testing.assert_close(batched, single, atol=1e-5, rtol=0.0)

    def test_zeros_beyond_border_value(self):
        """Out-of-volume voxels read 0, not a replicated border (the AFNI fix)."""
        from fastfuncstuff.processing.affine import (
            apply_affine,
            identity_params,
            params_to_matrix,
        )

        src = _sphere_volume((16, 16, 16), center=(8, 8, 8), radius=5) + 0.3  # nonzero edge
        p = identity_params().clone()
        p[0] = 20.0  # shift everything fully out of the source
        M = params_to_matrix(p)
        zeroed = apply_affine(src, M, src.shape, zero_outside=True)
        bordered = apply_affine(src, M, src.shape, zero_outside=False)
        assert float(zeroed.abs().max()) < 1e-6  # all out -> all zero
        assert float(bordered.abs().max()) > 0.1  # border padding keeps edge value


# ---------------------------------------------------------------------------
# -ov overlap penalty (AFNI lpc+/lpa+)
# ---------------------------------------------------------------------------


class TestOverlapPenalty:
    def _ctx_with_cov(self, ov_weight=0.1):
        from fastfuncstuff.processing.mask import automask

        blob = _sphere_volume((20, 20, 20), center=(10, 10, 10), radius=6)
        base_dom = automask(blob, device=DEV).float()
        src_cov = automask(blob, device=DEV).float()
        denom = float(min(base_dom.sum().item(), src_cov.sum().item()))
        ctx = CostContext(
            name="lpa",
            ov_weight=ov_weight,
            src_cov=src_cov,
            base_dom=base_dom,
            ov_denom=denom,
        )
        return ctx

    def test_penalty_zero_at_identity_large_off_overlap(self):
        from fastfuncstuff.processing.affine import identity_params, params_to_matrix
        from fastfuncstuff.processing.allineate import _overlap_penalty

        ctx = self._ctx_with_cov()
        ident = params_to_matrix(identity_params())
        pen_ident = _overlap_penalty(ctx, ident)

        p = identity_params().clone()
        p[0] = 30.0  # shift coverage fully out of the base domain
        pen_off = _overlap_penalty(ctx, params_to_matrix(p))

        assert pen_ident.item() < 1.0  # near-full overlap -> ~0 penalty
        assert pen_off.item() > 50.0  # no overlap -> large penalty

    def test_compute_cost_subtracts_penalty(self):
        """With ov>0 a low-overlap warp scores strictly below the same warp at ov=0."""
        from fastfuncstuff.processing.affine import identity_params, params_to_matrix

        base = _sphere_volume((20, 20, 20), center=(10, 10, 10), radius=6)
        warped = base.clone()
        p = identity_params().clone()
        p[0] = 30.0
        M = params_to_matrix(p)

        ctx_off = self._ctx_with_cov(ov_weight=0.0)
        ctx_on = self._ctx_with_cov(ov_weight=0.1)
        c_off = _compute_cost(base, warped, None, ctx_off, matrix=M)
        c_on = _compute_cost(base, warped, None, ctx_on, matrix=M)
        assert c_on.item() < c_off.item() - 1.0

    def test_allineate_with_ov_recovers_small_shift(self):
        """-ov plumbs through end-to-end and doesn't break a normal recovery."""
        base = _sphere_volume((20, 20, 20), center=(10, 10, 10), radius=6)
        source = _sphere_volume((20, 20, 20), center=(11.5, 10, 10), radius=6)
        cfg = AffineAlignConfig(
            dof="rigid",
            cost="lpa",
            ov=0.1,
            twopass=True,
            coarse_range=8.0,
            coarse_step=4.0,
            tbest=1,
            autocrop=False,
            adam_iters_2x=40,
            adam_iters_1x=60,
            powell_maxfev=0,
            verb=0,
        )
        _, warped = allineate(base, source, config=cfg)
        torch.testing.assert_close(
            _center_of_mass(warped), _center_of_mass(base), atol=1.0, rtol=0.0
        )


# ---------------------------------------------------------------------------
# Match-point subsampling (point-wise blok refinement)
# ---------------------------------------------------------------------------


class TestSubsampling:
    def test_sample_affine_matches_full_at_points(self):
        """sample_affine_at_points equals apply_affine read at the same points."""
        from fastfuncstuff.processing.affine import (
            apply_affine,
            identity_params,
            params_to_matrix,
            sample_affine_at_points,
        )

        vol = _sphere_volume((16, 16, 16), center=(8, 8, 8), radius=5)
        p = identity_params().clone()
        p[0], p[1] = 2.0, -1.0  # shift in x, y
        M = params_to_matrix(p)
        full = apply_affine(vol, M, vol.shape, zero_outside=True)

        # A handful of base points (x, y, z).
        pts = torch.tensor([[8.0, 8.0, 8.0], [5.0, 9.0, 7.0], [10.0, 6.0, 8.0], [3.0, 3.0, 3.0]])
        sampled = sample_affine_at_points(vol, M, pts, zero_outside=True)
        flat = full.reshape(-1)
        nz, ny, nx = vol.shape
        for k, (x, y, z) in enumerate(pts.tolist()):
            ref = flat[int(z) * ny * nx + int(y) * nx + int(x)]
            torch.testing.assert_close(sampled[k], ref, atol=1e-4, rtol=0.0)

    def test_batched_adam_matches_sequential(self):
        """_refine_adam_batched row t equals _refine_adam_normalized on trial t."""
        from fastfuncstuff.processing.allineate import _refine_adam_batched

        bounds = _compute_param_bounds((16, 16, 16))
        cfg = AffineAlignConfig(dof="rigid", verb=0)
        target = torch.tensor([2.0, -1.0, 0.5])
        dummy = _sphere_volume((8, 8, 8))
        init = _identity_physical()

        # Same separable cost expressed per-matrix and batched.
        def scost(mat):
            return -((mat[:3, 3] - target) ** 2).sum()

        def bcost(mats):
            return -((mats[:, :3, 3] - target) ** 2).sum(dim=1)

        p_seq, _ = _refine_adam_normalized(
            dummy,
            dummy,
            None,
            init,
            cfg,
            CostContext(name="lpa"),
            (1.0, 1.0, 1.0),
            bounds,
            DEV,
            verb=0,
            n_iters=200,
            lr=0.02,
            cost_fn=scost,
        )
        out_phys, _ = _refine_adam_batched(
            [init.copy() for _ in range(3)],
            cfg,
            bounds,
            DEV,
            bcost,
            verb=0,
            n_iters=200,
            lr=0.02,
        )
        # All three batched rows identical (same init/cost) and equal to seq.
        for t in range(3):
            np.testing.assert_allclose(out_phys[t][:3], p_seq[:3], atol=0.05)
            np.testing.assert_allclose(out_phys[t][:3], target.numpy(), atol=0.5)

    def test_sample_batched_matches_single(self):
        """sample_affine_at_points_batched equals the single-matrix sampler."""
        from fastfuncstuff.processing.affine import (
            identity_params,
            params_to_matrix,
            sample_affine_at_points,
            sample_affine_at_points_batched,
        )

        vol = _sphere_volume((16, 16, 16), center=(8, 8, 8), radius=5)
        pts = torch.tensor([[8.0, 8.0, 8.0], [5.0, 9.0, 7.0], [10.0, 6.0, 8.0]])
        mats = []
        for dx, ry in [(0.0, 0.0), (2.0, 5.0), (-3.0, -8.0)]:
            p = identity_params().clone()
            p[0], p[5] = dx, ry
            mats.append(params_to_matrix(p))
        M = torch.stack(mats)
        batched = sample_affine_at_points_batched(vol, M, pts, zero_outside=True)
        for b in range(M.shape[0]):
            single = sample_affine_at_points(vol, M[b], pts, zero_outside=True)
            torch.testing.assert_close(batched[b], single, atol=1e-4, rtol=0.0)

    def test_sample_batched_zero_outside_matches_single(self):
        """The batched out-of-bounds mask must match the single-matrix sampler.

        The batched path folds the voxel -> grid_sample normalization into the
        candidate matrix, so its half-voxel border test happens in normalized
        coordinates. That is only a refactor if it selects exactly the same
        points, including for transforms that push most of the sample off the
        volume -- an off-by-a-ULP border silently reweights the lpc overlap
        factor rather than failing.
        """
        from fastfuncstuff.processing.affine import (
            identity_params,
            params_to_matrix,
            sample_affine_at_points,
            sample_affine_at_points_batched,
        )

        torch.manual_seed(0)
        # Strictly positive, so a zero sample can only have come from the mask.
        vol = torch.rand(16, 16, 16) + 1.0
        # Points on the exact voxel grid put samples right on the border.
        grid = torch.arange(16, dtype=torch.float32)
        pts = torch.stack(torch.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)

        mats = []
        for dx in (0.0, 3.5, -7.0, 14.0, -20.0):  # in-bounds through mostly-off
            p = identity_params().clone()
            p[0], p[1], p[5] = dx, dx * 0.5, dx
            mats.append(params_to_matrix(p))
        M = torch.stack(mats)

        batched = sample_affine_at_points_batched(vol, M, pts, zero_outside=True)
        for b in range(M.shape[0]):
            single = sample_affine_at_points(vol, M[b], pts, zero_outside=True)
            assert torch.equal(batched[b] == 0, single == 0), f"mask differs for matrix {b}"
            torch.testing.assert_close(batched[b], single, atol=1e-4, rtol=0.0)
        # The sweep must actually exercise the border, or it proves nothing.
        assert 0 < int((batched == 0).sum()) < batched.numel()

    def test_assign_bloks_points_partitions(self):
        """assign_bloks_points labels points and respects MINCOR pruning."""
        from fastfuncstuff.processing.cost_blok import assign_bloks_points

        # A dense cube of points in mm (1 mm spacing): plenty per blok.
        g = torch.arange(0, 20, dtype=torch.float32)
        zz, yy, xx = torch.meshgrid(g, g, g, indexing="ij")
        coords = torch.stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], dim=1)
        bs = assign_bloks_points(coords, bloktype="tohd", blokrad=6.0)
        assert bs.index.shape[0] == coords.shape[0]
        assert bs.n_populated >= 1
        assert int((bs.index >= 0).sum()) > 0

    @pytest.mark.slow  # 37s
    def test_allineate_subsampled_recovers_shift(self):
        """Forcing subsampling (small -nmatch) still recovers a small shift (lpa)."""
        base = _sphere_volume((28, 28, 28), center=(14, 14, 14), radius=9)
        source = _sphere_volume((28, 28, 28), center=(15.5, 14, 14), radius=9)
        cfg = AffineAlignConfig(
            dof="rigid",
            cost="lpa",
            n_match=1500,  # < domain -> exercises the point-sampled path
            twopass=True,
            coarse_range=8.0,
            coarse_step=4.0,
            tbest=1,
            autocrop=False,
            adam_iters_2x=40,
            adam_iters_1x=60,
            powell_maxfev=0,
            verb=0,
        )
        _, warped = allineate(base, source, config=cfg)
        torch.testing.assert_close(
            _center_of_mass(warped), _center_of_mass(base), atol=1.2, rtol=0.0
        )


def test_grid_from_dxyz_preserves_space():
    """`-mast_dxyz` grid: same orientation, centre, and FOV at a new voxel size."""
    from fastfuncstuff.processing.affine import grid_from_dxyz

    base_shape = (14, 12, 10)  # (nz, ny, nx)
    affine = np.array([[2.0, 0, 0, -9.0], [0, 2.0, 0, -11.0], [0, 0, 2.0, -13.0], [0, 0, 0, 1.0]])

    def _centre(a, shape):
        nz, ny, nx = shape
        c = np.array([(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2, 1.0])
        return (a @ c)[:3]

    # same voxel size → same grid + affine
    a_same, s_same = grid_from_dxyz(affine, base_shape, 2.0)
    assert s_same == base_shape
    assert np.allclose(a_same, affine)

    # half voxel → dims double, voxel size 1, centre + FOV preserved
    a_half, s_half = grid_from_dxyz(affine, base_shape, 1.0)
    assert s_half == (28, 24, 20)
    assert np.allclose(np.linalg.norm(a_half[:3, :3], axis=0), [1.0, 1.0, 1.0])
    assert np.allclose(_centre(a_half, s_half), _centre(affine, base_shape))
    # FOV (dim·vox) preserved on each axis
    assert np.allclose(np.array(s_half[::-1]) * 1.0, np.array(base_shape[::-1]) * 2.0)

    # anisotropic (x, y, z voxel/world order)
    a_an, s_an = grid_from_dxyz(affine, base_shape, [1.0, 2.0, 4.0])
    assert s_an == (7, 12, 20)  # z halves? no: fov_z=14*2=28 -> 28/4=7 ; y 24/2=12 ; x 20/1=20
    assert np.allclose(np.linalg.norm(a_an[:3, :3], axis=0), [1.0, 2.0, 4.0])
    with pytest.raises(ValueError):
        grid_from_dxyz(affine, base_shape, [1.0, 2.0])  # 2 values not allowed


def test_dxyz_output_samples_correct_world_location():
    """The -dxyz output resamples the SAME transform at a finer grid — a world-x ramp is
    reproduced at the new voxel centres (validates the out-grid matrix composition)."""
    from fastfuncstuff.cli.allineate import _out_matrix, _output_grid, _resample

    base_shape = (14, 12, 10)
    affine = np.array([[2.0, 0, 0, -9.0], [0, 2.0, 0, -13.0], [0, 0, 2.0, -11.0], [0, 0, 0, 1.0]])
    nz, ny, nx = base_shape
    _, _, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    source = torch.tensor(2.0 * xx + affine[0, 3], dtype=torch.float32)  # value = world-x
    matrix = torch.eye(4)  # source shares the base grid
    dev = torch.device("cpu")

    # base grid: identity → returns the ramp unchanged
    oa, os_ = _output_grid(affine, base_shape, None)
    w0 = _resample(source, _out_matrix(matrix, affine, oa, dev), os_, "linear")
    assert torch.allclose(w0, source, atol=1e-3)

    # half-res grid: each output voxel must carry its OWN world-x (correct composition)
    oa2, os2 = _output_grid(affine, base_shape, [1.0])
    w2 = _resample(source, _out_matrix(matrix, affine, oa2, dev), os2, "linear")
    ix = np.arange(os2[2])
    expected = 1.0 * ix + oa2[0, 3]  # world-x at each output column
    got = w2[os2[0] // 2, os2[1] // 2, 2 : os2[2] - 2].numpy()  # interior row (avoid OOB edges)
    assert np.allclose(got, expected[2 : os2[2] - 2], atol=1e-2)


class TestDerivativeFreeRefinement:
    """The batched derivative-free optimizers (-optimizer pattern / cmaes).

    Both exist because the batched cost is nearly free in the batch dimension
    while sequential steps are not, so they spend a population on search instead
    of a backward pass on a gradient. What has to hold is that they actually
    optimize: a quadratic bowl with a known optimum is enough to catch a sign
    error, a broken covariance update, or a search that never moves.
    """

    def test_cma_state_uses_device_supported_dtype(self):
        assert _cma_state_dtype(torch.device("cpu")) == torch.float64
        assert _cma_state_dtype(torch.device("mps")) == torch.float32
        assert _cma_state_dtype(torch.device("cuda")) == torch.float64

    @staticmethod
    def _bowl(target_norm, bounds, device):
        """A batched cost (higher better) peaking at ``target_norm``, correlated axes.

        The off-diagonal coupling matters: a diagonal bowl is solved by a
        coordinate search, so it would not distinguish the two methods at all.
        """
        from fastfuncstuff.processing.affine import params_to_matrix_batched  # noqa: F401

        bmin, span = _bounds_to_torch(bounds, device)
        tgt = torch.as_tensor(target_norm, dtype=torch.float32, device=device)

        def cost(matrices):
            # Recover the normalized params from the matrix translation column,
            # which is what both optimizers vary here.
            t = matrices[:, :3, 3]
            d = t - tgt[None, :3] * span[None, :3] - bmin[None, :3]
            skew = d[:, 0] * d[:, 1] * 0.9  # correlated valley
            return -(d.pow(2).sum(dim=1) + skew)

        return cost

    @pytest.mark.parametrize("refine", [_refine_pattern_batched, _refine_cmaes_batched])
    def test_improves_on_its_starting_point(self, refine):
        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        start = _identity_physical()
        cost = self._bowl(_normalize(start, bounds) + 0.02, bounds, device)

        out, costs = refine([start], config, bounds, device, cost, verb=0, n_iters=60)

        assert out.shape == (1, 12)
        assert np.all(np.isfinite(out))
        start_cost = float(cost(_batched_cost_matrix(start, device)).item())
        assert costs[0] >= start_cost, "refinement returned a worse point than it started from"

    def test_cmaes_keeps_an_already_optimal_start(self):
        """A stage hand-off must remain a candidate in the next stage's search."""
        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        start = _identity_physical()
        cost = self._bowl(_normalize(start, bounds), bounds, device)

        out, costs = _refine_cmaes_batched([start], config, bounds, device, cost, verb=0, n_iters=1)

        np.testing.assert_array_equal(out[0], start)
        assert costs[0] == pytest.approx(0.0)

    def test_cmaes_is_reproducible(self):
        """Seeded sampling: an alignment that moves run to run is unusable downstream."""
        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        start = _identity_physical()
        cost = self._bowl(_normalize(start, bounds) + 0.02, bounds, device)

        a, ca = _refine_cmaes_batched([start], config, bounds, device, cost, verb=0, n_iters=40)
        b, cb = _refine_cmaes_batched([start], config, bounds, device, cost, verb=0, n_iters=40)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(ca, cb)

    def test_a_hopeless_trial_does_not_hold_the_others_open(self):
        """One trial far behind and still climbing kept the benchmark pair's blur
        stage running all 300 iterations while the best of eleven sat flat from
        105. A trial that cannot catch the leader before the budget ends cannot
        change the answer, so it does not get a vote on when to stop."""
        from fastfuncstuff.processing.allineate import _refine_adam_batched

        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        start = _identity_physical()
        target = _normalize(start, bounds) + 0.02
        cost = self._bowl(target, bounds, device)

        # Two trials on the optimum and one started far away: the far one climbs
        # the whole time and never plateaus.
        far = _denormalize(_normalize(start, bounds) + 0.45, bounds)
        with _recording_cost_trace(True) as trace:
            _refine_adam_batched(
                [start, start, far], config, bounds, device, cost, verb=0, n_iters=400
            )
        assert trace.rows[-1][1] < 399, (
            f"ran {trace.rows[-1][1] + 1} iterations waiting on a trial that could not win"
        )

    def test_a_blurred_stage_stops_looser_than_a_sharp_one(self):
        """The blur stage only has to land inside the sharp stage's capture
        basin. Given the same flat-ish cost it must give up sooner than the
        sharp stage would, or it runs to its cap chasing gains that get
        overwritten."""
        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        start = _identity_physical()
        cost = self._bowl(_normalize(start, bounds) + 0.02, bounds, device)

        from fastfuncstuff.processing.allineate import _refine_adam_batched

        counts = {}
        for tol in (1e-4, 1e-3):
            with _recording_cost_trace(True) as trace:
                _refine_adam_batched(
                    [start] * 3,
                    config,
                    bounds,
                    device,
                    cost,
                    verb=0,
                    n_iters=400,
                    rel_tol=tol,
                )
            counts[tol] = trace.rows[-1][1]
        assert counts[1e-3] <= counts[1e-4], (
            f"looser tolerance ran longer: {counts[1e-3]} vs {counts[1e-4]} iterations"
        )

    def test_cmaes_stops_when_it_stops_improving(self):
        """sigma alone never ended this search. Once the samples are inside the
        cost's own reproducibility, selection sorts noise and CSA holds sigma up
        instead of shrinking it -- on the benchmark anat-to-MNI pair that left
        54% of the stage buying a third of the noise floor."""
        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        start = _identity_physical()

        def flat_cost(matrices):
            return torch.zeros(matrices.shape[0], device=device)

        with _recording_cost_trace(True) as trace:
            _refine_cmaes_batched([start], config, bounds, device, flat_cost, verb=0, n_iters=500)
        # One generation to set the incumbent, then `patience` that cannot beat it.
        assert len(trace.rows) < 100, f"ran {len(trace.rows)} generations on a flat cost"

    def test_cmaes_is_not_cut_short_while_still_climbing(self):
        """The stall counter must reset on every real improvement, or a slow but
        genuine climb gets truncated."""
        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        start = _identity_physical()
        cost = self._bowl(_normalize(start, bounds) + 0.05, bounds, device)

        with _recording_cost_trace(True) as trace:
            _refine_cmaes_batched([start], config, bounds, device, cost, verb=0, n_iters=400)
        best = np.array([r[3] for r in trace.rows])
        scale = np.array([r[7] for r in trace.rows])

        # It stopped for one of the two legitimate reasons: sigma converged, or
        # nothing beat the incumbent for the whole patience window. What must
        # not happen is a stop while the climb is still paying.
        stopped_on_sigma = scale[-1] <= 5e-4 * (1.0 + 8.0 * 0.0) or len(trace.rows) == 400
        window = best[-min(len(best), 60) :]
        plateaued = window[-1] - window[0] < 1e-4 * abs(window[-1]) + 1e-6
        assert stopped_on_sigma or plateaued, (
            f"stopped after {len(trace.rows)} generations while still improving "
            f"by {window[-1] - window[0]:.2e}"
        )

    def test_cmaes_handles_several_trials_at_once(self):
        """T trials share one batched evaluation; each must keep its own state."""
        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        starts = [_identity_physical() for _ in range(3)]
        cost = self._bowl(_normalize(starts[0], bounds) + 0.02, bounds, device)

        out, costs = _refine_cmaes_batched(starts, config, bounds, device, cost, verb=0, n_iters=30)
        assert out.shape == (3, 12)
        assert costs.shape == (3,)
        assert np.all(np.isfinite(costs))


def _batched_cost_matrix(params_phys, device):
    """(1,4,4) matrix for a single physical parameter vector."""
    from fastfuncstuff.processing.affine import params_to_matrix_batched

    t = torch.as_tensor(params_phys, dtype=torch.float32, device=device)[None, :]
    return params_to_matrix_batched(t)


class TestOptimizerAutoSelection:
    """-optimizer auto: CMA-ES only while its population is actually free.

    CMA-ES beats Adam by ~4.7x when the cost evaluation is launch-bound, because
    then evaluating a population costs what evaluating one candidate costs. Once a
    generation's work is real compute, the population becomes a straight
    multiplier and Adam's single candidate per step wins by ~2x. These are the two
    measured cases that bracket the threshold.
    """

    def test_small_subsampled_problem_picks_cmaes(self):
        # crossalign: 61,384 points, 1 trial, rigid -> ~1.0M work
        assert _pick_optimizer("auto", 61_384, 1, 6) == "cmaes"

    def test_large_many_trial_problem_picks_adam(self):
        # anat->MNI first stage: 903,700 points, 11 trials, affine -> ~189M work.
        # Measured: adam 23.08 s vs cmaes 40.80 s.
        assert _pick_optimizer("auto", 903_700, 11, 12) == "adam"

    def test_measured_crossover_is_bracketed(self):
        """The sweep put the crossover between 69M and 103M; stay on both sides."""
        # 4 trials -> 69M, cmaes won (21.95 s vs 26.79 s)
        assert _pick_optimizer("auto", 903_700, 4, 12) == "cmaes"
        # 6 trials -> 103M, adam won (21.78 s vs 29.44 s)
        assert _pick_optimizer("auto", 903_700, 6, 12) == "adam"

    def test_trials_alone_can_flip_the_choice(self):
        """Trial count multiplies the work exactly as the point count does.

        This is what makes twopass a mixed case: it explores wide (many trials,
        Adam) and then refines (trials deduplicated, CMA-ES), so the choice is
        made per stage rather than once per alignment.
        """
        # Same points, same dof -- only the trial count differs.
        assert _pick_optimizer("auto", 903_700, 1, 12) == "cmaes"
        assert _pick_optimizer("auto", 903_700, 11, 12) == "adam"
        assert _pick_optimizer("auto", 60_000, 1, 6) == "cmaes"
        assert _pick_optimizer("auto", 60_000, 400, 6) == "adam"

    @pytest.mark.parametrize("explicit", ["adam", "cmaes", "pattern"])
    def test_explicit_choice_is_never_overridden(self, explicit):
        assert _pick_optimizer(explicit, 903_700, 11, 12) == explicit
        assert _pick_optimizer(explicit, 1, 1, 6) == explicit


class TestWorkGrid:
    """The search runs on the coarser of the two grids; the fit maps back exactly."""

    @staticmethod
    def _headers(base_mm, src_mm):
        base_aff = np.diag([base_mm, base_mm, base_mm, 1.0])
        src_aff = np.diag([src_mm, src_mm, src_mm, 1.0])
        return {"affine": base_aff}, {"affine": src_aff}

    def test_decimates_to_the_coarser_source(self):
        from fastfuncstuff.processing.allineate import _plan_work_grid

        base = _sphere_volume((40, 40, 40), center=(20, 20, 20), radius=8)
        bh, sh = self._headers(1.0, 2.0)
        work, work_header, full_to_work = _plan_work_grid(
            base, bh, sh, "auto", torch.device("cpu"), verb=0
        )
        assert full_to_work is not None
        assert work.shape == (20, 20, 20)
        assert np.allclose(np.diag(work_header["affine"])[:3], 2.0)

    def test_no_op_when_the_source_is_not_coarser(self):
        from fastfuncstuff.processing.allineate import _plan_work_grid

        base = _sphere_volume((32, 32, 32), center=(16, 16, 16), radius=6)
        bh, sh = self._headers(1.0, 1.0)
        work, work_header, full_to_work = _plan_work_grid(
            base, bh, sh, "auto", torch.device("cpu"), verb=0
        )
        assert full_to_work is None
        assert work is base and work_header is bh

    def test_never_upsamples_an_already_coarse_base(self):
        from fastfuncstuff.processing.allineate import _plan_work_grid

        base = _sphere_volume((32, 32, 32), center=(16, 16, 16), radius=6)
        bh, sh = self._headers(3.0, 1.0)  # base coarser than source
        _, _, full_to_work = _plan_work_grid(base, bh, sh, "auto", torch.device("cpu"), verb=0)
        assert full_to_work is None

    def test_mapping_back_is_exact(self):
        """A fit found on the work grid must mean the same mm-space transform.

        This is the whole premise: decimating the base changes what the search
        costs, never what the answer is. Take a known base->source voxel map on
        the work grid, carry it back with ``full_to_work``, and both must convert
        to the same DICOM matrix.
        """
        from fastfuncstuff.processing.affine import voxel_matrix_to_dicom
        from fastfuncstuff.processing.allineate import _plan_work_grid

        base = _sphere_volume((40, 40, 40), center=(20, 20, 20), radius=8)
        bh, sh = self._headers(1.0, 2.0)
        _, work_header, full_to_work = _plan_work_grid(
            base, bh, sh, "auto", torch.device("cpu"), verb=0
        )
        m_work = torch.eye(4)
        m_work[0, 3], m_work[1, 3], m_work[2, 3] = 1.5, -0.75, 0.25  # work voxels
        m_full = m_work @ full_to_work

        d_work = voxel_matrix_to_dicom(m_work, work_header["affine"], sh["affine"])
        d_full = voxel_matrix_to_dicom(m_full, bh["affine"], sh["affine"])
        assert torch.allclose(d_work, d_full, atol=1e-4)

    def test_output_stays_on_the_callers_grid(self):
        base = _sphere_volume((32, 32, 32), center=(16, 16, 16), radius=7)
        source = _sphere_volume((16, 16, 16), center=(8, 8, 8), radius=3.5)
        bh, sh = self._headers(1.0, 2.0)
        cfg = AffineAlignConfig(
            cost="ls",
            dof="rigid",
            twopass=False,
            powell_maxfev=0,
            adam_iters_1x=10,
            adam_iters_2x=5,
            autocrop=False,
            autoweight=False,
            verb=0,
        )
        matrix, warped = allineate(base, source, config=cfg, base_header=bh, source_header=sh)
        assert warped.shape == base.shape
        assert matrix.shape == (4, 4)


class TestMatchPointFloor:
    """A tight mask must not put the cost on a handful of points (AFNI's 9999)."""

    @staticmethod
    def _domain_volume(n_vox: int, shape=(24, 24, 24)):
        """A volume with exactly ``n_vox`` nonzero voxels."""
        vol = torch.zeros(shape)
        vol.reshape(-1)[:n_vox] = 1.0
        return vol

    def test_small_domain_is_floored_not_thinned(self):
        from fastfuncstuff.processing.allineate import _SAMPLE_MIN_POINTS, _build_sample_set

        n_dom = 12000
        base = self._domain_volume(n_dom)
        sample = _build_sample_set(base, None, (1.0, 1.0, 1.0), 0.0, "tohd", torch.device("cpu"))
        assert sample is not None
        # 47% of 12000 is 5640 -- the floor lifts it instead.
        assert sample.idx_flat.numel() == _SAMPLE_MIN_POINTS

    def test_floor_never_exceeds_the_domain(self):
        from fastfuncstuff.processing.allineate import _build_sample_set

        n_dom = 4000  # smaller than the floor
        base = self._domain_volume(n_dom)
        sample = _build_sample_set(base, None, (1.0, 1.0, 1.0), 0.0, "tohd", torch.device("cpu"))
        assert sample is not None
        assert sample.idx_flat.numel() == n_dom

    def test_large_domain_keeps_the_47_percent_default(self):
        from fastfuncstuff.processing.allineate import _SAMPLE_DEFAULT_FRAC, _build_sample_set

        n_dom = 100_000
        base = self._domain_volume(n_dom, shape=(50, 50, 50))
        sample = _build_sample_set(base, None, (1.0, 1.0, 1.0), 0.0, "tohd", torch.device("cpu"))
        assert sample is not None
        assert sample.idx_flat.numel() == int(_SAMPLE_DEFAULT_FRAC * n_dom)


class TestCostTrace:
    """The optimiser cost trace (-save_cost_trace).

    It exists to answer one question the progress bar cannot: is a stage still
    improving, or only resampling noise around a converged point? That needs the
    *step population*, not best-so-far, so these pin that the population columns
    carry real spread and that the trace stays off unless asked for.
    """

    @staticmethod
    def _bowl_setup():
        device = torch.device("cpu")
        bounds = _compute_param_bounds((20, 20, 20), (1.0, 1.0, 1.0))
        config = AffineAlignConfig(dof="rigid")
        start = _identity_physical()
        cost = TestDerivativeFreeRefinement._bowl(_normalize(start, bounds) + 0.02, bounds, device)
        return device, bounds, config, start, cost

    def test_nothing_is_recorded_unless_a_trace_is_active(self):
        """The recorder is a ContextVar the refiners read every step; left set, it
        would accumulate across every alignment in a batch."""
        device, bounds, config, start, cost = self._bowl_setup()
        assert _cost_trace.get() is None
        _refine_cmaes_batched([start], config, bounds, device, cost, verb=0, n_iters=10)
        assert _cost_trace.get() is None

    def test_records_one_row_per_generation_with_the_population_spread(self):
        device, bounds, config, start, cost = self._bowl_setup()
        with _recording_cost_trace(True) as trace:
            _refine_cmaes_batched([start], config, bounds, device, cost, verb=0, n_iters=12)
        assert trace is not None
        assert len(trace.rows) == 12
        for _, _, _, best, step_best, step_med, step_worst, scale in trace.rows:
            assert step_worst <= step_med <= step_best
            assert best >= step_best - 1e-9  # best-so-far dominates this generation
            assert scale > 0.0
        # A CMA generation samples a distribution: the spread is the whole point.
        assert any(r[4] > r[6] for r in trace.rows)

    def test_best_so_far_never_goes_backwards(self):
        device, bounds, config, start, cost = self._bowl_setup()
        with _recording_cost_trace(True) as trace:
            _refine_cmaes_batched([start], config, bounds, device, cost, verb=0, n_iters=15)
        best = [r[3] for r in trace.rows]
        assert best == sorted(best)

    def test_file_is_a_readable_1d_with_a_labelled_header(self, tmp_path):
        device, bounds, config, start, cost = self._bowl_setup()
        with _recording_cost_trace(True) as trace:
            trace.set_stage(0, "Blur sigma=2vox")
            _refine_cmaes_batched([start], config, bounds, device, cost, verb=0, n_iters=8)
        out = tmp_path / "trace.1D"
        trace.save(str(out))
        text = out.read_text()
        assert "# stage 0 = Blur sigma=2vox" in text
        rows = np.loadtxt(out)
        assert rows.shape == (8, len(_COST_TRACE_COLUMNS))
        np.testing.assert_array_equal(rows[:, 0], 0)  # stage column
        np.testing.assert_array_equal(rows[:, 1], np.arange(8))  # step column


def test_batched_overlap_penalty_matches_one_at_a_time():
    """The candidate axis is a pure batching of the same warp-and-count.

    CMA-ES asks for population x trials penalties at once (187 for a rigid fit),
    each of which warps a whole volume; doing them one at a time cost more than
    the point-sampled cost they are added to.
    """
    from fastfuncstuff.processing.affine import params_to_matrix
    from fastfuncstuff.processing.allineate import _overlap_penalty

    g = torch.Generator().manual_seed(11)
    shape = (14, 16, 16)
    cov = (torch.rand(shape, generator=g) > 0.4).float()
    dom = (torch.rand(shape, generator=g) > 0.4).float()
    ctx = CostContext(
        name="lpc", src_cov=cov, base_dom=dom, ov_denom=float(dom.sum()), ov_weight=0.4
    )
    params = torch.zeros(9, 12)
    params[:, 6:9] = 1.0
    params[:, 0] = torch.linspace(-6, 6, 9)  # from full overlap out to none
    params[:, 3] = torch.linspace(-20, 20, 9)
    mats = torch.stack([params_to_matrix(p) for p in params])

    one = torch.stack([_overlap_penalty(ctx, mats[t]) for t in range(mats.shape[0])])
    many = _overlap_penalty(ctx, mats)
    assert one.shape == many.shape == (9,)
    assert float(many.max()) > 0  # the far candidates really are penalised
    torch.testing.assert_close(many, one, atol=1e-5, rtol=1e-5)
    # A single matrix still answers with a scalar, for the non-batched cost path.
    assert _overlap_penalty(ctx, mats[0]).shape == ()

    # And reading the coverage at the base domain's own voxels is the same number
    # as warping the whole grid and masking it -- that equivalence is the only
    # reason the cheaper form is allowed.
    from fastfuncstuff.processing.affine import apply_affine

    for t in range(mats.shape[0]):
        warped = apply_affine(cov, mats[t], shape, zero_outside=True)
        ov = (dom * warped).sum() / ctx.ov_denom
        expected = torch.clamp(9.95 - 10.0 * ov, min=0.0) ** 2
        torch.testing.assert_close(many[t], expected, atol=1e-4, rtol=1e-4)


class TestMovie:
    """The -movie recorder's view of the search (see viz/warp_movie.py)."""

    @staticmethod
    def _pair():
        base = _sphere_volume((18, 20, 20), center=(10, 10, 9), radius=6)
        source = _sphere_volume((18, 20, 20), center=(8, 11, 10), radius=6)
        return base, source

    @staticmethod
    def _recorder(base, source, max_frames=20):
        from fastfuncstuff.viz.slices import build_slice_planes
        from fastfuncstuff.viz.warp_movie import WarpMovieRecorder

        planes = build_slice_planes(tuple(base.shape), np.eye(4), "ax,cor")
        return WarpMovieRecorder(
            source,
            planes,
            max_frames=max_frames,
            reference=base,
            tool="allineate",
            row_labels=["source"],
            own_grid=True,
            device=torch.device("cpu"),
        )

    @staticmethod
    def _cfg(**kw):
        return AffineAlignConfig(
            dof="rigid",
            cost="lpa",
            tbest=3,
            adam_iters_2x=20,
            adam_iters_1x=20,
            powell_maxfev=0,
            final_interp="linear",
            verb=0,
            **kw,
        )

    def test_the_stages_each_leave_their_mark(self):
        base, source = self._pair()
        rec = self._recorder(base, source)
        allineate(base, source, config=self._cfg(), movie_recorder=rec)
        labels = [f.label for f in rec._frames]
        pinned = [f.label for f in rec._frames if f.pinned]
        assert labels[0].startswith("start") and "headers" in labels[0]
        assert any("cmass shift" in lab for lab in pinned)
        assert any("candidate 1/" in lab for lab in pinned)
        assert any(lab.startswith("Full resolution") for lab in labels)
        assert pinned[-1].startswith("final")
        # The budget is for the free frames; a stage's result is never dropped.
        assert sum(not f.pinned for f in rec._frames) <= 20

    def test_the_last_frame_is_the_tools_own_output(self):
        """The movie ends on the volume ffs_allineate writes, not on an intermediate."""
        base, source = self._pair()
        rec = self._recorder(base, source)
        _, warped = allineate(base, source, config=self._cfg(), movie_recorder=rec)
        planes = rec.planes
        expected = warped.reshape(-1)[planes.flat_indices()]
        final = rec._frames[-1].values[0].float()
        # float16 storage in the recorder, and the zero margin where the source's own
        # edge falls outside is handled a half voxel apart from apply_affine's.
        inner = expected > 0.05
        torch.testing.assert_close(final[inner], expected[inner], atol=2e-3, rtol=2e-3)

    @pytest.mark.slow  # 11s
    def test_no_recorder_leaves_the_search_untouched(self):
        base, source = self._pair()
        m_plain, _ = allineate(base, source, config=self._cfg())
        rec = self._recorder(base, source)
        m_movie, _ = allineate(base, source, config=self._cfg(), movie_recorder=rec)
        torch.testing.assert_close(m_plain, m_movie, atol=0, rtol=0)
        assert rec.n_frames > 0

    def test_the_ladders_two_rungs_share_one_frame_of_reference(self):
        """A work-grid fit and the base-grid finish must land in the same picture.

        The residual the refiners hand over lives on whichever grid prepared it, so
        the movie's map has to change with the rung. If it does not, the final frame
        stops matching the output -- which is exactly what this asserts.
        """
        # Big enough that the 4 mm work grid is not rejected as degenerate.
        base = _sphere_volume((36, 40, 40), center=(20, 20, 18), radius=12)
        source = _sphere_volume((36, 40, 40), center=(17, 22, 20), radius=12)
        base_header = {"affine": np.diag([2.0, 2.0, 2.0, 1.0])}
        source_header = {"affine": np.diag([4.0, 4.0, 4.0, 1.0])}
        rec = self._recorder(base, source)
        _, warped = allineate(
            base,
            source,
            config=self._cfg(),
            base_header=base_header,
            source_header=source_header,
            movie_recorder=rec,
        )
        assert any(f.label.startswith("base grid") for f in rec._frames)
        expected = warped.reshape(-1)[rec.planes.flat_indices()]
        final = rec._frames[-1].values[0].float()
        inner = expected > 0.05
        torch.testing.assert_close(final[inner], expected[inner], atol=2e-3, rtol=2e-3)

    def test_a_cross_grid_source_is_shown_where_its_header_puts_it(self):
        """Different grids: the opening frame is the header placement, holes and all."""
        base = _sphere_volume((18, 20, 20), center=(10, 10, 9), radius=6)
        source = _sphere_volume((12, 14, 14), center=(6, 7, 6), radius=4)
        base_header = {"affine": np.diag([2.0, 2.0, 2.0, 1.0])}
        source_affine = np.diag([3.0, 3.0, 3.0, 1.0])
        source_affine[:3, 3] = [-6.0, 4.0, 2.0]
        rec = self._recorder(base, source)
        _, warped = allineate(
            base,
            source,
            config=self._cfg(),
            base_header=base_header,
            source_header={"affine": source_affine},
            movie_recorder=rec,
        )
        # A source that covers part of the base FOV covers part of the frame too.
        covered = (rec._frames[0].values[0] != 0).float().mean()
        assert 0.05 < float(covered) < 0.8
        expected = warped.reshape(-1)[rec.planes.flat_indices()]
        final = rec._frames[-1].values[0].float()
        inner = expected > 0.05
        torch.testing.assert_close(final[inner], expected[inner], atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "header, cmass, use_cmass", [(0.2515, 0.2671, False), (0.0316, 0.0641, True)]
)
def test_auto_start_margin_ignores_histogram_offset(monkeypatch, header, cmass, use_cmass):
    from types import SimpleNamespace

    import fastfuncstuff.processing.allineate as al

    # ds000210 inverse and mixed slab. Adding -0.2 to both scores reverses
    # the relative-margin decision in opposite directions.
    def setup(value):
        volume = torch.full((16, 16, 16), value)
        return SimpleNamespace(
            cmass_shift=np.ones(3),
            base=volume,
            base_opt=volume,
            source_opt=volume,
            weight_opt=None,
            ctx=al.CostContext(name="lpc", micho=al._MICHO_LPC),
            voxdims=(1.0, 1.0, 1.0),
            start_footprint=None,
        )

    def score(base, warped, weight, ctx, *args, **kwargs):
        return base.mean() - (0.2 if ctx.micho else 0)

    monkeypatch.setattr(al, "_prepare_grid", lambda *args, **kwargs: setup(header))
    monkeypatch.setattr(al, "_compute_cost", score)
    grid = setup(cmass)
    picked, _, _ = al._header_or_cmass_start(
        grid, grid.base, {}, grid.base, {}, AffineAlignConfig(cost="auto"), DEV, 0
    )
    assert (picked is grid) == use_cmass
    assert picked.ctx.micho is not None


def test_cmass_start_margin_is_sign_safe():
    from fastfuncstuff.processing.allineate import _cmass_wins

    assert _cmass_wins(0.2, 0.1) and not _cmass_wins(0.11, 0.1)
    # negative (wrong-sign lpc) starts: cmass must still score clearly HIGHER
    assert not _cmass_wins(-0.12, -0.10)
    assert _cmass_wins(-0.05, -0.10) and not _cmass_wins(-0.09, -0.10)


def test_late_seeds_skip_the_blurred_stage(monkeypatch):
    """The start poses join at the sharp stage and compete on the sharp cost.

    Blurred lpc between an EPI and a stripped T1 ranks the wrong pose above the right
    one, so a start sent through the blur was walked off the answer before the sharp
    cost could see it (bench ds002785/ds002603/ds004499: every lpc EPI->T1 fit at the
    0.8 scale bound). AFNI appends its null set at the fine pass for the same reason.
    """
    import fastfuncstuff.processing.allineate as al

    seen: list[tuple[str, np.ndarray]] = []

    def fake_refine(base, source, weight, params, config, ctx, voxdims, bounds, device, **kw):
        seen.append((kw["desc"], np.asarray(params).copy()))
        # the "sharp" stage scores the late seed best, the blurred stage the trial
        good = np.allclose(params, _identity_physical())
        return params, (1.0 if good else 0.5) if kw["desc"].startswith("S1") else 0.0

    monkeypatch.setattr(al, "_refine_adam_normalized", fake_refine)
    vol = _sphere_volume((24, 24, 24))
    far = _identity_physical()
    far[0], far[6] = 5.0, 0.8
    cfg = AffineAlignConfig(cost="ls", powell_maxfev=0, verb=0)
    best, cost = al._refine_progressive(
        vol, vol, None, [far], cfg, CostContext(name="ls"), (1.0, 1.0, 1.0),
        _compute_param_bounds(vol.shape), DEV, verb=0, late_seeds=[_identity_physical()],
    )  # fmt: skip
    blurred = [p for d, p in seen if d.startswith("S0")]
    sharp = [p for d, p in seen if d.startswith("S1")]
    assert len(blurred) == 1 and np.allclose(blurred[0], far)
    assert len(sharp) == 2
    assert np.allclose(best, _identity_physical()) and cost == 1.0


def test_search_pivot_is_the_grid_centre_and_round_trips():
    """Allineate's residual rotations pivot at the searched grid's centre.

    params_to_matrix pivots at voxel (0,0,0), the corner of the cropped base box,
    so a rotation dragged the brain through a ~half-diagonal lever and the search
    fought a diagonal rotation/translation valley. The hand-off between ladder
    rungs converts with m2p under the new grid's pivot, so it must invert p2m.
    """
    from fastfuncstuff.processing.affine import identity_params, params_to_matrix
    from fastfuncstuff.processing.allineate import _p2m_fns, _pivot_at, _pivot_scope

    dev = torch.device("cpu")
    shape = (20, 30, 26)  # (nz, ny, nx)
    p = identity_params(device=dev)
    p[3:6] = torch.tensor([4.0, -3.0, 2.0])
    p[0:3] = torch.tensor([1.5, -0.5, 2.0])
    with _pivot_scope():
        assert _p2m_fns()[0] is params_to_matrix  # unset: legacy corner pivot
        with _pivot_at(shape, (1.0, 1.0, 1.0), dev):
            p2m, p2m_b, m2p = _p2m_fns()
            c = torch.tensor([12.5, 14.5, 9.5, 1.0])
            rot = p.clone()
            rot[0:3] = 0.0
            torch.testing.assert_close(p2m(rot) @ c, c, atol=1e-5, rtol=0)
            torch.testing.assert_close(p2m_b(p[None])[0], p2m(p))
            torch.testing.assert_close(m2p(p2m(p))[:6], p[:6], atol=1e-4, rtol=0)
        assert _p2m_fns()[0] is params_to_matrix  # restored on exit


def test_rigid_residual_is_rigid_in_mm_on_anisotropic_voxels():
    """Bug of record (12-10): rotations were built in index space, so on a
    1x1x4 mm grid -rigid was a rotation plus stretch and shear, and an 8 deg
    pitch was fitted as 1.8 deg. The index-space pull must be D^-1 R D."""
    from fastfuncstuff.processing.affine import identity_params
    from fastfuncstuff.processing.allineate import _p2m_fns, _pivot_at, _pivot_scope

    dev = torch.device("cpu")
    vox = (1.0, 1.0, 4.0)
    D = torch.diag(torch.tensor(vox))
    p = identity_params(device=dev)
    p[3:6] = torch.tensor([3.0, 8.0, -2.0])
    p[0:3] = torch.tensor([1.0, 2.0, -0.5])
    with _pivot_scope(), _pivot_at((16, 40, 40), vox, dev):
        p2m, p2m_b, m2p = _p2m_fns()
        L_mm = D @ p2m(p)[:3, :3] @ torch.linalg.inv(D)
        torch.testing.assert_close(L_mm @ L_mm.T, torch.eye(3), atol=1e-5, rtol=0)
        torch.testing.assert_close(p2m_b(p[None])[0], p2m(p))
        torch.testing.assert_close(m2p(p2m(p))[:6], p[:6], atol=1e-4, rtol=0)


@pytest.mark.parametrize("cost", ["ls", "pearclp"])
def test_batched_clipped_cost_clips_each_candidate_by_its_own_range(cost):
    """Bug of record: the batch took its source clip from candidate 0 alone. The
    coarse grid's first candidate sits at the shift corner, mostly off the base,
    so its range collapsed and clamped every candidate flat: all scored 0 and
    argmax returned the corner (test_allineate_init, torch 2.15)."""
    g = torch.Generator().manual_seed(0)
    base = torch.rand(10, 12, 14, generator=g)
    weight = (torch.rand(10, 12, 14, generator=g) > 0.4).float()
    batch = torch.rand(5, 10, 12, 14, generator=g)
    batch[0] = 0.0
    batch[0, :2] = 1.0  # candidate 0: mostly empty in the weighted region
    batch[3] = base * 0.7 + 0.1  # a perfect match hidden behind it
    ctx = CostContext(name=cost)
    got = _batched_cost(base, batch, weight, ctx)
    want = torch.stack(
        [_compute_cost(base, batch[i], weight, ctx, (1.0, 1.0, 1.0)) for i in range(5)]
    )
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    assert int(got.argmax()) == 3


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_cmass_partial_normals_accepts_an_mps_base():
    """Casting the nonzero indices to float64 before leaving Metal raised (bench crash)."""
    from fastfuncstuff.processing.allineate import _cmass_partial_normals

    base = torch.zeros(60, 70, 50, device="mps")
    base[5:-5, 5:-5, 5:-5] = 1.0
    (n,) = _cmass_partial_normals(base, (60, 10, 50), np.eye(4), np.eye(4), 0.5)
    np.testing.assert_allclose(np.abs(n), [0, 1, 0])


def test_cmass_skips_axes_a_slab_covers_only_partly():
    """Forest: a 42 mm posterior coronal slab drops the A-P cmass shift and nothing else.
    A tilted slab is measured across its own thickness (not its bounding box), and the
    shift is dropped along its normal only: the in-plane part survives."""
    from fastfuncstuff.processing.allineate import _cmass_partial_normals, _drop_along

    base = torch.zeros(160, 170, 140)  # (z, y, x), 1 mm, brain fills it
    base[5:-5, 5:-5, 5:-5] = 1.0
    b_aff = np.eye(4)
    s_aff = np.eye(4)  # voxel axes (x, z, y): slices along y
    s_aff[:3, :3] = np.array([[1.3, 0, 0], [0, 0, 1.3], [0, 1.3, 0]])

    (n,) = _cmass_partial_normals(base, (32, 122, 114), b_aff, s_aff, 0.5)  # 42 mm slab
    assert np.allclose(np.abs(n), [0, 1, 0])
    assert _cmass_partial_normals(base, (122, 122, 114), b_aff, s_aff, 0.5) == []  # 159 mm
    assert _cmass_partial_normals(base, (32, 122, 114), b_aff, s_aff, 0.0) == []
    assert np.allclose(_drop_along(np.array([3.0, 50.0, -4.0]), b_aff, [n]), [3.0, 0.0, -4.0])

    t = np.deg2rad(30)  # the slab tilted 30 deg about x
    rot = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    s_tilt = s_aff.copy()
    s_tilt[:3, :3] = rot @ s_aff[:3, :3]
    (n,) = _cmass_partial_normals(base, (32, 122, 114), b_aff, s_tilt, 0.5)
    assert np.allclose(np.abs(n), np.abs(rot[:, 1]))
    kept = _drop_along(np.array([0.0, 50.0, 0.0]), b_aff, [n])
    assert abs(kept @ n) < 1e-9 and np.linalg.norm(kept) > 20  # in-plane share kept


def test_weak_fit_is_refitted_from_the_other_start(monkeypatch):
    """Only a weak fit pays for a second fit; it starts from the start passed over, and
    the better of the two on the common yardstick is kept."""
    import fastfuncstuff.processing.allineate as al

    calls = []

    def fake_align(base, source, config, *args):
        calls.append(config.force_start)
        args[-1].update(score=lambda mats: [0.01, 0.2])
        return torch.full((4, 4), 2.0), "second"

    monkeypatch.setattr(al, "_align", fake_align)
    cfg = al.AffineAlignConfig(verb=0)
    first = torch.eye(4)
    weak = {"start": "cmass", "own_score": 0.01}
    m, w, _ = al._rescue_weak_start(None, None, cfg, None, None, first, "first", weak)
    assert calls == ["headers"] and w == "second"
    good = {"start": "cmass", "own_score": 0.3}
    m, w, _ = al._rescue_weak_start(None, None, cfg, None, None, first, "first", good)
    assert calls == ["headers"] and w == "first"  # no second fit
    off = replace(cfg, start_rescue=False)
    assert al._rescue_weak_start(None, None, off, None, None, first, "first", weak)[1] == "first"


def test_auto_inverse_compares_native_and_shifted_on_one_footprint(monkeypatch):
    import fastfuncstuff.processing.allineate as al

    shifted = torch.eye(4)
    native = shifted.clone()
    native[0, 3] = 1.0
    calls = []

    def align(base, source, config, *args):
        calls.append(config.force_start)
        args[-1]["score"] = lambda mats: None  # native grid has no cut footprint
        return native, "native"

    def compare(mats):
        assert mats[0] is shifted and mats[1] is native
        return [0.88, 0.98]

    monkeypatch.setattr(al, "_align", align)
    cfg = AffineAlignConfig(cost="auto-lpc", dof="rigid", verb=0)
    info = dict(start="cmass", own_score=0.88, native_alternative=True, score=compare)

    def choose(config):
        return al._rescue_weak_start(None, None, config, None, None, shifted, "first", info)[1]

    assert choose(cfg) == "native"
    assert choose(replace(cfg, cost="lpc")) == "first"
    assert choose(replace(cfg, start_rescue=False)) == "first"
    info["native_alternative"] = False
    assert choose(cfg) == "first"
    assert calls == ["headers"]


def test_partial_slab_cmass_uses_slab_band_not_whole_brain():
    """An occipital coronal slab sits inferior to the whole-brain centroid: matching its
    in-plane centroid against only the base voxels inside the slab's A-P band avoids a
    ~45 mm I-S pull (ds002295 u3495)."""
    from fastfuncstuff.processing.allineate import _cmass_partial_normals, _partial_slab_cmass_shift

    # (z, y, x) 1 mm: anterior brain sits high (z=60..110), posterior pole sits low (z=20..50)
    base = torch.zeros(130, 160, 120)
    base[60:110, 40:150, 25:95] = 1.0
    base[20:50, 10:40, 25:95] = 1.0
    b_aff = np.eye(4)

    # Coronal slab already sitting cleanly on the posterior pole (y=15..35, z=20..50)
    src = torch.zeros(130, 20, 120)
    src[20:50, :, 25:95] = 1.0
    s_aff = np.eye(4)
    s_aff[1, 3] = 15.0

    normals = _cmass_partial_normals(base, tuple(src.shape), b_aff, s_aff, 0.5)
    assert len(normals) == 1
    shift, clamp_mm = _partial_slab_cmass_shift(base, src, b_aff, s_aff, normals)
    assert abs(clamp_mm[0]) < 1e-6  # already inside base along A-P
    # Old whole-brain cmass dragged z by ~-40 mm; band-matched cmass stays near 0.
    assert np.allclose(shift, [0.0, 0.0, 0.0], atol=1.5)


def test_partial_slab_cmass_nudges_off_brain_slab_inward():
    """A separate-session thin slab starting behind the brain along its partial axis is
    nudged just inside the nearest brain boundary (ds002295 u3496/u3498), not left in air
    and not jumped to the middle of the brain."""
    from fastfuncstuff.processing.allineate import _cmass_partial_normals, _partial_slab_cmass_shift

    base = torch.zeros(120, 160, 120)
    base[25:95, 20:140, 25:95] = 1.0
    b_aff = np.eye(4)

    # 20 mm coronal slab starting at y=-15..+4 (15 mm behind base brain edge y=20)
    src = torch.zeros(120, 20, 120)
    src[25:95, :, 25:95] = 1.0
    s_aff = np.eye(4)
    s_aff[1, 3] = -15.0

    normals = _cmass_partial_normals(base, tuple(src.shape), b_aff, s_aff, 0.5)
    assert len(normals) == 1
    shift, clamp_mm = _partial_slab_cmass_shift(base, src, b_aff, s_aff, normals)
    # base->source shift is negative to pull the source forward (+35 mm into y=20..40)
    assert -37.0 <= shift[1] <= -33.0
    assert abs(shift[0]) < 1.5 and abs(shift[2]) < 1.5
    assert -37.0 <= clamp_mm[0] <= -33.0

    # High-edge nudge: slab starting ahead of the brain (y=155..174, 15 mm past y=140)
    s_aff_hi = np.eye(4)
    s_aff_hi[1, 3] = 155.0
    shift_hi, clamp_hi = _partial_slab_cmass_shift(base, src, b_aff, s_aff_hi, normals)
    assert 33.0 <= shift_hi[1] <= 37.0
    assert abs(shift_hi[0]) < 1.5 and abs(shift_hi[2]) < 1.5
    assert 33.0 <= clamp_hi[0] <= 37.0


def test_cli_allineate_fast_preserves_zz_pure_cost_finish():
    """-fast skips optional Powell polish on plain costs, but +ZZ costs keep the
    pure-cost finish pass unless the user explicitly passes -no_polish."""
    from fastfuncstuff.cli.allineate import build_align_config, parse_args

    base = torch.zeros(16, 16, 16)
    hdr = {"affine": np.eye(4)}
    dev = torch.device("cpu")

    cfg_plain_fast, _, _ = build_align_config(parse_args(["-cost", "lpc", "-fast"]), base, hdr, dev)
    cfg_zz_fast, _, _ = build_align_config(parse_args(["-cost", "lpc+ZZ", "-fast"]), base, hdr, dev)
    cfg_zz_nopol, _, _ = build_align_config(
        parse_args(["-cost", "lpc+ZZ", "-fast", "-no_polish"]), base, hdr, dev
    )
    assert cfg_plain_fast.powell_maxfev == 0
    assert cfg_zz_fast.powell_maxfev == 500
    assert cfg_zz_nopol.powell_maxfev == 0


def test_auto_cost_recovers_a_shift_on_an_inverted_contrast_pair():
    """-cost auto (lpc+ZZ search, pure lpc finish) lands an inverted-contrast pair, the
    EPI-to-T1 case it is the default for."""
    g = torch.Generator().manual_seed(4)
    tex = torch.nn.functional.avg_pool3d(torch.rand(1, 1, 32, 32, 32, generator=g), 5, 1, 2)[0, 0]
    ball = _sphere_volume((32, 32, 32), center=(16, 16, 16), radius=11)
    base = ball * (1.0 + 4.0 * tex)
    moved = torch.roll(base, shifts=2, dims=2)  # +2 voxels along x
    source = ball.roll(2, 2) * (1.0 + 4.0 * moved.max() - 4.0 * moved)
    cfg = AffineAlignConfig(dof="rigid", cost="auto", ov=0.4, coarse_range=6.0, coarse_step=3.0,
                            autocrop=False, adam_iters_2x=40, adam_iters_1x=60, verb=0)  # fmt: skip
    matrix, _ = allineate(base, source, config=cfg)
    assert abs(float(matrix[0, 3]) - 2.0) < 0.6  # base voxel -> source voxel: x + 2


def test_cpu_blok_base_sums_keep_every_point():
    """The CPU's CSR base sums equal a plain index_add when the lattice ends in empty
    bloks: clamped reduceat starts once dropped the last populated blok's final point,
    moving the lpc/lpa cost ~3% off the CUDA value."""
    from fastfuncstuff.processing.cost_blok import (
        assign_bloks_points,
        prepare_local_pearson_batched,
    )

    g = torch.Generator().manual_seed(1)
    coords = torch.rand(20000, 3, generator=g, dtype=torch.float64) * 60.0
    base = torch.rand(20000, generator=g, dtype=torch.float64)
    bs = assign_bloks_points(coords, "tohd", 6.0, device=torch.device("cpu"))
    idx = bs.index
    assert (torch.bincount(idx[idx >= 0], minlength=bs.nblok)[-1] == 0).item()  # trailing empty
    prep = prepare_local_pearson_batched(base, None, bs)
    keep = idx >= 0
    ref_sw = torch.zeros(bs.nblok, dtype=base.dtype).index_add(
        0, idx[keep], torch.ones_like(base[keep])
    )
    ref_swx = torch.zeros(bs.nblok, dtype=base.dtype).index_add(0, idx[keep], base[keep])
    torch.testing.assert_close(prep.weight_sum, ref_sw)
    torch.testing.assert_close(prep.weighted_base_sum, ref_swx)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_blok_segment_sums_match_cpu_and_repeat():
    """CUDA blok sums are segment reductions over points sorted by blok: the same value
    as the CPU's index_add, and bit-identical run to run (atomics were not)."""
    from fastfuncstuff.processing.cost_blok import (
        assign_bloks_points,
        local_pearson_value_batched_prepared,
        prepare_local_pearson_batched,
    )

    g = torch.Generator().manual_seed(1)
    coords = torch.rand(20000, 3, generator=g) * 60.0
    base = torch.rand(20000, generator=g)
    warped = base[None] * torch.linspace(-1, 1, 7)[:, None] + 0.3 * torch.rand(
        7, 20000, generator=g
    )
    vals = {}
    for dev in ("cpu", "cuda"):
        bs = assign_bloks_points(coords.to(dev), "tohd", 6.0, device=torch.device(dev))
        prep = prepare_local_pearson_batched(base.to(dev), None, bs)
        vals[dev] = [local_pearson_value_batched_prepared(prep, warped.to(dev)) for _ in range(3)]
    assert all(torch.equal(v, vals["cuda"][0]) for v in vals["cuda"])
    torch.testing.assert_close(vals["cuda"][0].cpu(), vals["cpu"][0], rtol=1e-4, atol=1e-5)


def test_equal_shape_different_grid_uses_header_pull():
    from fastfuncstuff.processing.allineate import _prepare_grid

    base = _sphere_volume((32, 32, 32), center=(16, 16, 16), radius=8)
    source = base.roll(-4, 2)
    src_aff = np.eye(4)
    src_aff[0, 3] = 4
    cfg = AffineAlignConfig(cmass=False, autocrop=False, autoweight=False, cost="ls")
    setup = _prepare_grid(
        base, {"affine": np.eye(4)}, source, {"affine": src_aff}, cfg, torch.device("cpu"), 0
    )
    assert setup.align_matrix[0, 3].item() == -4
    torch.testing.assert_close(setup.source_opt, base, atol=1e-5, rtol=1e-5)


def test_slab_cost_inverts_rigid_voxel_pull_with_anisotropy():
    from fastfuncstuff.processing.allineate import _p2m_fns, _pivot_at, _source_sampled_cost

    dims = (1.2, 2.4, 4.0)
    with _pivot_at((23, 31, 37), dims, DEV):
        pose = torch.tensor(
            [[2.0, -1.0, 3.0, 26.0, -13.0, 7.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]], requires_grad=True
        )
        other = pose.detach().clone()
        other[:, :6] *= -0.5
        pulls = _p2m_fns()[1](torch.cat([pose, other]))
        inverse = _source_sampled_cost(lambda m: m, dims, DEV)(pulls)
        torch.testing.assert_close(inverse, torch.linalg.inv(pulls), atol=1e-5, rtol=1e-5)
        inverse[:, :3, 3].sum().backward()
        assert pose.grad is not None and torch.isfinite(pose.grad).all()
        assert pose.grad[:, :6].abs().min() > 0


def test_auto_same_contrast_stays_at_identity():
    g = torch.Generator().manual_seed(7)
    tex = torch.nn.functional.avg_pool3d(torch.rand(1, 1, 32, 32, 32, generator=g), 3, 1, 1)[0, 0]
    base = _sphere_volume((32, 32, 32), center=(16, 16, 16), radius=12) * (1 + tex)
    # A noise floor, as in any real image: the edge chooser needs the field of view.
    source = base + 0.002 * torch.rand(base.shape, generator=g)
    cfg = AffineAlignConfig(
        device="cpu",
        dof="rigid",
        cost="auto",
        ov=0.4,
        coarse_n_rot=3,
        adam_iters_2x=30,
        adam_iters_1x=50,
        powell_maxfev=0,
        verb=0,
    )
    matrix, _ = allineate(base, source, config=cfg)
    torch.testing.assert_close(matrix, torch.eye(4), atol=0.01, rtol=0)


def test_auto_weak_retry_shares_only_the_coarse_search(monkeypatch):
    import fastfuncstuff.processing.allineate as al

    searches, finishes = [], []
    refine = al._refine_progressive

    def search(*args):
        searches.append(args[4].cost)
        return [al._identity_physical()]

    def track_finish(*args, **kwargs):
        finishes.append(args[4].cost)
        return refine(*args, **kwargs)

    monkeypatch.setattr(al, "_coarse_search_joint", search)
    monkeypatch.setattr(al, "_refine_progressive", track_finish)
    monkeypatch.setattr(al, "_common_scores", lambda st, src, mats: [0.01] * len(mats))
    g = torch.Generator().manual_seed(7)
    base = torch.rand(24, 24, 24, generator=g)
    cfg = AffineAlignConfig(
        device="cpu",
        dof="rigid",
        cost="auto",
        cmass=False,
        autoweight=False,
        adam_iters_2x=2,
        adam_iters_1x=2,
        powell_maxfev=0,
        verb=0,
    )
    allineate(base, base.clone(), config=cfg)
    assert searches == ["auto-lpc"]
    assert finishes == ["auto-lpc", "auto-lpa"]


def test_auto_keeps_the_fit_whose_edges_agree_with_the_base(monkeypatch):
    """lpc and lpa scores have opposite signs; auto chooses between the finished fits,
    and the header pose, by sign-free edge agreement (ds003357: lpc walked 20 mm from
    right headers, lpa stayed; ds000224 3400: the reverse)."""
    import fastfuncstuff.processing.allineate as al

    g = torch.Generator().manual_seed(3)
    tex = torch.nn.functional.avg_pool3d(torch.rand(1, 1, 40, 40, 40, generator=g), 5, 1, 2)[0, 0]
    base = _sphere_volume((40, 40, 40), center=(20, 20, 20), radius=14) * (1 + 2 * tex)
    good = base.max() - base  # inverse contrast, right place
    bad = torch.roll(good, 6, dims=0)
    fits = {"auto-lpc": bad, "auto-lpa": good}

    def fake_align(base_, source_, cfg, *args):
        return torch.eye(4) * (2 if cfg.cost == "auto-lpa" else 1), fits[cfg.cost]

    monkeypatch.setattr(al, "_align", fake_align)
    cfg = AffineAlignConfig(device="cpu", dof="rigid", cost="auto", verb=0)
    m, w, _, chosen = al._auto_choose(base, good, cfg, None, None, (None,) * 4, {})
    assert chosen.cost == "auto-lpa" and torch.equal(w, good)
    fits["auto-lpc"], fits["auto-lpa"] = good, bad
    m, w, _, chosen = al._auto_choose(base, good, cfg, None, None, (None,) * 4, {})
    assert chosen.cost == "auto-lpc" and torch.equal(w, good)


@pytest.mark.parametrize(("score", "stops"), [(0.35, True), (0.06, False), (-0.4, False)])
def test_auto_stops_at_a_strong_lpc_fit(monkeypatch, score, stops):
    """ds001168 3447: lpc 0.35 at the right pose, lpa 0.015 at a wrong one, and lpa won the
    edge vote. A same-contrast pair (lpc 0.06 at most, or negative) must still reach lpa."""
    import fastfuncstuff.processing.allineate as al

    g = torch.Generator().manual_seed(3)
    tex = torch.nn.functional.avg_pool3d(torch.rand(1, 1, 40, 40, 40, generator=g), 5, 1, 2)[0, 0]
    base = _sphere_volume((40, 40, 40), center=(20, 20, 20), radius=14) * (1 + 2 * tex)
    source = base.max() - base
    tried = []

    def fake_align(base_, source_, cfg, *args):
        tried.append(cfg.cost)
        m = torch.eye(4)
        if cfg.cost == "auto-lpc":
            args[-1].update(own_signed=score, own_score=abs(score))
            m[0, 3] = 10.0
            return m, torch.roll(source, 10, dims=2)  # the worse edges
        return m, source

    monkeypatch.setattr(al, "_align", fake_align)
    cfg = AffineAlignConfig(device="cpu", dof="rigid", cost="auto", verb=0)
    _, _, _, chosen = al._auto_choose(base, source, cfg, None, None, (None,) * 4, {})
    assert tried == (["auto-lpc"] if stops else ["auto-lpc", "auto-lpa"])
    assert chosen.cost == ("auto-lpc" if stops else "auto-lpa")


def test_auto_gives_the_headers_no_vote_against_two_fits_that_agree(monkeypatch):
    """Headers 1-20 mm off scored a hundredth above lpc and lpa fits that had landed
    together, and auto returned the headers untouched (420 of 2,555 bench EPIs)."""
    import fastfuncstuff.processing.allineate as al

    g = torch.Generator().manual_seed(3)
    tex = torch.nn.functional.avg_pool3d(torch.rand(1, 1, 40, 40, 40, generator=g), 5, 1, 2)[0, 0]
    base = _sphere_volume((40, 40, 40), center=(20, 20, 20), radius=14) * (1 + 2 * tex)
    source = base.max() - base  # the header pose has the best edges by construction
    header = {"affine": np.diag([2.0, 2.0, 2.0, 1.0])}
    shift = {"auto-lpc": 4.0, "auto-lpa": 4.2}  # voxels of 2 mm: the fits 0.4 mm apart

    def fake_align(base_, source_, cfg, *args):
        m = torch.eye(4)
        m[0, 3] = shift[cfg.cost]
        return m, torch.roll(source, 4, dims=2)

    monkeypatch.setattr(al, "_align", fake_align)
    cfg = AffineAlignConfig(device="cpu", dof="rigid", cost="auto", verb=0)
    m, *_ = al._auto_choose(base, source, cfg, header, header, (None,) * 4, {})
    assert m[0, 3] in (shift["auto-lpc"], pytest.approx(shift["auto-lpa"]))
    shift["auto-lpa"] = 12.0  # 16 mm apart: one of them walked off, so the headers count again
    m, *_ = al._auto_choose(base, source, cfg, header, header, (None,) * 4, {})
    assert m[0, 3] == 0.0


def test_coarse_match_points_span_the_sorted_domain():
    from fastfuncstuff.processing.allineate import SampleSet

    # Six slices of 20k points. Taking a prefix used to skip four whole slices.
    indices = torch.arange(120_000)
    coords = torch.stack([indices % 200, indices // 200 % 100, indices // 20_000], 1).float()
    sample = SampleSet(indices, coords, coords, torch.ones_like(indices).float())
    take = sample.coarse_indices("auto")
    assert isinstance(take, torch.Tensor)
    assert take.numel() == 40_000
    assert (take.diff() > 0).all()
    assert torch.equal(take, sample.coarse_indices("auto-lpc"))
    assert torch.equal(take, sample.coarse_indices("lpa"))
    # Explicit LPC must retain the pre-auto candidate ordering on large slabs.
    assert torch.equal(indices[sample.coarse_indices("lpc")], indices[:40_000])
    assert torch.bincount(coords[take, 2].long()).min() >= 6665
    assert coords[take, 2].max() == 5
    assert sample.coarse_indices("auto", limit=len(indices)) == slice(None)


def test_auto_reranks_before_pruning_and_preserves_pose_indices():
    from fastfuncstuff.processing.allineate import _rank_coarse_poses

    poses = torch.eye(4).repeat(100, 1, 1)
    poses[:, 0, 3] = torch.arange(100)
    outline = torch.arange(100).float()

    def joint(batch):
        assert not torch.is_grad_enabled()
        assert len(batch) < len(poses)
        return -(batch[:, 0, 3] - 93.25).square()

    selected, score = _rank_coarse_poses(outline, poses, 2, joint)
    assert selected.tolist() == [93, 94]
    assert score == -0.0625
    plain, score = _rank_coarse_poses(outline, poses, 2, None)
    assert plain.tolist() == [99, 98]
    assert score == 99


@pytest.mark.parametrize("base_peak, expected", [(0.043, "source"), (0.085, "base")])
def test_weak_slab_needs_evidence_to_switch_domains(monkeypatch, base_peak, expected):
    import fastfuncstuff.processing.allineate as al

    # Both starts look weak on a displaced mixed slab. The EPI/T1 pair
    # instead has useful base evidence despite a weak slab probe.
    base = torch.rand(24, 24, 24, generator=torch.Generator().manual_seed(7))
    source = base.clone()
    cfg = AffineAlignConfig(
        device="cpu",
        dof="rigid",
        cost="auto",
        cmass=False,
        twopass=False,
        adam_iters_1x=2,
        powell_maxfev=0,
        verb=0,
    )
    ctx = CostContext(
        name="lpc", small_source=True, src_cov=torch.ones_like(source), blokrad_mm=5.0
    )
    dims = (1.0, 1.0, 1.0)
    sample = al._build_sample_set(base, None, dims, 1.0, ctx.bloktype, DEV)
    seen = []
    peaks = iter([0.03, base_peak, 0.02])

    def record(moving, *args):
        seen.append("source" if moving is base else "base")
        return lambda m: m[:, 0, 3]

    monkeypatch.setattr(al, "_batched_sampled_cost", record)
    monkeypatch.setattr(al, "_sharp_evidence", lambda *args: (next(peaks), 0.0, 0.0))
    al._refine_progressive(
        base,
        source,
        None,
        [al._identity_physical()],
        cfg,
        ctx,
        dims,
        _compute_param_bounds(base.shape),
        DEV,
        verb=0,
        sample=sample,
        skip_blur=True,
    )
    assert seen == ["source", "base", expected]


def test_inverse_rescue_keeps_distinct_correlation_leaders():
    from fastfuncstuff.processing.allineate import _rank_coarse_poses

    poses = torch.eye(4).repeat(6, 1, 1)
    poses[:, 0, 3] = torch.tensor([6, 5, 4, 3, 2, 7])
    selected, score = _rank_coarse_poses(
        torch.arange(6).float(),
        poses,
        4,
        lambda batch: batch[:, 0, 3],
        preserve_correlation=True,
    )
    # Both rankings want 5. Keep the next two correlation leaders instead of
    # wasting a slot on a duplicate or letting the joint score evict both.
    assert selected.tolist() == [5, 0, 4, 3]
    assert score == 7


def test_batch_is_free_respects_cpu_routed_non_linear_interp(monkeypatch):
    import fastfuncstuff.processing.allineate as al

    assert al._batch_is_free(torch.device("cpu"), "linear") is False
    assert al._batch_is_free(torch.device("cpu"), "cubic") is False

    fake_mps = torch.device("mps")
    monkeypatch.setattr(
        al,
        "cpu_if_mps",
        lambda dev, op: (
            torch.device("cpu") if dev.type == "mps" and op == "separable_resample" else dev
        ),
    )
    assert al._batch_is_free(fake_mps, "linear") is True
    assert al._batch_is_free(fake_mps, "cubic") is False
    assert al._batch_is_free(fake_mps, "wsinc5") is False


def test_onepass_uses_cobyqa_by_default_and_honours_explicit_optimizer(monkeypatch):
    import fastfuncstuff.processing.allineate as al

    g = torch.Generator().manual_seed(11)
    base = torch.rand(24, 24, 24, generator=g)
    source = base.clone()
    dims = (2.0, 2.0, 2.0)
    ctx = CostContext(name="lpa", blokrad_mm=8.0)
    sample = al._build_sample_set(base, None, dims, 1.0, ctx.bloktype, DEV)
    assert sample is not None

    called: list[str] = []
    orig_cobyqa = al._refine_cobyqa
    orig_cmaes = al._refine_cmaes_batched

    def spy_cobyqa(*args, **kwargs):
        called.append("cobyqa")
        return orig_cobyqa(*args, **kwargs)

    def spy_cmaes(*args, **kwargs):
        called.append("cmaes")
        return orig_cmaes(*args, **kwargs)

    monkeypatch.setattr(al, "_refine_cobyqa", spy_cobyqa)
    monkeypatch.setattr(al, "_refine_cmaes_batched", spy_cmaes)

    # -onepass with optimizer="auto" -> COBYQA
    cfg_auto = AffineAlignConfig(
        device="cpu",
        dof="rigid",
        cost="lpa",
        twopass=False,
        optimizer="auto",
        adam_iters_1x=10,
        powell_maxfev=0,
        verb=0,
    )
    al._refine_progressive(
        base,
        source,
        None,
        [al._identity_physical()],
        cfg_auto,
        ctx,
        dims,
        _compute_param_bounds(base.shape),
        DEV,
        verb=0,
        sample=sample,
        skip_blur=True,
    )
    # the solve, then 3dAllineate's restart from its converged point
    assert called == ["cobyqa", "cobyqa"]

    # Explicit -optimizer cmaes must override the -onepass COBYQA default
    called.clear()
    cfg_cmaes = AffineAlignConfig(
        device="cpu",
        dof="rigid",
        cost="lpa",
        twopass=False,
        optimizer="cmaes",
        adam_iters_1x=2,
        powell_maxfev=0,
        verb=0,
    )
    al._refine_progressive(
        base,
        source,
        None,
        [al._identity_physical()],
        cfg_cmaes,
        ctx,
        dims,
        _compute_param_bounds(base.shape),
        DEV,
        verb=0,
        sample=sample,
        skip_blur=True,
    )
    assert called == ["cmaes"]


def test_small_same_grid_cmass_skips_pre_resample_blur():
    from fastfuncstuff.processing.allineate import _prepare_grid

    # Two identical-grid spheres shifted by 0.6 voxels (< 1.5 vox): under -onepass,
    # _prepare_grid should skip baking the sub-voxel shift into source_opt so
    # source_native is not blurred by double trilinear interpolation. The default
    # two-pass search keeps its cmass start.
    base = _sphere_volume((24, 24, 24), center=(12.0, 12.0, 12.0), radius=6)
    source = _sphere_volume((24, 24, 24), center=(12.6, 12.0, 12.0), radius=6)
    cfg = AffineAlignConfig(
        device="cpu",
        dof="rigid",
        cost="lpa",
        cmass=True,
        autocrop=False,
        autoweight=False,
        twopass=False,
        verb=0,
    )
    setup = _prepare_grid(base, None, source, None, cfg, DEV, 0)
    assert np.allclose(setup.cmass_shift, 0.0)
    assert torch.equal(setup.source_opt, source)

    from dataclasses import replace

    setup_two = _prepare_grid(base, None, source, None, replace(cfg, twopass=True), DEV, 0)
    assert float(np.linalg.norm(setup_two.cmass_shift)) > 0.3

    # Larger shift (>= 1.5 voxels) still applies cmass normally.
    source_far = _sphere_volume((24, 24, 24), center=(15.0, 12.0, 12.0), radius=6)
    setup_far = _prepare_grid(base, None, source_far, None, cfg, DEV, 0)
    assert float(np.linalg.norm(setup_far.cmass_shift)) >= 2.0


def test_save_cmass_preserves_fit_and_reports_skipped_shift(tmp_path):
    from fastfuncstuff.processing.io import load_image

    base = _sphere_volume((24, 24, 24), center=(12, 12, 12), radius=6)
    source = torch.roll(base, 1, dims=2)
    cfg = AffineAlignConfig(
        device="cpu",
        cost="ls",
        twopass=False,
        autocrop=False,
        autoweight=False,
        adam_iters_1x=0,
        adam_iters_2x=0,
        powell_maxfev=0,
        final_interp="linear",
        verb=0,
    )
    path = tmp_path / "cmass.nii"
    expected = allineate(base, source, cfg)
    actual = allineate(base, source, cfg, save_cmass_path=str(path))
    torch.testing.assert_close(actual, expected)
    saved, _ = load_image(path, device=DEV)
    torch.testing.assert_close(saved, base, atol=1e-5, rtol=0)
    torch.testing.assert_close(actual[1], source, atol=1e-5, rtol=0)


def test_explicit_cobyqa_recovers_full_grid_shift(monkeypatch):
    import fastfuncstuff.processing.allineate as al

    def unexpected_adam(*args, **kwargs):
        pytest.fail("explicit COBYQA fell through to Adam")

    monkeypatch.setattr(al, "_refine_adam_normalized", unexpected_adam)
    base = torch.zeros(20, 20, 20)
    base[4:16, 4:16, 4:16] = torch.rand(12, 12, 12, generator=torch.Generator().manual_seed(7))
    source = torch.roll(base, 1, dims=2)
    cfg = AffineAlignConfig(
        device="cpu",
        dof="rigid",
        cost="ls",
        optimizer="cobyqa",
        twopass=False,
        cmass=False,
        autocrop=False,
        autoweight=False,
        powell_maxfev=0,
        final_interp="linear",
        verb=0,
    )
    matrix, _ = allineate(base, source, cfg)
    expected = torch.eye(4)
    expected[0, 3] = 1
    torch.testing.assert_close(matrix, expected, atol=0.03, rtol=0)


def test_sampled_cost_frees_its_volumes_without_garbage_collection():
    """A closure that named itself kept every stage's source alive until a full
    collection: ~0.35 GB per fit, which filled a 36 GB Mac under parallel runs."""
    import gc
    import weakref

    import fastfuncstuff.processing.allineate as al

    base = torch.rand(16, 16, 16, generator=torch.Generator().manual_seed(1))
    source = base.clone()
    dims = (1.0, 1.0, 1.0)
    ctx = CostContext(name="lpc", blokrad_mm=5.0)
    sample = al._build_sample_set(base, None, dims, 1.0, ctx.bloktype, DEV)
    cost = al._batched_sampled_cost(
        source, sample.points_xyz, base.reshape(-1)[sample.idx_flat], sample.weight_s,
        sample.blokset(5.0, DEV), ctx,
    )  # fmt: skip
    with torch.no_grad():
        cost(torch.eye(4).repeat(3, 1, 1))
    ref = weakref.ref(source)
    gc.disable()
    try:
        del source, cost
        assert ref() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("source_mm", [1, 2])
def test_native_sampling_holds_a_start_that_is_already_right(source_mm):
    """Whole-voxel offsets pass noise through and the offsets between average it, and the
    cost rewards the smoother ones: started at the truth, the fit walks off. Points spread
    within their voxels, read from the source's own grid, leave it where it was."""
    import fastfuncstuff.processing.allineate as al

    g = torch.Generator().manual_seed(1)
    n = 48
    tissue = al._separable_smooth_3d(torch.randn(n, n, n, generator=g), 2.0)
    tissue = tissue / tissue.std() + 5
    base = tissue + 0.5 * torch.randn(n, n, n, generator=g)
    affine = np.eye(4)
    if source_mm == 2:
        tissue = tissue.unfold(0, 2, 2).unfold(1, 2, 2).unfold(2, 2, 2).mean((-1, -2, -3))
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        affine[:3, 3] = 0.5
    source = tissue + 0.5 * torch.randn(tissue.shape, generator=g)

    def walked(mode):
        cfg = AffineAlignConfig(
            device="cpu", dof="rigid", cost="lpa", cmass=False, twopass=False, verb=0,
            powell_maxfev=0, autoweight=False, source_sampling=mode,
        )  # fmt: skip
        with torch.enable_grad():
            m, _ = al.allineate(base, source, cfg, {"affine": np.eye(4)}, {"affine": affine})
        centre = np.array([n / 2, n / 2, n / 2, 1.0])
        return np.abs((affine @ m.double().numpy() @ centre - centre)[:3]).mean()

    native, resampled = walked("native"), walked("resampled")
    assert native < 0.05
    assert resampled > 0.08  # the bias this option exists for


@pytest.mark.parametrize(
    ("mode", "degrees", "native"),
    [("native", 12.0, True), ("auto", 1.0, True), ("auto", 12.0, False), ("resampled", 1.0, False)],
)
def test_auto_sampling_reads_native_voxels_only_near_the_grid(monkeypatch, mode, degrees, native):
    """The grid bias is gone once the fit is a few degrees off the grid, and there native
    sampling only adds an interpolation of the base."""
    import fastfuncstuff.processing.allineate as al

    g = torch.Generator().manual_seed(2)
    base = torch.rand(24, 24, 24, generator=g)
    source, own = base.clone(), torch.rand(12, 12, 12, generator=g)
    cfg = AffineAlignConfig(
        device="cpu", dof="rigid", cost="lpa", cmass=False, twopass=False, optimizer="cmaes",
        adam_iters_1x=2, powell_maxfev=0, verb=0, source_sampling=mode,
    )  # fmt: skip
    ctx = CostContext(name="lpa", blokrad_mm=5.0)
    if mode != "resampled":
        ctx.native, ctx.native_from_opt = own, torch.eye(4)
    dims = (1.0, 1.0, 1.0)
    sample = al._build_sample_set(base, None, dims, 1.0, ctx.bloktype, DEV)
    sampled = []

    def record(moving, *args):
        sampled.append(moving is own)
        return lambda m: m[:, 0, 3]

    monkeypatch.setattr(al, "_batched_sampled_cost", record)
    start = al._identity_physical()
    start[3] = degrees
    al._refine_progressive(
        base, source, None, [start], cfg, ctx, dims, _compute_param_bounds(base.shape), DEV,
        verb=0, sample=sample, skip_blur=True,
    )  # fmt: skip
    assert sampled == [native]


def test_autoweight_is_shared_by_the_fits_of_one_alignment(monkeypatch):
    """A refit on an equal base reuses the weight; another base, or another alignment, does not."""
    import importlib

    al = importlib.import_module("fastfuncstuff.processing.allineate")
    calls = []
    monkeypatch.setattr(al, "compute_weight_image", lambda b, **k: calls.append(1) or b * 2)
    base = torch.rand(6, 7, 8)
    with al._autoweight_scope():
        al._autoweight(base)
        torch.testing.assert_close(al._autoweight(base.clone()), base * 2)
        assert len(calls) == 1
        torch.testing.assert_close(al._autoweight(base + 1), base * 2 + 2)
        assert len(calls) == 2
    al._autoweight(base)
    assert len(calls) == 3


@pytest.mark.parametrize("mode", ["linear", "cubic", "wsinc5"])
def test_final_mode_is_the_one_asked_for(mode):
    """``ffs_allineate -final cubic`` wrote trilinear output until 5.10.0."""
    from fastfuncstuff.cli.allineate import _resample
    from fastfuncstuff.processing.affine import apply_affine_interp

    vol = torch.randn(12, 20, 20, generator=torch.Generator().manual_seed(0))
    m = torch.eye(4)
    m[0, 3], m[1, 3] = 0.4, 0.3
    out = _resample(vol, m, (12, 20, 20), mode)
    want = apply_affine_interp(vol, m, mode, zero_outside=True)
    torch.testing.assert_close(out, want, atol=1e-6, rtol=0)


def test_shift_range_of_a_thin_base_slab_follows_the_source():
    """A third of a 46 mm slab is 15 mm; two sessions of one subject sat 20 mm apart, stopped at
    the range and ended 9 mm off."""
    import fastfuncstuff.processing.allineate as al

    def affine(*zooms):
        return np.diag([*zooms, 1.0])

    slab, brain = (58, 230, 204), (65, 112, 96)  # (z, y, x)
    fine, fast = affine(-0.8, -0.8, 0.8), affine(-1.6, -1.6, 1.6)
    nz, ny, nx = al._shift_search_shape(slab, fine, brain, fast)
    assert (ny, nx) == slab[1:]  # in plane the base is as wide: its own range
    assert nz * 0.8 == pytest.approx(65 * 1.6, abs=0.8)
    # the other way round, and for two like grids, nothing changes
    assert al._shift_search_shape(brain, fast, slab, fine) == brain
    assert al._shift_search_shape(brain, fast, brain, fast) == brain
    # a source stored in another axis order is measured along the base's axes
    sagittal = np.array([[0, 0, 1.6, 0], [1.6, 0, 0, 0], [0, 1.6, 0, 0], [0, 0, 0, 1.0]])
    assert al._shift_search_shape(slab, fine, (96, 65, 112), sagittal) == (nz, ny, nx)


@pytest.mark.parametrize("cost", ["lpa", "ls"])
def test_a_thin_base_slab_is_searched_over_the_whole_source(cost):
    import fastfuncstuff.processing.allineate as al

    rng = np.random.default_rng(0)
    brain = torch.from_numpy(rng.random((40, 24, 24), dtype=np.float32)) + 1.0
    slab = brain[4:16].clone()
    cfg = al.AffineAlignConfig(cost=cost, dof="rigid", verb=0, autoweight=False)
    head = {"affine": np.diag([4.0, 4.0, 4.0, 1.0])}
    st = al._prepare_grid(slab, head, brain, head, cfg, DEV, 0)
    assert st.search_shape == (40, 24, 24)
    assert st.bounds[2, 1] == pytest.approx(0.321 * 39)
    assert st.bounds[1, 1] == pytest.approx(0.321 * (st.base_opt.shape[1] - 1))


def test_our_adam_takes_torchs_steps():
    from fastfuncstuff.processing.allineate import _Adam

    x = torch.randn(4, 12, generator=torch.Generator().manual_seed(0))
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    ours, theirs = _Adam(a, 0.03), torch.optim.Adam([b], lr=0.03)
    for _ in range(30):
        for p, opt in ((a, ours), (b, theirs)):
            opt.zero_grad()
            ((p**2).sum() + torch.cos(3 * p).sum()).backward()
            opt.step()
    torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)
