"""Tests for fastfuncstuff.processing.nwarpforge.

Covers dataclasses, composition functions, utility helpers, and the compose_chain
pipeline using small synthetic tensors on CPU.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch

from fastfuncstuff.processing.nwarpforge import (
    AffineTransform,
    NonlinearWarp,
    _apply_affine_chain_batched,
    _nifti_mm_to_voxels,
    _regrid_to_dxyz,
    apply_composed_warp,
    compose_chain,
    compose_matrix_then_warp,
    compose_warp_then_matrix,
    compose_warp_then_warp,
    compute_cardinal_affine,
    identify_transform_type,
    load_affine_1D,
    load_warp,
    parse_nwarp_string,
    prepare_warp_for_grid,
)

DEVICE = torch.device("cpu")
SHAPE = (8, 8, 8)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _identity_affine(voxel_size: float = 2.0, origin: tuple = (-7.0, -7.0, -7.0)) -> np.ndarray:
    """Create a simple diagonal NIfTI affine."""
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0] = voxel_size
    aff[1, 1] = voxel_size
    aff[2, 2] = voxel_size
    aff[0, 3] = origin[0]
    aff[1, 3] = origin[1]
    aff[2, 3] = origin[2]
    return aff


def _make_zero_warp(shape=SHAPE, affine=None, units="voxels") -> NonlinearWarp:
    """Create a zero-displacement (identity) warp."""
    if affine is None:
        affine = _identity_affine()
    return NonlinearWarp(
        xd=torch.zeros(shape, dtype=torch.float32, device=DEVICE),
        yd=torch.zeros(shape, dtype=torch.float32, device=DEVICE),
        zd=torch.zeros(shape, dtype=torch.float32, device=DEVICE),
        header_info={"affine": affine.copy()},
        units=units,
    )


def _make_small_warp(shape=SHAPE, scale=0.5, affine=None, units="voxels") -> NonlinearWarp:
    """Create a small smooth displacement field."""
    if affine is None:
        affine = _identity_affine()
    torch.manual_seed(42)
    xd = torch.randn(shape, dtype=torch.float32, device=DEVICE) * scale
    yd = torch.randn(shape, dtype=torch.float32, device=DEVICE) * scale
    zd = torch.randn(shape, dtype=torch.float32, device=DEVICE) * scale
    return NonlinearWarp(
        xd=xd,
        yd=yd,
        zd=zd,
        header_info={"affine": affine.copy()},
        units=units,
    )


def _make_affine_transform(matrix_4x4: torch.Tensor | None = None) -> AffineTransform:
    """Create AffineTransform from a single 4x4 matrix (identity by default)."""
    if matrix_4x4 is None:
        matrix_4x4 = torch.eye(4, dtype=torch.float32, device=DEVICE)
    return AffineTransform(
        matrices=matrix_4x4.unsqueeze(0),
        base_affine=_identity_affine(),
        source_affine=_identity_affine(),
    )


# ---------------------------------------------------------------------------
# Tests: compute_cardinal_affine
# ---------------------------------------------------------------------------


class TestComputeCardinalAffine:
    def test_diagonal_affine_unchanged(self):
        aff = _identity_affine(voxel_size=3.0, origin=(-10.0, 5.0, 2.0))
        cardinal = compute_cardinal_affine(aff)
        np.testing.assert_allclose(cardinal, aff, atol=1e-10)

    def test_oblique_affine_cardinalized(self):
        """Oblique affine should produce axis-aligned cardinal affine."""
        aff = np.eye(4, dtype=np.float64)
        # Slight rotation: dominant axis still clear
        aff[0, 0] = 2.0
        aff[0, 1] = 0.1
        aff[1, 1] = 2.0
        aff[1, 0] = -0.1
        aff[2, 2] = 2.0
        aff[:3, 3] = [10.0, 20.0, 30.0]

        cardinal = compute_cardinal_affine(aff)
        # Off-diagonal elements should be zero
        for i in range(3):
            for j in range(3):
                if i != j:
                    assert cardinal[i, j] == 0.0, f"cardinal[{i},{j}] should be 0"
        # Origin preserved
        np.testing.assert_allclose(cardinal[:3, 3], aff[:3, 3])
        # Voxel sizes preserved (approximately)
        for col in range(3):
            orig_size = np.sqrt(np.sum(aff[:3, col] ** 2))
            card_size = np.sqrt(np.sum(cardinal[:3, col] ** 2))
            np.testing.assert_allclose(card_size, orig_size, atol=1e-10)

    def test_negative_diagonal(self):
        """Negative voxel spacing (LPI convention) preserved."""
        aff = np.eye(4, dtype=np.float64)
        aff[0, 0] = -2.0
        aff[1, 1] = -2.0
        aff[2, 2] = 2.0
        cardinal = compute_cardinal_affine(aff)
        assert cardinal[0, 0] == -2.0
        assert cardinal[1, 1] == -2.0
        assert cardinal[2, 2] == 2.0


# ---------------------------------------------------------------------------
# Tests: AffineTransform dataclass
# ---------------------------------------------------------------------------


class TestAffineTransform:
    def test_single_time_point(self):
        xform = _make_affine_transform()
        assert not xform.is_time_dependent
        mat = xform.at_time(0)
        assert mat.shape == (4, 4)
        torch.testing.assert_close(mat, torch.eye(4))

    def test_multi_time_point(self):
        mats = torch.stack([torch.eye(4) * (i + 1) for i in range(5)])
        xform = AffineTransform(matrices=mats)
        assert xform.is_time_dependent
        # at_time clamps to last index
        torch.testing.assert_close(xform.at_time(4), mats[4])
        torch.testing.assert_close(xform.at_time(100), mats[4])

    def test_at_time_zero(self):
        mats = torch.stack([torch.eye(4), torch.eye(4) * 2])
        xform = AffineTransform(matrices=mats)
        torch.testing.assert_close(xform.at_time(0), mats[0])


# ---------------------------------------------------------------------------
# Tests: NonlinearWarp dataclass
# ---------------------------------------------------------------------------


class TestNonlinearWarp:
    def test_default_units(self):
        warp = _make_zero_warp()
        assert warp.units == "voxels"


# ---------------------------------------------------------------------------
# Tests: parse_nwarp_string
# ---------------------------------------------------------------------------


class TestParseNwarpString:
    def test_single_path(self):
        assert parse_nwarp_string("warp.nii") == ["warp.nii"]

    def test_multiple_paths(self):
        result = parse_nwarp_string("warp.nii mat.1D other.nii.gz")
        assert result == ["warp.nii", "mat.1D", "other.nii.gz"]

    def test_strips_whitespace(self):
        result = parse_nwarp_string("  warp.nii  mat.1D  ")
        assert result == ["warp.nii", "mat.1D"]


# ---------------------------------------------------------------------------
# Tests: identify_transform_type
# ---------------------------------------------------------------------------


class TestIdentifyTransformType:
    def test_1d_file(self):
        assert identify_transform_type("mat.1D") == "affine"
        assert identify_transform_type("MAT.1d") == "affine"

    def test_txt_file(self):
        assert identify_transform_type("transform.txt") == "affine"
        assert identify_transform_type("TRANSFORM.TXT") == "affine"

    def test_nii_file(self):
        assert identify_transform_type("warp.nii") == "nonlinear"

    def test_nii_gz_file(self):
        assert identify_transform_type("warp.nii.gz") == "nonlinear"

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Cannot identify"):
            identify_transform_type("mystery.hdf5")


# ---------------------------------------------------------------------------
# Tests: _nifti_mm_to_voxels
# ---------------------------------------------------------------------------


class TestNiftiMmToVoxels:
    def test_identity_affine(self):
        """With identity affine (1mm iso), mm displacements == voxel displacements."""
        aff = np.eye(4, dtype=np.float64)
        xd = torch.tensor([[[1.0, 2.0]]], device=DEVICE)
        yd = torch.tensor([[[3.0, 4.0]]], device=DEVICE)
        zd = torch.tensor([[[5.0, 6.0]]], device=DEVICE)
        vx, vy, vz = _nifti_mm_to_voxels(xd, yd, zd, aff)
        torch.testing.assert_close(vx, xd)
        torch.testing.assert_close(vy, yd)
        torch.testing.assert_close(vz, zd)

    def test_scaled_affine(self):
        """2mm voxels: 4mm displacement = 2 voxels."""
        aff = np.eye(4, dtype=np.float64) * 2.0
        aff[3, 3] = 1.0
        xd = torch.tensor([[[4.0]]], device=DEVICE)
        yd = torch.tensor([[[0.0]]], device=DEVICE)
        zd = torch.tensor([[[0.0]]], device=DEVICE)
        vx, vy, vz = _nifti_mm_to_voxels(xd, yd, zd, aff)
        assert abs(vx.item() - 2.0) < 1e-5

    def test_negative_diagonal(self):
        """Negative voxel spacing inverts displacement direction."""
        aff = np.diag([-2.0, 2.0, 2.0, 1.0]).astype(np.float64)
        xd = torch.tensor([[[4.0]]], device=DEVICE)
        yd = torch.tensor([[[4.0]]], device=DEVICE)
        zd = torch.tensor([[[0.0]]], device=DEVICE)
        vx, vy, vz = _nifti_mm_to_voxels(xd, yd, zd, aff)
        assert abs(vx.item() - (-2.0)) < 1e-5
        assert abs(vy.item() - 2.0) < 1e-5


# ---------------------------------------------------------------------------
# Tests: compose_warp_then_matrix
# ---------------------------------------------------------------------------


class TestComposeWarpThenMatrix:
    def test_identity_matrix_preserves_warp(self):
        warp = _make_small_warp()
        identity = torch.eye(4, dtype=torch.float32, device=DEVICE)
        result = compose_warp_then_matrix(warp, identity)
        torch.testing.assert_close(result.xd, warp.xd, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.yd, warp.yd, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.zd, warp.zd, atol=1e-5, rtol=1e-5)

    def test_zero_warp_with_translation(self):
        """Zero warp + translation matrix = pure translation displacement."""
        warp = _make_zero_warp()
        mat = torch.eye(4, dtype=torch.float32, device=DEVICE)
        mat[0, 3] = 3.0  # translate x by 3 voxels
        result = compose_warp_then_matrix(warp, mat)
        # Every voxel should have xd=3
        torch.testing.assert_close(
            result.xd,
            torch.full(SHAPE, 3.0, device=DEVICE),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            result.yd,
            torch.zeros(SHAPE, device=DEVICE),
            atol=1e-5,
            rtol=1e-5,
        )


# ---------------------------------------------------------------------------
# Tests: compose_matrix_then_warp
# ---------------------------------------------------------------------------


class TestComposeMatrixThenWarp:
    def test_identity_matrix_preserves_warp(self):
        warp = _make_small_warp()
        identity = torch.eye(4, dtype=torch.float32, device=DEVICE)
        result = compose_matrix_then_warp(identity, warp, DEVICE)
        torch.testing.assert_close(result.xd, warp.xd, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.yd, warp.yd, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.zd, warp.zd, atol=1e-5, rtol=1e-5)

    def test_zero_warp_with_translation(self):
        """Identity warp + matrix with translation: displacement = translation."""
        warp = _make_zero_warp()
        mat = torch.eye(4, dtype=torch.float32, device=DEVICE)
        mat[1, 3] = 2.0  # translate y by 2 voxels
        result = compose_matrix_then_warp(mat, warp, DEVICE)
        # The warp is zero so sampling it at translated coords gives zero displacement.
        # Result displacement = matrix @ x - x = translation
        torch.testing.assert_close(
            result.yd,
            torch.full(SHAPE, 2.0, device=DEVICE),
            atol=1e-5,
            rtol=1e-5,
        )


# ---------------------------------------------------------------------------
# Tests: compose_warp_then_warp
# ---------------------------------------------------------------------------


class TestComposeWarpThenWarp:
    def test_identity_warp_composition(self):
        """Composing with a zero (identity) warp preserves the original."""
        warp_a = _make_small_warp()
        warp_b = _make_zero_warp()
        result = compose_warp_then_warp(warp_a, warp_b)
        # B is zero, so sampling B at warped coords gives zero -> result = A
        torch.testing.assert_close(result.xd, warp_a.xd, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.yd, warp_a.yd, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.zd, warp_a.zd, atol=1e-5, rtol=1e-5)

    def test_two_zero_warps(self):
        """Composing two identity warps gives identity."""
        warp_a = _make_zero_warp()
        warp_b = _make_zero_warp()
        result = compose_warp_then_warp(warp_a, warp_b)
        torch.testing.assert_close(
            result.xd,
            torch.zeros(SHAPE, device=DEVICE),
            atol=1e-6,
            rtol=0,
        )

    def test_composition_not_commutative(self):
        """Warp composition is generally not commutative."""
        warp_a = _make_small_warp(scale=0.5)
        torch.manual_seed(99)
        warp_b = NonlinearWarp(
            xd=torch.randn(SHAPE, device=DEVICE) * 0.5,
            yd=torch.randn(SHAPE, device=DEVICE) * 0.5,
            zd=torch.randn(SHAPE, device=DEVICE) * 0.5,
            header_info={"affine": _identity_affine()},
        )
        ab = compose_warp_then_warp(warp_a, warp_b)
        ba = compose_warp_then_warp(warp_b, warp_a)
        # They should NOT be equal in general
        assert not torch.allclose(ab.xd, ba.xd, atol=1e-4)


# ---------------------------------------------------------------------------
# Tests: compose_chain
# ---------------------------------------------------------------------------


class TestComposeChain:
    def test_empty_chain_raises(self):
        with pytest.raises(ValueError, match="Empty transform chain"):
            compose_chain([], SHAPE, _identity_affine(), DEVICE)

    def test_single_identity_affine(self):
        xform = _make_affine_transform()
        result = compose_chain([xform], SHAPE, _identity_affine(), DEVICE, verb=0)
        assert result.shape == SHAPE
        # Identity affine -> zero displacement
        torch.testing.assert_close(
            result.xd,
            torch.zeros(SHAPE, device=DEVICE),
            atol=1e-5,
            rtol=0,
        )

    def test_single_zero_warp(self):
        """A single zero warp in voxel units goes through prepare_warp_for_grid (needs nifti_mm)."""
        # For compose_chain, warps need to be in nifti_mm so prepare_warp_for_grid works.
        aff = _identity_affine()
        warp = _make_zero_warp(units="nifti_mm", affine=aff)
        result = compose_chain([warp], SHAPE, aff, DEVICE, verb=0)
        assert result.shape == SHAPE
        # Zero mm displacements -> zero voxel displacements
        assert result.xd.abs().max().item() < 1e-5

    def test_two_affines_compose(self):
        """Two translation affines should add their translations."""
        mat1 = torch.eye(4, dtype=torch.float32, device=DEVICE)
        mat1[0, 3] = 1.0
        mat2 = torch.eye(4, dtype=torch.float32, device=DEVICE)
        mat2[0, 3] = 2.0
        xform1 = _make_affine_transform(mat1)
        xform2 = _make_affine_transform(mat2)
        result = compose_chain([xform1, xform2], SHAPE, _identity_affine(), DEVICE, verb=0)
        # Net translation should be 3.0 in x
        # Check center voxel
        mid = SHAPE[0] // 2
        assert abs(result.xd[mid, mid, mid].item() - 3.0) < 1e-4

    def test_affine_and_inverse_cancel(self):
        """Composing a translation with its inverse should give near-zero displacement."""
        mat = torch.eye(4, dtype=torch.float32, device=DEVICE)
        mat[0, 3] = 2.5
        mat[1, 3] = -1.5
        mat_inv = torch.linalg.inv(mat)
        xform = _make_affine_transform(mat)
        xform_inv = _make_affine_transform(mat_inv)
        result = compose_chain([xform, xform_inv], SHAPE, _identity_affine(), DEVICE, verb=0)
        assert result.xd.abs().max().item() < 1e-4
        assert result.yd.abs().max().item() < 1e-4
        assert result.zd.abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# Tests: prepare_warp_for_grid
# ---------------------------------------------------------------------------


class TestPrepareWarpForGrid:
    def test_same_grid_no_resample(self):
        """When warp and target grids match, warp values are converted but not resampled."""
        aff = _identity_affine()
        warp = _make_zero_warp(units="nifti_mm", affine=aff)
        result = prepare_warp_for_grid(warp, SHAPE, aff, DEVICE, verb=0)
        assert result.units == "voxels"
        assert result.shape == SHAPE
        assert result.xd.abs().max().item() < 1e-6

    def test_wrong_units_raises(self):
        warp = _make_zero_warp(units="voxels")
        with pytest.raises(AssertionError, match="NIfTI mm"):
            prepare_warp_for_grid(warp, SHAPE, _identity_affine(), DEVICE)

    def test_different_grid_resamples(self):
        """Resampling to a different-sized grid should produce correct output shape."""
        aff = _identity_affine()
        warp = _make_zero_warp(shape=(8, 8, 8), units="nifti_mm", affine=aff)
        target_shape = (10, 10, 10)
        # Different shape -> needs resample
        result = prepare_warp_for_grid(warp, target_shape, aff, DEVICE, verb=0)
        assert result.shape == target_shape
        assert result.units == "voxels"


# ---------------------------------------------------------------------------
# Tests: apply_composed_warp
# ---------------------------------------------------------------------------


class TestApplyComposedWarp:
    def test_identity_warp_preserves_volume(self):
        """Zero displacement should return the source volume (approximately)."""
        torch.manual_seed(123)
        source = torch.rand(SHAPE, dtype=torch.float32, device=DEVICE)
        warp = _make_zero_warp()
        aff = _identity_affine()
        # Use linear interp for speed in tests
        result = apply_composed_warp(source, warp, aff, aff, interp="linear")
        assert result.shape == SHAPE
        # Interior voxels should match well (edges may have boundary effects)
        interior = slice(2, 6)
        torch.testing.assert_close(
            result[interior, interior, interior],
            source[interior, interior, interior],
            atol=1e-4,
            rtol=1e-4,
        )

    def test_translation_warp_shifts_data(self):
        """A constant displacement should shift the sampled data."""
        source = torch.zeros(SHAPE, dtype=torch.float32, device=DEVICE)
        source[4, 4, 4] = 100.0  # point source
        aff = _identity_affine()
        # Displace by 1 voxel in x
        warp = NonlinearWarp(
            xd=torch.full(SHAPE, 1.0, device=DEVICE),
            yd=torch.zeros(SHAPE, device=DEVICE),
            zd=torch.zeros(SHAPE, device=DEVICE),
            header_info={"affine": aff.copy()},
        )
        result = apply_composed_warp(source, warp, aff, aff, interp="linear")
        # The peak should appear shifted: at (4,4,3) result should pick up the
        # source at (4,4,4+1)=5, so result[4,4,3] should sample source[4,4,4]
        # (pull mapping: result[i] = source[i + disp])
        assert result[4, 4, 3].item() > 50.0


# ---------------------------------------------------------------------------
# Tests: _regrid_to_dxyz
# ---------------------------------------------------------------------------


class TestRegridToDxyz:
    def test_same_voxel_size(self):
        """dxyz matching current voxel size should preserve shape."""
        aff = _identity_affine(voxel_size=2.0)
        new_shape, new_aff = _regrid_to_dxyz(SHAPE, aff, dxyz=2.0)
        assert new_shape == SHAPE

    def test_halving_voxel_size(self):
        """Halving voxel size should roughly double grid dimensions."""
        aff = _identity_affine(voxel_size=2.0)
        new_shape, new_aff = _regrid_to_dxyz(SHAPE, aff, dxyz=1.0)
        # 8 voxels * 2mm = 16mm FOV, at 1mm -> 16 voxels
        assert new_shape == (16, 16, 16)
        # New voxel size should be 1.0
        new_voxel_sizes = np.sqrt((new_aff[:3, :3] ** 2).sum(axis=0))
        np.testing.assert_allclose(new_voxel_sizes, 1.0, atol=1e-10)

    def test_doubling_voxel_size(self):
        """Doubling voxel size should roughly halve grid dimensions."""
        aff = _identity_affine(voxel_size=2.0)
        new_shape, new_aff = _regrid_to_dxyz(SHAPE, aff, dxyz=4.0)
        # 8 voxels * 2mm = 16mm, at 4mm -> 4 voxels
        assert new_shape == (4, 4, 4)

    def test_fov_center_preserved(self):
        """FOV center should be preserved after regridding."""
        aff = _identity_affine(voxel_size=2.0, origin=(-10.0, -10.0, -10.0))
        old_center = aff[:3, 3] + aff[:3, :3] @ ((np.array([8, 8, 8]) - 1) * 0.5)

        new_shape, new_aff = _regrid_to_dxyz(SHAPE, aff, dxyz=1.0)
        new_shape_ijk = np.array([new_shape[2], new_shape[1], new_shape[0]])
        new_center = new_aff[:3, 3] + new_aff[:3, :3] @ ((new_shape_ijk - 1) * 0.5)

        np.testing.assert_allclose(new_center, old_center, atol=1e-10)


# ---------------------------------------------------------------------------
# Tests: load_affine_1D
# ---------------------------------------------------------------------------


class TestLoadAffine1D:
    def test_load_identity(self):
        """Loading an identity matrix from a .1D file."""
        content = "1 0 0 0 0 1 0 0 0 0 1 0\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".1D", delete=False) as f:
            f.write(content)
            f.flush()
            path = f.name
        try:
            aff = _identity_affine()
            result = load_affine_1D(path, aff, device=DEVICE)
            assert isinstance(result, AffineTransform)
            assert result.matrices.shape == (1, 4, 4)
            # Identity DICOM matrix -> identity voxel matrix
            torch.testing.assert_close(
                result.matrices[0],
                torch.eye(4, dtype=torch.float32),
                atol=1e-5,
                rtol=1e-5,
            )
        finally:
            os.unlink(path)

    def test_load_multi_row(self):
        """Loading multiple time points."""
        lines = "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".1D", delete=False) as f:
            f.write(lines)
            f.flush()
            path = f.name
        try:
            result = load_affine_1D(path, _identity_affine(), device=DEVICE)
            assert result.matrices.shape[0] == 2
            assert result.is_time_dependent
        finally:
            os.unlink(path)

    def test_bad_column_count_raises(self):
        """Wrong number of columns should raise ValueError."""
        content = "1 0 0 0 0\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".1D", delete=False) as f:
            f.write(content)
            f.flush()
            path = f.name
        try:
            with pytest.raises(ValueError, match="Expected 12"):
                load_affine_1D(path, _identity_affine(), device=DEVICE)
        finally:
            os.unlink(path)

    def test_debug_mode_runs(self):
        """Debug mode should run without error."""
        content = "1 0 0 0 0 1 0 0 0 0 1 0\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".1D", delete=False) as f:
            f.write(content)
            f.flush()
            path = f.name
        try:
            result = load_affine_1D(path, _identity_affine(), device=DEVICE, debug=True)
            assert result.matrices.shape == (1, 4, 4)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Tests: compose_chain with time-dependent affines
# ---------------------------------------------------------------------------


class TestComposeChainTimeDep:
    def test_time_dependent_affine(self):
        """Time-dependent affine should use the correct time index."""
        mats = torch.stack([torch.eye(4), torch.eye(4)], dim=0).float()
        mats[0, 0, 3] = 1.0  # t=0: translate x by 1
        mats[1, 0, 3] = 5.0  # t=1: translate x by 5
        xform = AffineTransform(matrices=mats, base_affine=_identity_affine())

        r0 = compose_chain([xform], SHAPE, _identity_affine(), DEVICE, time_idx=0, verb=0)
        r1 = compose_chain([xform], SHAPE, _identity_affine(), DEVICE, time_idx=1, verb=0)

        mid = SHAPE[0] // 2
        assert abs(r0.xd[mid, mid, mid].item() - 1.0) < 1e-4
        assert abs(r1.xd[mid, mid, mid].item() - 5.0) < 1e-4


class TestAffineFastPath:
    """The affine-only fast path must reproduce the field path (compose_chain +
    apply_composed_warp) it replaces, including cross-grid (oblique↔cardinal) and
    per-volume (time-dependent) affine chains."""

    def _chain(self, device, T):
        def rot(ang_deg, tx):
            a = np.deg2rad(ang_deg)
            c, s = np.cos(a), np.sin(a)
            M = torch.eye(4)
            M[1, 1] = c
            M[1, 2] = -s
            M[2, 1] = s
            M[2, 2] = c
            M[0, 3] = tx
            return M

        static = AffineTransform(matrices=rot(7.0, 0.6)[None].to(device))  # 1 matrix
        pervol = AffineTransform(
            matrices=torch.stack([rot(0.5 * t, 0.1 * t) for t in range(T)]).to(device)
        )  # T matrices → time-dependent
        return [static, pervol]

    def test_matches_field_path_4d_cross_grid(self):
        dev = DEVICE
        torch.manual_seed(0)
        nz, ny, nx = 10, 12, 11
        T = 4
        src4d = torch.stack([torch.randn(nz, ny, nx) for _ in range(T)]).to(dev)
        out_shape = (nz, ny, nx)
        # oblique source, cardinal output → exercises the cardinal grid conversion
        src_aff = np.eye(4)
        src_aff[:3, :3] = np.array([[2.0, 0, 0], [0, 2.0, -0.3], [0, 0.3, 2.0]])
        out_aff = np.diag([2.0, 2.0, 2.0, 1.0])
        tf = self._chain(dev, T)

        field = torch.stack(
            [
                apply_composed_warp(
                    src4d[t],
                    compose_chain(tf, out_shape, out_aff, dev, time_idx=t, interp="wsinc5", verb=0),
                    src_aff,
                    out_aff,
                    interp="wsinc5",
                )
                for t in range(T)
            ]
        )
        fast = torch.stack(
            _apply_affine_chain_batched(
                tf, src4d, True, 0, T, src_aff, out_aff, out_shape, "wsinc5", False, dev
            )
        )
        assert fast.shape == field.shape
        assert torch.allclose(fast, field, atol=1e-4)

    def test_time_range_subset(self):
        dev = DEVICE
        torch.manual_seed(1)
        nz, ny, nx = 8, 8, 8
        T = 6
        src4d = torch.randn(T, nz, ny, nx).to(dev)
        aff = np.diag([2.0, 2.0, 2.0, 1.0])
        tf = self._chain(dev, T)
        # frames 2..4 only; result must equal the full-run frames 2..4
        sub = _apply_affine_chain_batched(
            tf, src4d, True, 2, 5, aff, aff, (nz, ny, nx), "cubic", False, dev
        )
        full = _apply_affine_chain_batched(
            tf, src4d, True, 0, T, aff, aff, (nz, ny, nx), "cubic", False, dev
        )
        assert len(sub) == 3
        for k, t in enumerate(range(2, 5)):
            assert torch.allclose(sub[k], full[t], atol=1e-5)


# ---------------------------------------------------------------------------
# Warp mm round-trip convention (DICOM on disk; save<->load is identity)
# ---------------------------------------------------------------------------


class TestWarpMmRoundtrip:
    """save_warp_field(units='mm') writes AFNI DICOM-mm and round-trips cleanly.

    Regression for the bug where FFS wrote RAS-mm while load_warp assumed
    DICOM-mm, double-flipping x,y (3dQwarp on the same data showed inverted x,y).
    """

    def _aff(self):
        # Radiological-ish cardinal affine (negative x,y diagonal), like an EPI.
        return np.array(
            [[-3.0, 0, 0, 90.0], [0, -3.0, 0, 90.0], [0, 0, 3.0, -40.0], [0, 0, 0, 1.0]]
        )

    def test_save_load_roundtrip_is_identity(self):
        from fastfuncstuff.processing.io import save_warp_field

        aff = self._aff()
        xd = torch.full((6, 7, 8), 2.0)
        yd = torch.full((6, 7, 8), 1.0)
        zd = torch.full((6, 7, 8), 0.5)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.nii.gz")
            save_warp_field(xd, yd, zd, p, header_info={"affine": aff}, units="mm")
            w = load_warp(p, units="mm")
            vx, vy, vz = _nifti_mm_to_voxels(w.xd, w.yd, w.zd, aff)
        assert torch.allclose(vx, xd, atol=1e-4)
        assert torch.allclose(vy, yd, atol=1e-4)
        assert torch.allclose(vz, zd, atol=1e-4)

    def test_on_disk_is_dicom_mm(self):
        """On disk x,y are DICOM (negated vs RAS); z matches RAS."""
        import nibabel as nib

        from fastfuncstuff.processing.io import save_warp_field

        aff = self._aff()  # rs diag = (-3, -3, 3)
        xd = torch.full((6, 7, 8), 2.0)  # +2 vox
        yd = torch.full((6, 7, 8), 1.0)
        zd = torch.full((6, 7, 8), 0.5)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.nii.gz")
            save_warp_field(xd, yd, zd, p, header_info={"affine": aff}, units="mm")
            arr = np.asarray(nib.load(p).dataobj)  # (nx,ny,nz,3)
        # RAS-mm would be (-6, -3, 1.5); DICOM negates x,y -> (+6, +3, 1.5).
        assert np.allclose(arr[..., 0], 6.0, atol=1e-3)
        assert np.allclose(arr[..., 1], 3.0, atol=1e-3)
        assert np.allclose(arr[..., 2], 1.5, atol=1e-3)


def test_warp_after_affine_is_sampled_on_its_own_grid_not_the_masters(tmp_path):
    """'MATRIX WARP' where the WARP lives in source space and the master is smaller.

    The affine carries master points to source positions OUTSIDE the master's box.
    The warp must be read there from its own grid; resampling it onto the master
    first clamped those reads to the master's border and silently dropped the warp
    (subject->MNI: a frontal pole the warp had pulled in came back out 10 mm).
    Reference: warp the source on its own grid, then apply the matrix alone --
    the same transform, interpolated twice.
    """
    nib = pytest.importorskip("nibabel")
    from fastfuncstuff.processing.affine import save_matrix_1D
    from fastfuncstuff.processing.io import load_image, save_warp_field
    from fastfuncstuff.processing.nwarpforge import nwarpforge

    cpu = torch.device("cpu")
    src_aff = np.diag([2.0, 2.0, 2.0, 1.0])
    src_aff[:3, 3] = -40.0
    n = 40
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, dtype=torch.float32),) * 3, indexing="ij")
    src = 100 + 50 * torch.sin(xx / 3.0) + 20 * torch.cos(yy / 5.0)
    sp = tmp_path / "src.nii.gz"
    nib.save(nib.Nifti1Image(src.permute(2, 1, 0).numpy(), src_aff), sp)
    _, sinfo = load_image(sp, device=cpu)

    # Master: the same 2 mm lattice but only y in [-40, 0) mm -- source y >= 0 is outside.
    mst_aff = src_aff.copy()
    mp = tmp_path / "master.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((n, n // 2, n), np.float32), mst_aff), mp)

    # Warp on the source grid: a 3-voxel x shove in a blob at source y ~ +16 mm.
    blob = torch.exp(-(((xx - 20) / 5) ** 2 + ((yy - 28) / 4) ** 2 + ((zz - 20) / 5) ** 2))
    wp = tmp_path / "w_WARP.nii.gz"
    save_warp_field(3.0 * blob, torch.zeros_like(blob), torch.zeros_like(blob), wp,
                    header_info=sinfo, units="mm")  # fmt: skip

    # base->source: +24 mm in y (DICOM y is -RAS y, so -24 in the aff12's frame).
    m = torch.eye(4)
    m[1, 3] = 12.0  # voxels
    from fastfuncstuff.processing.affine import voxel_matrix_to_dicom

    ap = tmp_path / "m.aff12.1D"
    save_matrix_1D(voxel_matrix_to_dicom(m, mst_aff, src_aff), ap)

    chain = tmp_path / "chain.nii.gz"
    nwarpforge(str(sp), [str(ap), str(wp)], str(chain), master_path=str(mp),
               interp="linear", device=cpu, verb=0, auto_pad=False)  # fmt: skip
    own = tmp_path / "own.nii.gz"
    nwarpforge(str(sp), [str(wp)], str(own), master_path=str(sp),
               interp="linear", device=cpu, verb=0, auto_pad=False)  # fmt: skip
    two = tmp_path / "two.nii.gz"
    nwarpforge(str(own), [str(ap)], str(two), master_path=str(mp),
               interp="linear", device=cpu, verb=0, auto_pad=False)  # fmt: skip

    got = np.asarray(nib.load(chain).dataobj)
    ref = np.asarray(nib.load(two).dataobj)
    plain = tmp_path / "plain.nii.gz"
    nwarpforge(str(sp), [str(ap)], str(plain), master_path=str(mp),
               interp="linear", device=cpu, verb=0, auto_pad=False)  # fmt: skip
    affine_only = np.asarray(nib.load(plain).dataobj)
    inner = (slice(3, -3), slice(3, -3), slice(3, -3))
    # The warp must have done something here, or the test proves nothing.
    assert np.abs(ref - affine_only)[inner].max() > 20
    # Linear-twice vs linear-once: small, not the size of the dropped warp.
    assert np.abs(got - ref)[inner].max() < 5


def test_static_warp_after_per_volume_affine_keeps_its_own_grid(tmp_path):
    """afni_proc order: '... volreg.aff12.1D(per-volume) blip_WARP' onto a smaller master.

    A static run AFTER a time-dependent transform used to be pre-collapsed onto the
    master grid, then read per frame at the moved positions with clamping at the
    master's border -- the same bounding-box loss as an affine-then-warp chain. Each
    frame must match the one-volume chain run with that frame's matrix.
    """
    nib = pytest.importorskip("nibabel")
    from fastfuncstuff.processing.affine import save_matrix_1D, voxel_matrix_to_dicom
    from fastfuncstuff.processing.io import load_image, save_warp_field
    from fastfuncstuff.processing.nwarpforge import nwarpforge

    cpu = torch.device("cpu")
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = -40.0
    n = 40
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, dtype=torch.float32),) * 3, indexing="ij")
    vol = 100 + 50 * torch.sin(xx / 3.0) + 20 * torch.cos(yy / 5.0)
    sp = tmp_path / "src.nii.gz"
    nib.save(nib.Nifti1Image(torch.stack([vol, vol]).permute(3, 2, 1, 0).numpy(), aff), sp)
    _, sinfo = load_image(sp, device=cpu)
    mp = tmp_path / "master.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((n, n // 2, n), np.float32), aff), mp)

    blob = torch.exp(-(((xx - 20) / 5) ** 2 + ((yy - 28) / 4) ** 2 + ((zz - 20) / 5) ** 2))
    wp = tmp_path / "blip_WARP.nii.gz"
    save_warp_field(3.0 * blob, torch.zeros_like(blob), torch.zeros_like(blob), wp,
                    header_info=sinfo, units="mm")  # fmt: skip

    rows = []
    for t, shift in enumerate((12.0, 11.0)):
        m = torch.eye(4)
        m[1, 3] = shift
        one = tmp_path / f"m{t}.aff12.1D"
        save_matrix_1D(voxel_matrix_to_dicom(m, aff, aff), one)
        rows.append(np.loadtxt(one).reshape(-1))
    motion = tmp_path / "motion.aff12.1D"
    np.savetxt(motion, np.stack(rows))

    out = tmp_path / "series.nii.gz"
    nwarpforge(str(sp), [str(motion), str(wp)], str(out), master_path=str(mp),
               interp="linear", device=cpu, verb=0, auto_pad=False)  # fmt: skip
    got = np.asarray(nib.load(out).dataobj)
    inner = (slice(3, -3), slice(3, -3), slice(3, -3))
    for t in range(2):
        ref_p = tmp_path / f"ref{t}.nii.gz"
        nwarpforge(f"{sp}[{t}]", [str(tmp_path / f"m{t}.aff12.1D"), str(wp)], str(ref_p),
                   master_path=str(mp), interp="linear", device=cpu, verb=0,
                   auto_pad=False)  # fmt: skip
        ref = np.asarray(nib.load(ref_p).dataobj).squeeze()
        np.testing.assert_allclose(got[..., t][inner], ref[inner], atol=1e-2)


def test_nwarpforge_composes_at_full_fp32_even_after_a_solver_enabled_tf32(tmp_path, monkeypatch):
    """Solvers leave float32 matmul at 'high' (TF32) process-wide; a transform applied
    later in the same process (the -allineate rebuild, a batch) inherited it and lost
    ~0.1 voxel of coordinate precision. nwarpforge must run at 'highest' and hand
    the caller's setting back."""
    nib = pytest.importorskip("nibabel")
    import fastfuncstuff.processing.nwarpforge as nf

    seen = []
    real = nf.compose_chain

    def spy(*a, **k):
        seen.append(torch.get_float32_matmul_precision())
        return real(*a, **k)

    monkeypatch.setattr(nf, "compose_chain", spy)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    sp = tmp_path / "s.nii.gz"
    nib.save(nib.Nifti1Image(np.random.rand(8, 8, 8).astype(np.float32), aff), sp)
    wp = tmp_path / "w_WARP.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8, 1, 3), np.float32), aff), wp)
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        nf.nwarpforge(str(sp), [str(wp)], str(tmp_path / "o.nii.gz"),
                      device=torch.device("cpu"), verb=0)  # fmt: skip
        assert seen and set(seen) == {"highest"}
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(before)


def _rigid_aff12(tmp_path):
    """A 7° rotation + shift as an .aff12.1D, written straight in DICOM mm."""
    from fastfuncstuff.processing.affine import save_matrix_1D

    a = np.deg2rad(7.0)
    m = np.eye(4)
    m[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    m[:3, 3] = [3.0, -2.0, 1.5]
    p = tmp_path / "m.aff12.1D"
    save_matrix_1D(torch.from_numpy(m).float(), p)
    return p


def test_inv_matrix_is_the_exact_inverse_on_an_oblique_grid(tmp_path):
    # The grid conversion is a similarity, so inverting in mm first must agree with
    # inverting the converted voxel matrix -- on an oblique output grid too.
    from fastfuncstuff.processing.nwarpforge import load_affine_1D

    p = _rigid_aff12(tmp_path)
    b = np.deg2rad(12.0)
    out_aff = np.eye(4)
    out_aff[:3, :3] = 1.5 * np.array(
        [[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]
    )
    out_aff[:3, 3] = [-30.0, 20.0, -10.0]
    fwd = load_affine_1D(p, out_aff).matrices[0].double()
    inv = load_affine_1D(p, out_aff, inverse=True).matrices[0].double()
    assert torch.allclose(fwd @ inv, torch.eye(4, dtype=torch.float64), atol=1e-5)


def test_chain_through_a_matrix_and_its_inv_returns_the_source(tmp_path):
    nib = pytest.importorskip("nibabel")
    from fastfuncstuff.processing.nwarpforge import nwarpforge

    n = 24
    zz, yy, xx = np.meshgrid(*(np.arange(n, dtype=np.float32),) * 3, indexing="ij")
    src = (100 + 50 * np.sin(xx / 3.0) + 20 * np.cos(yy / 4.0)).transpose(2, 1, 0)
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = -24.0
    sp = tmp_path / "src.nii.gz"
    nib.save(nib.Nifti1Image(src, aff), sp)
    m = str(_rigid_aff12(tmp_path))
    out = tmp_path / "o.nii.gz"
    nwarpforge(str(sp), [m, f"INV({m})"], str(out), master_path=str(sp), interp="linear",
               device=torch.device("cpu"), verb=0, auto_pad=False)  # fmt: skip
    got = np.asarray(nib.load(out).dataobj)
    # Interior only: the round trip is the identity, so no edge resampling either.
    inner = (slice(2, -2),) * 3
    np.testing.assert_allclose(got[inner], src[inner], rtol=1e-4, atol=1e-2)


def test_split_inv_parses_the_afni_form():
    from fastfuncstuff.processing.nwarpforge import split_inv

    assert split_inv("INV(a.aff12.1D)") == ("a.aff12.1D", True)
    assert split_inv("a.aff12.1D") == ("a.aff12.1D", False)
    with pytest.raises(ValueError, match="malformed"):
        split_inv("INV(a.aff12.1D")


def test_inv_pulls_back_onto_an_oblique_source_grid_without_a_frame_slip(tmp_path):
    """EPI (oblique slab) -> anat grid through M, then back onto the EPI grid
    through INV(M). The forward leg has the matrix's base as output; the return leg
    has its SOURCE as output, which no chain did before INV(). On oblique grids with
    different origins a cardinal-frame mistake there is a fixed mm shift
    (project_aff12_base_grid), so the round trip must land on the original voxels."""
    nib = pytest.importorskip("nibabel")
    from fastfuncstuff.processing.nwarpforge import nwarpforge

    cpu = torch.device("cpu")
    n = 32
    zz, yy, xx = np.meshgrid(*(np.arange(n, dtype=np.float32),) * 3, indexing="ij")
    epi = (100 + 40 * np.sin(xx / 4.0) + 30 * np.cos(yy / 5.0) + 20 * np.sin(zz / 3.0)).transpose(
        2, 1, 0
    )
    b = np.deg2rad(15.0)
    epi_aff = np.eye(4)
    epi_aff[:3, :3] = 2.0 * np.array(
        [[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]
    )
    epi_aff[:3, 3] = [-30.0, -20.0, -25.0]
    ep = tmp_path / "epi.nii.gz"
    nib.save(nib.Nifti1Image(epi, epi_aff), ep)
    anat_aff = np.diag([1.0, 1.0, 1.0, 1.0])
    anat_aff[:3, 3] = [-45.0, -50.0, -45.0]
    ap = tmp_path / "anat_grid.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((90, 100, 90), np.float32), anat_aff), ap)
    m = str(_rigid_aff12(tmp_path))

    fwd = tmp_path / "fwd.nii.gz"
    nwarpforge(str(ep), [m], str(fwd), master_path=str(ap), interp="linear",
               device=cpu, verb=0, auto_pad=False)  # fmt: skip
    back = tmp_path / "back.nii.gz"
    nwarpforge(str(fwd), [f"INV({m})"], str(back), master_path=str(ep), interp="linear",
               device=cpu, verb=0, auto_pad=False)  # fmt: skip
    got = np.asarray(nib.load(back).dataobj)
    inner = (slice(6, -6),) * 3
    # Measured: median 0.19 / p99 0.60 (two linear resamples); with the return grid's
    # header slipped 1 mm (half an EPI voxel), median 3.6 / p99 5.3.
    err = np.abs(got[inner] - epi[inner])
    assert np.median(err) < 0.5 and np.percentile(err, 99) < 2.0, (np.median(err), err.max())
