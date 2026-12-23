"""
Comprehensive tests for GLM core functionality.

Tests cover:
- Basic GLM fitting (OLS)
- Design matrix construction
- Statistical tests (t-stats, F-stats)
- R² computation
- Edge cases and numerical stability
"""

import numpy as np
import pytest
import torch

from fastfuncstuff.glm.core import (
    construct_polynomial_matrix,
    fit_glm,
    orthogonalize_design,
    percent_bold_change,
)


class TestBasicGLM:
    """Test basic GLM fitting functionality."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_simple_glm_fit(self, device):
        """Test basic GLM fit with known signal."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10
        n_regressors = 2

        # Create design matrix
        X = torch.randn(n_timepoints, n_regressors, device=device)

        # True betas
        true_betas = torch.tensor([[1.0, 2.0]] * n_voxels, device=device)

        # Generate signal with small noise
        signal = X @ true_betas.T  # (n_timepoints, n_voxels)
        noise = 0.1 * torch.randn_like(signal)
        data = (signal + noise).T  # (n_voxels, n_timepoints)

        # Fit GLM
        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # Check beta recovery
        assert results.betas.shape == (n_voxels, n_regressors)
        assert torch.allclose(results.betas, true_betas, atol=0.3)  # Allow some noise tolerance

        # Check R² is high (low noise)
        assert torch.all(results.r2 > 0.9)

    def test_glm_perfect_fit(self, device):
        """Test GLM with perfect fit (no noise)."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 5
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)

        # Perfect signal (no noise)
        signal = X @ true_betas.T
        data = signal.T

        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # Perfect recovery
        assert torch.allclose(results.betas, true_betas, atol=1e-5)

        # R² should be 1 (or very close)
        assert torch.all(results.r2 > 0.9999)

    def test_glm_single_voxel(self, device):
        """Test GLM with single voxel."""
        torch.manual_seed(42)

        n_timepoints = 50
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_beta = torch.tensor([[2.5, -1.5]], device=device)

        signal = X @ true_beta.T
        noise = 0.5 * torch.randn(n_timepoints, 1, device=device)
        data = (signal + noise).T  # (1, n_timepoints)

        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        assert results.betas.shape == (1, 2)
        assert results.r2.shape == (1,)
        assert torch.allclose(results.betas, true_beta, atol=0.5)

    def test_glm_single_regressor(self, device):
        """Test GLM with single regressor."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10

        X = torch.randn(n_timepoints, 1, device=device)
        true_betas = torch.randn(n_voxels, 1, device=device) * 2

        signal = X @ true_betas.T
        noise = 0.3 * torch.randn_like(signal)
        data = (signal + noise).T

        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        assert results.betas.shape == (n_voxels, 1)
        assert torch.allclose(results.betas, true_betas, atol=0.5)


class TestGLMStatistics:
    """Test statistical outputs from GLM."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_tstat_computation(self, device):
        """Test t-statistic computation."""
        torch.manual_seed(42)

        n_timepoints = 200
        n_voxels = 20
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)

        signal = X @ true_betas.T
        noise = 0.5 * torch.randn_like(signal)
        data = (signal + noise).T

        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # Check t-stats shape
        assert results.tstats.shape == (n_voxels, n_regressors)

        # t-stats should be finite
        assert torch.all(torch.isfinite(results.tstats))

        # For true signal, t-stats should be large
        # (|t| > 2 is roughly p < 0.05 for large df)
        mean_abs_tstat = torch.abs(results.tstats).mean()
        assert mean_abs_tstat > 2.0

    def test_fstat_computation(self, device):
        """Test F-statistic computation."""
        torch.manual_seed(42)

        n_timepoints = 150
        n_voxels = 15
        n_regressors = 4

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)

        signal = X @ true_betas.T
        noise = 0.3 * torch.randn_like(signal)
        data = (signal + noise).T

        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # F-stat is overall model significance
        assert results.fstats.shape == (n_voxels,)
        assert torch.all(torch.isfinite(results.fstats))
        assert torch.all(results.fstats >= 0)  # F-stats are non-negative

        # For signal + noise, F should be significant
        assert torch.all(results.fstats > 1.0)

    def test_r2_range(self, device):
        """Test that R² is in valid range [0, 1]."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 20
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)

        signal = X @ true_betas.T

        # Test different noise levels
        for noise_std in [0.1, 0.5, 1.0, 2.0]:
            noise = noise_std * torch.randn_like(signal)
            data = (signal + noise).T

            results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

            # R² should be in [0, 1]
            assert torch.all(results.r2 >= 0)
            assert torch.all(results.r2 <= 1)

            # Higher noise should decrease R²
            if noise_std == 0.1:
                high_r2 = results.r2.mean().item()
            elif noise_std == 2.0:
                low_r2 = results.r2.mean().item()

        assert high_r2 > low_r2

    def test_residuals_orthogonal(self, device):
        """Test that residuals are orthogonal to design matrix."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)

        signal = X @ true_betas.T
        noise = 0.5 * torch.randn_like(signal)
        data = (signal + noise).T

        # Disable polynomial detrending completely (use -1 to get no polynomial terms)
        results = fit_glm(data, X, tr=1.0, max_poly_degree=-1, verbose=False, device=device)

        # Residuals = data - predictions
        predictions = (X @ results.betas.T).T  # (n_voxels, n_timepoints)
        residuals = data - predictions

        # Check X^T @ residuals ≈ 0
        orth_check = X.T @ residuals.T  # (n_regressors, n_voxels)

        # Should be close to zero
        assert torch.abs(orth_check).max() < 1e-4


class TestGLMEdgeCases:
    """Test edge cases and numerical stability."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_glm_with_constant(self, device):
        """Test GLM with constant regressor (intercept)."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 5

        # Design with constant
        X = torch.ones(n_timepoints, 1, device=device)
        true_mean = torch.tensor([[100.0]] * n_voxels, device=device)

        signal = X @ true_mean.T
        noise = 2.0 * torch.randn_like(signal)
        data = (signal + noise).T

        # Disable polynomial detrending completely (use -1 to avoid adding constant)
        results = fit_glm(data, X, tr=1.0, max_poly_degree=-1, verbose=False, device=device)

        # Beta should estimate mean
        assert torch.allclose(results.betas, true_mean, atol=1.0)

    def test_glm_large_data(self, device):
        """Test GLM with large data (stress test)."""
        torch.manual_seed(42)

        n_timepoints = 500
        n_voxels = 1000
        n_regressors = 10

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)

        signal = X @ true_betas.T
        noise = 0.5 * torch.randn_like(signal)
        data = (signal + noise).T

        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # Should complete without error
        assert results.betas.shape == (n_voxels, n_regressors)
        assert torch.all(torch.isfinite(results.betas))
        assert torch.all(torch.isfinite(results.tstats))
        assert torch.all(torch.isfinite(results.fstats))

    def test_glm_collinear_regressors(self, device):
        """Test GLM with highly collinear regressors."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 5

        # Create collinear design
        x1 = torch.randn(n_timepoints, 1, device=device)
        x2 = x1 + 0.01 * torch.randn(n_timepoints, 1, device=device)  # Almost identical
        X = torch.cat([x1, x2], dim=1)

        data = torch.randn(n_voxels, n_timepoints, device=device)

        # Should still run (ridge regularization handles this)
        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # Results should be finite (no NaN/Inf)
        assert torch.all(torch.isfinite(results.betas))

    def test_glm_rank_deficient_min_norm_betas(self, device):
        """Exactly collinear columns give the minimum-norm betas, not a blow-up.

        Two conditions locked at a fixed onset gap make their FIR lags exact
        duplicates. The singular path used lstsq, whose only CUDA driver
        (gels) assumes full rank and returned |beta| ~1e6 for every column.
        """
        torch.manual_seed(0)
        n_timepoints, n_voxels = 505, 8
        base = torch.randn(n_timepoints, 20, device=device)
        X = torch.cat([base, base[:, :9]], dim=1)  # rank 20 / 29
        data = (X[:, :20] @ torch.randn(20, n_voxels) + 0.5 * torch.randn(n_timepoints, n_voxels)).T

        with pytest.warns(RuntimeWarning, match="rank 20 / 29"):
            results = fit_glm(data, X, tr=1.0, max_poly_degree=-1, verbose=False, device=device)

        expected = (torch.linalg.pinv(X.double()) @ data.double().T).T
        assert torch.allclose(results.betas.double(), expected, atol=1e-4)

    def test_glm_zero_variance_data(self, device):
        """Test GLM with zero-variance data (constant signal)."""
        n_timepoints = 100
        n_voxels = 5
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)

        # Constant data (no variance)
        data = torch.ones(n_voxels, n_timepoints, device=device) * 50.0

        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # R² = 1 - SS_res/SS_tot is undefined when SS_tot=0. The kernel adds
        # 1e-10 to the denominator, so constant data with ~zero residual lands
        # at r2 ~= 1. The contract worth asserting is finiteness, not a value
        # — both 0 and 1 are defensible for this degenerate case.
        assert torch.all(torch.isfinite(results.r2))

    def test_glm_different_tr_values(self, device):
        """Test that TR parameter is handled correctly."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)
        signal = X @ true_betas.T
        data = signal.T

        # Test different TRs
        for tr in [0.5, 1.0, 2.0, 3.0]:
            results = fit_glm(data, X, tr=tr, verbose=False, device=device)

            # Beta estimates shouldn't depend on TR
            assert torch.allclose(results.betas, true_betas, atol=1e-4)


class TestGLMBatchProcessing:
    """Test batch processing capabilities."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_multiple_voxel_batches(self, device):
        """Test GLM processes all voxels correctly."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)

        # Process different numbers of voxels
        for n_voxels in [1, 5, 50, 500]:
            true_betas = torch.randn(n_voxels, n_regressors, device=device)
            signal = X @ true_betas.T
            data = signal.T

            results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

            assert results.betas.shape == (n_voxels, n_regressors)
            assert results.r2.shape == (n_voxels,)
            assert results.tstats.shape == (n_voxels, n_regressors)
            assert results.fstats.shape == (n_voxels,)

    def test_batched_vs_sequential(self, device):
        """Test that batched processing gives same results as sequential."""
        torch.manual_seed(42)

        n_timepoints = 80
        n_voxels = 10
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        # Batch process
        results_batch = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # Sequential process
        betas_seq = []
        for v in range(n_voxels):
            results_single = fit_glm(data[v : v + 1], X, tr=1.0, verbose=False, device=device)
            betas_seq.append(results_single.betas)

        betas_seq = torch.cat(betas_seq, dim=0)

        # Should match
        assert torch.allclose(results_batch.betas, betas_seq, atol=1e-5)


class TestGLMResultsToSpatial:
    """Test GLMResults.to_spatial() spatial reshaping."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_to_spatial_3d(self, device):
        """Test reshaping results back to 3D spatial format."""

        torch.manual_seed(42)
        nx, ny, nz = 5, 6, 4
        n_voxels = nx * ny * nz
        n_timepoints = 100
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)
        signal = X @ true_betas.T
        data = signal.T

        results = fit_glm(data, X, tr=1.0, verbose=False, device=device)

        # Store original shape and call to_spatial
        results.original_shape = (nx, ny, nz)
        results = results.to_spatial()

        # Check shapes are now spatial
        assert results.betas.shape == (nx, ny, nz, n_regressors)
        assert results.r2.shape == (nx, ny, nz)
        assert results.tstats.shape == (nx, ny, nz, n_regressors)
        assert results.fstats.shape == (nx, ny, nz)

    def test_to_spatial_no_original_shape_warns(self, device):
        """Test that to_spatial warns when original_shape is None."""
        import warnings

        from fastfuncstuff.glm.core import GLMResults

        results = GLMResults()
        results.betas = torch.randn(100, 3)
        results.r2 = torch.randn(100)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            results.to_spatial()
            assert len(w) == 1
            assert "Original shape not stored" in str(w[0].message)


class TestGLM4DInput:
    """Test GLM with 4D spatial data input."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_4d_data_input(self, device):
        """Test GLM with 4D (nx, ny, nz, nt) data input."""
        torch.manual_seed(42)

        nx, ny, nz, n_timepoints = 5, 5, 3, 80
        n_regressors = 2

        # 4D data
        data_4d = torch.randn(nx, ny, nz, n_timepoints, device=device)
        X = torch.randn(n_timepoints, n_regressors, device=device)

        results = fit_glm(data_4d, X, tr=1.0, verbose=False, device=device)

        # Should be flattened
        n_voxels = nx * ny * nz
        assert results.betas.shape == (n_voxels, n_regressors)
        assert results.original_shape == (nx, ny, nz)

    def test_invalid_data_dimension(self, device):
        """Test that invalid data dimensions raise error."""
        X = torch.randn(100, 2, device=device)
        data_3d = torch.randn(10, 10, 100, device=device)  # Wrong 3D

        with pytest.raises(ValueError, match="must be 2D.*or 4D"):
            fit_glm(data_3d, X, tr=1.0, verbose=False, device=device)


class TestGLMMultiRun:
    """Test GLM with multiple runs."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_multi_run_fit(self, device):
        """Test GLM with list of runs."""
        torch.manual_seed(42)

        n_voxels = 50
        n_timepoints_per_run = 100
        n_regressors = 3
        n_runs = 2

        # Create data and design for each run
        data_list = [
            torch.randn(n_voxels, n_timepoints_per_run, device=device) for _ in range(n_runs)
        ]
        design_list = [
            torch.randn(n_timepoints_per_run, n_regressors, device=device) for _ in range(n_runs)
        ]

        results = fit_glm(data_list, design_list, tr=1.0, verbose=False, device=device)

        # Betas should have task regressors from all runs
        # Default behavior: n_runs * n_regressors task betas
        assert results.betas.shape[0] == n_voxels
        assert torch.all(torch.isfinite(results.betas))

    def test_multi_run_with_extra_regressors(self, device):
        """Test multi-run GLM with extra nuisance regressors."""
        torch.manual_seed(42)

        n_voxels = 30
        n_timepoints = 80
        n_task = 2
        n_extra = 3
        n_runs = 2

        data_list = [torch.randn(n_voxels, n_timepoints, device=device) for _ in range(n_runs)]
        design_list = [torch.randn(n_timepoints, n_task, device=device) for _ in range(n_runs)]
        extra_list = [torch.randn(n_timepoints, n_extra, device=device) for _ in range(n_runs)]

        results = fit_glm(
            data_list,
            design_list,
            tr=1.0,
            extra_regressors=extra_list,
            verbose=False,
            device=device,
        )

        assert results.betas.shape[0] == n_voxels
        assert torch.all(torch.isfinite(results.r2))


class TestGLMAdvancedFeatures:
    """Test advanced GLM features."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_use_double_precision(self, device):
        """Test GLM with double precision."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(data, X, tr=1.0, use_double=True, verbose=False, device=device)

        # Results should be in float64. On MPS (no float64) fit_glm honours the
        # request by transparently running the fit on CPU, so betas are still
        # float64 regardless of the requested device.
        assert results.betas.dtype == torch.float64

    def test_streaming_mode(self, device):
        """Test GLM with preload_data_to_device=False (streaming)."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 100
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        # Force data to CPU for streaming test
        data_cpu = data.cpu()

        results = fit_glm(
            data_cpu, X, tr=1.0, preload_data_to_device=False, verbose=False, device=device
        )

        assert results.betas.shape == (n_voxels, n_regressors)
        assert torch.all(torch.isfinite(results.betas))

    def test_want_residuals_and_predicted(self, device):
        """Test GLM returning residuals and predicted values."""
        torch.manual_seed(42)

        n_timepoints = 80
        n_voxels = 20
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)
        signal = X @ true_betas.T
        data = signal.T + 0.1 * torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(
            data, X, tr=1.0, want_residuals=True, want_predicted=True, verbose=False, device=device
        )

        # Should have residuals and predicted
        assert results.residuals is not None
        assert results.predicted is not None
        assert results.residuals.shape == (n_voxels, n_timepoints)
        assert results.predicted.shape == (n_voxels, n_timepoints)

    def test_partial_r2_computation(self, device):
        """Test partial R² computation."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 30
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(data, X, tr=1.0, want_r2_partial=True, verbose=False, device=device)

        # Should have partial R²
        assert results.r2_partial is not None
        # Partial R² should be in [0, 1]
        assert torch.all(results.r2_partial >= 0)
        assert torch.all(results.r2_partial <= 1)

    def test_semipartial_r2_computation(self, device):
        """Test semi-partial R² computation."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 30
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(data, X, tr=1.0, want_r2_semipartial=True, verbose=False, device=device)

        # Should have semi-partial R²
        assert results.r2_semipartial is not None
        assert torch.all(results.r2_semipartial >= 0)


class TestGLMContrasts:
    """Test GLT contrast computation."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_basic_contrast(self, device):
        """Test basic single-row contrast (t-test)."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 20
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        # Simple contrast: first regressor vs zero
        glt_labels = ["reg1_vs_zero"]
        glt_matrices = [np.array([1.0, 0.0, 0.0])]

        results = fit_glm(
            data,
            X,
            tr=1.0,
            max_poly_degree=-1,  # No polynomial to keep regressor count simple
            glt_labels=glt_labels,
            glt_matrices=glt_matrices,
            verbose=False,
            device=device,
        )

        assert results.contrast_labels == glt_labels
        assert results.contrast_betas is not None
        assert results.contrast_tstats is not None
        assert results.contrast_betas.shape == (n_voxels, 1)

    def test_difference_contrast(self, device):
        """Test difference contrast between two regressors."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 20
        n_regressors = 2

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.tensor([[5.0, 1.0]] * n_voxels, device=device)
        signal = X @ true_betas.T
        data = signal.T + 0.1 * torch.randn(n_voxels, n_timepoints, device=device)

        # Contrast: regressor 1 - regressor 2
        glt_labels = ["reg1_minus_reg2"]
        glt_matrices = [np.array([1.0, -1.0])]

        results = fit_glm(
            data,
            X,
            tr=1.0,
            max_poly_degree=-1,
            glt_labels=glt_labels,
            glt_matrices=glt_matrices,
            verbose=False,
            device=device,
        )

        # Contrast beta should be approximately 5 - 1 = 4
        mean_contrast_beta = results.contrast_betas.mean().item()
        assert abs(mean_contrast_beta - 4.0) < 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_hrf_library_running_best_matches_per_voxel_gather(monkeypatch):
    """fit_glm_hrf_library keeps a running best instead of every candidate's fit.

    The winner must be exactly the old ``argmax`` + per-voxel gather's,
    including its tie (first maximum) and NaN (argmax treats NaN as the
    maximum) behaviour.
    """
    import fastfuncstuff.glm.core as core
    from fastfuncstuff.glm.core import GLMResults, fit_glm_hrf_library

    n_voxels, n_reg, n_hrfs = 9, 3, 4
    gen = torch.Generator().manual_seed(3)
    betas = [torch.randn(n_voxels, n_reg, generator=gen) for _ in range(n_hrfs)]
    r2 = torch.rand(n_hrfs, n_voxels, generator=gen)
    r2[:, 0] = 0.5  # four-way tie
    r2[2, 1] = float("nan")  # NaN mid-way
    r2[1, 2] = r2[3, 2] = float("nan")  # two NaNs: the first one wins
    r2[0, 3] = float("nan")  # NaN first

    fits = iter(range(n_hrfs))

    def fake_fit_glm(*_args, **_kwargs):
        k = next(fits)
        res = GLMResults()
        res.betas, res.r2 = betas[k].clone(), r2[k].clone()
        res.meanvol = torch.ones(n_voxels)
        return res

    monkeypatch.setattr(core, "fit_glm", fake_fit_glm)
    monkeypatch.setattr(core, "build_task_design", lambda *a, **k: torch.zeros(10, n_reg))

    cpu = torch.device("cpu")
    best, hrf_index, r2_all = fit_glm_hrf_library(
        torch.zeros(n_voxels, 10),
        torch.zeros(200, n_reg),
        torch.zeros(n_hrfs, 20),
        tr=2.0,
        device=cpu,
        verbose=False,
    )

    # The old path, verbatim in effect.
    expected_index = torch.argmax(r2.T, dim=1)
    expected_betas = torch.stack([betas[int(h)][v] for v, h in enumerate(expected_index)])
    expected_r2 = torch.stack([r2[int(h), v] for v, h in enumerate(expected_index)])

    assert torch.equal(hrf_index, expected_index)
    assert torch.equal(best.betas, expected_betas)
    torch.testing.assert_close(best.r2, expected_r2, equal_nan=True, rtol=0, atol=0)
    assert torch.equal(r2_all.isnan(), r2.T.isnan())


class TestPolynomialMatrix:
    """Test polynomial design matrix construction."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_construct_polynomial_basic(self, device):
        """Test constructing polynomial matrix with different degrees."""
        n_timepoints = 100

        # Degree 1 (constant + linear trend)
        poly1 = construct_polynomial_matrix(n_timepoints, max_degree=1, device=device)
        assert poly1.shape == (n_timepoints, 2)  # constant + linear

        # First column should be constant (t^0 = 1)
        assert torch.allclose(poly1[:, 0], torch.ones(n_timepoints, device=device))

        # Second column should be linear (t^1 = t)
        t = torch.linspace(-1, 1, n_timepoints, device=device)
        assert torch.allclose(poly1[:, 1], t)

    def test_construct_polynomial_degree_2(self, device):
        """Test quadratic Legendre polynomial."""
        n_timepoints = 100
        poly2 = construct_polynomial_matrix(n_timepoints, max_degree=2, device=device)

        assert poly2.shape == (n_timepoints, 3)  # constant + linear + quadratic

        # Compare against a float64 reference on CPU: the production matrix is
        # numpy-float64 cast to float32, so a float32 closed form recomputed on
        # the device (esp. MPS, which has no float64) differs by ~1 ULP. atol
        # suits the float32 storage precision.
        poly2_cpu = poly2.cpu().double()
        t = torch.linspace(-1, 1, n_timepoints, dtype=torch.float64)

        # First column: constant (P0)
        assert torch.allclose(
            poly2_cpu[:, 0], torch.ones(n_timepoints, dtype=torch.float64), atol=1e-5
        )

        # Second column: linear (P1 = t)
        assert torch.allclose(poly2_cpu[:, 1], t, atol=1e-5)

        # Third column: quadratic Legendre (P2 = (3t² - 1) / 2)
        expected_p2 = (3 * t**2 - 1) / 2
        assert torch.allclose(poly2_cpu[:, 2], expected_p2, atol=1e-5)

    def test_construct_polynomial_degree_3(self, device):
        """Test cubic Legendre polynomial."""
        n_timepoints = 50
        poly3 = construct_polynomial_matrix(n_timepoints, max_degree=3, device=device)

        assert poly3.shape == (n_timepoints, 4)  # constant + linear + quadratic + cubic

        t = torch.linspace(-1, 1, n_timepoints, device=device)
        # First column: constant (P0)
        assert torch.allclose(poly3[:, 0], torch.ones(n_timepoints, device=device))
        # Second column: linear (P1 = t)
        assert torch.allclose(poly3[:, 1], t)
        # Third column: quadratic Legendre (P2 = (3t² - 1) / 2)
        expected_p2 = (3 * t**2 - 1) / 2
        assert torch.allclose(poly3[:, 2], expected_p2)
        # Fourth column: cubic Legendre (P3 = (5t³ - 3t) / 2)
        expected_p3 = (5 * t**3 - 3 * t) / 2
        assert torch.allclose(poly3[:, 3], expected_p3)

    def test_construct_polynomial_orthogonal(self, device):
        """Test that polynomial columns have controlled correlations."""
        n_timepoints = 100
        poly = construct_polynomial_matrix(n_timepoints, max_degree=3, device=device)

        # Note: Raw polynomial basis is NOT orthogonal
        # But correlations should be reasonable (not perfectly correlated)
        poly_normalized = poly / poly.norm(dim=0, keepdim=True)
        corr = poly_normalized.T @ poly_normalized

        # Diagonal should be 1
        assert torch.allclose(torch.diag(corr), torch.ones(4, device=device))

        # All correlations should be finite (not NaN or Inf)
        assert torch.all(torch.isfinite(corr))

    def test_construct_polynomial_different_lengths(self, device):
        """Test polynomial construction with different timepoint lengths."""
        for n in [10, 50, 100, 200, 1000]:
            poly = construct_polynomial_matrix(n, max_degree=2, device=device)
            assert poly.shape == (n, 3)  # constant + linear + quadratic
            assert not torch.any(torch.isnan(poly))

    def test_construct_polynomial_zero_degree(self, device):
        """Test that degree 0 returns constant column."""
        n_timepoints = 100
        poly = construct_polynomial_matrix(n_timepoints, max_degree=0, device=device)

        # Should return just constant term
        assert poly.shape == (n_timepoints, 1)
        assert torch.allclose(poly[:, 0], torch.ones(n_timepoints, device=device))


class TestOrthogonalizeDesign:
    """Test design matrix orthogonalization."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_orthogonalize_basic(self, device):
        """Test basic orthogonalization."""
        torch.manual_seed(42)

        # Task regressors
        X = torch.randn(100, 3, device=device)

        # Nuisance regressors (confounds)
        Z = torch.randn(100, 2, device=device)

        # Orthogonalize
        X_orth = orthogonalize_design(X, Z)

        # Check shape preserved
        assert X_orth.shape == X.shape

        # Check orthogonal to Z
        corr = (X_orth.T @ Z).abs()
        assert torch.all(corr < 1e-5), "X_orth should be orthogonal to Z"

    def test_orthogonalize_removes_shared_variance(self, device):
        """Test that orthogonalization removes shared variance."""
        torch.manual_seed(42)

        # Create task regressor with shared variance
        base = torch.randn(100, 1, device=device)
        X = base + 0.5 * torch.randn(100, 1, device=device)
        Z = base + 0.5 * torch.randn(100, 1, device=device)

        # Before orthogonalization, should be correlated
        corr_before = (X.T @ Z)[0, 0] / (X.norm() * Z.norm())
        assert corr_before.abs() > 0.3, "Should have correlation before orthogonalization"

        # After orthogonalization
        X_orth = orthogonalize_design(X, Z)
        corr_after = (X_orth.T @ Z).abs().max()

        assert corr_after < 1e-4, "Should have minimal correlation after orthogonalization"

    def test_orthogonalize_preserves_independent_variance(self, device):
        """Test that independent variance is largely preserved."""
        torch.manual_seed(42)

        # Create completely independent regressors
        X = torch.randn(100, 2, device=device)
        Z = torch.randn(100, 2, device=device)

        # Orthogonalize
        X_orth = orthogonalize_design(X, Z)

        # Check that X_orth is orthogonal to Z
        corr = (X_orth.T @ Z).abs().max()
        assert corr < 1e-4, "Should be orthogonal to Z"

        # Variance should be similar (independent regressors)
        var_orig = X.var(dim=0)
        var_orth = X_orth.var(dim=0)
        # Allow some difference due to removing small correlations
        assert torch.allclose(var_orig, var_orth, rtol=0.5)

    def test_orthogonalize_constant_regressor(self, device):
        """Test orthogonalizing with constant regressor (mean removal)."""
        torch.manual_seed(42)

        # Task regressor
        X = torch.randn(100, 1, device=device)

        # Constant regressor
        Z = torch.ones(100, 1, device=device)

        # Orthogonalize (this should mean-center X)
        X_orth = orthogonalize_design(X, Z)

        # Should be mean-centered
        assert torch.allclose(X_orth.mean(dim=0), torch.tensor([0.0], device=device), atol=1e-5)


class TestPercentBoldChange:
    """Test percent BOLD signal change conversion."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_percent_bold_basic(self, device):
        """Test basic percent BOLD change computation."""
        # Beta value of 1.0 with mean of 100 = 1% signal change
        betas = torch.tensor([[1.0, 2.0, 0.5]], device=device)
        meanvol = torch.tensor([100.0], device=device)

        psc = percent_bold_change(betas, meanvol)

        expected = torch.tensor([[1.0, 2.0, 0.5]], device=device)
        assert torch.allclose(psc, expected)

    def test_percent_bold_different_means(self, device):
        """Test with different mean volumes."""
        betas = torch.tensor([[10.0]], device=device)

        # Higher baseline = lower % change
        meanvol_high = torch.tensor([1000.0], device=device)
        psc_high = percent_bold_change(betas, meanvol_high)
        assert torch.allclose(psc_high, torch.tensor([[1.0]], device=device))

        # Lower baseline = higher % change
        meanvol_low = torch.tensor([100.0], device=device)
        psc_low = percent_bold_change(betas, meanvol_low)
        assert torch.allclose(psc_low, torch.tensor([[10.0]], device=device))

    def test_percent_bold_multiple_voxels(self, device):
        """Test with multiple voxels."""
        n_voxels = 50
        n_regressors = 3

        betas = torch.randn(n_voxels, n_regressors, device=device) * 10
        meanvol = torch.rand(n_voxels, device=device) * 100 + 50

        psc = percent_bold_change(betas, meanvol)

        # Check shape
        assert psc.shape == betas.shape

        # Manual check for first voxel
        expected_first = (betas[0] / meanvol[0]) * 100
        assert torch.allclose(psc[0], expected_first)

    def test_percent_bold_sign_preservation(self, device):
        """Test that sign is preserved."""
        betas = torch.tensor([[-1.0, 0.0, 1.0]], device=device)
        meanvol = torch.tensor([100.0], device=device)

        psc = percent_bold_change(betas, meanvol)

        # Sign should be preserved
        assert psc[0, 0] < 0
        assert psc[0, 1] == 0
        assert psc[0, 2] > 0


class TestGLMChunkSize:
    """Test GLM with explicit chunk_size parameter."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_glm_with_chunk_size(self, device):
        """Test that chunk_size parameter works."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 500
        n_regressors = 5

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        # Fit with explicit chunk size
        results = fit_glm(data, X, tr=2.0, chunk_size=100, verbose=False, device=device)

        assert results.betas.shape == (n_voxels, n_regressors)
        assert results.r2.shape == (n_voxels,)

    def test_glm_small_chunks(self, device):
        """Test with very small chunks."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 100
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        true_betas = torch.randn(n_voxels, n_regressors, device=device)
        data = (X @ true_betas.T).T + 0.1 * torch.randn(n_voxels, n_timepoints, device=device)

        # Fit with small chunks
        results_chunked = fit_glm(data, X, tr=2.0, chunk_size=10, verbose=False, device=device)

        # Fit without chunking
        results_full = fit_glm(data, X, tr=2.0, chunk_size=None, verbose=False, device=device)

        # Results should be identical regardless of chunk size
        assert torch.allclose(results_chunked.betas, results_full.betas, rtol=1e-4)
        assert torch.allclose(results_chunked.r2, results_full.r2, rtol=1e-4)

    def test_glm_chunk_size_larger_than_data(self, device):
        """Test when chunk_size is larger than n_voxels."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 50
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        # Chunk size larger than data
        results = fit_glm(data, X, tr=2.0, chunk_size=1000, verbose=False, device=device)

        # Should still work
        assert results.betas.shape == (n_voxels, n_regressors)


class TestGLMResidualsAndPredicted:
    """Test GLM with residuals and predicted values."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_glm_with_residuals(self, device):
        """Test that residuals are computed correctly."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(data, X, tr=2.0, want_residuals=True, verbose=False, device=device)

        assert results.residuals is not None
        assert results.residuals.shape == data.shape

        # Residuals should have mean close to zero (after accounting for design)
        assert results.residuals.abs().mean() > 0  # Should have some residuals

    def test_glm_with_predicted(self, device):
        """Test that predicted values are computed correctly."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(data, X, tr=2.0, want_predicted=True, verbose=False, device=device)

        assert results.predicted is not None
        assert results.predicted.shape == data.shape

    def test_residuals_plus_predicted_equals_data(self, device):
        """Test that residuals + predicted = original data."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(
            data,
            X,
            tr=2.0,
            want_residuals=True,
            want_predicted=True,
            verbose=False,
            device=device,
        )

        # residuals + predicted should equal data
        reconstructed = results.predicted + results.residuals
        assert torch.allclose(reconstructed, data, rtol=1e-4)

    def test_residuals_orthogonal_to_design(self, device):
        """Test that residuals are orthogonal to design matrix."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10
        n_regressors = 3

        X = torch.randn(n_timepoints, n_regressors, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(data, X, tr=2.0, want_residuals=True, verbose=False, device=device)

        # Compute correlation between residuals and design
        for i in range(n_regressors):
            for j in range(n_voxels):
                corr = torch.corrcoef(torch.stack([results.residuals[j], X[:, i]]))[0, 1]
                assert torch.abs(corr) < 0.1, "Residuals should be uncorrelated with design"


class TestGLMPolynomialRegressors:
    """Test GLM with polynomial nuisance regressors."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_glm_with_linear_trend(self, device):
        """Test GLM removes linear trend."""
        torch.manual_seed(42)

        n_timepoints = 200
        n_voxels = 20

        # Create data with strong linear trend
        t = torch.linspace(0, 1, n_timepoints, device=device)
        trend = 10 * t  # Strong upward trend
        data = trend.unsqueeze(0).repeat(n_voxels, 1)
        data += 0.1 * torch.randn(n_voxels, n_timepoints, device=device)

        # Task regressor (no relationship with trend)
        X = torch.randn(n_timepoints, 1, device=device)

        # Fit with linear detrending
        results = fit_glm(
            data,
            X,
            tr=2.0,
            max_poly_degree=1,
            want_residuals=True,
            verbose=False,
            device=device,
        )

        # Residuals should have trend removed
        # Check that residuals don't have linear trend
        t_centered = t - t.mean()
        for j in range(min(5, n_voxels)):  # Check first few voxels
            resid = results.residuals[j]
            corr = torch.corrcoef(torch.stack([resid, t_centered]))[0, 1]
            assert torch.abs(corr) < 0.2, "Linear trend should be removed"

    def test_glm_with_quadratic_trend(self, device):
        """Test GLM with quadratic detrending."""
        torch.manual_seed(42)

        n_timepoints = 200
        n_voxels = 10

        # Create data with quadratic trend
        t = torch.linspace(-1, 1, n_timepoints, device=device)
        trend = 5 * t**2  # Quadratic trend
        data = trend.unsqueeze(0).repeat(n_voxels, 1)
        data += 0.1 * torch.randn(n_voxels, n_timepoints, device=device)

        X = torch.randn(n_timepoints, 1, device=device)

        # Fit with quadratic detrending
        results = fit_glm(data, X, tr=2.0, max_poly_degree=2, verbose=False, device=device)

        # Should successfully fit
        assert results.betas.shape == (n_voxels, 1)


class TestGLMExtraRegressors:
    """Test GLM with extra nuisance regressors."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_glm_with_motion_regressors(self, device):
        """Test GLM with motion nuisance regressors."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 20
        n_task = 3
        n_motion = 6  # 6 motion parameters

        # Task regressors
        X_task = torch.randn(n_timepoints, n_task, device=device)

        # Motion regressors (simulated)
        X_motion = torch.randn(n_timepoints, n_motion, device=device) * 0.1

        # Create data influenced by motion
        motion_effect = X_motion @ torch.randn(n_motion, n_voxels, device=device)
        task_effect = X_task @ torch.randn(n_task, n_voxels, device=device)
        data = (
            motion_effect + task_effect + 0.1 * torch.randn(n_timepoints, n_voxels, device=device)
        ).T

        # Fit with motion regressors
        results = fit_glm(
            data,
            X_task,
            tr=2.0,
            extra_regressors=X_motion,
            verbose=False,
            device=device,
        )

        # Should successfully fit
        assert results.betas.shape == (n_voxels, n_task)

        # Task betas should be estimable even with motion confounds
        assert not torch.any(torch.isnan(results.betas))

    def test_glm_extra_regressors_concatenated(self, device):
        """Test extra_regressors with concatenated array."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10

        X = torch.randn(n_timepoints, 2, device=device)
        data = torch.randn(n_voxels, n_timepoints, device=device)

        # Extra regressors as single concatenated array
        extra = torch.randn(n_timepoints, 3, device=device)

        results = fit_glm(data, X, tr=2.0, extra_regressors=extra, verbose=False, device=device)

        assert results.betas.shape == (n_voxels, 2)


class TestGLMNumericalStability:
    """Test GLM numerical stability in edge cases."""

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    def test_glm_with_very_small_values(self, device):
        """Test GLM with very small data values."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10

        X = torch.randn(n_timepoints, 2, device=device)
        # Very small values
        data = torch.randn(n_voxels, n_timepoints, device=device) * 1e-6

        results = fit_glm(data, X, tr=2.0, verbose=False, device=device)

        # Should not produce NaN or Inf
        assert not torch.any(torch.isnan(results.betas))
        assert not torch.any(torch.isinf(results.betas))

    def test_glm_with_large_values(self, device):
        """Test GLM with very large data values."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10

        X = torch.randn(n_timepoints, 2, device=device)
        # Very large values
        data = torch.randn(n_voxels, n_timepoints, device=device) * 1e6

        results = fit_glm(data, X, tr=2.0, verbose=False, device=device)

        # Should not produce NaN or Inf
        assert not torch.any(torch.isnan(results.betas))
        assert not torch.any(torch.isinf(results.betas))

    def test_glm_with_mixed_scales(self, device):
        """Test GLM when regressors have very different scales."""
        torch.manual_seed(42)

        n_timepoints = 100
        n_voxels = 10

        # Regressors with different scales
        X1 = torch.randn(n_timepoints, 1, device=device) * 1e-3
        X2 = torch.randn(n_timepoints, 1, device=device) * 1e3
        X = torch.cat([X1, X2], dim=1)

        data = torch.randn(n_voxels, n_timepoints, device=device)

        results = fit_glm(data, X, tr=2.0, verbose=False, device=device)

        # Should produce reasonable results
        assert not torch.any(torch.isnan(results.betas))
        assert results.r2.min() >= 0
        assert results.r2.max() <= 1


def _ols_task_stats(X, y):
    """Reference beta and t of column 0 for a full-rank design.

    Callers compare at rtol 1e-6: fit_glm agrees to ~1e-8 in float64, and the bugs
    these tests guard against were off by 1e-2 or more.
    """
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    s2 = r @ r / (len(y) - X.shape[1])
    return b[0], b[0] / np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])


def test_zero_padded_nuisance_column_is_fitted_as_absent():
    """A run padded to the widest run's nuisance width carries all-zero columns.

    QR turned each into an arbitrary unit vector that orthogonalize_design then
    projected out of the task regressor: ffs_denoise -save_model_fit betas were off
    by ~15% of their scale on ordinary unequal-length runs (auto polort 2/1/2). The
    padding is not a regressor either, so it must not cost a degree of freedom
    (t is checked against the unpadded design) or force the pseudo-inverse path.
    """
    import warnings

    rng = np.random.default_rng(0)
    n_t = 120
    task = rng.normal(size=(n_t, 1))
    nuis = rng.normal(size=(n_t, 4))
    y = 2.0 * task[:, 0] + nuis @ rng.normal(size=4) + rng.normal(size=n_t)
    beta, t = _ols_task_stats(np.hstack([task, nuis]), y)
    padded = np.hstack([nuis[:, :2], np.zeros((n_t, 3)), nuis[:, 2:]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = fit_glm(
            data=torch.tensor(y[None]),
            design=torch.tensor(task),
            tr=2.0,
            max_poly_degree=-1,
            extra_regressors=torch.tensor(padded),
            device=torch.device("cpu"),
            use_double=True,
            verbose=False,
        )
    assert fit.betas is not None and fit.tstats is not None
    np.testing.assert_allclose(fit.betas[0, 0].item(), beta, rtol=1e-6)
    np.testing.assert_allclose(fit.tstats[0, 0].item(), t, rtol=1e-6)


def test_regressor_of_one_run_matches_the_block_diagonal_design():
    """Per-run nuisance where one run lacks a regressor (its slice is all zero)."""
    rng = np.random.default_rng(1)
    lens = [70, 60]
    task = [rng.normal(size=(n, 1)) for n in lens]
    motion = rng.normal(size=(lens[0], 2))
    ys = [2 * task[0][:, 0] + motion @ [1.0, -1.0], 2 * task[1][:, 0]]
    ys = [y + rng.normal(size=len(y)) for y in ys]
    extra = [motion, np.zeros((lens[1], 2))]
    # fit_glm block-diagonalizes every run, task included: [task 1 motion | task 1].
    blocks = [
        np.hstack([task[0], np.ones((lens[0], 1)), motion]),
        np.hstack([task[1], np.ones((lens[1], 1))]),
    ]
    X = np.zeros((sum(lens), 6))
    X[: lens[0], :4], X[lens[0] :, 4:] = blocks
    beta, t = _ols_task_stats(X, np.concatenate(ys))
    fit = fit_glm(
        data=[torch.tensor(y[None]) for y in ys],
        design=[torch.tensor(x) for x in task],
        tr=2.0,
        max_poly_degree=0,
        extra_regressors=[torch.tensor(e) for e in extra],
        device=torch.device("cpu"),
        use_double=True,
        verbose=False,
    )
    assert fit.betas is not None and fit.tstats is not None
    np.testing.assert_allclose(fit.betas[0, 0].item(), beta, rtol=1e-6)
    np.testing.assert_allclose(fit.tstats[0, 0].item(), t, rtol=1e-6)


def test_fit_glm_solves_a_crowded_tent_design_exactly():
    """Events far closer than the TR leave 13 TENT knots nearly collinear. Solved from a
    float32 X'y the betas of a real run were 9% off, where 3dDeconvolve is exact."""
    from fastfuncstuff.glm.core import fit_glm

    rng = np.random.default_rng(0)
    n_t, tr, step = 1700, 0.556, 0.033
    on = np.convolve(rng.random(int(n_t * tr / step) // 300 + 2) > 0.3, [1], "same")
    onsets = np.flatnonzero(np.repeat(on, 300)) * step
    lag = np.arange(n_t)[:, None] * tr - onsets[None, :]
    knots = np.arange(13) * tr
    tent = np.stack([np.clip(1 - np.abs(lag - k) / tr, 0, None).sum(1) for k in knots], 1)
    drift = np.polynomial.legendre.legvander(np.linspace(-1, 1, n_t), 7)
    design = np.concatenate([tent, drift], 1).astype(np.float32)
    data = (1000 + 20 * rng.normal(size=(60, n_t))).astype(np.float32)
    exact = np.linalg.lstsq(design.astype(np.float64), data.T.astype(np.float64), rcond=None)[0].T
    fit = fit_glm(
        torch.from_numpy(data),
        torch.from_numpy(design),
        tr=tr,
        max_poly_degree=-1,
        device=torch.device("cpu"),
        verbose=False,
    )
    err = np.asarray(fit.betas)[:, :13] - exact[:, :13]
    assert np.linalg.norm(err) < 1e-3 * np.linalg.norm(exact[:, :13])
