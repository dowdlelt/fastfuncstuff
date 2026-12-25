"""Tests for the memory module."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch

from fastfuncstuff import memory as memory_module
from fastfuncstuff.memory import (
    NORDIC_GPU_MAX_FRACTION,
    NORDIC_GPU_RESERVE_BYTES,
    MemoryConfig,
    _nordic_budget_from_free,
    bytes_per_voxel_arma,
    bytes_per_voxel_denoise,
    bytes_per_voxel_glm,
    bytes_per_voxel_hrf_xval,
    bytes_per_voxel_ridge,
    bytes_per_voxel_xval,
    compute_registration_candidate_batch_size,
    dyn_chunk_estimator,
    estimate_chunk_size,
    estimate_keep_on_cpu,
    estimate_nonlinear_memory_bytes,
    estimate_nordic_llr_memory,
    get_available_memory,
    get_memory_config,
    plan_nordic_llr_memory,
    reset_memory_config,
    set_memory_config,
)
from fastfuncstuff.processing.affine import batched_sample_bytes_per_point


def test_registration_candidate_batch_uses_shared_memory_budget():
    with patch("fastfuncstuff.memory.get_available_memory", return_value=52 * 1000):
        assert compute_registration_candidate_batch_size(100, 50, torch.device("cpu")) == 10


def test_registration_candidate_batch_respects_point_budget():
    """A big memory budget must not license an unbounded points-per-launch peak.

    Bug of record: the coarse search took 4096 candidates x 40k points in one
    call (12.9 GiB of coordinate scratch) because only the candidate count was
    capped.
    """
    with patch("fastfuncstuff.memory.get_available_memory", return_value=64 * 1024**3):
        assert (
            compute_registration_candidate_batch_size(
                40_000, 4096, torch.device("cpu"), bytes_per_point=80, max_points=30_000_000
            )
            == 750
        )


def test_registration_candidate_point_budget_scales_with_the_device():
    """The default budget follows the hardware, so it is not a one-GPU constant."""
    cpu = torch.device("cpu")
    with patch("fastfuncstuff.memory.get_available_memory", return_value=64 * 1024**3):
        with patch("fastfuncstuff.memory.saturating_point_count", return_value=4_000_000):
            small = compute_registration_candidate_batch_size(40_000, 4096, cpu, bytes_per_point=80)
        with patch("fastfuncstuff.memory.saturating_point_count", return_value=64_000_000):
            big = compute_registration_candidate_batch_size(40_000, 4096, cpu, bytes_per_point=80)
    assert small == 100
    assert big == 1600


def test_registration_candidate_batch_is_smaller_for_costlier_points():
    """The separable (cubic/wsinc5) sampler costs far more per point than linear."""
    cpu = torch.device("cpu")
    with patch("fastfuncstuff.memory.get_available_memory", return_value=200 * 1024**2):
        linear = compute_registration_candidate_batch_size(
            40_000, 4096, cpu, bytes_per_point=batched_sample_bytes_per_point("linear")
        )
        cubic = compute_registration_candidate_batch_size(
            40_000, 4096, cpu, bytes_per_point=batched_sample_bytes_per_point("cubic")
        )
        cubic_grad = compute_registration_candidate_batch_size(
            40_000, 4096, cpu, bytes_per_point=batched_sample_bytes_per_point("cubic", grad=True)
        )
    assert cubic_grad < cubic < linear


def test_nonlinear_memory_models_scale_and_order_engines():
    shape = (64, 64, 64)
    opti = estimate_nonlinear_memory_bytes(shape, "optiwarp")
    syn = estimate_nonlinear_memory_bytes(shape, "formwarp")
    qwarp = estimate_nonlinear_memory_bytes(shape, "qwarp")
    assert opti < syn < qwarp
    assert opti < syn
    assert estimate_nonlinear_memory_bytes((128, 64, 64), "optiwarp") == 2 * opti
    assert estimate_nonlinear_memory_bytes(shape, "qwarp", n_sources=3) > qwarp


class TestMemoryConfig:
    """Tests for MemoryConfig dataclass."""

    def test_invalid_gpu_safety_factor_high(self):
        """Test that gpu_safety_factor > 1 raises ValueError."""
        with pytest.raises(ValueError, match="gpu_safety_factor"):
            MemoryConfig(gpu_safety_factor=1.5)

    def test_invalid_gpu_safety_factor_zero(self):
        """Test that gpu_safety_factor <= 0 raises ValueError."""
        with pytest.raises(ValueError, match="gpu_safety_factor"):
            MemoryConfig(gpu_safety_factor=0.0)

    def test_invalid_gpu_safety_factor_negative(self):
        """Test that negative gpu_safety_factor raises ValueError."""
        with pytest.raises(ValueError, match="gpu_safety_factor"):
            MemoryConfig(gpu_safety_factor=-0.5)

    def test_invalid_cpu_safety_factor(self):
        """Test that invalid cpu_safety_factor raises ValueError."""
        with pytest.raises(ValueError, match="cpu_safety_factor"):
            MemoryConfig(cpu_safety_factor=0.0)

    def test_invalid_min_chunk_size(self):
        """Test that min_chunk_size < 100 raises ValueError."""
        with pytest.raises(ValueError, match="min_chunk_size"):
            MemoryConfig(min_chunk_size=50)


def test_hrf_xval_memory_scales_with_library_size():
    small = bytes_per_voxel_hrf_xval(300, 20, 5)
    library = bytes_per_voxel_hrf_xval(300, 20, 20)
    assert library > small
    assert library == (20 * (300 + 20) + 3 * 300) * 4

    many_runs = bytes_per_voxel_hrf_xval(300, 20, 20, n_runs=100, n_splits=100)
    assert many_runs > library


class TestGlobalConfig:
    """Tests for global configuration management."""

    def teardown_method(self):
        """Reset global config after each test."""
        reset_memory_config()

    def test_get_memory_config_default(self):
        """Test getting default config."""
        reset_memory_config()
        config = get_memory_config()
        assert isinstance(config, MemoryConfig)
        assert config.gpu_safety_factor == 0.5

    def test_set_memory_config(self):
        """Test setting custom config."""
        custom = MemoryConfig(gpu_safety_factor=0.8)
        set_memory_config(custom)
        config = get_memory_config()
        assert config.gpu_safety_factor == 0.8

    def test_reset_memory_config(self):
        """Test resetting config to defaults."""
        custom = MemoryConfig(gpu_safety_factor=0.8)
        set_memory_config(custom)
        reset_memory_config()
        config = get_memory_config()
        assert config.gpu_safety_factor == 0.5

    def test_env_override_gpu_safety_factor(self):
        """Test environment variable override for gpu_safety_factor."""
        reset_memory_config()
        with patch.dict(os.environ, {"FFS_GPU_SAFETY_FACTOR": "0.7"}):
            config = get_memory_config()
            assert config.gpu_safety_factor == 0.7

    def test_env_override_min_chunk_size(self):
        """Test environment variable override for min_chunk_size."""
        reset_memory_config()
        with patch.dict(os.environ, {"FFS_MIN_CHUNK_SIZE": "2000"}):
            config = get_memory_config()
            assert config.min_chunk_size == 2000

    def test_env_override_max_chunk_size_gpu(self):
        """Test environment variable override for max_chunk_size_gpu."""
        reset_memory_config()
        with patch.dict(os.environ, {"FFS_MAX_CHUNK_SIZE_GPU": "100000"}):
            config = get_memory_config()
            assert config.max_chunk_size_gpu == 100000

    def test_env_override_cpu_safety_factor(self):
        """Test environment variable override for cpu_safety_factor."""
        reset_memory_config()
        with patch.dict(os.environ, {"FFS_CPU_SAFETY_FACTOR": "0.6"}):
            config = get_memory_config()
            assert config.cpu_safety_factor == 0.6


# The planners' formulas are their own specification; restating them here would only
# fail on a deliberate change. What a caller relies on is that a bigger problem never
# plans as smaller, so a chunk sized from these can only err towards fitting.
@pytest.mark.parametrize(
    "planner,second",
    [
        (bytes_per_voxel_glm, "n_regressors"),
        (bytes_per_voxel_xval, "n_regressors"),
        (bytes_per_voxel_ridge, "n_regressors"),
        (bytes_per_voxel_denoise, "n_noise_pcs"),
        (bytes_per_voxel_arma, "n_regressors"),
    ],
)
def test_bytes_per_voxel_grows_with_the_problem(planner, second):
    base = planner(n_timepoints=200, **{second: 10})
    assert base > 0
    assert planner(n_timepoints=400, **{second: 10}) > base
    assert planner(n_timepoints=200, **{second: 40}) > base


class TestGetAvailableMemory:
    """Tests for get_available_memory function."""

    def teardown_method(self):
        """Reset global config after each test."""
        reset_memory_config()

    def test_cpu_memory(self):
        """Test CPU memory detection."""
        device = torch.device("cpu")
        result = get_available_memory(device)
        assert result > 0
        assert isinstance(result, int)

    def test_cpu_memory_with_safety_factor(self):
        """Test CPU memory with custom safety factor."""
        device = torch.device("cpu")
        result_full = get_available_memory(device, safety_factor=1.0)
        result_half = get_available_memory(device, safety_factor=0.5)
        assert result_half < result_full

    def test_cpu_memory_uses_config(self):
        """Test that CPU memory uses config default."""
        reset_memory_config()
        config = MemoryConfig(cpu_safety_factor=0.5)
        set_memory_config(config)
        device = torch.device("cpu")
        result = get_available_memory(device)
        assert result > 0

    def test_mps_memory_respects_watermark_allocated_and_empty_cache(self, monkeypatch):
        """MPS budget tracks Metal's working-set cap, live allocations, and cache flush."""
        from fastfuncstuff import utils as utils_mod

        gib = 1024**3
        emptied = []
        monkeypatch.setattr(torch.mps, "empty_cache", lambda: emptied.append(True))
        monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 20 * gib)
        monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 6 * gib)
        monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 9 * gib)
        monkeypatch.setattr(utils_mod, "host_memory_available", lambda: 16 * gib)
        monkeypatch.delenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", raising=False)
        monkeypatch.delenv("FFS_MAX_RAM_GB", raising=False)

        mps = torch.device("mps")
        # mps_free = 20 - 6 = 14 GiB; host_free = 16 + (9 - 6) = 19 GiB -> min = 14 * 0.5 = 7 GiB
        assert get_available_memory(mps, empty_cache=True) == 7 * gib
        assert len(emptied) == 1

        # empty_cache=False skips the flush
        assert get_available_memory(mps, empty_cache=False) == 7 * gib
        assert len(emptied) == 1

        # High watermark ratio < 1 tightens mps_limit: 0.5 * 20 = 10 -> 10 - 6 = 4 -> * 0.5 = 2 GiB
        monkeypatch.setenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
        assert get_available_memory(mps, empty_cache=False) == 2 * gib

        # Host RAM tighter than Metal cap wins
        monkeypatch.delenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", raising=False)
        monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 6 * gib)
        monkeypatch.setattr(utils_mod, "host_memory_available", lambda: 4 * gib)
        assert get_available_memory(mps, empty_cache=False) == 2 * gib

    def test_empty_device_cache_routes_cuda_and_mps(self, monkeypatch):
        from fastfuncstuff.memory import empty_device_cache

        calls = []
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
        monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps"))
        empty_device_cache(None)
        empty_device_cache(torch.device("cpu"))
        empty_device_cache(torch.device("cuda"))
        empty_device_cache(torch.device("mps"))
        assert calls == ["cuda", "mps"]


class TestEstimateChunkSize:
    """Tests for estimate_chunk_size function."""

    def teardown_method(self):
        """Reset global config after each test."""
        reset_memory_config()

    def test_basic_estimation(self):
        """Test basic chunk size estimation."""
        result = estimate_chunk_size(
            n_voxels=10000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
        )
        assert result > 0
        assert result <= 10000

    def test_chunk_size_respects_min(self):
        """Test that chunk size respects minimum."""
        config = MemoryConfig(min_chunk_size=5000)
        set_memory_config(config)
        result = estimate_chunk_size(
            n_voxels=100000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
        )
        assert result >= 5000

    def test_chunk_size_respects_max_cpu(self):
        """Test that chunk size respects CPU maximum."""
        config = MemoryConfig(max_chunk_size_cpu=50000)
        set_memory_config(config)
        result = estimate_chunk_size(
            n_voxels=1000000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
        )
        assert result <= 50000

    def test_chunk_size_different_operations(self):
        """Test chunk size for different operations."""
        base_params = {
            "n_voxels": 10000,
            "n_timepoints": 100,
            "n_regressors": 10,
            "device": torch.device("cpu"),
        }

        for op in ["glm", "xval", "ridge", "denoise", "arma"]:
            result = estimate_chunk_size(**base_params, operation=op)
            assert result > 0, f"Failed for operation: {op}"

    def test_chunk_size_double_precision(self):
        """Test that double precision doubles memory estimate."""
        result_single = estimate_chunk_size(
            n_voxels=100000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
            use_double=False,
        )
        result_double = estimate_chunk_size(
            n_voxels=100000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
            use_double=True,
        )
        assert result_double <= result_single

    def test_chunk_size_verbose(self, capsys):
        """Test verbose output."""
        estimate_chunk_size(
            n_voxels=10000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
            verbose=True,
        )
        captured = capsys.readouterr()
        assert "Chunk size estimation" in captured.out

    def test_chunk_size_does_not_exceed_n_voxels(self):
        """Test that chunk size doesn't exceed total voxels."""
        result = estimate_chunk_size(
            n_voxels=1000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
        )
        assert result <= 1000


class TestDynChunkEstimator:
    """Tests for dyn_chunk_estimator function."""

    def teardown_method(self):
        """Reset global config after each test."""
        reset_memory_config()

    def test_basic_estimation(self):
        """Test basic dynamic chunk estimation."""
        result = dyn_chunk_estimator(
            n_voxels=10000,
            n_timepoints=100,
            n_task_regressors=10,
            n_nuisance_regressors=5,
            device=torch.device("cpu"),
            operation="glm",
        )
        assert result > 0
        assert result <= 10000

    def test_loro_cv_strategy(self):
        """Test LORO CV strategy."""
        result = dyn_chunk_estimator(
            n_voxels=10000,
            n_timepoints=100,
            n_task_regressors=10,
            device=torch.device("cpu"),
            operation="denoise",
            cv_strategy=1,
            n_runs=5,
            streaming_stats=True,
        )
        assert result > 0

    def test_split_half_cv_strategy(self):
        """Test split-half CV strategy."""
        result = dyn_chunk_estimator(
            n_voxels=10000,
            n_timepoints=100,
            n_task_regressors=10,
            device=torch.device("cpu"),
            operation="xval",
            cv_strategy=0.5,
        )
        assert result > 0

    def test_denoise_streaming_vs_full(self):
        """Test denoise with streaming vs full accumulators."""
        base_params = {
            "n_voxels": 10000,
            "n_timepoints": 100,
            "n_task_regressors": 10,
            "n_nuisance_regressors": 20,
            "device": torch.device("cpu"),
            "operation": "denoise",
            "n_runs": 5,
            "max_components": 10,
        }

        result_streaming = dyn_chunk_estimator(**base_params, cv_strategy=1, streaming_stats=True)
        result_full = dyn_chunk_estimator(**base_params, cv_strategy=0.5, streaming_stats=False)

        assert result_streaming > 0
        assert result_full > 0

    def test_verbose_output(self, capsys):
        """Test verbose output."""
        dyn_chunk_estimator(
            n_voxels=10000,
            n_timepoints=100,
            n_task_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
            verbose=True,
        )
        captured = capsys.readouterr()
        assert "Dynamic Chunk Size Estimation" in captured.out


class TestEstimateKeepOnCpu:
    """Tests for estimate_keep_on_cpu function."""

    def teardown_method(self):
        """Reset global config after each test."""
        reset_memory_config()

    def test_force_cpu_true(self):
        """Test that force_cpu=True returns True."""
        result = estimate_keep_on_cpu(
            n_voxels=10000,
            n_timepoints_total=100,
            device=torch.device("cpu"),
            force_cpu=True,
        )
        assert result is True

    def test_small_data_on_gpu(self):
        """Test that small data doesn't force CPU."""
        result = estimate_keep_on_cpu(
            n_voxels=1000,
            n_timepoints_total=100,
            device=torch.device("cpu"),
            force_cpu=False,
            data_threshold_gb=100.0,
        )
        assert result is False

    def test_large_data_forces_cpu(self):
        """Test that large data forces CPU storage."""
        result = estimate_keep_on_cpu(
            n_voxels=1000000,
            n_timepoints_total=1000,
            device=torch.device("cpu"),
            force_cpu=False,
            data_threshold_gb=0.1,
        )
        assert result is True

    def test_cuda_gate_sees_a_busy_card(self, monkeypatch):
        """A neighbour process on the card must push the same data to CPU.

        The gate used to read ``total_memory - memory_reserved``, which counts
        another process's VRAM as ours to spend. A 8 GiB dataset then routed
        onto a card with only 8 GiB genuinely free and OOM'd a few steps later
        in the first mask shrink. Driving the decision off the driver's figure
        is what makes the two cases below differ at all.
        """
        gib = 1024**3
        free_bytes = {"value": 0}

        def fake_available(device, safety_factor=None, empty_cache=True):
            assert safety_factor == 1.0, "the fraction is applied by the gate, not the probe"
            return free_bytes["value"]

        monkeypatch.setattr(memory_module, "get_available_memory", fake_available)

        # 2e6 voxels x 1074 TRs x 4 bytes ~ 8.0 GiB
        kwargs = dict(
            n_voxels=2_000_000,
            n_timepoints_total=1074,
            device=torch.device("cuda"),
            force_cpu=False,
            gpu_safety_fraction=0.6,
        )

        free_bytes["value"] = int(15.46 * gib)  # idle card: 9.28 GiB budget
        assert estimate_keep_on_cpu(**kwargs) is False

        free_bytes["value"] = int(8.0 * gib)  # neighbour holding 7.5 GiB: 4.8 GiB budget
        assert estimate_keep_on_cpu(**kwargs) is True

    def test_working_copies_raise_the_bar(self, monkeypatch):
        """A declared working copy must move the decision, on its own.

        The real failure this encodes: ffs_pyrf loaded 6.3 GiB onto a 15.46 GiB
        card because the data fit, then OOM'd on the very next line building a
        full-size boolean beside it. Budgeting only where the data *sits* is
        what made that pass, so the gate has to count what the caller then
        holds next to it.
        """
        gib = 1024**3

        def fake_available(device, safety_factor=None, empty_cache=True):
            return int(15.46 * gib)

        monkeypatch.setattr(memory_module, "get_available_memory", fake_available)
        # 1055808 voxels x 1600 TRs x 4 bytes ~ 6.29 GiB; budget 0.6 x 15.46 = 9.28
        kwargs = dict(
            n_voxels=1_055_808,
            n_timepoints_total=1600,
            device=torch.device("cuda"),
            gpu_safety_fraction=0.6,
        )
        assert estimate_keep_on_cpu(**kwargs) is False
        assert estimate_keep_on_cpu(**kwargs, working_copies=1.0) is True

    def test_fraction_defaults_to_the_memory_config(self, monkeypatch):
        """Unset, the fraction is the one knob FFS_GPU_SAFETY_FACTOR turns."""
        gib = 1024**3

        def fake_available(device, safety_factor=None, empty_cache=True):
            return int(10.0 * gib)

        monkeypatch.setattr(memory_module, "get_available_memory", fake_available)
        # 6.0 GiB of data: over the default 0.5 budget (5.0), under a 0.7 one.
        kwargs = dict(
            n_voxels=1_572_864,
            n_timepoints_total=1024,
            device=torch.device("cuda"),
        )
        assert estimate_keep_on_cpu(**kwargs) is True
        set_memory_config(MemoryConfig(gpu_safety_factor=0.7))
        assert estimate_keep_on_cpu(**kwargs) is False


class TestFiniteScanPlanner:
    """Sizing for the voxel-validity scan (``utils.invalid_voxel_mask``)."""

    def teardown_method(self):
        reset_memory_config()

    def test_budgets_the_isfinite_abs_copy(self):
        """``torch.isfinite`` is ``self.abs() != inf``: a full float copy first.

        Bug of record: a 6.29 GiB series went through a whole-dataset
        ``~torch.isfinite(data).all(dim=1)``, which reserved 6.29 GiB for the
        abs copy and then OOM'd on the 1.57 GiB boolean -- with
        ``memory_allocated`` still reading 6.29 GiB, so only
        ``memory_reserved`` showed it. A planner that counted the booleans
        alone (2 bytes/sample) returned a chunk the size of the whole dataset
        and reproduced the OOM, so the abs copy has to be in the figure.
        """
        from fastfuncstuff.memory import bytes_per_voxel_finite_scan

        assert bytes_per_voxel_finite_scan(1600) >= 1600 * (4 + 1 + 1)

    def test_chunk_splits_a_series_that_does_not_fit_whole(self, monkeypatch):
        from fastfuncstuff.memory import finite_scan_voxel_chunk

        monkeypatch.setattr(memory_module, "get_available_memory", lambda *a, **k: 3 * 1024**3)
        n_voxels, n_timepoints = 1_055_808, 1600
        chunk = finite_scan_voxel_chunk(n_voxels, n_timepoints, torch.device("cuda"))
        assert 0 < chunk < n_voxels
        assert chunk * memory_module.bytes_per_voxel_finite_scan(n_timepoints) <= 3 * 1024**3

    def test_chunk_is_the_whole_series_when_it_fits(self, monkeypatch):
        from fastfuncstuff.memory import finite_scan_voxel_chunk

        monkeypatch.setattr(memory_module, "get_available_memory", lambda *a, **k: 64 * 1024**3)
        assert finite_scan_voxel_chunk(50_000, 100, torch.device("cuda")) == 50_000


class TestIntegration:
    """Integration tests for memory module."""

    def teardown_method(self):
        """Reset global config after each test."""
        reset_memory_config()

    def test_config_affects_chunk_size(self):
        """Test that config changes affect chunk size estimation."""
        reset_memory_config()

        result_default = estimate_chunk_size(
            n_voxels=100000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
        )

        aggressive = MemoryConfig(cpu_safety_factor=0.9, max_chunk_size_cpu=2000000)
        set_memory_config(aggressive)

        result_aggressive = estimate_chunk_size(
            n_voxels=100000,
            n_timepoints=100,
            n_regressors=10,
            device=torch.device("cpu"),
            operation="glm",
        )

        assert result_aggressive >= result_default

    def test_memory_estimation_consistency(self):
        """Test that memory estimation is consistent across calls."""
        params = {
            "n_voxels": 50000,
            "n_timepoints": 200,
            "n_regressors": 20,
            "device": torch.device("cpu"),
            "operation": "glm",
        }

        results = [estimate_chunk_size(**params) for _ in range(5)]
        assert len(set(results)) == 1


class TestPlanNordicLLRMemory:
    """Fitting a NORDIC LLR pass into a GPU memory budget."""

    # Shape / kernel from the OHBM pilot case that OOMed: complex64, 14^3 patch.
    SHAPE = (160, 160, 114, 225)
    KERNEL = (14, 14, 14)
    DTYPE_BYTES = 8  # complex64

    def _est(self, batch, n_echoes=1):
        return estimate_nordic_llr_memory(
            self.SHAPE,
            self.KERNEL,
            batch,
            self.DTYPE_BYTES,
            return_recon=True,
            n_echoes=n_echoes,
        )

    def test_fits_leaves_everything_resident(self):
        """When the full estimate fits, don't offload or shrink the batch."""
        est = self._est(512)
        plan = plan_nordic_llr_memory(
            self.SHAPE,
            self.KERNEL,
            512,
            self.DTYPE_BYTES,
            avail_bytes=est["total"] + 1,
        )
        assert plan["offload_data"] is False
        assert plan["svd_batch_size"] == 512
        assert plan["fits"] is True

    def test_working_set_overflow_shrinks_batch(self):
        """The OOM regression: input offload alone can't fit the working set,
        so the batch must come down to fit the post-offload budget."""
        est = self._est(512)
        # Budget that admits the accumulators but only a fraction of the B=512
        # working set — offloading the 4.9 GiB input does not rescue this.
        avail = est["recon_acc"] + est["diag_maps"] + est["batch_working"] // 8
        plan = plan_nordic_llr_memory(
            self.SHAPE,
            self.KERNEL,
            512,
            self.DTYPE_BYTES,
            avail_bytes=avail,
        )
        assert plan["offload_data"] is True
        assert plan["fits"] is True
        assert 1 <= plan["svd_batch_size"] < 512
        # The chosen batch's working set must actually fit the remaining budget.
        chosen = self._est(plan["svd_batch_size"])
        resident = chosen["recon_acc"] + chosen["diag_maps"] + chosen["batch_working"]
        assert resident <= avail

    def test_accumulators_alone_overflow_flags_not_fits(self):
        """If the resident accumulators exceed the budget, report fits=False
        and fall back to the minimum batch rather than a bogus large one."""
        est = self._est(512)
        avail = est["recon_acc"] // 2  # can't even hold the recon accumulator
        plan = plan_nordic_llr_memory(
            self.SHAPE,
            self.KERNEL,
            512,
            self.DTYPE_BYTES,
            avail_bytes=avail,
        )
        assert plan["offload_data"] is True
        assert plan["fits"] is False
        assert plan["svd_batch_size"] == 1

    def test_batch_never_exceeds_request(self):
        """A generous-but-not-full budget never inflates the batch past the
        requested size."""
        est = self._est(256)
        avail = est["recon_acc"] + est["diag_maps"] + est["batch_working"] // 2
        plan = plan_nordic_llr_memory(
            self.SHAPE,
            self.KERNEL,
            256,
            self.DTYPE_BYTES,
            avail_bytes=avail,
        )
        assert plan["svd_batch_size"] <= 256


class TestNordicBudgetFromFree:
    """The fixed-reserve / fraction-cap GPU budget policy for NORDIC LLR."""

    GiB = 1024**3

    def test_large_idle_card_fraction_binds(self):
        """On a big idle card the fraction cap limits the grab (courtesy)."""
        free = 30 * self.GiB
        budget = _nordic_budget_from_free(free)
        assert budget == int(free * NORDIC_GPU_MAX_FRACTION)
        assert budget < free - NORDIC_GPU_RESERVE_BYTES

    def test_nearly_full_card_reserve_binds(self):
        """On a nearly-full card the fixed reserve limits the grab (allocator
        headroom + protecting other tenants)."""
        free = 6 * self.GiB
        budget = _nordic_budget_from_free(free)
        assert budget == free - NORDIC_GPU_RESERVE_BYTES
        assert budget < int(free * NORDIC_GPU_MAX_FRACTION)

    def test_free_below_reserve_is_nonnegative(self):
        """Free smaller than the reserve yields a floored-at-zero budget."""
        assert _nordic_budget_from_free(self.GiB) == 0

    def test_looser_than_half_for_this_data(self):
        """Regression intent: the policy leaves materially more than the old flat
        0.5x free, so the LLR batch is not starved."""
        free = 10 * self.GiB
        assert _nordic_budget_from_free(free) > free // 2


class TestReservedAndAllocated:
    """One allocator query instead of two dict-flattening ones."""

    @pytest.mark.gpu
    def test_matches_the_torch_helpers(self):
        from fastfuncstuff.memory import _reserved_and_allocated

        device = torch.device("cuda")
        held = torch.zeros(1 << 20, device=device)  # something to actually report
        reserved, allocated = _reserved_and_allocated(device)
        assert reserved == torch.cuda.memory_reserved(device)
        assert allocated == torch.cuda.memory_allocated(device)
        del held

    def test_cpu_budget_is_unaffected(self):
        """get_available_memory's CPU branch never touches the CUDA allocator."""
        from fastfuncstuff.memory import get_available_memory

        assert get_available_memory(torch.device("cpu")) > 0


class TestGlmPlannerHelpers:
    """Planners that replaced hand-rolled sizing in glm/arma.py and glm/ridge.py."""

    def test_arma_gls_shrinks_to_budget_below_its_floor_too(self):
        from fastfuncstuff.glm.arma import check_cuda_memory_before_batch
        from fastfuncstuff.memory import bytes_per_voxel_arma_gls

        bpv = bytes_per_voxel_arma_gls(200, 10, has_glts=True)
        cpu = torch.device("cpu")
        with patch("fastfuncstuff.memory.get_available_memory", return_value=bpv * 5000):
            assert check_cuda_memory_before_batch(20000, 200, 10, cpu) == 5000
            assert check_cuda_memory_before_batch(3000, 200, 10, cpu) == 3000
        with patch("fastfuncstuff.memory.get_available_memory", return_value=bpv * 10):
            assert check_cuda_memory_before_batch(20000, 200, 10, cpu) == 10

    def test_slicetime_row_chunk_matches_its_old_local_model(self):
        """_row_chunk moved onto the planner; sizes must not move with it."""
        from fastfuncstuff.processing.slicetime import _row_chunk

        cpu = torch.device("cpu")
        nt = 300
        for avail, n_rows in [(16 * 8 * nt * 5000, 20000), (10**12, 3000), (10, 20000)]:
            old = max(1, min(n_rows, int(avail // (16 * 8 * nt))))
            with patch("fastfuncstuff.memory.get_available_memory", return_value=avail):
                assert _row_chunk(n_rows, nt, cpu) == old

    def test_arma_gls_glts_add_covariance(self):
        from fastfuncstuff.memory import bytes_per_voxel_arma_gls

        with_glts = bytes_per_voxel_arma_gls(200, 10, has_glts=True)
        without = bytes_per_voxel_arma_gls(200, 10, has_glts=False)
        assert with_glts - without == pytest.approx(10 * 10 * 4 / 0.85, abs=2)

    def test_ridge_cv_keeps_a_timeseries_per_fraction_only_when_folds_overlap(self):
        from fastfuncstuff.memory import bytes_per_voxel_ridge_cv

        def per_fraction(partition):
            lo, hi = (bytes_per_voxel_ridge_cv(300, 20, f, partition) for f in (1, 21))
            return (hi - lo) / 20

        assert per_fraction(False) >= 300 * 4
        assert per_fraction(True) < 300


class TestNordicBudgetSharedCard:
    """The NORDIC budget must not spend VRAM that another process holds."""

    GiB = 1024**3

    def _patch_card(self, monkeypatch, *, total, driver_free, reserved):
        monkeypatch.delenv("FFS_GPU_SAFETY_FACTOR", raising=False)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (driver_free, total))
        monkeypatch.setattr(
            memory_module, "_reserved_and_allocated", lambda device: (reserved, reserved)
        )

    def test_cotenant_memory_is_excluded(self, monkeypatch):
        # bug-of-record: 15.5 GiB card, 6 GiB ours, 2.3 GiB another job's. The old
        # `total - reserved` budgeted the 2.3 GiB too, and the prep stage OOM'd.
        total, ours, theirs = int(15.5 * self.GiB), 6 * self.GiB, int(2.3 * self.GiB)
        self._patch_card(monkeypatch, total=total, driver_free=total - ours - theirs, reserved=ours)
        budget = memory_module.nordic_llr_gpu_budget(torch.device("cuda"))
        assert budget == _nordic_budget_from_free(total - theirs)

    def test_fits_on_gpu_counts_only_free_memory(self, monkeypatch):
        total = 16 * self.GiB
        self._patch_card(monkeypatch, total=total, driver_free=8 * self.GiB, reserved=6 * self.GiB)
        dev = torch.device("cuda")
        assert memory_module.nordic_fits_on_gpu(dev, 5 * self.GiB)
        assert not memory_module.nordic_fits_on_gpu(dev, 7 * self.GiB)
        assert memory_module.nordic_fits_on_gpu(torch.device("cpu"), 10**15)


# --- host huge pages ---------------------------------------------------------

GB = 1024**3
_BUDDYINFO = """\
Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      1      2
Node 0, zone    DMA32      5      4      3      2      1      0      0      0      0      3      0
Node 0, zone   Normal 9000 8000 7000 6000 5000 4000 3000 2000 1000    100     50
"""


def test_buddyinfo_counts_only_blocks_a_huge_page_fits():
    # order 9 = 2 MB, order 10 = 4 MB: DMA 1*2+2*4, DMA32 3*2, Normal 100*2+50*4 MB
    mb = memory_module.parse_buddyinfo_free_bytes(_BUDDYINFO) / 1024**2
    assert mb == 10 + 6 + 400


def _decide(**kw):
    base = dict(enabled="madvise", defrag="madvise", hugepage_free=3 * GB, mem_total=251 * GB)
    return memory_module.decide_numpy_hugepage(**(base | kw))[0]


def test_numpy_hugepage_off_when_2mb_blocks_short_under_sync_defrag():
    # The 2026-10-23 state that stalled NORDIC: ~3 GB in 2 MB blocks, defrag=madvise.
    assert _decide() is False
    assert _decide(defrag="defer+madvise") is False


@pytest.mark.parametrize(
    "kw",
    [
        {"defrag": "defer"},  # compaction already backgrounded
        {"defrag": "never"},
        {"enabled": "never"},
        {"hugepage_free": 100 * GB},  # fresh host: keep the ~12% huge pages buy
        {"numpy_env_set": True},  # the user chose explicitly
        {"hugepage_free": None},  # not Linux
    ],
)
def test_numpy_hugepage_left_alone(kw):
    assert _decide(**kw) is None


def test_numpy_hugepage_floor_scales_with_ram_and_plan():
    # 32 GB laptop: floor is 8 GB, not 16
    assert _decide(mem_total=32 * GB, hugepage_free=10 * GB) is None
    assert _decide(mem_total=32 * GB, hugepage_free=6 * GB) is False
    # a planned footprint above the floor raises the bar
    assert _decide(hugepage_free=20 * GB, planned_bytes=30 * GB) is False


def test_numpy_hugepage_ffs_override_wins():
    assert _decide(ffs_setting="on") is True
    assert _decide(ffs_setting="off", hugepage_free=100 * GB, defrag="defer") is False
    assert _decide(ffs_setting="on", numpy_env_set=True) is True


def test_configure_numpy_hugepages_applies_decision(monkeypatch, capsys):
    from numpy._core import multiarray

    calls = []
    monkeypatch.setattr(multiarray, "_set_madvise_hugepage", lambda v: calls.append(v) or True)
    monkeypatch.setattr(memory_module, "_read_thp_mode", lambda name: "madvise")
    monkeypatch.setattr(memory_module, "_read_hugepage_free_bytes", lambda: 1 * GB)
    monkeypatch.delenv("NUMPY_MADVISE_HUGEPAGE", raising=False)
    monkeypatch.delenv("FFS_NUMPY_HUGEPAGE", raising=False)
    assert memory_module.configure_numpy_hugepages() is False
    assert calls == [False]
    assert "numpy huge pages off" in capsys.readouterr().err

    calls.clear()
    monkeypatch.setattr(memory_module, "_read_hugepage_free_bytes", lambda: 200 * GB)
    assert memory_module.configure_numpy_hugepages() is None
    assert calls == []


def test_nordic_host_batch_fits_long_runs_into_the_ram_budget(monkeypatch):
    """A 1766-frame run on CPU took >60 GB under FFS_MAX_RAM_GB=6 (EPYC 12-05): the
    batch must shrink until the itemized footprint fits the host budget."""
    from fastfuncstuff.memory import estimate_nordic_llr_memory, nordic_llr_host_batch

    small = (64, 64, 30, 200)
    capped, _ = nordic_llr_host_batch(small, (11, 11, 11), 512, 8, 64 * 1024**3)
    assert capped * 11**3 * 200 * 8 <= memory_module.CPU_BATCH_BYTES < 512 * 11**3 * 200 * 8
    monkeypatch.setattr(memory_module, "CPU_BATCH_BYTES", 1 << 60)  # memory alone from here
    shape, kernel, gb = (96, 96, 28, 1766), (27, 27, 27), 1024**3
    b, fits = nordic_llr_host_batch(shape, kernel, 512, 8, 12 * gb)
    assert fits and 1 <= b < 512
    assert estimate_nordic_llr_memory(shape, kernel, b, 8)["total"] <= 12 * gb
    assert estimate_nordic_llr_memory(shape, kernel, b + 1, 8)["total"] > 12 * gb
    assert nordic_llr_host_batch(shape, kernel, 512, 8, 4 * gb) == (1, False)
    # a short run fits untouched
    assert nordic_llr_host_batch(small, (11, 11, 11), 512, 8, 64 * gb) == (512, True)


def test_the_chunk_floor_never_outgrows_the_memory(monkeypatch):
    """1000 voxels was the floor whatever they cost: long runs on a small card were handed a
    chunk that could not fit."""
    import fastfuncstuff.memory as M

    free = 2 * 1024**3
    monkeypatch.setattr(
        M, "get_available_memory", lambda d, safety_factor=0.5, **k: int(free * safety_factor)
    )
    big = 4 * 1024**2  # bytes per voxel: 1000 of them are 4 GB
    n = M._bounded_chunk(int(free * 0.5) // big, 1000, 90000, big, torch.device("cpu"))
    assert 1 <= n * big <= free
    assert M._bounded_chunk(400, 1000, 90000, 1024, torch.device("cpu")) == 1000  # it fits


def test_map_voxels_halves_until_it_fits_and_keeps_the_order():
    from fastfuncstuff.memory import map_voxels

    x = torch.arange(1000.0)
    calls = []

    def fit(part):
        calls.append(part)
        if part.stop - part.start > 300:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return x[part] * 2, None

    y, none = map_voxels(fit, 1000, torch.device("cpu"))
    assert torch.equal(y, x * 2) and none is None
    assert len(calls) == 7  # 1000, two of 500, four of 250


def test_map_voxels_lets_other_errors_and_hopeless_ones_through():
    from fastfuncstuff.memory import map_voxels

    def wrong(part):
        raise ValueError("shape")

    def never(part):
        raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(ValueError, match="shape"):
        map_voxels(wrong, 8, torch.device("cpu"))
    with pytest.raises(torch.OutOfMemoryError):
        map_voxels(never, 8, torch.device("cpu"))


def test_map_voxels_lets_go_of_each_chunk():
    """fit_glm streams chunks through a closure; a reference cycle in map_voxels kept every
    one of them alive, so a 144 MB dataset in 7 MB chunks peaked at 173 MB."""
    import gc
    import weakref

    from fastfuncstuff.memory import map_voxels

    chunk = torch.ones(8, 4)
    ref = weakref.ref(chunk)
    gc.disable()
    try:
        map_voxels(lambda part, c=chunk: (c[part].sum(1),), 8, torch.device("cpu"))
        del chunk
        assert ref() is None
    finally:
        gc.enable()


def test_retry_smaller_restarts_with_half_the_batch():
    from fastfuncstuff.memory import retry_smaller

    tried, freed = [], []

    def fn(batch):
        tried.append(batch)
        if batch > 3:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return "done"

    got = retry_smaller(fn, 12, torch.device("cpu"), before_retry=lambda: freed.append(1))
    assert got == "done" and tried == [12, 6, 3] and len(freed) == 2
    with pytest.raises(torch.OutOfMemoryError):
        retry_smaller(lambda b: fn(99), 4, torch.device("cpu"))


def test_mixture_tile_stays_worth_launching_when_memory_is_short(monkeypatch):
    import fastfuncstuff.memory as M

    monkeypatch.setattr(M, "get_available_memory", lambda *a, **k: 200 * 1024**2)
    tile = M.mixture_voxel_chunk(340_000, 90, torch.device("cpu"))
    assert 1000 < tile < 340_000  # was 1


def test_nordic_plan_covers_the_rebuild_of_long_runs():
    """1649 frames on a 16 GB card: the plan said 12 patches needed 11.2 GiB, the rebuild took
    12.5 and the run died (20 units, 2026-12-20). Measured since: 11.4 GiB at 24 patches."""
    from fastfuncstuff.memory import nordic_rebuild_patches

    shape, kernel, gb = (96, 96, 28, 1649), (26, 26, 26), 1024**3
    m, n = 26**3, 1649
    plan = plan_nordic_llr_memory(shape, kernel, 512, 8, int(11.93 * gb))
    b = plan["svd_batch_size"]
    est = estimate_nordic_llr_memory(shape, kernel, b, 8)
    held = est["recon_acc"] + est["diag_maps"] + b * (m * n + n * n) * 8
    copies = nordic_rebuild_patches(m, n, 8) * 2.5 * m * n * 8
    assert plan["fits"] and held + copies <= 11.93 * gb
    assert b > 12  # and more of them than when a whole batch was rebuilt at once


def test_cpu_batches_do_not_follow_the_core_count(monkeypatch):
    """Batches of so many volumes a thread moved ffs_moco's last digits with the machine."""
    from fastfuncstuff.memory import compute_moco_resample_batch_size, nordic_llr_host_batch

    size = (30, 64, 64, 1000, torch.device("cpu"))
    got = []
    for n in (1, 6, 64):
        monkeypatch.setattr(torch, "get_num_threads", lambda n=n: n)
        got.append(
            (
                compute_moco_resample_batch_size(*size),
                compute_moco_resample_batch_size(*size, whole_run=True),
                nordic_llr_host_batch((64, 64, 30, 900), (11, 11, 11), 512, 8, 64 * GB)[0],
            )
        )
    assert got[0] == got[1] == got[2]
    assert got[0][0] < got[0][1] == 1000  # the estimate takes the run, the resampling a batch
