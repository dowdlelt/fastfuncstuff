"""
Tests for utility functions in fastfuncstuff/utils.py

These tests cover device management, tensor conversion,
memory calculations, and chunk size optimization.
"""

import warnings
from unittest import mock

import numpy as np
import pytest
import torch

from fastfuncstuff.memory import estimate_chunk_size
from fastfuncstuff.utils import (
    _MPS_CPU_OPS,
    _MPS_CPU_UP_TO,
    _MPS_KEEP_OPS,
    _torch_at_least,
    calc_memory_usage,
    compute_power_spectra,
    compute_power_spectrum,
    configure_torch_backends,
    cpu_if_mps,
    gaussian_blur_3d,
    generate_synthetic_runs,
    get_device,
    linalg_lstsq,
    load_per_run_nuisance_files,
    mps_is_good_for,
    print_device_info,
    scale_to_percent_signal,
    std_any,
    to_tensor,
)


class TestGetDevice:
    """Test device selection logic"""

    def test_prefer_cuda_when_available(self):
        """Test requesting CUDA when it's available"""
        with mock.patch("torch.cuda.is_available", return_value=True):
            device = get_device(prefer_device="cuda")
            assert device.type == "cuda"

    def test_prefer_cuda_when_unavailable_raises(self):
        """Test requesting CUDA when unavailable raises RuntimeError"""
        with mock.patch("torch.cuda.is_available", return_value=False):
            with pytest.raises(RuntimeError, match="CUDA device requested but not available"):
                get_device(prefer_device="cuda")

    def test_prefer_mps_when_available(self):
        """Test requesting MPS when it's available"""
        with mock.patch("torch.backends.mps.is_available", return_value=True):
            device = get_device(prefer_device="mps")
            assert device.type == "mps"

    def test_prefer_mps_when_unavailable_raises(self):
        """Test requesting MPS when unavailable raises RuntimeError"""
        with mock.patch("torch.backends.mps.is_available", return_value=False):
            with pytest.raises(RuntimeError, match="MPS device requested but not available"):
                get_device(prefer_device="mps")

    def test_prefer_cpu_on_non_mac(self):
        """Requesting CPU is honoured on any platform, with no warning."""
        with mock.patch("platform.system", return_value="Linux"):
            with mock.patch("torch.backends.mps.is_available", return_value=False):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    device = get_device(prefer_device="cpu")
                    assert device.type == "cpu"
                    # CPU is a first-class device choice — no warning on request.
                    assert not any("CPU" in str(x.message) for x in w)

    def test_prefer_cpu_on_mac_returns_cpu(self):
        """Requesting CPU on macOS is honoured (no longer raises)."""
        with mock.patch("platform.system", return_value="Darwin"):
            with mock.patch("torch.backends.mps.is_available", return_value=True):
                device = get_device(prefer_device="cpu")
                assert device.type == "cpu"

    def test_invalid_device_preference(self):
        """Test invalid device preference raises ValueError"""
        with pytest.raises(ValueError, match="Unknown prefer_device"):
            get_device(prefer_device="tpu")

    def test_auto_prefers_mps_over_cpu(self):
        """A Mac user should get the GPU without having to ask for it."""
        with mock.patch("torch.cuda.is_available", return_value=False):
            with mock.patch("torch.backends.mps.is_available", return_value=True):
                with mock.patch("fastfuncstuff.utils.mps_fallback_active", return_value=True):
                    with mock.patch("fastfuncstuff.utils._torch_at_least", return_value=True):
                        assert get_device().type == "mps"

    def test_auto_declines_mps_without_the_cpu_fallback(self):
        """Without the fallback armed, an op Metal lacks raises mid-fit.

        Auto-detect must not hand the user a device that dies partway through a
        long run just because torch was imported before fastfuncstuff.
        """
        with mock.patch("torch.cuda.is_available", return_value=False):
            with mock.patch("torch.backends.mps.is_available", return_value=True):
                with mock.patch("fastfuncstuff.utils.mps_fallback_active", return_value=False):
                    with mock.patch("fastfuncstuff.utils._torch_at_least", return_value=True):
                        with pytest.warns(UserWarning, match="fallback did not arm"):
                            assert get_device().type == "cpu"

    def test_auto_declines_mps_on_old_torch(self):
        """The Metal policy table is measured against a specific torch."""
        with mock.patch("torch.cuda.is_available", return_value=False):
            with mock.patch("torch.backends.mps.is_available", return_value=True):
                with mock.patch("fastfuncstuff.utils._torch_at_least", return_value=False):
                    with pytest.warns(UserWarning, match="predates"):
                        assert get_device().type == "cpu"

    def test_explicit_mps_is_honoured(self):
        with mock.patch("torch.backends.mps.is_available", return_value=True):
            assert get_device("mps").type == "mps"

    def test_auto_select_cuda_when_mps_unavailable(self):
        """Test auto-selecting CUDA when MPS unavailable on non-Mac"""
        with mock.patch("torch.backends.mps.is_available", return_value=False):
            with mock.patch("platform.system", return_value="Linux"):
                with mock.patch("torch.cuda.is_available", return_value=True):
                    device = get_device()
                    assert device.type == "cuda"

    def test_fallback_to_cpu_on_non_mac(self):
        """Test falling back to CPU when no GPU on non-Mac"""
        with mock.patch("torch.backends.mps.is_available", return_value=False):
            with mock.patch("platform.system", return_value="Linux"):
                with mock.patch("torch.cuda.is_available", return_value=False):
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        device = get_device()
                        assert device.type == "cpu"
                        assert len(w) == 1
                        assert "No GPU backend detected" in str(w[0].message)

    def test_mac_without_mps_falls_back_to_cpu(self):
        """macOS without MPS (and no CUDA) falls back to CPU with a warning."""
        with mock.patch("torch.backends.mps.is_available", return_value=False):
            with mock.patch("platform.system", return_value="Darwin"):
                with mock.patch("torch.cuda.is_available", return_value=False):
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        device = get_device()
                        assert device.type == "cpu"
                        assert any("No GPU backend detected" in str(x.message) for x in w)


class TestPrintDeviceInfo:
    """Test device info printing"""

    def test_print_cuda_info(self, capsys):
        """Test printing CUDA device info"""
        mock_props = mock.MagicMock()
        mock_props.total_memory = 16e9  # 16 GB

        with mock.patch("torch.cuda.get_device_name", return_value="NVIDIA RTX 4090"):
            with mock.patch("torch.cuda.get_device_properties", return_value=mock_props):
                print_device_info(torch.device("cuda"))
                captured = capsys.readouterr()
                assert "NVIDIA RTX 4090" in captured.out
                assert "16.00 GB" in captured.out

    def test_print_mps_info(self, capsys):
        """Test printing MPS device info"""
        print_device_info(torch.device("mps"))
        captured = capsys.readouterr()
        assert "Apple Metal Performance Shaders" in captured.out

    def test_print_cpu_info(self, capsys):
        """Test printing CPU device info"""
        print_device_info(torch.device("cpu"))
        captured = capsys.readouterr()
        assert "Using CPU" in captured.out


class TestToTensor:
    """Test tensor conversion utility"""

    def test_numpy_to_tensor(self):
        """Test converting numpy array to tensor"""
        arr = np.array([1.0, 2.0, 3.0])
        tensor = to_tensor(arr)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
        np.testing.assert_array_almost_equal(tensor.numpy(), arr)

    def test_list_to_tensor(self):
        """Test converting list to tensor"""
        data = [1.0, 2.0, 3.0]
        tensor = to_tensor(data)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
        assert list(tensor.numpy()) == data

    def test_tuple_to_tensor(self):
        """Test converting tuple to tensor"""
        data = (1.0, 2.0, 3.0)
        tensor = to_tensor(data)
        assert isinstance(tensor, torch.Tensor)
        assert len(tensor) == 3

    def test_tensor_passthrough(self):
        """Test that tensor is converted to correct dtype"""
        original = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        tensor = to_tensor(original, dtype=torch.float32)
        assert tensor.dtype == torch.float32

    def test_with_device(self):
        """Test tensor conversion with device specification"""
        arr = np.array([1.0, 2.0, 3.0])
        tensor = to_tensor(arr, device=torch.device("cpu"))
        assert tensor.device.type == "cpu"


class TestCalcMemoryUsage:
    """Test memory calculation utility"""

    def test_simple_shape(self):
        """Test memory calculation for simple shape"""
        # 1000 float32 elements = 4000 bytes = 4e-6 GB
        memory_gb = calc_memory_usage((1000,), dtype=torch.float32)
        assert abs(memory_gb - 4e-6) < 1e-10

    def test_multidimensional_shape(self):
        """Test memory calculation for multi-dimensional shape"""
        # 100 x 100 x 100 float32 = 1e6 * 4 bytes = 4e-3 GB
        memory_gb = calc_memory_usage((100, 100, 100), dtype=torch.float32)
        assert abs(memory_gb - 4e-3) < 1e-7

    def test_different_dtype(self):
        """Test memory calculation with different dtype"""
        # 1000 float64 elements = 8000 bytes = 8e-6 GB
        memory_gb = calc_memory_usage((1000,), dtype=torch.float64)
        assert abs(memory_gb - 8e-6) < 1e-10


class TestOptimalChunkSize:
    """Test optimal chunk size calculation"""

    def test_cuda_chunk_size(self):
        """Test chunk size calculation for CUDA device"""
        mock_props = mock.MagicMock()
        mock_props.total_memory = 16e9  # 16 GB

        with mock.patch("torch.cuda.get_device_properties", return_value=mock_props):
            with mock.patch("torch.cuda.memory_reserved", return_value=0):
                chunk_size = estimate_chunk_size(
                    n_voxels=100000,
                    n_timepoints=1000,
                    n_regressors=50,
                    device=torch.device("cuda"),
                    operation="glm",
                )
                assert chunk_size >= 1000
                assert chunk_size <= 100000

    def test_mps_chunk_size(self):
        """Test chunk size calculation for MPS device"""
        chunk_size = estimate_chunk_size(
            n_voxels=100000,
            n_timepoints=1000,
            n_regressors=50,
            device=torch.device("mps"),
            operation="glm",
        )
        # MPS uses conservative 4GB estimate
        assert chunk_size >= 1000
        assert chunk_size <= 100000

    def test_cpu_chunk_size(self):
        """Test chunk size calculation for CPU device"""
        chunk_size = estimate_chunk_size(
            n_voxels=100000,
            n_timepoints=1000,
            n_regressors=50,
            device=torch.device("cpu"),
            operation="glm",
        )
        # CPU uses 8GB estimate
        assert chunk_size >= 1000
        assert chunk_size <= 100000

    def test_small_dataset_returns_all(self):
        """Test that small datasets return all voxels"""
        chunk_size = estimate_chunk_size(
            n_voxels=500,
            n_timepoints=100,
            n_regressors=20,
            device=torch.device("cpu"),
            operation="glm",
        )
        # Should return all 500 voxels for small dataset
        assert chunk_size == 500

    def test_minimum_chunk_size(self):
        """Test that chunk size respects minimum bounds"""
        # Very large memory requirement per voxel
        chunk_size = estimate_chunk_size(
            n_voxels=100000,
            n_timepoints=10000,
            n_regressors=1000,
            device=torch.device("cpu"),
            operation="glm",
            safety_factor=0.01,  # Very conservative
        )
        # Should be at least min_chunk
        assert chunk_size >= 1000


class TestFactorDevice:
    """Small float64 factorizations belong on the CPU when the data is on CUDA."""

    def test_cuda_and_mps_factor_on_cpu(self):
        from fastfuncstuff.utils import factor_device

        assert factor_device(torch.device("cuda")).type == "cpu"
        assert factor_device(torch.device("mps")).type == "cpu"

    def test_cpu_stays_put(self):
        from fastfuncstuff.utils import factor_device

        assert factor_device(torch.device("cpu")).type == "cpu"

    def test_distinct_from_linalg_device(self):
        """The two answer different questions and must not be conflated.

        linalg_device asks where float64 arithmetic is possible (CUDA: yes, so
        no-op); factor_device asks where a small float64 factorization is fast
        (CUDA: no, 1/64 rate plus cuSOLVER latency). Voxel-sized accumulators
        follow the first; fold-sized factorizations follow the second.
        """
        from fastfuncstuff.utils import factor_device, linalg_device

        assert linalg_device(torch.device("cuda")).type == "cuda"
        assert factor_device(torch.device("cuda")).type == "cpu"


class TestPinvF64:
    def test_matches_float64_pinv_and_round_trips_dtype(self):
        from fastfuncstuff.utils import pinv_f64

        torch.manual_seed(0)
        x = torch.randn(60, 12)
        reference = torch.linalg.pinv(x.double()).float()
        result = pinv_f64(x)

        assert result.dtype == x.dtype
        assert result.device == x.device
        assert torch.allclose(result, reference, atol=1e-6)

    def test_beats_float32_pinv_on_an_ill_conditioned_design(self):
        """The float64 promotion is the point; a float32 pinv loses accuracy."""
        from fastfuncstuff.utils import pinv_f64

        torch.manual_seed(1)
        x = torch.randn(200, 20)
        x[:, 1] = x[:, 0] + 1e-4 * torch.randn(200)  # nearly collinear pair
        exact = torch.linalg.pinv(x.double())

        promoted = (pinv_f64(x).double() - exact).abs().max()
        native = (torch.linalg.pinv(x).double() - exact).abs().max()
        assert promoted < native


class TestSaveR2CeilingStack:
    """The family's shared R2-plus-ceiling writer."""

    @staticmethod
    def _read(path):
        import nibabel as nib

        return nib.load(path)

    def test_stacks_in_order_with_labels(self, tmp_path):
        from fastfuncstuff.cli_utils import save_r2_ceiling_stack

        r2 = np.arange(8, dtype=np.float32)
        ceiling = r2 + 10.0
        explainable = r2 + 20.0
        path = save_r2_ceiling_stack(
            [(r2, "xval_R2"), (ceiling, "noise_ceiling"), (explainable, "explainable_R2")],
            str(tmp_path / "s.nii.gz"),
            (2, 2, 2),
            np.eye(4),
        )
        image = self._read(path)
        assert image.shape == (2, 2, 2, 3)
        for index, expected in enumerate((r2, ceiling, explainable)):
            assert np.allclose(image.get_fdata()[..., index].ravel(), expected)

    def test_none_layers_drop_out_leaving_a_plain_3d_map(self, tmp_path):
        """No ceiling must give a 3-D map, not a one-volume stack."""
        from fastfuncstuff.cli_utils import save_r2_ceiling_stack

        path = save_r2_ceiling_stack(
            [(np.arange(8, dtype=np.float32), "xval_R2"), (None, "noise_ceiling")],
            str(tmp_path / "s.nii.gz"),
            (2, 2, 2),
            np.eye(4),
        )
        assert self._read(path).shape == (2, 2, 2)

    def test_masked_input_is_unmasked_onto_the_grid(self, tmp_path):
        from fastfuncstuff.cli_utils import save_r2_ceiling_stack

        mask = np.zeros(8, dtype=bool)
        mask[[1, 4]] = True
        path = save_r2_ceiling_stack(
            [(np.array([5.0, 7.0], dtype=np.float32), "xval_R2")],
            str(tmp_path / "s.nii.gz"),
            (2, 2, 2),
            np.eye(4),
            mask_flat=mask,
        )
        assert np.allclose(self._read(path).get_fdata().ravel(), [0, 5, 0, 0, 7, 0, 0, 0])

    def test_all_none_is_an_error_not_an_empty_file(self, tmp_path):
        from fastfuncstuff.cli_utils import save_r2_ceiling_stack

        with pytest.raises(ValueError):
            save_r2_ceiling_stack(
                [(None, "xval_R2")], str(tmp_path / "s.nii.gz"), (2, 2, 2), np.eye(4)
            )


class TestToFactorF64:
    """to_factor_f64 sends small float64 factorizations to the CPU."""

    def test_cpu_tensor_is_promoted_in_place(self):
        from fastfuncstuff.utils import to_factor_f64

        x = torch.eye(4, dtype=torch.float32)
        out = to_factor_f64(x)
        assert out.dtype is torch.float64
        assert out.device.type == "cpu"

    def test_cuda_tensor_lands_on_the_cpu(self):
        """The whole point: a consumer card runs float64 at 1/64 rate."""
        from fastfuncstuff.utils import factor_device

        assert factor_device(torch.device("cuda")).type == "cpu"
        assert factor_device(torch.device("cpu")).type == "cpu"


class TestSymmetricDecorrelation:
    """The FastICA whitening step must not change device or dtype."""

    def test_returns_orthonormal_rows_on_the_input_device(self):
        from fastfuncstuff.decomposition.ica import FastICA

        torch.manual_seed(0)
        w = torch.randn(6, 6, dtype=torch.float32)
        out = FastICA._symmetric_decorrelation(w)
        assert out.dtype is w.dtype
        assert out.device == w.device
        assert torch.allclose(out @ out.T, torch.eye(6), atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestMPSPolicy:
    """The single table that decides what runs on Metal (utils._MPS_CPU_OPS).

    These are policy tests, not performance tests: they pin the *shape* of the
    decision so a future edit cannot quietly send a 7-second QR back to the GPU.
    The numbers behind the table come from scripts/bench_mps_policy.py.
    """

    def test_cpu_if_mps_is_identity_off_metal(self):
        for dev in (torch.device("cpu"), torch.device("cuda:0")):
            assert cpu_if_mps(dev, "qr") == dev
            assert cpu_if_mps(dev, "grid_sample") == dev

    def test_slow_and_broken_ops_leave_metal(self):
        mps = torch.device("mps")
        # QR is the headline: torch 2.14 runs it natively and ~12000x slower
        # than Apple's CPU LAPACK at the tall-skinny shapes we use.
        assert cpu_if_mps(mps, "qr").type == "cpu"
        # Registered but aborts inside the Metal shader compiler, which the
        # PYTORCH_ENABLE_MPS_FALLBACK env var does not intercept.
        assert cpu_if_mps(mps, "lstsq").type == "cpu"
        assert cpu_if_mps(mps, "svd_batched").type == "cpu"

    def test_ops_metal_wins_stay_on_metal(self):
        mps = torch.device("mps")
        for op in ("grid_sample", "eigh_batched", "fft", "conv3d", "matmul"):
            assert cpu_if_mps(mps, op).type == "mps", op

    def test_the_two_resamplers_go_opposite_ways(self):
        """Linear stays on Metal; the separable gather in torch does not.

        Both are "resampling", which is why this pair is worth pinning: Metal's
        grid_sample wins by 4-6x, while the 11-tap separable kernel behind
        -final wsinc5/cubic is launch-bound there and loses by 3-19x.
        """
        mps = torch.device("mps")
        assert cpu_if_mps(mps, "grid_sample").type == "mps"
        assert cpu_if_mps(mps, "separable_resample").type == "cpu"

    def test_an_op_either_side_wins_goes_by_size(self):
        mps, cuda = torch.device("mps"), torch.device("cuda:0")
        for op, (limit, _reason) in _MPS_CPU_UP_TO.items():
            assert cpu_if_mps(mps, op, limit / 2).type == "cpu"
            assert cpu_if_mps(mps, op, limit * 2).type == "mps"
            assert cpu_if_mps(cuda, op, limit / 2) == cuda
            with pytest.raises(ValueError, match="size"):
                cpu_if_mps(mps, op)

    def test_compositing_leaves_metal_so_two_threads_never_share_it(self):
        """The viewer repaints while a worker computes; Metal aborts on that.

        Not a speed entry like the rest of the table. Two Python threads inside
        MPS kill the process outright -- "failed assertion _status <
        MTLCommandBufferStatusCommitted" -- so the GUI thread has to be kept out
        of Metal entirely while a mode or a preproc tool holds it.
        """
        assert cpu_if_mps(torch.device("mps"), "viewer_compose").type == "cpu"
        # CUDA serialises concurrent work on its stream, so it keeps the GPU.
        assert cpu_if_mps(torch.device("cuda:0"), "viewer_compose").type == "cuda"

    def test_unknown_op_raises_rather_than_defaulting_to_metal(self):
        """A typo must not silently leave work on a backend we never measured."""
        with pytest.raises(KeyError, match="unknown op"):
            cpu_if_mps(torch.device("mps"), "qrr")

    def test_batched_and_unbatched_eigh_disagree(self):
        """The split that makes the table worth having.

        Unbatched eigh loses to the CPU; a batch of tiny matrices wins on Metal
        by up to 12x, and a batch of large ones loses by up to 8x. One 'is eigh ok
        on MPS?' answer would be wrong for two of them.
        """
        mps = torch.device("mps")
        assert cpu_if_mps(mps, "eigh").type == "cpu"
        assert cpu_if_mps(mps, "eigh_batched").type == "mps"
        assert cpu_if_mps(mps, "eigh_batched_large").type == "cpu"

    def test_every_reason_names_the_torch_it_was_measured_on(self):
        """A reason without a version is folklore; it must be re-checkable.

        A row may instead say it is unmeasured, which is an honest claim of no
        measurement rather than a measurement missing its version.
        """
        for op, reason in _MPS_CPU_OPS.items():
            ok = "torch" in reason.lower() or reason.lower().startswith("unmeasured")
            assert ok, f"{op}: {reason!r}"

    def test_keep_and_cpu_lists_are_disjoint(self):
        assert not (set(_MPS_CPU_OPS) & set(_MPS_KEEP_OPS))

    def test_mps_is_good_for_matches_the_table(self):
        assert not mps_is_good_for("qr")
        assert mps_is_good_for("grid_sample")

    def test_torch_version_floor_parses(self):
        assert _torch_at_least((0, 1))
        assert not _torch_at_least((99, 0))


class TestLinalgLstsq:
    """lstsq must survive Metal's shape-dependent shader-compiler failure."""

    def test_matches_torch_on_cpu(self):
        torch.manual_seed(0)
        a, b = torch.randn(64, 4), torch.randn(64, 3)
        # atol, not the default rtol alone: the first CPU LAPACK call in a process
        # differs from later identical calls by ~1e-7, which is a large *relative*
        # error on a near-zero coefficient.
        assert torch.allclose(
            linalg_lstsq(a, b).solution, torch.linalg.lstsq(a, b).solution, atol=1e-5
        )

    def test_returns_a_full_result_tuple(self):
        """Call sites read .solution, but the other fields must survive the trip."""
        a, b = torch.randn(64, 4), torch.randn(64, 3)
        result = linalg_lstsq(a, b)
        assert hasattr(result, "solution")
        assert hasattr(result, "residuals")
        assert hasattr(result, "rank")

    @pytest.mark.gpu
    def test_survives_the_shape_that_kills_metal(self):
        """(256,32) reliably aborts in the Metal shader compiler on torch 2.14.

        Not a hypothetical: this exact shape raises RuntimeError through bare
        torch.linalg.lstsq, and it is a RuntimeError rather than a
        NotImplementedError, so PYTORCH_ENABLE_MPS_FALLBACK does not catch it.
        """
        if not torch.backends.mps.is_available():
            pytest.skip("no MPS")
        torch.manual_seed(0)
        a = torch.randn(256, 32, device="mps")
        b = torch.randn(256, 8, device="mps")
        got = linalg_lstsq(a, b).solution
        assert got.device.type == "mps"
        expected = torch.linalg.lstsq(a.cpu(), b.cpu()).solution
        assert torch.allclose(got.cpu(), expected, atol=1e-5)


def test_configure_torch_backends_keeps_cudnn_convolutions_out_of_tf32():
    """cuDNN TF32 is on by default and torch 2.14.1 actually uses it for our float32
    filters (1e-3 errors in the optiwarp normal equations); the CLIs must switch it off."""
    from fastfuncstuff.utils import configure_torch_backends

    prev_tf32 = torch.backends.cudnn.allow_tf32
    prev_bench = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.allow_tf32 = True
        configure_torch_backends(torch.device("cuda"))
        assert torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32
        torch.backends.cudnn.benchmark = prev_bench


@pytest.mark.gpu
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_pinv_f64_survives_the_mps_float64_cast():
    """torch 2.14 turns ``mps_tensor.to(cpu, float64)`` into silent zeros.

    The combined cast used to raise; now it returns a zero matrix of the right
    shape, so a pinv built on it is the pinv of zero. Device must move first.
    """
    from fastfuncstuff.utils import pinv_f64

    matrix = torch.tensor([[2.0, 0.0], [0.0, 4.0], [0.0, 0.0]], device="mps")
    torch.testing.assert_close(
        pinv_f64(matrix).cpu(), torch.linalg.pinv(matrix.cpu().double()).float()
    )


class TestInvalidVoxelMask:
    """The chunked replacement for ``~isfinite(data).all(dim=1)``."""

    def _reference(self, data, run_starts):
        invalid = ~torch.isfinite(data).all(dim=1)
        ends = [*run_starts[1:], data.shape[1]]
        for start, end in zip(run_starts, ends, strict=True):
            invalid |= data[:, start:end].eq(0).all(dim=1)
        return invalid

    def test_matches_the_whole_dataset_expression(self):
        from fastfuncstuff.utils import invalid_voxel_mask

        torch.manual_seed(0)
        data = torch.randn(40, 24) + 100.0
        run_starts = [0, 8, 16]
        data[3] = float("nan")
        data[5, 20] = float("inf")
        data[7, 8:16] = 0.0  # dead in run 2 only: outside that run's coverage
        data[9, :] = 0.0
        expected = self._reference(data.clone(), run_starts)
        got = invalid_voxel_mask(data, run_starts)
        assert torch.equal(got, expected)
        assert bool(got[3]) and bool(got[5]) and bool(got[7]) and bool(got[9])
        assert not bool(got[0])

    def test_chunking_does_not_change_the_answer(self, monkeypatch):
        """Same mask whether it takes one chunk or many."""
        from fastfuncstuff import memory as memory_module
        from fastfuncstuff.utils import invalid_voxel_mask

        torch.manual_seed(1)
        data = torch.randn(3000, 12) + 50.0
        data[17] = float("nan")
        data[2999, :] = 0.0
        whole = invalid_voxel_mask(data, [0, 6])
        monkeypatch.setattr(memory_module, "finite_scan_voxel_chunk", lambda *a, **k: 7)
        assert torch.equal(invalid_voxel_mask(data, [0, 6]), whole)

    def test_without_run_starts_the_zero_test_spans_the_series(self):
        from fastfuncstuff.utils import invalid_voxel_mask

        data = torch.ones(3, 10)
        data[1, :5] = 0.0  # zero in a would-be first run, but no runs declared
        data[2, :] = 0.0
        got = invalid_voxel_mask(data)
        assert not bool(got[1]) and bool(got[2])


class TestZeroNonFinite:
    """In-place chunked replacement for ``x[~torch.isfinite(x)] = 0``."""

    def test_matches_the_boolean_index_form(self):
        from fastfuncstuff.utils import zero_non_finite_

        torch.manual_seed(0)
        x = torch.randn(9, 4, 5)
        x[0, 0, 0] = float("nan")
        x[3, 2, 1] = float("inf")
        x[8, 3, 4] = float("-inf")
        expected = x.clone()
        expected[~torch.isfinite(expected)] = 0
        n_bad = zero_non_finite_(x)
        assert n_bad == 3
        assert torch.equal(x, expected)

    def test_zeroes_the_whole_complex_value(self):
        """Unlike ``nan_to_num_``, which would keep a finite component."""
        from fastfuncstuff.utils import zero_non_finite_

        x = torch.tensor([[complex(float("nan"), 1.0)], [complex(2.0, 3.0)]])
        assert zero_non_finite_(x) == 1
        assert x[0, 0] == 0
        assert x[1, 0] == complex(2.0, 3.0)

    def test_chunking_does_not_change_the_answer(self, monkeypatch):
        from fastfuncstuff import memory as memory_module
        from fastfuncstuff.utils import zero_non_finite_

        torch.manual_seed(2)
        x = torch.randn(500, 7)
        x[17, 3] = float("nan")
        x[499, 0] = float("inf")
        whole = x.clone()
        assert zero_non_finite_(whole) == 2
        monkeypatch.setattr(memory_module, "nonfinite_sweep_rows", lambda *a, **k: 3)
        assert zero_non_finite_(x) == 2
        assert torch.equal(x, whole)

    def test_empty_and_clean_inputs(self):
        from fastfuncstuff.utils import zero_non_finite_

        assert zero_non_finite_(torch.empty(0, 4)) == 0
        clean = torch.ones(5, 3)
        assert zero_non_finite_(clean) == 0
        assert torch.equal(clean, torch.ones(5, 3))


class TestParallelCpuHelpers:
    def test_seeded_normals_do_not_depend_on_thread_count(self, monkeypatch):
        from fastfuncstuff.utils import ParallelNormalCPU

        shape = (3, 64, 64, 32)  # past the size that takes the thread pool
        monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
        a = ParallelNormalCPU(seed=7).randn(shape)
        monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
        b = ParallelNormalCPU(seed=7).randn(shape)
        assert torch.equal(a, b)
        assert abs(float(a.mean())) < 0.01
        assert float(a.std()) == pytest.approx(1.0, abs=0.01)
        # Blocks come from distinct streams, not one stream repeated.
        flat = a.ravel()
        assert not torch.equal(flat[:1000], flat[flat.numel() // 2 : flat.numel() // 2 + 1000])

    def test_threaded_ifftn_matches_plain(self, monkeypatch):
        from fastfuncstuff.utils import batched_ifftn

        monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: False)
        monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
        x = torch.randn(7, 12, 10, 6, dtype=torch.complex64)
        torch.testing.assert_close(
            batched_ifftn(x, dim=(1, 2, 3)), torch.fft.ifftn(x, dim=(1, 2, 3))
        )


class TestConfigureTorchBackends:
    def test_sets_matmul_precision(self):
        """Reduced precision only for a tool that asks: twelve tools gained no time from it."""
        configure_torch_backends(torch.device("cpu"), tf32=True)
        assert torch.get_float32_matmul_precision() == "high"
        configure_torch_backends(torch.device("cpu"))
        assert torch.get_float32_matmul_precision() == "highest"


class TestScaleToPercentSignal:
    def test_basic_scaling(self):
        """Mean of each run should be ~100 after scaling."""
        torch.manual_seed(42)
        n_voxels, n_tp = 50, 200
        data = torch.randn(n_voxels, n_tp) + 1000.0  # positive signal
        run_starts = [0, 100]

        scaled, violations, info = scale_to_percent_signal(data.clone(), run_starts, verbose=False)

        # Mean of each run should be ~100 (within tolerance for clipping)
        for _run_idx, (start, end) in enumerate(
            zip(run_starts, run_starts[1:] + [n_tp], strict=False)
        ):
            run_mean = scaled[:, start:end].mean(dim=1)
            # Most voxels should have mean ~100
            assert torch.abs(run_mean.mean() - 100.0) < 5.0

    def test_no_violations_for_stable_signal(self):
        """Stable signal (low variance) should have no ceiling violations."""
        data = torch.ones(10, 100) * 500.0 + torch.randn(10, 100) * 0.1
        _, violations, info = scale_to_percent_signal(data, [0], max_scale=200.0, verbose=False)
        assert info["n_violations"] == 0

    def test_violations_for_extreme_signal(self):
        """Very low mean + high spikes should trigger ceiling violations."""
        data = torch.ones(5, 50) * 1.0  # very low mean
        data[0, 10] = 1000.0  # extreme spike
        _, violations, info = scale_to_percent_signal(
            data.clone(), [0], max_scale=200.0, verbose=False
        )
        assert info["n_violations"] > 0
        assert info["n_voxels_with_violations"] > 0

    def test_zero_mean_voxels(self):
        """Zero-mean voxels should be set to 0, not NaN/Inf."""
        data = torch.zeros(3, 50)
        data[1, :] = 100.0  # only voxel 1 has signal
        scaled, _, _ = scale_to_percent_signal(data.clone(), [0], verbose=False)
        assert torch.isfinite(scaled).all()
        # Zero-mean voxels should be zero
        assert (scaled[0, :] == 0).all()
        assert (scaled[2, :] == 0).all()

    def test_multi_run(self):
        """Each run should be scaled independently."""
        data = torch.ones(5, 200)
        data[:, :100] *= 500.0  # run 1 mean=500
        data[:, 100:] *= 1000.0  # run 2 mean=1000
        scaled, _, info = scale_to_percent_signal(data.clone(), [0, 100], verbose=False)
        assert info["scale_factors"].shape == (5, 2)
        assert info["mean_per_run"].shape == (5, 2)

    def test_scale_info_structure(self):
        """Check that all expected keys are present in scale_info."""
        data = torch.ones(3, 50) * 100.0
        _, _, info = scale_to_percent_signal(data.clone(), [0], verbose=False)
        assert "n_violations" in info
        assert "n_voxels_with_violations" in info
        assert "violation_voxel_indices" in info
        assert "mean_per_run" in info
        assert "scale_factors" in info

    def test_track_violations_false_matches_stats(self):
        """track_violations=False skips the full mask but reports identical stats.

        The whole-dataset reml path relies on this to avoid a tens-of-GB
        (n_voxels, n_timepoints) bool mask it never reads.
        """
        data = torch.ones(5, 50) * 1.0  # low mean -> guaranteed violations
        data[0, 10] = 1000.0
        data[3, 25] = 5000.0

        scaled_full, mask_full, info_full = scale_to_percent_signal(
            data.clone(), [0, 25], max_scale=200.0, verbose=False, track_violations=True
        )
        scaled_none, mask_none, info_none = scale_to_percent_signal(
            data.clone(), [0, 25], max_scale=200.0, verbose=False, track_violations=False
        )

        assert mask_full is not None and mask_full.shape == (5, 50)
        assert mask_none is None
        assert torch.equal(scaled_full, scaled_none)
        assert info_full["n_violations"] == info_none["n_violations"]
        assert info_full["n_voxels_with_violations"] == info_none["n_voxels_with_violations"]
        assert torch.equal(
            info_full["violation_voxel_indices"], info_none["violation_voxel_indices"]
        )
        # The reported count must match the full mask ground truth.
        assert info_none["n_violations"] == int(mask_full.sum().item())


class TestGaussianBlur3D:
    def test_basic_blur(self):
        """Blurring should reduce spatial variance."""
        rng = np.random.default_rng(42)
        data = rng.standard_normal((10, 10, 10, 3)).astype(np.float32)
        blurred = gaussian_blur_3d(
            data,
            fwhm_mm=4.0,
            voxel_sizes=(2.0, 2.0, 2.0),
            device=torch.device("cpu"),
            verbose=False,
        )
        assert blurred.shape == data.shape
        # Blurred data should have lower spatial variance
        for t in range(3):
            assert blurred[:, :, :, t].std() < data[:, :, :, t].std()

    def test_output_shape_matches_input(self):
        """Output shape should match input shape."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal((8, 8, 8, 5)).astype(np.float32)
        blurred = gaussian_blur_3d(
            data,
            fwhm_mm=4.0,
            voxel_sizes=(2.0, 2.0, 2.0),
            device=torch.device("cpu"),
            verbose=False,
        )
        assert blurred.shape == data.shape
        assert blurred.dtype == data.dtype

    def test_afni_kernel_keeps_a_constant_at_every_face(self):
        """Mirrored edges and unit-sum taps: a flat field stays flat to the last voxel,
        where the sampled kernel's zero padding darkens it."""
        data = np.full((9, 7, 6, 2), 5.0, dtype=np.float32)
        out = gaussian_blur_3d(data, 6.0, (2.0, 2.5, 3.0), device=torch.device("cpu"),
                               verbose=False, kernel="afni")  # fmt: skip
        np.testing.assert_allclose(out, 5.0, rtol=1e-6)

    def test_afni_kernel_matches_3dmerge(self, tmp_path):
        """kernel='afni' is 3dmerge -1blur_fwhm, faces included (AFNI mirrors the high
        end of x and y differently from z). Measured 2026-12-18: 4.8e-7 at 4 mm and
        3.0e-7 at 9 mm on 3 x 3 x 3.5 mm voxels, CPU and CUDA alike."""
        import shutil
        import subprocess

        nib = pytest.importorskip("nibabel")
        if shutil.which("3dmerge") is None:
            pytest.skip("AFNI 3dmerge not on PATH")
        rng = np.random.default_rng(3)
        data = rng.standard_normal((17, 13, 11, 2)).astype(np.float32)
        aff = np.diag([3.0, 3.0, 3.5, 1.0])
        nib.save(nib.Nifti1Image(data, aff), tmp_path / "in.nii.gz")
        for fwhm in (4.0, 9.0):
            subprocess.run(["3dmerge", "-overwrite", "-1blur_fwhm", f"{fwhm:g}", "-doall",
                            "-prefix", "out.nii.gz", "in.nii.gz"], cwd=tmp_path, check=True,
                           capture_output=True)  # fmt: skip
            ref = np.asarray(nib.load(tmp_path / "out.nii.gz").dataobj)
            ours = gaussian_blur_3d(data, fwhm, (3.0, 3.0, 3.5), device=torch.device("cpu"),
                                    verbose=False, kernel="afni")  # fmt: skip
            np.testing.assert_allclose(ours, ref, atol=2e-6)

    def test_wrong_ndim_raises(self):
        data = np.ones((10, 10), dtype=np.float32)
        with pytest.raises(ValueError, match="Expected 4D data"):
            gaussian_blur_3d(
                data,
                fwhm_mm=4.0,
                voxel_sizes=(2.0, 2.0, 2.0),
                device=torch.device("cpu"),
                verbose=False,
            )

    def test_anisotropic_voxels(self):
        """Should handle anisotropic voxels without error."""
        rng = np.random.default_rng(0)
        data = rng.standard_normal((6, 8, 10, 2)).astype(np.float32)
        blurred = gaussian_blur_3d(
            data,
            fwhm_mm=6.0,
            voxel_sizes=(1.0, 1.5, 3.0),
            device=torch.device("cpu"),
            verbose=False,
        )
        assert blurred.shape == data.shape

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_streaming_in_slabs_is_exact(self, monkeypatch, order):
        """Many small slabs (with a halo, for C order) give the one-slab result bit for bit."""
        import fastfuncstuff.memory as memory

        rng = np.random.default_rng(1)
        data = np.asarray(rng.standard_normal((23, 9, 7, 5)), dtype=np.float32, order=order)
        kw = dict(
            fwhm_mm=5.0, voxel_sizes=(1.0, 1.2, 2.0), device=torch.device("cpu"), verbose=False
        )
        whole = gaussian_blur_3d(data, **kw)
        slab = data.nbytes // (data.shape[0] if order == "C" else data.shape[3])
        # Room for a 2-wide slab plus the x kernel's halo (radius 9 at sigma 2.1).
        monkeypatch.setattr(memory, "get_available_memory", lambda device: 3 * slab * (2 + 2 * 9))
        np.testing.assert_array_equal(gaussian_blur_3d(data, **kw), whole)


class TestGenerateSyntheticRuns:
    def test_all_synthetic(self):
        """Generate all synthetic runs (no real data)."""
        result = generate_synthetic_runs(
            first_run_data=None,
            n_runs_total=3,
            run_length=50,
            n_voxels=100,
            verbose=False,
        )
        assert result.shape == (100, 150)
        # Values should be in the expected range
        assert result.min() >= 10.0
        assert result.max() <= 100.0

    def test_with_first_run_data(self):
        """First run is real, rest are synthetic."""
        real_data = torch.ones(20, 50) * 75.0
        result = generate_synthetic_runs(
            first_run_data=real_data,
            n_runs_total=3,
            run_length=50,
            verbose=False,
        )
        assert result.shape == (20, 150)
        # First run should be preserved exactly
        torch.testing.assert_close(result[:, :50], real_data)

    def test_reproducible_with_generator(self):
        gen1 = torch.Generator().manual_seed(123)
        r1 = generate_synthetic_runs(None, 2, 30, n_voxels=10, generator=gen1, verbose=False)
        gen2 = torch.Generator().manual_seed(123)
        r2 = generate_synthetic_runs(None, 2, 30, n_voxels=10, generator=gen2, verbose=False)
        torch.testing.assert_close(r1, r2)

    def test_raises_without_n_voxels(self):
        with pytest.raises(ValueError, match="n_voxels must be provided"):
            generate_synthetic_runs(None, 3, 50, verbose=False)


class TestLoadPerRunNuisanceFiles:
    def test_load_basic(self, tmp_path):
        """Load per-run nuisance files with 2D data."""
        for i in range(1, 4):
            data = np.random.randn(100, 3)
            np.savetxt(tmp_path / f"test_run{i:02d}_PCs.txt", data)

        prefix = str(tmp_path / "test")
        result = load_per_run_nuisance_files(prefix, 3, suffix="_PCs.txt")
        assert len(result) == 3
        for arr in result:
            assert arr is not None
            assert arr.shape == (100, 3)

    def test_missing_file_returns_none(self, tmp_path):
        """Missing files should return None for that run."""
        # Only create run 1
        np.savetxt(tmp_path / "test_run01_PCs.txt", np.random.randn(50, 2))

        result = load_per_run_nuisance_files(str(tmp_path / "test"), 2, suffix="_PCs.txt")
        assert len(result) == 2
        assert result[0] is not None
        assert result[1] is None

    def test_empty_file_returns_none(self, tmp_path):
        """Empty files should return None."""
        (tmp_path / "test_run01_PCs.txt").write_text("")
        result = load_per_run_nuisance_files(str(tmp_path / "test"), 1, suffix="_PCs.txt")
        assert result[0] is None

    def test_single_column_reshaped(self, tmp_path):
        """Single-column file should be reshaped to (n, 1)."""
        np.savetxt(tmp_path / "test_run01_PCs.txt", np.random.randn(50))
        result = load_per_run_nuisance_files(str(tmp_path / "test"), 1, suffix="_PCs.txt")
        assert result[0].ndim == 2
        assert result[0].shape[1] == 1


class TestComputePowerSpectrum:
    def test_sine_wave_peak(self):
        """A pure sine wave should have a peak at its frequency."""
        fs = 100.0  # 100 Hz sampling rate
        freq = 10.0  # 10 Hz sine wave
        t = np.arange(0, 1.0, 1.0 / fs)
        signal = np.sin(2 * np.pi * freq * t)

        freqs, amps = compute_power_spectrum(signal, sampling_rate=fs)
        peak_freq = freqs[np.argmax(amps)]
        assert abs(peak_freq - freq) < 1.5  # Within 1.5 Hz

    def test_dc_component(self):
        """Constant signal should have only DC component."""
        signal = np.ones(100) * 5.0
        freqs, amps = compute_power_spectrum(signal, sampling_rate=10.0)
        # DC component should be dominant
        assert amps[0] > amps[1:].max() * 10

    def test_rejects_2d(self):
        with pytest.raises(ValueError, match="must be 1-D"):
            compute_power_spectrum(np.ones((10, 2)), sampling_rate=1.0)


class TestComputePowerSpectra:
    def test_batch_matches_individual(self):
        """Batch result should match individual calls."""
        rng = np.random.default_rng(42)
        signals = rng.standard_normal((5, 100))

        freqs_batch, amps_batch = compute_power_spectra(signals, sampling_rate=10.0)

        for i in range(5):
            freqs_i, amps_i = compute_power_spectrum(signals[i], sampling_rate=10.0)
            np.testing.assert_array_equal(freqs_batch, freqs_i)
            np.testing.assert_allclose(amps_batch[i], amps_i, atol=1e-10)

    def test_torch_input(self):
        signals = torch.randn(3, 50)
        freqs, amps = compute_power_spectra(signals, sampling_rate=5.0)
        assert amps.shape == (3, 26)  # n_freqs = 50//2 + 1

    def test_custom_axis(self):
        """Should work with non-default axis."""
        signals = np.random.randn(100, 4)  # time along axis 0
        freqs, amps = compute_power_spectra(signals, sampling_rate=10.0, axis=0)
        assert amps.shape == (51, 4)  # 100//2 + 1 = 51


class TestCalcMemoryUsageExtended:
    def test_zero_element(self):
        """Shape with zero dimension should give 0 memory."""
        assert calc_memory_usage((0, 100)) == 0.0

    def test_int16(self):
        """int16 = 2 bytes per element."""
        mem = calc_memory_usage((1000,), dtype=torch.int16)
        assert abs(mem - 2e-6) < 1e-10


def _std_any_devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append(pytest.param("mps", marks=pytest.mark.gpu))
    return devs


@pytest.mark.parametrize("dev", _std_any_devices())
def test_std_any_matches_numpy_complex_std(dev):
    # torch 2.14's std of a complex MPS tensor came back ~40x small, which zeroed
    # NORDIC's noise threshold on Metal (ds004928: ts r 0.56 against MATLAB). The
    # size sits between 2**20 and 2**21, the slab count of a real noise volume.
    rng = np.random.default_rng(0)
    n = 1_852_200
    z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64) * 0.8 + 3
    want = np.std(z.astype(np.complex128), ddof=1)
    got = std_any(torch.from_numpy(z).to(dev))
    assert not got.is_complex()
    assert abs(float(got) - want) < 1e-4 * want
    x = rng.standard_normal(1000).astype(np.float32)
    assert abs(float(std_any(torch.from_numpy(x).to(dev))) - np.std(x, ddof=1)) < 1e-5
