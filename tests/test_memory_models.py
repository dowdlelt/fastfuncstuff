"""Do the ``bytes_per_*`` models match what the code really allocates?

A planner formula is a claim about live tensor bytes, so it can be checked without a
GPU: count the tensor storage alive while the real function runs, at two chunk sizes.
The difference over the difference in chunk size is the true cost per voxel, with every
fixed cost (designs, solvers) cancelled. What this cannot see is what a CUDA library
allocates inside one call (solver and FFT workspace) and allocator fragmentation; the
0.5 GPU safety factor is there for those.

The formulas below were 1.4x to 300x under before they were measured this way.
"""

from __future__ import annotations

import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fastfuncstuff import memory as mem

CPU = torch.device("cpu")


class PeakBytes(TorchDispatchMode):
    """Peak bytes of tensor storage created while active; inputs are not counted."""

    def __init__(self):
        super().__init__()
        self.live: dict[int, int] = {}
        self.now = self.peak = 0

    def _free(self, key):
        self.now -= self.live.pop(key)

    def _track(self, values, created):
        for x in values:
            if isinstance(x, (tuple, list)):
                self._track(x, created)
            elif isinstance(x, torch.Tensor) and x.layout == torch.strided:
                storage = x.untyped_storage()
                key = storage._cdata
                if key not in self.live and storage.nbytes():
                    self.live[key] = storage.nbytes() if created else 0
                    self.now += self.live[key]
                    weakref.finalize(storage, self._free, key)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self._track(args, created=False)
        out = func(*args, **(kwargs or {}))
        self._track(out if isinstance(out, (tuple, list)) else (out,), created=True)
        self.peak = max(self.peak, self.now)
        return out


def _peak(fn) -> int:
    with PeakBytes() as counter:
        fn()
    return counter.peak


def _decay(n):
    from fastfuncstuff.complex_me.physics import fit_complex_me_parameters

    z = torch.randn(n, 3, 40, dtype=torch.complex64)
    tes = torch.tensor([0.01, 0.03, 0.05])
    return lambda: fit_complex_me_parameters(z, tes, max_iter=2, chunk_size=n)


def _curvefit(n):
    from fastfuncstuff.processing.multiecho import _lm_curvefit_chunk

    te = torch.tensor([10.0, 25.0, 40.0, 55.0])
    y = 100 * torch.exp(-te / 30).repeat(n, 1) + torch.rand(n, 4)
    s0, t2 = torch.full((n,), 100.0), torch.full((n,), 30.0)
    return lambda: _lm_curvefit_chunk(y, te, s0, t2, torch.ones_like(y), 2)


def _blind(n):
    from fastfuncstuff.denoise.blind import BlindDenoiseConfig, run_blind_denoise

    vol = torch.randn(40, 2, n // 20, 10)
    cfg = BlindDenoiseConfig(
        mode="j_invariant",
        epochs=1,
        hidden_channels=16,
        n_temporal_blocks=2,
        spatial_blind=True,
        batch_voxels=n,
        verbose=False,
    )
    return lambda: run_blind_denoise(vol, mask=torch.ones(vol.shape[1:]).bool(), config=cfg)


_A = np.repeat(np.arange(4), 30)
_B = np.tile(np.repeat(np.arange(5), 6), 4)
_RUN = np.tile(np.arange(6), 20)


def _varpart(nested):
    def make(n):
        from fastfuncstuff.stats.variance_partition import partition_variance

        z = torch.randn(n, 120)
        return lambda: partition_variance(
            z,
            {"a": _A, "b": _B},
            run=_RUN,
            nested_gamma=nested,
            n_nuclear_taus=11,
            chunk_size=n,
            device=CPU,
            verbose=False,
        )

    return make


def _ridge(splits):
    def make(n):
        from fastfuncstuff.glm.ridge import fit_ridge_single_trial

        torch.manual_seed(0)
        cond = torch.arange(24) % 4
        trials, conditions = torch.randn(300, 24), torch.randn(300, 4)
        y = torch.randn(n, 300)
        return lambda: fit_ridge_single_trial(
            y,
            trials,
            [0, 100, 200],
            2.0,
            cond,
            conditions,
            fracs=np.linspace(0.05, 1, 20),
            polort=2,
            cv_splits=splits,
            chunk_size=n,
            device=CPU,
        )

    return make


def _trial_cv(metric):
    def make(n):
        from fastfuncstuff.glm.xval import single_trial_cv_helper

        betas = torch.randn(4, n, 120)
        cond, run = torch.arange(120) % 20, torch.arange(120) // 40
        return lambda: single_trial_cv_helper(
            betas, cond, run, LORO, metric=metric, device=CPU, chunk_size=n, verbose=False
        )

    return make


LORO = [([1, 2], [0]), ([0, 2], [1]), ([0, 1], [2])]
REPEATED = [([0], [1, 2]), ([1], [0, 2]), ([2], [0, 1])]

CASES = {
    # name: (make(n) -> call, float32 model bytes, float64 work?)
    "complex decay": (_decay, mem.bytes_per_voxel_decay_fit(40, 3), True),
    "t2* curvefit": (_curvefit, mem.bytes_per_voxel_t2s_curvefit(4), True),
    "blind-spot net": (_blind, mem.bytes_per_voxel_blindspot(40, 16, 2), False),
    "varpart nested": (
        _varpart(True),
        mem.bytes_per_voxel_varpart(120, 3, 6, n_pairs=1, max_rank=3, n_taus=11),
        False,
    ),
    "varpart pooled": (
        _varpart(False),
        mem.bytes_per_voxel_varpart(120, 3, 6, n_pairs=1, max_rank=3, n_taus=11, nested=False),
        False,
    ),
    # On the CPU the betas are not uploaded, and SSE's z-scoring clone is a host copy too.
    "trial cv cod": (
        _trial_cv("cod"),
        mem.bytes_per_voxel_trial_cv(4, 120, 20, 40, 3, False) - 4 * 4 * 120,
        False,
    ),
    "trial cv sse": (
        _trial_cv("sse"),
        mem.bytes_per_voxel_trial_cv(4, 120, 20, 40, 3, True),
        False,
    ),
    "ridge loro": (_ridge(LORO), mem.bytes_per_voxel_ridge_cv(300, 24, 20, True), False),
    "ridge repeated": (_ridge(REPEATED), mem.bytes_per_voxel_ridge_cv(300, 24, 20), False),
}


@pytest.mark.parametrize("name", CASES)
def test_model_matches_measured_bytes(name):
    make, model, double = CASES[name]
    small, large = 400, 1200
    true = (_peak(make(large)) - _peak(make(small))) / (large - small)
    ratio = true / (model * (2 if double else 1))
    # Above ~1.5 the 0.5 safety factor starts to run out; far below, chunks are needlessly small.
    assert 0.6 < ratio < 1.25, f"{name}: {true:.0f} B measured, {model} modelled"


def test_metal_takes_the_gpu_safety_factor(monkeypatch):
    """dyn_chunk_estimator gave MPS the CPU's 0.75 share."""
    seen = []

    def available(device, safety_factor=None, empty_cache=True):
        seen.append(safety_factor)
        return 10**9

    monkeypatch.setattr(mem, "get_available_memory", available)
    for dev in ("mps", "cpu"):
        mem.dyn_chunk_estimator(10_000, 300, 5, device=torch.device(dev), operation="denoise")
    cfg = mem.get_memory_config()
    assert seen == [cfg.gpu_safety_factor, cfg.cpu_safety_factor]


def test_xval_batch_is_capped_on_metal(monkeypatch):
    """The x4 / x20 batch multipliers were capped to free memory on CUDA only."""
    from fastfuncstuff.glm import xval

    monkeypatch.setattr(xval, "get_available_memory", lambda device: 100 * 10**6)
    kw = {"cv_splits": LORO, "run_lengths": np.array([200] * 3), "use_fast_r2": True}
    capped = xval._cap_batch_to_free_vram(500_000, device=torch.device("mps"), **kw)
    assert capped < 10_000
    assert xval._cap_batch_to_free_vram(500_000, device=CPU, **kw) == 500_000


def test_loro_pc_chunks_follow_the_longest_run():
    """One long run among short ones peaked well past a plan made from the mean length."""
    kw = {
        "n_voxels": 10**7,
        "n_timepoints": 1000,
        "n_task_regressors": 2,
        "device": CPU,
        "operation": "denoise",
        "cv_strategy": 1,
        "n_runs": 5,
        "max_components": 1,
        "max_chunk_size": 10**7,
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mem, "get_available_memory", lambda *a, **k: 10**9)
        even = mem.dyn_chunk_estimator(**kw, longest_run=200)
        uneven = mem.dyn_chunk_estimator(**kw, longest_run=600)
        assert mem.dyn_chunk_estimator(**kw) == even
    assert uneven * 6 * 600 * 4 <= 10**9


def test_blok_assignment_does_not_depend_on_the_piece_size(monkeypatch):
    from fastfuncstuff.processing import cost_blok

    def index(step):
        monkeypatch.setattr(cost_blok, "estimate_chunk_size", lambda *a, **k: step)
        return cost_blok.assign_bloks((101, 100, 100), bloktype="tohd", blokrad=4.0, device=CPU)

    whole, pieces = index(10**9), index(300_007)
    assert torch.equal(whole.index, pieces.index) and whole.nblok == pieces.nblok


@pytest.mark.parametrize("kw", [{"metric": "sse"}, {"metric": "cod", "zscore_by_run": True}])
def test_trial_scores_do_not_depend_on_the_chunk(kw):
    """The normalization moved inside the chunk loop, so no copy of every beta is made."""
    from fastfuncstuff.glm.xval import single_trial_cv_helper

    betas = 5 + torch.randn(3, 50, 24, generator=torch.Generator().manual_seed(2))
    cond, run = torch.arange(24) % 4, torch.arange(24) // 8
    before = betas.clone()
    whole, pieces = (
        single_trial_cv_helper(
            betas, cond, run, LORO, device=CPU, chunk_size=c, verbose=False, **kw
        )["r2"]
        for c in (50, 7)
    )
    torch.testing.assert_close(whole, pieces, rtol=1e-6, atol=1e-6)
    assert torch.equal(betas, before)


@pytest.mark.gpu
def test_offloading_a_cut_series_packs_nothing_on_the_card():
    from fastfuncstuff.memory import offload_to_host

    x = torch.randn(64, 64, 64, 40, device="cuda")
    view = x[..., :37]
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    host = offload_to_host(view)
    assert torch.cuda.max_memory_allocated() - before < view.numel() * 4 / 2 + 2**26
    assert torch.equal(host, view.cpu())
