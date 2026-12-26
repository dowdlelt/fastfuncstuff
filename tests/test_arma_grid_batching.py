"""The (a, b) search gives one answer, whether or not the grid fits in memory."""

import pytest
import torch
from torch.testing import assert_close

from fastfuncstuff import memory
from fastfuncstuff.glm import arma, arma_fast

CPU = torch.device("cpu")
N, V = 400, 160
A, B = arma.get_default_arma_grids(CPU)


@pytest.fixture(params=["semiseparable", "banded", "dense"])
def kind(request, monkeypatch):
    """Each whitener in turn: the default, -afni_mode, and a device without the fast kernels."""
    if request.param == "banded":
        monkeypatch.setattr(arma._REML_MODE, "afni_faithful", True)
    if request.param == "dense":
        monkeypatch.setattr(arma_fast, "semiseparable_search_available", lambda device: False)
    assert arma._whitener_kind(CPU, None) == request.param
    return request.param


def _slow_noise(baseline: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Voxels with weak, slowly decaying noise: a = 0.8, b = -0.7. Its narrow valley in the
    likelihood is what the coarse-to-fine search can miss and a search of all pairs finds."""
    g = torch.Generator().manual_seed(3)
    e = torch.randn(V, N + 1, generator=g, dtype=torch.float64)
    y = torch.zeros(V, N, dtype=torch.float64)
    for t in range(N):
        y[:, t] = e[:, t + 1] - 0.7 * e[:, t] + (0.8 * y[:, t - 1] if t else 0)
    ramp = torch.linspace(-1, 1, N, dtype=torch.float64)
    x = torch.stack([torch.ones(N, dtype=torch.float64), ramp, torch.sin(9 * ramp)], 1)
    return (y + baseline).float(), x.float()


def _fit(y, x, batching, **kw):
    fit = arma.fit_glm_arma11(
        y, x, tr=1.0, device=CPU, verbose=False, use_grid_batching=batching, run_starts=[0, 240], **kw
    )  # fmt: skip
    return fit.arma_params, fit


@pytest.mark.parametrize("voxels_at_once", [V, 37])
@pytest.mark.parametrize("pairs_at_once", [1, 20])
def test_low_memory_search_chooses_the_same_noise_model(
    kind, pairs_at_once, voxels_at_once, monkeypatch
):
    monkeypatch.setattr(arma, "plan_arma_grid_batches", lambda *a: (pairs_at_once, voxels_at_once))
    y, x = _slow_noise()
    whole, fit = _fit(y, x, False)
    parts, fit_parts = _fit(y, x, True)
    assert_close(parts, whole, rtol=0, atol=0)
    assert_close(fit_parts.tstats, fit.tstats, rtol=1e-5, atol=1e-5)


def test_exhaustive_is_a_different_search_and_also_the_same_in_parts(kind):
    y, x = _slow_noise()
    descent, _ = _fit(y, x, False)
    whole, _ = _fit(y, x, False, force_exhaustive_search=True)
    parts, _ = _fit(y, x, True, force_exhaustive_search=True)
    # Otherwise the test above could not tell the two searches apart.
    assert (whole != descent).any(dim=1).sum() > 5
    lam = [arma._compute_arma11_lambda(p[:, 0], p[:, 1]) for p in (whole, parts)]
    assert_close(lam[1], lam[0], rtol=0, atol=1e-6)  # ties between white-noise pairs aside


def test_low_memory_search_survives_a_large_baseline():
    """Its own likelihood squared the baseline in float32 (REML search conditioning)."""
    y, x = _slow_noise(baseline=20000.0)
    exact, _ = _fit(y.double(), x.double(), False, use_double=True)
    parts, _ = _fit(y, x, True)
    assert (parts.double() - exact).abs().amax(dim=1).lt(1e-4).float().mean() > 0.97


def test_low_memory_search_keeps_the_likelihood_surface():
    y, x = _slow_noise()
    _, whole = _fit(y, x, False, save_profile_likelihoods=True)
    _, parts = _fit(y, x, True, save_profile_likelihoods=True)
    assert parts.reml_surface_params == whole.reml_surface_params
    assert_close(parts.reml_lklhd_surface, whole.reml_lklhd_surface, rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("censored", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_estimate_is_the_size_of_the_grid(kind, dtype, censored):
    """It counted T x T a pair for whiteners of 3 T: 2.2 GB for 6 MB on 2,247 volumes."""
    x = _slow_noise()[1].to(dtype)
    tau = torch.arange(N) + (torch.arange(N) > 100) if censored else None
    kw = {"dtype": dtype, "run_starts": [0, 240], "tau": tau}
    grid = arma.precompute_reml_grid(x, N, A, B, CPU, **kw)
    held = sum(
        v.nbytes for pair in grid.values() for v in pair.values() if not isinstance(v, float)
    )
    assert arma.reml_grid_bytes(A, B, N, x.shape[1], CPU, **kw) == (len(grid), held)


def test_long_run_switches_only_when_its_real_size_is_too_big(monkeypatch):
    _, fast = arma.reml_grid_bytes(A, B, 2247, 6, CPU)
    monkeypatch.setattr(memory, "get_available_memory", lambda device: 1 << 30)
    assert memory.arma_grid_fits(fast, CPU)
    monkeypatch.setattr(arma_fast, "semiseparable_search_available", lambda device: False)
    _, dense = arma.reml_grid_bytes(A, B, 2247, 6, CPU)
    assert not memory.arma_grid_fits(dense, CPU)
    pairs, voxels = memory.plan_arma_grid_batches(10**6, 2247, 6, dense // 117, CPU)
    assert 1 <= pairs < 117
    assert 1 <= voxels < 10**6
