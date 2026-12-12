"""Tests for exact O(T) semiseparable ARMA(1,1) Cholesky whitening and REML search."""

from __future__ import annotations

import pytest
import torch

from fastfuncstuff.glm import arma_fast
from fastfuncstuff.glm.arma import (
    build_arma11_covariance_batch,
    fit_glm_arma11,
    precompute_reml_grid,
    search_voxels_precomputed_grid,
    search_voxels_precomputed_grid_hierarchical,
    set_afni_mode,
)
from fastfuncstuff.glm.arma_fast import (
    SemiseparableWhitener,
    arma11_semiseparable_whiteners,
    stack_semisep_cols,
    stack_semisep_t_cols,
)
from fastfuncstuff.glm.whiten import stack_cols

CPU = torch.device("cpu")
F64 = torch.float64
F32 = torch.float32
A_SMALL = torch.tensor([0.0, 0.3, 0.6, 0.8], dtype=F64)
B_SMALL = torch.tensor([-0.4, 0.0, 0.2, 0.5], dtype=F64)


@pytest.mark.parametrize(
    "lens, censor",
    [
        ([60], False),
        ([40, 40, 40], False),
        ([35, 55, 25], False),
        ([40, 50, 35], True),
    ],
    ids=["single", "equal_runs", "unequal_runs", "censored_runs"],
)
def test_semiseparable_whitener_matches_dense_cholesky_f64(lens: list[int], censor: bool) -> None:
    torch.manual_seed(0)
    n = sum(lens)
    run_starts = [sum(lens[:i]) for i in range(len(lens))]
    tau = None
    if censor:
        tau = torch.cat([torch.sort(torch.randperm(m + 8)[:m]).values for m in lens])

    R, _, pairs_dense = build_arma11_covariance_batch(
        A_SMALL, B_SMALL, n, CPU, F64, run_starts=run_starts, tau=tau
    )
    L = torch.linalg.cholesky(R)
    eye = torch.eye(n, dtype=F64).expand(len(pairs_dense), -1, -1)
    L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
    logdet_ref = 2.0 * torch.log(torch.diagonal(L, dim1=1, dim2=2) + 1e-10).sum(dim=1)

    ws, logdet_ss, pairs_ss = arma11_semiseparable_whiteners(
        A_SMALL, B_SMALL, n, run_starts=run_starts, tau=tau, device=CPU, dtype=F64
    )
    assert pairs_ss == pairs_dense
    torch.testing.assert_close(logdet_ss, logdet_ref, rtol=0.0, atol=1e-10)

    X = torch.randn(n, 7, dtype=F64)
    Q = torch.randn(len(ws), n, 7, dtype=F64)
    Y = torch.randn(17, n, dtype=F64)

    for i, w in enumerate(ws):
        assert isinstance(w, SemiseparableWhitener)
        torch.testing.assert_close(w.cols(X), L_inv[i] @ X, rtol=0.0, atol=1e-10)
        torch.testing.assert_close(w.t_cols(Q[i]), L_inv[i].T @ Q[i], rtol=0.0, atol=1e-10)
        torch.testing.assert_close(w.rows(Y), Y @ L_inv[i].T, rtol=0.0, atol=1e-10)

    torch.testing.assert_close(stack_cols(ws, X), L_inv @ X, rtol=0.0, atol=1e-10)
    torch.testing.assert_close(stack_semisep_cols(ws, X), L_inv @ X, rtol=0.0, atol=1e-10)
    torch.testing.assert_close(
        stack_semisep_t_cols(ws, Q),
        torch.bmm(L_inv.transpose(1, 2), Q),
        rtol=0.0,
        atol=1e-10,
    )


def _make_ar_series(
    n_voxels: int, n_time: int, run_starts: list[int], dtype: torch.dtype, seed: int = 7
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(n_voxels, n_time, generator=g, dtype=dtype)
    Y = torch.empty_like(eps)
    rho = torch.linspace(0.0, 0.75, n_voxels, dtype=dtype)
    starts = set(run_starts)
    for t in range(n_time):
        if t in starts:
            Y[:, t] = eps[:, t]
        else:
            Y[:, t] = rho * Y[:, t - 1] + eps[:, t]
    return Y


@pytest.mark.parametrize("dtype", [F64, F32], ids=["f64", "f32"])
@pytest.mark.parametrize("hierarchical", [False, True], ids=["exhaustive", "hierarchical"])
@pytest.mark.parametrize("censor", [False, True], ids=["uncensored", "censored"])
def test_reml_search_matches_dense_path(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, hierarchical: bool, censor: bool
) -> None:
    torch.manual_seed(11)
    lens = [60, 70]
    T = sum(lens)
    K = 8
    V = 128
    run_starts = [0, 60]
    tau = (
        torch.cat([torch.sort(torch.randperm(m + 6)[:m]).values for m in lens]) if censor else None
    )
    X = torch.randn(T, K, dtype=dtype)
    Y = _make_ar_series(V, T, run_starts, dtype)
    a_grid = torch.linspace(0.0, 0.8, 5, dtype=dtype)
    b_grid = torch.linspace(-0.6, 0.6, 7, dtype=dtype)

    g_ss = precompute_reml_grid(
        X, T, a_grid, b_grid, CPU, dtype=dtype, run_starts=run_starts, tau=tau
    )
    assert isinstance(next(iter(g_ss.values()))["whitener"], SemiseparableWhitener)
    if hierarchical:
        bp_ss, bl_ss = search_voxels_precomputed_grid_hierarchical(X, Y, g_ss, CPU)
        surf_ss = None
    else:
        bp_ss, bl_ss, surf_ss, _ = search_voxels_precomputed_grid(
            X, Y, g_ss, CPU, return_profile=True
        )

    monkeypatch.setattr(arma_fast, "semiseparable_search_available", lambda _d: False)
    g_dn = precompute_reml_grid(
        X, T, a_grid, b_grid, CPU, dtype=dtype, run_starts=run_starts, tau=tau
    )
    assert not isinstance(next(iter(g_dn.values()))["whitener"], SemiseparableWhitener)
    if hierarchical:
        bp_dn, bl_dn = search_voxels_precomputed_grid_hierarchical(X, Y, g_dn, CPU)
        surf_dn = None
    else:
        bp_dn, bl_dn, surf_dn, _ = search_voxels_precomputed_grid(
            X, Y, g_dn, CPU, return_profile=True
        )

    atol_lik = 1e-10 if dtype == F64 else 1e-3
    torch.testing.assert_close(bl_ss, bl_dn, rtol=1e-6 if dtype == F32 else 0.0, atol=atol_lik)
    # Every (a, -a) pair yields identical white noise (lambda == 0, R == I), so a
    # 1-ULP rounding difference (~1e-13) can swap (0, 0) with (0.6, -0.6) at identical
    # likelihood. Verify exact (a, b) agreement everywhere lambda > 0, and identical
    # lambda everywhere.
    from fastfuncstuff.glm.arma import _compute_arma11_lambda

    lam_ss = _compute_arma11_lambda(bp_ss[:, 0], bp_ss[:, 1])
    lam_dn = _compute_arma11_lambda(bp_dn[:, 0], bp_dn[:, 1])
    assert isinstance(lam_ss, torch.Tensor) and isinstance(lam_dn, torch.Tensor)
    torch.testing.assert_close(lam_ss, lam_dn, rtol=0.0, atol=1e-12)
    non_white = (lam_ss.abs() > 1e-12) | (lam_dn.abs() > 1e-12)
    torch.testing.assert_close(bp_ss[non_white], bp_dn[non_white], rtol=0.0, atol=0.0)
    if surf_ss is not None and surf_dn is not None:
        torch.testing.assert_close(
            surf_ss, surf_dn, rtol=1e-5 if dtype == F32 else 0.0, atol=atol_lik
        )


def test_hierarchical_large_k_bucket_sort_matches_dense(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the G_act * K > 2048 large-K cohort path in hierarchical search."""
    torch.manual_seed(23)
    T, K, V = 180, 64, 96
    X = torch.randn(T, K, dtype=F64)
    Y = _make_ar_series(V, T, [0], F64, seed=23)
    a_grid = torch.linspace(0.0, 0.8, 9, dtype=F64)
    b_grid = torch.linspace(-0.8, 0.8, 17, dtype=F64)

    g_ss = precompute_reml_grid(X, T, a_grid, b_grid, CPU, dtype=F64)
    bp_ss, bl_ss = search_voxels_precomputed_grid_hierarchical(X, Y, g_ss, CPU)

    monkeypatch.setattr(arma_fast, "semiseparable_search_available", lambda _d: False)
    g_dn = precompute_reml_grid(X, T, a_grid, b_grid, CPU, dtype=F64)
    bp_dn, bl_dn = search_voxels_precomputed_grid_hierarchical(X, Y, g_dn, CPU)

    torch.testing.assert_close(bl_ss, bl_dn, rtol=0.0, atol=1e-9)
    torch.testing.assert_close(bp_ss, bp_dn, rtol=0.0, atol=0.0)


def test_end_to_end_fit_glm_arma11_matches_dense(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(31)
    T, K, V = 120, 6, 64
    X = torch.randn(T, K, dtype=F32)
    true_betas = torch.randn(V, K, dtype=F32)
    Y = true_betas @ X.T + _make_ar_series(V, T, [0, 60], F32, seed=31)
    a_grid = torch.linspace(0.0, 0.8, 5, dtype=F32)
    b_grid = torch.linspace(-0.6, 0.6, 7, dtype=F32)

    res_ss = fit_glm_arma11(
        Y, X, tr=1.0, run_starts=[0, 60], a_grid=a_grid, b_grid=b_grid, device=CPU, verbose=False
    )

    monkeypatch.setattr(arma_fast, "semiseparable_search_available", lambda _d: False)
    res_dn = fit_glm_arma11(
        Y, X, tr=1.0, run_starts=[0, 60], a_grid=a_grid, b_grid=b_grid, device=CPU, verbose=False
    )

    torch.testing.assert_close(res_ss.arma_params, res_dn.arma_params, rtol=0.0, atol=0.0)
    torch.testing.assert_close(res_ss.betas, res_dn.betas, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(res_ss.tstats, res_dn.tstats, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(res_ss.r2, res_dn.r2, rtol=1e-5, atol=1e-5)


def test_afni_faithful_stays_on_dense_banded_path() -> None:
    X = torch.randn(60, 4, dtype=F64)
    a_grid = torch.tensor([0.0, 0.4], dtype=F64)
    b_grid = torch.tensor([-0.2, 0.0, 0.2], dtype=F64)
    set_afni_mode(True)
    try:
        g = precompute_reml_grid(X, 60, a_grid, b_grid, CPU, dtype=F64)
        assert not isinstance(next(iter(g.values()))["whitener"], SemiseparableWhitener)
    finally:
        set_afni_mode(False)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_triton_fit_matches_dense(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = torch.device("cuda")
    if not arma_fast.semiseparable_search_available(cuda):
        pytest.skip("no Triton")
    torch.manual_seed(37)
    T, K, V = 200, 6, 256
    X = torch.randn(T, K, dtype=F32)
    Y = torch.randn(V, K, dtype=F32) @ X.T + _make_ar_series(V, T, [0, 100], F32, seed=37)
    a_grid = torch.linspace(0.0, 0.8, 5, dtype=F32)
    b_grid = torch.linspace(-0.6, 0.6, 7, dtype=F32)
    kw = dict(tr=1.0, run_starts=[0, 100], a_grid=a_grid, b_grid=b_grid, device=cuda, verbose=False)

    res_ss = fit_glm_arma11(Y, X, **kw)
    monkeypatch.setattr(arma_fast, "semiseparable_search_available", lambda _d: False)
    res_dn = fit_glm_arma11(Y, X, **kw)

    # Measured on CUDA: identical (a, b), betas within 2e-6, t within 6e-5 (T=600, 20k voxels).
    torch.testing.assert_close(res_ss.arma_params, res_dn.arma_params, rtol=0.0, atol=0.0)
    torch.testing.assert_close(res_ss.betas, res_dn.betas, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(res_ss.tstats, res_dn.tstats, rtol=1e-4, atol=1e-3)
