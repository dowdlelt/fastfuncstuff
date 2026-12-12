"""Partial eigensolve (policy_linalg.eigh_above / lapack_evr), the NORDIC hot path on a Mac."""

import pytest
import torch

from fastfuncstuff import lapack_evr
from fastfuncstuff import policy_linalg as P


def _graded_gram(n: int, n_signal: int, dtype, seed: int = 0) -> torch.Tensor:
    """A NORDIC-like Gram: a few huge signal eigenvalues over a dense noise bulk six
    decades below, built exactly in float64 and then rounded to ``dtype``."""
    g = torch.Generator().manual_seed(seed)
    cplx = dtype.is_complex
    a = torch.randn(n, n, generator=g, dtype=torch.complex128 if cplx else torch.float64)
    q, _ = torch.linalg.qr(a)
    signal = torch.logspace(9, 7, n_signal, dtype=torch.float64)
    noise = torch.linspace(3e3, 1.2e4, n - n_signal, dtype=torch.float64)
    lam = torch.cat([signal, noise])
    gram = (q * lam.to(q.dtype)) @ q.mH
    return (0.5 * (gram + gram.mH)).to(dtype)


needs_native = pytest.mark.skipif(
    not lapack_evr.available(torch.complex64), reason="no Accelerate LAPACK on this platform"
)


@needs_native
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.float32, torch.float64])
def test_eigh_above_recovers_pairs(dtype):
    a = _graded_gram(200, 20, dtype)
    vl = 8e3
    w, v = lapack_evr.eigh_above(a.numpy(), vl)
    ref = torch.linalg.eigvalsh(a.to(torch.complex128 if dtype.is_complex else torch.float64))
    assert len(w) == int((ref > vl).sum())
    w_t, v_t = torch.from_numpy(w).double(), torch.from_numpy(v)
    assert torch.all(w_t[1:] >= w_t[:-1])
    big = a.to(v_t.dtype)
    resid = (big @ v_t - v_t * w_t.to(v_t.dtype)).norm(dim=0).max()
    tol = 1e-5 if dtype in (torch.complex64, torch.float32) else 1e-12
    assert resid <= tol * ref[-1]


@needs_native
def test_threshold_count_matches_float64_on_graded_spectrum():
    """The bug that motivated it: float32 divide-and-conquer eigh (torch's) biased the
    near-threshold eigenvalues of real NORDIC Grams low and kept ~3% too few
    components. The partial solve must count like float64."""
    a = _graded_gram(400, 40, torch.complex64, seed=3)
    vl = 7.5e3
    exact = int((torch.linalg.eigvalsh(a.to(torch.complex128)) > vl).sum())
    w, _, k = P.eigh_above(a[None], vl)
    assert abs(int(k[0]) - exact) <= 1


def test_native_and_fallback_agree(monkeypatch):
    a = torch.stack([_graded_gram(160, s, torch.complex64, seed=s) for s in (5, 10, 15)])
    a[2] = a[2] * 1e-6  # nothing above the cut: k = 0, all-zero padding
    vl = 1e5  # in the gap between bulk and signal: the count is not a rounding call
    w1, v1, k1 = P.eigh_above(a, vl)
    monkeypatch.setattr(P, "eigh_above_native", lambda _a: False)
    w2, v2, k2 = P.eigh_above(a, vl)
    assert torch.equal(k1, k2) and k1[2] == 0
    assert torch.all(w1[:, :-1] >= w1[:, 1:])  # descending
    torch.testing.assert_close(w1, w2, rtol=1e-4, atol=1e-2)
    for i in range(3):
        k = int(k1[i])
        p1 = v1[i, :, :k] @ v1[i, :, :k].mH
        p2 = v2[i, :, :k] @ v2[i, :, :k].mH
        torch.testing.assert_close(p1, p2, rtol=0, atol=1e-3)
        if k < v1.shape[-1]:
            assert v1[i, :, k:].abs().max() == 0


@needs_native
def test_real_evr_ignores_unwritten_workspace_query(monkeypatch):
    import numpy as np

    original = np.empty

    def poison_query(shape, dtype=float, **kwargs):
        buf = original(shape, dtype=dtype, **kwargs)
        if shape == 2 and buf.dtype == np.float64:
            buf.fill(np.nan)
        return buf

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", poison_query)
        w, _ = lapack_evr.eigh_above(np.diag([1.0, 2.0, 3.0]), 1.5)
    np.testing.assert_allclose(w, [2.0, 3.0])
