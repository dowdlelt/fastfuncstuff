"""-afni_mode on the CPU solves inside the band; the full inverse is the yardstick."""

import pytest
import torch

from fastfuncstuff.glm.arma import precompute_reml_grid, set_afni_mode
from fastfuncstuff.glm.arma import search_voxels_precomputed_grid_hierarchical as search
from fastfuncstuff.glm.whiten import arma11_whitener, arma11_whiteners
from fastfuncstuff.glm.whiten_banded import BandedWhitener, arma11_banded_whiteners

CPU = torch.device("cpu")
A = torch.arange(9, dtype=torch.float64) * 0.1
B = torch.arange(-8, 9, dtype=torch.float64) * 0.1


@pytest.fixture(autouse=True)
def _afni_mode():
    set_afni_mode(True)
    yield
    set_afni_mode(False)


@pytest.mark.parametrize("run_starts", [None, [0, 70, 200], [0, 100, 200]])
def test_band_solve_is_the_full_inverse(run_starts):
    n = 300
    g = torch.Generator().manual_seed(0)
    full, logdet, pairs = arma11_whiteners(
        A, B, n, run_starts=run_starts, device=CPU, dtype=torch.float64
    )
    band, logdet_b, pairs_b = arma11_banded_whiteners(
        A, B, n, run_starts=run_starts, dtype=torch.float64
    )
    assert pairs_b == pairs and len(pairs) > 50
    torch.testing.assert_close(logdet_b, logdet, rtol=1e-10, atol=1e-10)
    y = torch.randn(37, n, generator=g, dtype=torch.float64)  # 37: a part-filled last tile
    x = torch.randn(n, 5, generator=g, dtype=torch.float64)
    for f, w in zip(full, band, strict=True):
        torch.testing.assert_close(w.rows(y), f.rows(y), rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(w.cols(x), f.cols(x), rtol=1e-9, atol=1e-10)


def test_search_picks_the_same_parameters(monkeypatch):
    """The whole path the tool takes, against the same path on full inverses."""
    import fastfuncstuff.glm.whiten_banded as wb

    g = torch.Generator().manual_seed(1)
    n = 240
    e = torch.randn(60, n, generator=g, dtype=torch.float64)
    y = e.clone()
    for t in range(1, n):
        y[:, t] = 0.5 * y[:, t - 1] + e[:, t] + 0.2 * e[:, t - 1]
    x = torch.linspace(-1, 1, n, dtype=torch.float64)[:, None] ** torch.arange(3)
    kw = {"n_timepoints": n, "a_grid": A, "b_grid": B, "device": CPU, "dtype": torch.float64}
    grid = precompute_reml_grid(x, **kw)
    assert all(isinstance(v["whitener"], BandedWhitener) for v in grid.values())
    monkeypatch.setattr(
        wb,
        "arma11_banded_whiteners",
        lambda a, b, n, run_starts=None, dtype=None: arma11_whiteners(
            a, b, n, run_starts=run_starts, device=CPU, dtype=dtype
        ),
    )
    full = precompute_reml_grid(x, **kw)
    assert not any(isinstance(v["whitener"], BandedWhitener) for v in full.values())
    params, lik = search(x, y, grid, CPU)
    params_f, lik_f = search(x, y, full, CPU)
    assert torch.equal(params, params_f) and params[:, 0].unique().numel() > 2
    torch.testing.assert_close(lik, lik_f, rtol=1e-10, atol=1e-8)


def test_one_pair_and_the_wrong_device():
    w = arma11_whitener(0.6, 0.2, 50, device=CPU, dtype=torch.float64)
    assert isinstance(w, BandedWhitener) and w.nbytes < 50 * 50 * 8
    with pytest.raises(ValueError, match="CPU"):
        w.to("cuda")
