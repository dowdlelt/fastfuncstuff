"""Variance normalisation: does it recover a noise level we planted?

The claim under test is that dividing by *noise* std beats dividing by total std, and
that the degrees-of-freedom correction removes a real bias. Both are checkable against
data whose noise level we set ourselves.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastfuncstuff.decomposition.varnorm import (
    apply_noise_std_map,
    noise_std_map,
    variance_normalize,
)

CPU = torch.device("cpu")


def _data(n_vox, n_time, noise_sd, rank=5, signal_amp=0.0, seed=0):
    """(n_vox, n_time) = shared low-rank signal + per-voxel iid noise of known sd."""
    rng = np.random.default_rng(seed)
    noise_sd = np.broadcast_to(np.asarray(noise_sd, dtype=float), (n_vox,))
    x = rng.standard_normal((n_vox, n_time)) * noise_sd[:, None]
    if signal_amp:
        ts = rng.standard_normal((rank, n_time))
        load = rng.standard_normal((n_vox, rank))
        x = x + signal_amp * (load @ ts)
    return torch.tensor(x, dtype=torch.float64, device=CPU)


def test_recovers_a_planted_noise_level():
    """With no signal, the estimated noise std must match the sd we generated with."""
    true_sd = 2.5
    x = _data(n_vox=20000, n_time=120, noise_sd=true_sd, seed=1)
    est, const, n_const = noise_std_map(x)
    assert n_const == 0 and not const.any()
    assert abs(float(est.mean()) - true_sd) < 0.03 * true_sd


def test_bias_shrinks_as_voxels_outnumber_timepoints():
    """The documented assumption, pinned as a test rather than left as a footnote.

    The top r principal directions of a finite sample capture more than their share of
    noise variance (Marchenko-Pastur spread), so the residual under-estimates the noise
    when V is close to T. fMRI runs far from that regime; this records where the estimator
    stops being trustworthy.
    """
    true_sd, n_time, r = 2.5, 200, 30
    ratios = []
    for n_vox in (400, 2000, 20000):
        x = _data(n_vox=n_vox, n_time=n_time, noise_sd=true_sd, seed=1)
        est, _, _ = noise_std_map(x, signal_rank=r)
        ratios.append(float(est.mean()) / true_sd)

    assert ratios[0] < ratios[1] < ratios[2], ratios
    assert ratios[0] < 0.92, "V~2T should show visible downward bias"
    assert ratios[-1] > 0.97, "at fMRI scale the bias should be under a few percent"


def test_dof_correction_removes_a_real_bias():
    """Without the correction the residual std is biased low by sqrt((T-r-1)/(T-1)).

    This test would fail if the correction were dropped, which is the point of having it.
    """
    n_time, r, true_sd = 60, 30, 1.0
    x = _data(n_vox=30000, n_time=n_time, noise_sd=true_sd, seed=2)
    est, _, _ = noise_std_map(x, signal_rank=r)

    corrected = float(est.mean())
    uncorrected = corrected * np.sqrt((n_time - r - 1) / (n_time - 1))

    assert abs(corrected - true_sd) < 0.04 * true_sd
    # The uncorrected value is materially off at this rank -- ~30% here.
    assert uncorrected < 0.85 * true_sd


def test_noise_std_ignores_signal_that_total_std_does_not():
    """The whole reason for this module: total std tracks signal, noise std should not."""
    n_vox, n_time = 20000, 120
    quiet = _data(n_vox, n_time, noise_sd=1.0, signal_amp=0.0, seed=3)
    loud = _data(n_vox, n_time, noise_sd=1.0, signal_amp=3.0, rank=5, seed=3)

    total_quiet = float(torch.std(quiet, dim=1, unbiased=True).mean())
    total_loud = float(torch.std(loud, dim=1, unbiased=True).mean())
    noise_quiet = float(noise_std_map(quiet)[0].mean())
    noise_loud = float(noise_std_map(loud)[0].mean())

    # Adding strong signal inflates total std a lot...
    assert total_loud > 1.5 * total_quiet
    # ...but must leave the noise estimate essentially where it was.
    assert abs(noise_loud - noise_quiet) < 0.10 * noise_quiet


def test_normalisation_equalises_heteroscedastic_noise():
    """Voxels generated with wildly different noise levels end up on a common scale."""
    n_vox, n_time = 20000, 120
    sds = np.linspace(0.5, 20.0, n_vox)
    x = _data(n_vox, n_time, noise_sd=sds, signal_amp=0.0, seed=4)

    before = torch.std(x, dim=1, unbiased=True)
    out, n_const = variance_normalize(x)
    after = torch.std(out, dim=1, unbiased=True)

    assert n_const == 0
    # A 40x spread in noise scale collapses to near-uniform.
    assert float(before.max() / before.min()) > 20
    assert float(after.max() / after.min()) < 1.6


def test_normalisation_preserves_snr_differences():
    """Noise normalisation must NOT flatten total variance -- that is total-std's job.

    Equal signal on top of unequal noise means unequal SNR, and a high-SNR voxel should
    come out of normalisation with more variance than a low-SNR one. Dividing by total
    std would erase exactly that, which is why this module does not.
    """
    n_vox, n_time = 20000, 120
    sds = np.linspace(0.5, 20.0, n_vox)
    x = _data(n_vox, n_time, noise_sd=sds, signal_amp=2.0, rank=5, seed=4)

    out, _ = variance_normalize(x)
    after = torch.std(out, dim=1, unbiased=True)

    # Voxels are ordered by increasing noise, so SNR falls across the array.
    high_snr = float(after[: n_vox // 10].mean())
    low_snr = float(after[-n_vox // 10 :].mean())
    assert high_snr > 1.5 * low_snr, (high_snr, low_snr)

    # Total-std normalisation, by contrast, would drive both to exactly 1.
    total_norm = x / torch.std(x, dim=1, keepdim=True, unbiased=True)
    tn = torch.std(total_norm, dim=1, unbiased=True)
    assert abs(float(tn.mean()) - 1.0) < 1e-6


def test_constant_voxels_are_zeroed_not_amplified():
    """A flat voxel must not be divided by its own near-zero spread into unit variance.

    This is the failure recorded in the wiki: constant voxels inside the mask become
    perfect unit-variance "signal" and the mixture model fits them.
    """
    x = _data(n_vox=20000, n_time=80, noise_sd=1.0, seed=5)
    x[7, :] = 3.14  # exactly constant
    x[11, :] = 0.0

    est, const, n_const = noise_std_map(x)
    assert n_const == 2
    assert bool(const[7]) and bool(const[11])

    out, _ = variance_normalize(x)
    assert torch.all(out[7, :] == 0)
    assert torch.all(out[11, :] == 0)
    assert torch.isfinite(out).all()
    # The ordinary voxels are untouched by the presence of the constant ones.
    assert float(torch.std(out[0, :], unbiased=True)) == pytest.approx(1.0, abs=0.25)


def test_map_can_be_estimated_once_and_reused():
    """Splitting estimate from apply is what keeps multiple runs on a common scale."""
    n_vox, n_time = 20000, 100
    sds = np.linspace(1.0, 5.0, n_vox)
    a = _data(n_vox, n_time, noise_sd=sds, seed=6)
    b = _data(n_vox, n_time, noise_sd=sds, seed=7)

    est, const, _ = noise_std_map((a + b) / 2.0)
    out_a = apply_noise_std_map(a, est, const)
    out_b = apply_noise_std_map(b, est, const)

    # Both runs land on the same scale, rather than each being normalised to its own.
    sa = float(torch.std(out_a, dim=1, unbiased=True).mean())
    sb = float(torch.std(out_b, dim=1, unbiased=True).mean())
    assert abs(sa - sb) < 0.1 * sa
    assert out_a.shape == a.shape


def test_rank_is_clamped_to_leave_residual_dof():
    """An absurd rank request must not consume every degree of freedom."""
    x = _data(n_vox=50, n_time=10, noise_sd=1.0, seed=8)
    est, _, _ = noise_std_map(x, signal_rank=999)
    assert torch.isfinite(est).all()
    assert float(est.min()) > 0

    tiny = _data(n_vox=5, n_time=3, noise_sd=1.0, seed=9)
    est2, _, _ = noise_std_map(tiny)
    assert est2.shape == (5,)
    assert torch.isfinite(est2).all()


def test_voxel_chunked_float64_matches_single_chunk(monkeypatch):
    """The float64 working copy is built per voxel chunk; the chunked covariance sum
    and residual must agree with doing all voxels at once."""
    import fastfuncstuff.memory as memory

    x = _data(101, 60, noise_sd=np.linspace(0.5, 2.0, 101), signal_amp=3.0)
    monkeypatch.setattr(memory, "estimate_chunk_size", lambda *a, **k: k["n_voxels"])
    whole, mask_whole, _ = noise_std_map(x, signal_rank=5)
    monkeypatch.setattr(memory, "estimate_chunk_size", lambda *a, **k: 7)
    chunked, mask_chunked, _ = noise_std_map(x, signal_rank=5)
    torch.testing.assert_close(chunked, whole, rtol=1e-6, atol=1e-7)
    assert torch.equal(mask_chunked, mask_whole)


def _threshold_reference(x_vt: np.ndarray, rank: int, keep_z: float) -> np.ndarray:
    """Independent NumPy statement of the thresholded estimator (SVD route): temporal
    components from the series with each volume's spatial mean also removed, coefficients
    and residual from the temporally demeaned series."""
    x = x_vt.T - x_vt.T.mean(axis=0)  # (T, V), temporally demeaned
    u = np.linalg.svd(x - x.mean(axis=1, keepdims=True), full_matrices=False)[0][:, :rank]
    c = u.T @ x  # (rank, V) coefficient maps
    keep = np.abs(c / c.std(axis=1, keepdims=True)) > keep_z
    resid = x - u @ np.where(keep, c, 0.0)
    return resid.std(axis=0, ddof=1)


def test_thresholded_estimator_matches_an_independent_reference():
    # A few "vessel" voxels carry a strong shared signal on top of noise: the estimator
    # must remove it there and only there.
    rng = np.random.default_rng(7)
    n_vox, n_time = 3000, 90
    x = rng.standard_normal((n_vox, n_time))
    ts = rng.standard_normal((3, n_time))
    load = np.zeros((n_vox, 3))
    load[:60] = 8.0 * rng.standard_normal((60, 3))
    x += load @ ts
    got, const, _ = noise_std_map(torch.tensor(x, device=CPU), 10, keep_z=2.3)
    want = _threshold_reference(x, 10, 2.3)
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-6)
    assert not const.any()


def test_thresholded_estimator_leaves_weak_voxels_at_total_sd():
    # The defining behaviour: a voxel with no strong loading keeps its total SD exactly,
    # while the strongly loaded voxels are divided by much less than their total SD.
    rng = np.random.default_rng(11)
    n_vox, n_time = 4000, 120
    x = rng.standard_normal((n_vox, n_time))
    ts = rng.standard_normal((2, n_time))
    x[:50] += 10.0 * np.sign(rng.standard_normal((50, 2))) @ ts  # every one strongly loaded
    xt = torch.tensor(x, device=CPU)
    got = noise_std_map(xt, 30, keep_z=2.3)[0].numpy()
    total = x.std(axis=1, ddof=1)
    ratio = got / total
    assert np.median(ratio[50:]) == pytest.approx(1.0, abs=1e-12)
    assert np.all(ratio[:50] < 0.3)


def test_thresholded_divisor_takes_components_from_volume_demeaned_data():
    """The keep_z divisor reproduces MELODIC's rule: components from the series with each
    volume's spatial mean removed, coefficients and residual SD (ddof 1) from the plainly
    demeaned series. A dominant global component (ds003469's end-of-run ramp) is where
    components of the plain covariance went wrong on a fifth of the voxels."""
    import numpy as np
    import torch

    from fastfuncstuff.decomposition.varnorm import noise_std_map

    rng = np.random.default_rng(3)
    V, T, r, z = 400, 60, 8, 2.3
    x = rng.standard_normal((V, T))
    ramp = np.r_[np.zeros(T - 6), np.linspace(1, 4, 6)]
    x += (5 + rng.standard_normal(V))[:, None] * ramp[None, :]  # one dominant global component
    x[:40] += 3 * rng.standard_normal((40, 1)) * np.sin(np.arange(T) / 3)[None, :]

    xd = x - x.mean(1, keepdims=True)
    vt = np.linalg.svd(xd - xd.mean(0, keepdims=True), full_matrices=False)[2][:r]
    c = xd @ vt.T
    keep = np.abs(c / c.std(0)) > z
    want = (xd - np.where(keep, c, 0) @ vt).std(1, ddof=1)

    got = noise_std_map(torch.from_numpy(x), r, keep_z=z)[0].numpy()
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_pica_order_search_stops_at_98_percent_of_the_spectrum():
    """MELODIC searches orders below the component at which the spectrum's cumulative
    share reaches 98%; a spectrum dominated by a few components cannot pick past that."""
    import numpy as np

    from fastfuncstuff.decomposition.model_order import select_model_order_pica

    rng = np.random.default_rng(2)
    T = 400
    ev = np.r_[np.array([400.0, 200, 100, 50, 25, 12]), 0.05 + 0.01 * rng.random(T - 6)]
    share = np.cumsum(np.sort(ev)[::-1][: T - 2]) / np.sort(ev)[::-1][: T - 2].sum()
    limit = int(np.searchsorted(share, 0.98))
    res = select_model_order_pica(ev, n_samples=20000, n_time=T)
    assert res.k <= limit


@pytest.mark.parametrize("keep_z", [None, 0.0])
@pytest.mark.parametrize("chunk", [17, 128])
def test_exact_rank_one_residual_is_excluded(monkeypatch, keep_z, chunk):
    monkeypatch.setattr("fastfuncstuff.memory.estimate_chunk_size", lambda **kw: chunk)
    g = torch.Generator().manual_seed(3)
    x = torch.arange(1, 129)[:, None] * torch.randint(-10, 11, (1, 100), generator=g).float()
    # Subtraction of squared norms previously inflated normalized values above 1e8.
    sd, mask, count = noise_std_map(x, signal_rank=1, keep_z=keep_z)
    assert count == len(x)
    assert sd.max() < 1e-6
    assert not apply_noise_std_map(x, sd, mask).any()
