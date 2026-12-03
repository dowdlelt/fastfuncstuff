"""Model-order selection: does it recover a rank we planted?

The bar for this module is not "matches some other tool" but "finds the right answer on
data whose answer we know, and says so with a defensible ceiling". See
../fmri_wiki/notes/FSL clean-room policy.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from fastfuncstuff.decomposition.model_order import (
    adjust_eigenspectrum,
    effective_sample_size,
    effective_sample_size_from_resels,
    laplace_evidence_curve,
    melodic_evidence_curve,
    mp_expected_eigenvalues,
    mp_noise_level,
    mp_signal_count,
    select_model_order,
    select_model_order_pica,
)


def _planted(n_time, n_vox, rank, snr, rng, smooth=None):
    """(time, vox) data = rank-`rank` signal + iid noise, returns its temporal spectrum."""
    x = rng.standard_normal((n_time, n_vox))
    if rank > 0:
        sources = rng.standard_normal((rank, n_vox))
        mixing = rng.standard_normal((n_time, rank))
        signal = mixing @ sources
        signal *= snr / np.sqrt(np.mean(signal**2))
        x = x + signal
    if smooth:
        # Crude spatial smoothing: a moving average along the voxel axis, which makes
        # neighbouring "voxels" dependent exactly the way real smoothing does.
        kern = np.ones(smooth) / smooth
        x = np.apply_along_axis(lambda r: np.convolve(r, kern, mode="same"), 1, x)
    x -= x.mean(axis=1, keepdims=True)
    cov = (x @ x.T) / n_vox
    return np.sort(np.linalg.eigvalsh(cov))[::-1]


@pytest.mark.parametrize("rank", [3, 8, 20])
def test_recovers_planted_rank(rank):
    rng = np.random.default_rng(0xC1EA + rank)
    ev = _planted(n_time=120, n_vox=4000, rank=rank, snr=3.0, rng=rng)
    res = select_model_order(ev, n_samples=4000, k_min=1)
    # Exact recovery is not the claim; being within a component or two of the planted
    # rank, and never wildly above it, is.
    assert abs(res.k - rank) <= 2, f"k={res.k} for planted rank {rank}"
    assert res.k_mp >= rank - 1, f"MP ceiling {res.k_mp} cut below the planted rank"


def test_pure_noise_selects_almost_nothing():
    # The failure this module exists to prevent: an evidence curve that keeps rising
    # through the noise bulk and returns a large k for data with no structure at all.
    rng = np.random.default_rng(7)
    ev = _planted(n_time=100, n_vox=5000, rank=0, snr=0.0, rng=rng)
    res = select_model_order(ev, n_samples=5000, k_min=1)
    assert res.k_mp <= 3, f"MP found {res.k_mp} signal directions in pure noise"
    assert res.k <= 5, f"selected k={res.k} on pure noise"


def test_mp_ceiling_binds():
    rng = np.random.default_rng(11)
    ev = _planted(n_time=100, n_vox=4000, rank=5, snr=3.0, rng=rng)
    capped = select_model_order(ev, n_samples=4000, use_mp_ceiling=True)
    uncapped = select_model_order(ev, n_samples=4000, use_mp_ceiling=False)
    assert capped.k <= capped.k_mp
    assert uncapped.k >= capped.k


def test_overstated_sample_size_is_what_inflates_k():
    """The documented failure mode: raw voxel count instead of effective sample size.

    This is the reason the module insists on effective_sample_size, so it is worth a test
    that the inflation is real and in the direction claimed.
    """
    rng = np.random.default_rng(3)
    n_vox = 6000
    ev = _planted(n_time=120, n_vox=n_vox, rank=6, snr=2.5, rng=rng, smooth=8)
    honest = select_model_order(ev, n_samples=effective_sample_size(n_vox, (8, 1, 1)))
    inflated = select_model_order(ev, n_samples=n_vox)
    assert inflated.k >= honest.k


def test_effective_sample_size_divides_by_the_resel():
    assert effective_sample_size(1000, (1.0, 1.0, 1.0)) == 1000
    assert effective_sample_size(1000, (2.0, 2.0, 1.0)) == 250
    # Sub-voxel smoothness is no smoothing, not a sample-size *increase*.
    assert effective_sample_size(1000, (0.5, 0.5, 0.5)) == 1000


def test_effective_sample_size_from_resels_cannot_exceed_the_voxel_count():
    """The product form must clamp too -- it is the one every caller uses.

    Bug of record: the per-axis form clamped at 1.0 per axis but the product form did
    not, so a sub-voxel resel (barely-smoothed data, which reads FWHM < 1 voxel on every
    axis) reported *more* independent samples than there were voxels, and inflated the
    selected ICA model order by ~15%.
    """
    assert effective_sample_size_from_resels(1000, 1.0) == 1000
    assert effective_sample_size_from_resels(1000, 4.0) == 250
    assert effective_sample_size_from_resels(1000, 0.83) == 1000
    assert effective_sample_size_from_resels(1000, 1e-9) == 1000
    with pytest.raises(ValueError):
        effective_sample_size(0, (1.0, 1.0, 1.0))


def test_mp_noise_level_is_robust_to_spikes():
    """The iterative bulk fit must not be dragged upward by strong signal eigenvalues."""
    rng = np.random.default_rng(5)
    ev_clean = _planted(n_time=100, n_vox=4000, rank=0, snr=0.0, rng=rng)
    sigma2_clean, edge_clean = mp_noise_level(ev_clean, 4000)

    spiked = ev_clean.copy()
    spiked[:6] += np.array([500.0, 400.0, 300.0, 200.0, 150.0, 100.0])
    spiked = np.sort(spiked)[::-1]
    sigma2_spiked, edge_spiked = mp_noise_level(spiked, 4000)

    # Six huge spikes must barely move the estimated noise floor.
    assert abs(sigma2_spiked - sigma2_clean) < 0.15 * sigma2_clean
    assert abs(edge_spiked - edge_clean) < 0.15 * edge_clean
    assert mp_signal_count(spiked, 4000)[0] == 6


def test_laplace_curve_shape_and_guards():
    rng = np.random.default_rng(13)
    ev = _planted(n_time=60, n_vox=2000, rank=4, snr=3.0, rng=rng)
    curve = laplace_evidence_curve(ev, n_samples=2000, k_min=1, k_max=20)
    assert curve.shape == (20,)
    assert np.isfinite(curve).all()
    # The peak should sit near the planted rank rather than at an endpoint.
    assert 1 <= int(np.argmax(curve)) + 1 <= 8

    # k_max beyond the spectrum is clamped, not an error.
    short = laplace_evidence_curve(ev, n_samples=2000, k_min=1, k_max=10_000)
    assert short.size == ev.size - 1
    assert laplace_evidence_curve(ev, 2000, k_min=50, k_max=10).size == 0


def test_unsorted_input_is_sorted_not_trusted():
    rng = np.random.default_rng(17)
    ev = _planted(n_time=80, n_vox=3000, rank=5, snr=3.0, rng=rng)
    shuffled = ev.copy()
    rng.shuffle(shuffled)
    assert select_model_order(shuffled, 3000).k == select_model_order(ev, 3000).k


def test_result_is_serialisable():
    rng = np.random.default_rng(19)
    ev = _planted(n_time=60, n_vox=2000, rank=4, snr=3.0, rng=rng)
    d = select_model_order(ev, 2000).as_dict()
    assert set(d) >= {"k", "k_mp", "sigma2", "lambda_plus", "n_samples", "log_evidence"}
    assert isinstance(d["log_evidence"], list)


def test_at_ceiling_flags_a_user_cap_not_the_mp_cap():
    """The warning must fire for a k_max that truncates, and stay quiet for the MP cap.

    The MP cap binding is the estimator working as designed -- if that raised a warning,
    it would raise one on every correct answer.
    """
    rng = np.random.default_rng(0xC1EA + 8)
    ev = _planted(n_time=120, n_vox=4000, rank=8, snr=3.0, rng=rng)

    natural = select_model_order(ev, n_samples=4000)
    assert natural.k == natural.k_mp
    assert natural.ceiling_source == "mp"
    assert not natural.at_ceiling, "MP cap must not raise the still-rising warning"

    truncated = select_model_order(ev, n_samples=4000, k_max=4)
    assert truncated.k == 4
    assert truncated.ceiling_source == "k_max"
    assert truncated.at_ceiling, "a k_max that cuts a rising curve must warn"


def test_mp_expected_eigenvalues_span_the_mp_interval():
    """Pure noise has a SLOPING spectrum; this function is that slope."""
    p, n, s2 = 200, 5000, 2.0
    exp = mp_expected_eigenvalues(p, n, sigma2=s2)
    g = p / n
    lo, hi = s2 * (1 - np.sqrt(g)) ** 2, s2 * (1 + np.sqrt(g)) ** 2
    assert exp.size == p
    assert np.all(np.diff(exp) <= 1e-9)  # descending
    assert lo <= exp[-1] < exp[0] <= hi
    # the spread is real, not a rounding artifact
    assert exp[0] / exp[-1] > 1.2
    assert abs(float(np.mean(exp)) - s2) < 0.05 * s2


def test_adjust_eigenspectrum_flattens_pure_noise():
    """On noise the adjusted spectrum must be ~flat at 1 -- that is the whole point."""
    rng = np.random.default_rng(0)
    n, p = 4000, 150
    x = rng.standard_normal((n, p))
    ev = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2 / n
    ev = np.sort(ev)[::-1]
    adj, _ = adjust_eigenspectrum(ev, n)
    raw_spread = ev[0] / ev[-1]
    adj_spread = adj[0] / adj[-1]
    assert adj_spread < raw_spread / 2, f"{adj_spread=} not much flatter than {raw_spread=}"
    assert 0.5 < float(np.median(adj)) < 2.0


def test_adjustment_lowers_the_count_on_a_sloping_noise_tail():
    """Bug of record: without the PICA adjustment the count runs away.

    The unadjusted spectrum makes one more component always pay, because the noise tail
    still slopes. Measured on real data as k=84 vs k=59; here it just has to move the
    right way on planted data.
    """
    rng = np.random.default_rng(7)
    ev = _planted(n_time=150, n_vox=8000, rank=5, snr=3.0, rng=rng)
    k_adj = select_model_order(ev, n_samples=8000, adjust_spectrum=True).k
    k_raw = select_model_order(ev, n_samples=8000, adjust_spectrum=False).k
    assert k_adj <= k_raw


def _laplace_loop(ev, n, k_min, k_max):
    """The pair term as the paper writes it, one i at a time (pre-vectorisation code)."""
    from scipy.special import gammaln

    d, eps = ev.size, 1e-15
    idx = np.arange(1, d + 1, dtype=np.float64)
    pu_cum = np.cumsum(gammaln((d - idx + 1) / 2) - np.log(np.pi) * (d - idx + 1) / 2)
    out = []
    for k in range(k_min, k_max + 1):
        v = max(eps, ev[k:].sum() / (d - k))
        hat = ev.copy()
        hat[k:] = v
        inv = 1 / np.maximum(hat, eps)
        pa = sum(
            np.sum(np.log(np.maximum((ev[i] - ev[i + 1 :]) * (inv[i + 1 :] - inv[i]) * n, eps)))
            for i in range(k)
        )
        m = d * k - k * (k + 1) / 2
        out.append(-k * np.log(2) + pu_cum[k - 1] - np.log(ev[:k]).sum() * n / 2
                   - np.log(v) * n * (d - k) / 2 + np.log(2 * np.pi) * (m + k) / 2
                   - pa / 2 - k * np.log(n) / 2)  # fmt: skip
    return np.array(out)


def test_vectorised_laplace_curve_equals_the_loop():
    rng = np.random.default_rng(3)
    ev = _planted(n_time=60, n_vox=2000, rank=6, snr=2.0, rng=rng)[:-1]
    np.testing.assert_allclose(laplace_evidence_curve(ev, 500, 1, 40),
                               _laplace_loop(ev, 500.0, 1, 40), rtol=1e-12)  # fmt: skip


@pytest.mark.parametrize("rank", [5, 15])
def test_pica_order_recovers_planted_rank(rank):
    rng = np.random.default_rng(0xB1CA + rank)
    ev = _planted(n_time=150, n_vox=6000, rank=rank, snr=3.0, rng=rng)
    res = select_model_order_pica(ev, n_samples=6000, n_time=150)
    assert abs(res.k - rank) <= max(2, rank // 4), f"k={res.k} for planted rank {rank}"


def test_pica_order_models_the_top_t_minus_2():
    # The modelled spectrum is T - 2 long whatever the input carries, and an extra
    # trailing eigenvalue (zero or not) cannot change the answer.
    rng = np.random.default_rng(5)
    ev = _planted(n_time=100, n_vox=5000, rank=8, snr=3.0, rng=rng)
    a = select_model_order_pica(ev, n_samples=3000, n_time=100)
    b = select_model_order_pica(np.concatenate([ev[:98], [0.0, 0.0]]), n_samples=3000, n_time=100)
    assert a.k == b.k
    assert a.log_evidence.size <= 97


def _melodic_curve_loop(s, n):
    """Direct O(d^3) MELODIC evidence: N*L + pair term (+1) + Stiefel + 1.363*m."""
    from scipy.special import gammaln

    d = s.size
    out = []
    for k in range(1, d):
        v = s[k:].sum() / (d - k)
        loglik = -(np.log(s[:k]).sum() + (d - k) * np.log(v)) / 2
        lhat = s.copy()
        lhat[k:] = v
        pa = sum(np.log((s[i] - s[j]) * (1 / lhat[j] - 1 / lhat[i]))
                 for i in range(k) for j in range(i + 1, d))  # fmt: skip
        i_ = np.arange(1, k + 1)
        pu = -k * np.log(2) + np.sum(gammaln((d - i_ + 1) / 2) - np.log(np.pi) * (d - i_ + 1) / 2)
        out.append(n * loglik + pa + pu + 1.363 * (d * k - k * (k + 1) / 2))
    return np.array(out)


def test_melodic_evidence_curve_equals_the_loop():
    rng = np.random.default_rng(11)
    s = np.sort(np.r_[[9.0, 5.0, 3.0], 1 + 0.3 * rng.random(17)])[::-1]
    np.testing.assert_allclose(melodic_evidence_curve(s, 800.0), _melodic_curve_loop(s, 800.0),
                               rtol=1e-10)  # fmt: skip


# pcaD of two synthetic runs fed to MELODIC 3.15 (T=40, 80), with the sample size its BIC
# column implies; MELODIC kept 5 and 7 components.
_MELODIC_S40 = [24.2831, 11.6982, 6.85281, 3.76935, 1.98262, 0.263471, 0.253788, 0.249394,
                0.242337, 0.237256, 0.235008, 0.23254, 0.229592, 0.225277, 0.224782, 0.219453,
                0.21473, 0.211033, 0.209946, 0.206348, 0.20416, 0.200626, 0.198696, 0.195393,
                0.193928, 0.1923, 0.186409, 0.183474, 0.178185, 0.17638, 0.173625, 0.171954,
                0.167905, 0.164701, 0.160025, 0.156257, 0.150563, 0.146509, 0.142268, 0.0]  # fmt: skip
_MELODIC_A80 = [44.6736, 23.3719, 13.0243, 6.59341, 3.60687, 1.9581, 1.35973, 0.272574,
                0.264623, 0.256552, 0.254156, 0.251804, 0.249132, 0.245869, 0.240056, 0.23716,
                0.23646, 0.235365, 0.23152, 0.229443, 0.224223, 0.223481, 0.21953, 0.215321,
                0.214465, 0.213061, 0.211801, 0.20987, 0.207804, 0.206142, 0.203284, 0.20063,
                0.199165, 0.197376, 0.192828, 0.188802, 0.18859, 0.186407, 0.185574, 0.183989,
                0.182197, 0.18002, 0.179437, 0.177753, 0.176328, 0.174952, 0.173762, 0.171901,
                0.168911, 0.168184, 0.166481, 0.16481, 0.162812, 0.160303, 0.160066, 0.158168,
                0.156651, 0.154871, 0.154372, 0.152026, 0.148718, 0.147592, 0.147106, 0.145801,
                0.145151, 0.141678, 0.139993, 0.139367, 0.138671, 0.137226, 0.134306, 0.132476,
                0.130816, 0.128862, 0.125062, 0.122701, 0.120665, 0.115631, 0.11197, 0.0]  # fmt: skip


@pytest.mark.parametrize(
    "ev,n,t,k_melodic", [(_MELODIC_S40, 4986, 40, 5), (_MELODIC_A80, 5106, 80, 7)]
)
def test_pica_order_reproduces_melodic_on_its_own_runs(ev, n, t, k_melodic):
    assert select_model_order_pica(np.array(ev), n_samples=n, n_time=t).k == k_melodic


def test_pica_order_on_white_noise_is_tiny():
    # No Marchenko-Pastur ceiling any more: the evidence itself must stop on pure noise
    # (MELODIC keeps 1 on white synthetic runs).
    rng = np.random.default_rng(4)
    x = rng.standard_normal((60, 4000))
    x -= x.mean(0)
    x -= x.mean(1, keepdims=True)
    ev = np.linalg.eigvalsh(x @ x.T / x.shape[1])[::-1]
    assert select_model_order_pica(ev, n_samples=4000, n_time=60).k <= 2


def test_pica_order_leaves_the_spectrum_unadjusted_below_its_length():
    # MELODIC skips the Marchenko-Pastur adjustment when n_samples <= p (gamma >= 1):
    # its criteria then fit raw pcaD exactly (ds004645, ds003469).
    rng = np.random.default_rng(8)
    ev = np.sort(np.r_[[30.0, 12.0, 6.0, 3.0], 0.5 + 0.2 * rng.random(96)])[::-1]
    t = ev.size + 2
    share = np.cumsum(ev) / ev.sum()
    limit = int(np.searchsorted(share, 0.98))
    want = int(np.argmax(melodic_evidence_curve(ev[:limit], 60))) + 1
    assert select_model_order_pica(ev, n_samples=60, n_time=t).k == want
