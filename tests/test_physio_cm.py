"""Constant-modulus cardiac starts (physio_cm). CPU only, synthetic data."""

import numpy as np
import torch

from fastfuncstuff.processing import physio, physio_cm

CPU = torch.device("cpu")


def test_unwrap_around_rate_keeps_a_heartbeat_crossing_nyquist_continuous():
    """Aliased steps of a rate drifting through (k + 1/2)/TR sit near +-pi; plain
    unwrapping flips them by 2 pi (a cycle slip, a 1/TR rate jump); lifting around
    the local mean step must keep the drift."""
    tr = 2.0
    t = np.arange(300) * tr
    rate = 1.25 + 0.05 * np.sin(2 * np.pi * t / 120)  # crosses 2.5/TR repeatedly
    true_steps = 2 * np.pi * rate[:-1] * tr
    wrapped = np.angle(np.exp(1j * true_steps))
    lifted = physio_cm.unwrap_around_rate(wrapped, tr)
    # equal to the truth up to one common multiple of 2 pi
    offset = np.round((true_steps - lifted) / (2 * np.pi))
    assert np.all(offset == offset[0])
    # taking the steps as they come (what unwrapping the phase does) slips cycles
    assert len(np.unique(np.round((true_steps - wrapped) / (2 * np.pi)))) > 1


def test_a_stretch_that_creeps_off_does_not_commit_the_clock_to_a_cycle_slip():
    """A stretch where the trace follows something else, its step creeping a whole
    cycle away (TR 3 s), in the middle of a steady heartbeat: after it, the clock must
    come back on the same cycle count as before. Chaining the local reference volume
    to volume followed the creep and kept the whole-cycle offset for the rest of the
    run (ds001168 sub-13: 0.97 lock for 7.5 min, then 1/TR fast to the end)."""
    tr = 3.0
    n = 300
    true_steps = 2 * np.pi * (1.38 + 0.02 * np.sin(np.arange(n) / 30)) * tr
    observed = true_steps.copy()
    observed[130:190] += np.linspace(0, 2 * np.pi, 60)
    wrapped = np.angle(np.exp(1j * observed))
    lifted = physio_cm.unwrap_around_rate(wrapped, tr)
    offset = np.round((true_steps - lifted) / (2 * np.pi))
    before, after = offset[:130], offset[200:]
    assert np.all(before == before[0]) and np.all(after == before[0])


def test_constant_modulus_traces_find_a_rotating_pair_in_noise():
    """A phasor with an aliased, wandering phase mixed into 30 noisy series, among
    Gaussian sources of larger variance: the flat-radius search returns it first."""
    rng = np.random.default_rng(0)
    nt = 400
    phi = np.cumsum(rng.uniform(-np.pi, np.pi, nt) * 0.3 + 2.0)
    sources = np.vstack([np.cos(phi), np.sin(phi), 1.5 * rng.standard_normal((8, nt))])
    Y = rng.standard_normal((3000, sources.shape[0])) @ sources + 0.5 * rng.standard_normal(
        (3000, nt)
    )
    Y = (Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)
    G = torch.from_numpy(Y.T @ Y)
    ratio, c = physio_cm.constant_modulus_traces(G)[0]
    assert ratio < 1.3
    lock = max(abs(np.exp(1j * (np.angle(c) - s * phi)).mean()) for s in (1, -1))
    assert lock > 0.9


def _folding_run(nt=260, shape=(16, 16, 24), tr=2.0, seed=3, heart=True):
    """TR 2 s, sequential slices, a pulse whose rate wanders 70-80/min: its alias
    folds at Nyquist (75/min) all run long, where spectral starts lose it."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    st = np.arange(nz) * tr / nz
    t = np.arange(nt)[None, :] * tr + st[:, None]
    fine = np.arange(0, nt * tr + 1, 0.01)
    rate = 1.25 + 0.08 * np.sin(2 * np.pi * fine / 70)
    clock = np.cumsum(rate) * 0.01 * 2 * np.pi
    vessel = rng.random(shape) < 0.05
    delay = rng.uniform(0, 0.15, shape)
    sign = np.where(rng.random(shape) < 0.7, 1.0, -1.0)
    theta = np.interp(t[None, None] - delay[..., None], fine, clock)
    beat = np.cos(theta) + 0.5 * np.cos(2 * theta - 0.5)
    pulse = 0.03 * sign[..., None] * beat * vessel[..., None] if heart else 0.0
    base = 100.0 + 20.0 * rng.random(shape)
    mag = base[..., None] * (1.0 + pulse + 0.01 * rng.standard_normal((nx, ny, nz, nt)))
    return mag.astype(np.float32), st, tr, (fine, clock)


def test_a_heartbeat_folding_at_nyquist_is_found_and_its_phase_reaches_the_regressors():
    mag, st, tr, (fine, clock) = _folding_run()
    traces = physio.excitation_traces(mag, st, tr, device=CPU)
    ref = physio.refine_cardiac(mag, traces, st, tr, "magnitude", split_axis=0, device=CPU)
    assert ref.found and ref.method == "constant_modulus", ref.tried
    traces.cardiac, traces.cardiac_phase = ref.trace, ref.phase
    _, _, diag = physio.slice_regressors(traces, "weighted", "magnitude")
    s = diag["series"]
    truth = np.interp(s["t_card"], fine, clock)
    assert abs(np.exp(1j * (s["phi_card"] - truth)).mean()) > 0.9


def test_a_half_with_no_alias_in_band_reports_nan_split_half_not_a_crash(monkeypatch):
    """ds004645: a brain half's own clock had no alias in the split-half band, and the
    diagnostic's max() over no candidates killed a run whose heartbeat had been found."""
    real = physio_cm.complete_aliases

    def none_for_halves(times, phase, tr, band):
        return [] if tuple(band) == (0.3, 3.0) else real(times, phase, tr, band)

    monkeypatch.setattr(physio_cm, "complete_aliases", none_for_halves)
    mag, st, tr, _ = _folding_run()
    traces = physio.excitation_traces(mag, st, tr, device=CPU)
    ref = physio.refine_cardiac(mag, traces, st, tr, "magnitude", split_axis=0, device=CPU)
    assert ref.found and np.isnan(ref.split_half)


def test_without_a_heartbeat_the_constant_modulus_path_finds_nothing():
    mag, st, tr, _ = _folding_run(heart=False)
    traces = physio.excitation_traces(mag, st, tr, device=CPU)
    ref = physio.refine_cardiac(mag, traces, st, tr, "magnitude", split_axis=0, device=CPU)
    assert not ref.found


def test_batched_slice_alignments_equal_the_one_phase_estimator():
    """The batched null scorer must be the same estimator as slice_alignment of
    _voxel_fits, including an empty excitation and voxels with a non-zero mean."""
    rng = np.random.default_rng(0)
    nt, G = 200, 5
    times = np.arange(nt)[:, None] * 1.0 + np.arange(G)[None] / G
    Ys = [
        torch.from_numpy(rng.standard_normal((0 if g == 2 else 400 + 50 * g, nt)) + 3.0)
        for g in range(G)
    ]
    phases = [2 * np.pi * f * times + rng.uniform(0, 6) for f in rng.uniform(0.5, 2, 12)]
    got = physio.slice_alignments(Ys, phases, CPU)
    want = [physio.slice_alignment(physio._voxel_fits(Ys, q, CPU)) for q in phases]
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


def test_polar_retraction_returns_the_nearest_orthonormal_frame():
    M = torch.randn((6, 9, 2), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    W = physio_cm._polar(M)
    eye = torch.eye(2, dtype=torch.float64).expand(6, 2, 2)
    torch.testing.assert_close(W.transpose(1, 2) @ W, eye)
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)  # nearest frame = U V^T
    torch.testing.assert_close(W, U @ Vh)


def test_null_derangement_is_invariant_to_start_alias_step():
    """Shifting ``start`` by an integer multiple of 2 pi t / TR does not change its
    alias set, so the derangement null must be identical. Previously _null permuted
    start[:, perm] without permuting times in + 2 pi step * times / TR, making the null
    depend on excitation_phase's arbitrary mid=1.3 Hz reference."""
    rng = np.random.default_rng(7)
    nt, G, tr = 120, 8, 2.0
    times = np.arange(nt)[:, None] * tr + np.linspace(0, tr * (1 - 1 / G), G)[None]
    Ys = [torch.from_numpy(rng.standard_normal((120, nt))) for _ in range(G)]
    start0 = 2 * np.pi * 1.15 * times
    start1 = start0 + 2 * np.pi * 1 * times / tr  # shifted by +1/TR
    n0 = physio_cm._null(Ys, times, start0, tr, CPU, (0.6, 2.0), 10, np.random.default_rng(3))
    n1 = physio_cm._null(Ys, times, start1, tr, CPU, (0.6, 2.0), 10, np.random.default_rng(3))
    np.testing.assert_allclose(n0, n1, rtol=1e-12, atol=1e-12)


def test_unaliased_short_tr_cardiac_found_via_direct_harmonic_on_cm():
    """At TR < 0.25 s (full cardiac band below volume Nyquist, e.g. ds004645), reversed
    slice times make the slice-time test fail, but direct_harmonic_coupling accepts
    cm.phase directly without running the fallback ICA path."""
    rng = np.random.default_rng(5)
    tr, nt, G = 0.22, 500, 5
    shape = (12, 12, G)
    st = np.linspace(0, tr * (1 - 1 / G), G)
    t = np.arange(nt)[None, :] * tr + st[:, None]
    theta = 2 * np.pi * 1.15 * t[None, None]
    vessel = rng.random(shape) < 0.08
    beat = np.cos(theta) + 0.5 * np.cos(2 * theta - 0.5)
    mag = (
        100.0 * (1.0 + 0.04 * beat * vessel[..., None]) + rng.normal(0, 0.3, (*shape, nt))
    ).astype(np.float32)
    # Reverse slice times so the slice-time alignment test cannot pass
    st_rev = st[::-1].copy()
    traces = physio.excitation_traces(mag, st_rev, tr, device=CPU)
    ref = physio.refine_cardiac(mag, traces, st_rev, tr, "magnitude", split_axis=0, device=CPU)
    assert ref.found
    assert ref.method == "direct_harmonic"
    assert ref.start.startswith("cm")
    assert abs(ref.heart_rate_per_min - 69.0) < 2.0


def test_excitation_phase_ignores_the_traces_global_phase():
    """A constant-modulus trace comes back rotated by an arbitrary angle (the Gram's
    eigenvector signs move with the thread count): the phase handed on must not, or the
    cardiac regressors changed with -device cpu,N (bench physio_threads, 12-04)."""
    tr, G = 1.0, 4
    tv = np.arange(200) * tr
    times = tv[:, None] + np.arange(G)[None] * tr / G
    c = np.exp(1j * (2 * np.pi * 1.1 * tv + 0.3 * np.sin(tv / 7)))
    a = physio_cm.excitation_phase(c, times, tr)
    b = physio_cm.excitation_phase(c * np.exp(1.68j), times, tr)
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_unwrap_around_rate_on_a_run_shorter_than_its_window():
    """60 volumes at TR 1 give 59 steps against a 61-step window; np.convolve's 'same'
    mode then returns 61 values and ffs_physio crashed on any run under ~60 s of volumes."""
    from fastfuncstuff.processing.physio_cm import unwrap_around_rate

    for n in (2, 5, 59, 60):
        steps = np.full(n, 2.9)  # near +pi: a plain unwrap slips here
        out = unwrap_around_rate(steps, tr=1.0)
        assert out.shape == (n,)
        np.testing.assert_allclose(out, 2.9, atol=1e-9)
