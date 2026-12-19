"""The physio judge's beat delay: a fixed time shift between recording and images."""

import numpy as np

from fastfuncstuff.benchmark.checks.physio import best_lag, plv
from fastfuncstuff.processing.physio import beat_phase


def test_delay_is_recovered_and_restores_locking_under_a_varying_rate():
    rng = np.random.default_rng(0)
    rr = 0.75 + 0.08 * np.sin(np.arange(500) / 15) + 0.03 * rng.standard_normal(500)
    peaks = np.cumsum(rr)
    times = np.linspace(5, peaks[-1] - 5, 20000)[:, None]
    ok = np.ones(times.shape, bool)
    true_lag = 0.31  # a fingertip-like delay, past a third of a beat
    # plus a constant phase: where ffs puts its zero is a convention, not a delay
    phi = beat_phase(peaks + true_lag, times.ravel()).reshape(times.shape) + 1.3

    lag, locked, gain = best_lag(peaks, phi, times, ok)

    assert abs(lag - true_lag) < 0.006
    assert locked > 0.999
    # unshifted, the varying rate turns the fixed delay into a wandering phase
    assert plv(phi[ok], beat_phase(peaks, times.ravel())[ok.ravel()]) < locked - 0.01
    assert gain > 0.01


def test_waveform_delay_only_uses_first_half_and_preserves_input():
    from scripts.physio_phase_review.validate_waveforms import pulse_comparison

    t = np.arange(0, 120, 0.05)
    rt = np.arange(0, 121, 0.005)

    def shape(s):
        return np.cos(7 * s + 0.8 * np.sin(2 * s)) + 0.4 * np.cos(14 * s)

    brain = shape(t)
    original = brain.copy()
    ok = np.ones(len(t), dtype=bool)
    pulse = -shape(rt - 0.215)
    result = pulse_comparison(t, brain, rt, pulse, ok)
    assert result["finger_delay_ms"] == 215
    assert result["polarity"] == -1 and result["test_r_aligned"] > 0.999
    pulse[rt > 60] = shape(rt[rt > 60])
    changed = pulse_comparison(t, brain, rt, pulse, ok)
    assert changed["finger_delay_ms"] == 215 and changed["polarity"] == -1
    assert changed["test_r_aligned"] < 0.5
    np.testing.assert_array_equal(original, brain)
    assert pulse_comparison(t, brain, rt, pulse * 0, ok) is None
