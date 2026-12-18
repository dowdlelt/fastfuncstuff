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
