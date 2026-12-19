"""The physio judge's beat delay: a fixed time shift between recording and images."""

import numpy as np

from fastfuncstuff.benchmark.checks.physio import (
    best_lag,
    breath_wave_scores,
    plv,
    pulse_shape_scores,
)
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


def _varying_phase(t, f0, depth, period, seed=0):
    """Cycle phase of a rate that wanders, so a time delay is not a constant phase."""
    rng = np.random.default_rng(seed)
    f = f0 * (1 + depth * np.sin(2 * np.pi * t / period) + 0.02 * rng.standard_normal(t.size))
    return 2 * np.pi * np.cumsum(f) * (t[1] - t[0])


def _pulse(phi):
    # a fingertip-like beat: a sharp upstroke and a dicrotic notch need three harmonics
    return np.cos(phi) + 0.5 * np.cos(2 * phi - 0.7) + 0.25 * np.sin(3 * phi)


def test_pulse_shape_share_separates_shape_from_timing():
    rt = np.arange(0, 200, 0.005)
    phi_rec = _varying_phase(rt, 1.1, 0.1, 25)
    t = np.arange(2, 198, 0.05)
    delay = 0.215  # the recording trails the brain
    phi = np.interp(t + delay, rt, phi_rec)  # the image phase, already right in time
    pulse = -_pulse(phi_rec)  # the opposite sign from the image's
    ok = np.ones(t.size, bool)

    full = pulse_shape_scores(t, _pulse(phi), phi, rt, pulse, ok)
    assert abs(full["delay_ms"] - 215) <= 5 and full["polarity"] == -1
    assert full["r"] > 0.99 and full["floor"] < 0.95
    assert full["share"] > 0.95
    # the right timing with no shape: the floor, and no credit for shape
    sine = pulse_shape_scores(t, np.cos(phi), phi, rt, pulse, ok)
    assert abs(sine["share"]) < 0.1
    assert pulse_shape_scores(t, _pulse(phi), phi, rt, pulse * 0, ok) is None


def test_pulse_shape_is_scored_only_on_the_half_it_was_not_fitted_on():
    rt = np.arange(0, 200, 0.005)
    phi_rec = _varying_phase(rt, 1.1, 0.1, 25)
    t = np.arange(2, 198, 0.05)
    phi = np.interp(t + 0.215, rt, phi_rec)
    pulse = -_pulse(phi_rec)
    pulse[rt > 100] *= -1  # the second half flips: a fit leaking into the test would hide it
    sc = pulse_shape_scores(t, _pulse(phi), phi, rt, pulse, np.ones(t.size, bool))
    assert sc["polarity"] == -1 and sc["r"] < -0.9


def test_breath_depth_recovers_breath_holds_that_phase_alone_cannot():
    rt = np.arange(0, 300, 0.02)
    phi_rec = _varying_phase(rt, 0.25, 0.1, 60, seed=1)
    depth = np.ones_like(rt)
    for start in (40, 130, 220):  # three 30 s holds, each in a different place
        hold = (rt > start) & (rt < start + 30)
        depth[hold] = 0.05
    depth = np.convolve(depth, np.ones(200) / 200, mode="same")  # breathing eases in and out
    belt = depth * np.cos(phi_rec)
    t = np.arange(5, 295, 0.1)
    phi = np.interp(t, rt, phi_rec)
    amp = np.interp(t, rt, depth)
    ok = np.ones(t.size, bool)

    sc = breath_wave_scores(t, phi, amp, rt, belt, ok, 0.25)
    assert sc["depth"] > 0.95 and sc["depth"] > sc["flat"] + 0.1
    assert sc["depth_r"] > 0.9
    # an envelope from the wrong time (holds moved halfway between the real ones) earns
    # nothing over phase alone
    wrong = breath_wave_scores(t, phi, np.roll(amp, amp.size // 6), rt, belt, ok, 0.25)
    assert wrong["depth"] < sc["flat"] + 0.02
