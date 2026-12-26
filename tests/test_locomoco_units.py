"""The estimators must not care what units the images are stored in.

ds006206 stores brain near 0.004; the solvers' fixed constants swallowed it and
ffs_locomoco returned almost no correction, without a word (2026-12-24).
"""

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

from fastfuncstuff.processing.locomoco import (
    _shift3d_axis,
    estimate_residual_flow,
    estimate_residual_flow_me_interecho,
    estimate_residual_flow_me_scaled,
    estimate_residual_flow_multiecho,
    estimate_residual_flow_rotaware,
    image_unit_gain,
)

CPU = torch.device("cpu")
TINY = 2.0**-18  # brain 1000 -> 0.004
KW = {"window_sigma": 3.0, "automask": False, "device": CPU, "verbose": False}


def _series(axis, amp=0.5, shape=(28, 26, 12), nt=10, seed=0):
    """``(series, shift)``: a textured image moved along ``axis`` by a known amount per frame."""
    rng = np.random.default_rng(seed)
    x = gaussian_filter(rng.standard_normal(shape), 1.5)
    base = torch.from_numpy((1000 + 200 * x / x.std()).astype(np.float32))[None]
    s = amp * np.sin(1.3 * np.arange(nt))
    v = np.stack([_shift3d_axis(base, float(k), axis, mode="lanczos")[0].numpy() for k in s], -1)
    return v + 5 * rng.standard_normal(v.shape).astype(np.float32), s


def _recovered(field, s):
    """Slope of the estimated shift on the true one, away from the edges."""
    e = field[5:-5, 5:-5, 3:-3].reshape(-1, len(s))
    e = e - e.mean(1, keepdim=True)
    t = torch.from_numpy(s - s.mean()).float()
    return abs(float((e @ t).mean() / (t @ t)))


ROUTES = {
    "flow": dict(backend="flow"),
    "flow full 2-D": dict(backend="flow", pe_only=False),
    "xcorr": dict(backend="xcorr"),
    "phase": dict(backend="phase", patch=16, stride=8),
    "flow 3-D": dict(backend="flow", is_3dacq=True),
    "flow 3-D two axes": dict(backend="flow", is_3dacq=True, pe_axis2=2),
    "xcorr 3-D": dict(backend="xcorr", is_3dacq=True),
}


@pytest.mark.parametrize("route", ROUTES)
def test_single_echo_answer_does_not_depend_on_units(route):
    data, s = _series(1)
    big = estimate_residual_flow(data, 1, 2, **ROUTES[route], **KW)
    dim = estimate_residual_flow(data * np.float32(TINY), 1, 2, **ROUTES[route], **KW)
    assert _recovered(dim.pe_displacement(), s) > 0.6
    torch.testing.assert_close(dim.pe_displacement(), big.pe_displacement(), atol=2e-3, rtol=0)
    # The corrected series comes back in the units that went in.
    torch.testing.assert_close(
        dim.corrected_series() / TINY, big.corrected_series(), atol=1.0, rtol=0
    )


def test_refine_templates_come_back_in_input_units():
    data, _ = _series(1, nt=6)
    kw = KW | {"is_3dacq": True, "refine_rounds": 1, "save_refine_templates": True}
    out = estimate_residual_flow(data * np.float32(TINY), 1, 2, **kw)
    assert out.refine_templates is not None
    for t in out.refine_templates:
        assert float(t["mean"].median()) == pytest.approx(1000 * TINY, rel=0.02)


@pytest.mark.parametrize(
    "solve",
    [estimate_residual_flow_multiecho, estimate_residual_flow_me_interecho],
    ids=["shared field", "interecho"],
)
def test_multi_echo_answer_does_not_depend_on_units(solve):
    te = [12.0, 30.0]
    echoes = [_series(2, amp=0.2 * t / te[0], shape=(26, 24, 20))[0] * np.exp(-t / 40) for t in te]
    echoes = [e.astype(np.float32) for e in echoes]
    big, dim = (
        solve([e * np.float32(k) for e in echoes], te, 2, 0, backend="flow", **KW)
        for k in (1, TINY)
    )
    assert float(big.per_echo[1].pe_displacement().std()) > 0.05
    for b, d in zip(big.per_echo, dim.per_echo, strict=True):
        torch.testing.assert_close(d.pe_displacement(), b.pe_displacement(), atol=2e-3, rtol=0)
        torch.testing.assert_close(
            d.corrected_series() / TINY, b.corrected_series(), atol=1, rtol=0
        )


def test_one_echo_scaled_to_the_rest_does_not_depend_on_units():
    te = [12.0, 30.0]
    echoes = [_series(2, amp=0.2 * t / te[0], shape=(26, 24, 20))[0] for t in te]
    big, dim = (
        estimate_residual_flow_me_scaled(
            [e * np.float32(k) for e in echoes], te, 1, 2, 0, backend="flow", **KW
        )
        for k in (1, TINY)
    )
    torch.testing.assert_close(dim.w_field, big.w_field, atol=2e-3, rtol=0)


def test_rotation_aware_answer_does_not_depend_on_units():
    data, s = _series(1, nt=8)
    eye = torch.eye(4).repeat(data.shape[3], 1, 1)
    big, dim = (
        estimate_residual_flow_rotaware(
            data * np.float32(k),
            data * np.float32(k),
            eye,
            eye,
            np.diag([3.0, 3.0, 3.0, 1.0]),
            1,
            2,
            ref_mode="median",
            fuse="off",
            **KW,
        )
        for k in (1, TINY)
    )
    assert _recovered(dim.pe_displacement(), s) > 0.6
    torch.testing.assert_close(dim.pe_displacement(), big.pe_displacement(), atol=2e-3, rtol=0)
    torch.testing.assert_close(
        dim.corrected_series() / TINY, big.corrected_series(), atol=1, rtol=0
    )


def test_ordinary_images_are_left_alone():
    """Gain 1 means the estimator gets the caller's own array: same bytes in, same bytes out."""
    data, _ = _series(1, nt=4)
    for level in (0.12, 1.0, 10.0, 60.0):
        assert image_unit_gain(data * np.float32(level)) == 1.0


def test_gain_is_a_power_of_two_and_survives_odd_input():
    data, _ = _series(1, nt=4)
    for level in (1e-9, 3.3e-6, 0.007):
        gain = image_unit_gain(data * np.float32(level))
        assert np.log2(gain) == round(np.log2(gain))
        assert 500 < 1000 * level * gain < 2000
    assert image_unit_gain(np.zeros((8, 8, 4, 5), np.float32)) == 1.0
    assert image_unit_gain(np.full((8, 8, 4, 5), np.nan, np.float32)) == 1.0
