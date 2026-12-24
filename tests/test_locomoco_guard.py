"""Noise guards for the locomoco flow solve: quiet on noise, still able to follow a shift."""

import math

import numpy as np
import pytest
import torch

from fastfuncstuff.processing.locomoco import _shift3d_axes, estimate_residual_flow
from fastfuncstuff.processing.locomoco_guard import (
    GuardOptions,
    column_halves,
    holdout_score,
    shared_patterns,
    split_half_trust,
    ward_labels,
)

CPU = torch.device("cpu")
KW = dict(
    ref_mode="median", warp_interp="lanczos", automask=False, n_iters=4, device=CPU, verbose=False
)


def _texture(shape, seed=0):
    """A smooth-edged random image with plenty of structure along every axis."""
    from scipy.ndimage import gaussian_filter

    x = gaussian_filter(np.random.default_rng(seed).standard_normal(shape), 1.6)
    return (1000 + 250 * x / x.std()).astype(np.float32)


def _run(shift, noise, seed=1, axes=(1,)):
    """``(X,Y,Z,T)`` series whose correction is ``shift``: one ``(X,Y,Z,T)`` array per axis."""
    shape = shift[0].shape
    base = torch.from_numpy(_texture(shape[:3]))[None].expand(shape[3], -1, -1, -1).contiguous()
    back = [-torch.from_numpy(s.astype(np.float32)).permute(3, 0, 1, 2).contiguous() for s in shift]
    v = _shift3d_axes(base, back, list(axes), mode="lanczos").permute(1, 2, 3, 0).numpy()
    return v + noise * np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _fast(field):
    return field - field.mean(-1, keepdim=True)


def _slope(est, true):
    e, t = _fast(est).reshape(-1), _fast(torch.from_numpy(true).float()).reshape(-1)
    return float((e * t).sum() / (t * t).sum())


def test_halves_never_touch():
    a, b = column_halves(40, CPU)
    assert float((a * b).sum()) == 0
    near = torch.nn.functional.pad(a, (1, 1))
    assert float(((near[2:] + near[:-2]) * b).sum()) == 0


def test_trust_is_the_signal_share():
    g = torch.Generator().manual_seed(0)
    s = torch.randn(4000, 30, generator=g)
    a, b = (s + 2.0 * torch.randn(s.shape, generator=g) for _ in range(2))
    t = split_half_trust((a * a).sum(0), (b * b).sum(0), (a * b).sum(0))
    assert abs(float(t.mean()) - 1 / (1 + 4 / 2)) < 0.02


def test_ward_finds_up_and_down():
    g = torch.Generator().manual_seed(0)
    up = torch.randn(400, generator=g)
    sign = torch.where(torch.arange(60) % 2 == 0, 1.0, -1.0)
    m = sign[:, None] * up + 2.0 * torch.randn(60, 400, generator=g)
    lab = ward_labels(m @ m.T, 2)
    assert len(set(lab[::2].tolist())) == len(set(lab[1::2].tolist())) == 1
    assert int(lab[0]) != int(lab[1])


def test_shared_patterns_finds_one_and_not_noise():
    g = torch.Generator().manual_seed(0)
    t = torch.sin(torch.arange(80) * 0.7)
    noise = [torch.randn(80, 300, generator=g) for _ in range(2)]
    signal = t[:, None] * torch.randn(300, generator=g) * 0.8

    def pair(add):
        a, b = (n + add for n in noise)
        c = a @ b.T
        avg = (a + b) / 2
        return shared_patterns((c + c.T) / 2, avg @ avg.T)

    found = pair(signal)
    assert found is not None
    best = int(found[1].argmax())
    assert abs(float(torch.corrcoef(torch.stack([found[0][:, best], t]))[0, 1])) > 0.95
    empty = pair(0.0)
    assert empty is None or float(empty[1].max()) < 0.5 * float(found[1].max())


@pytest.mark.parametrize("mode", ["brake", "groups", "blend"])
def test_guard_is_quiet_on_pure_noise(mode):
    data = _run([np.zeros((48, 40, 3, 80))], noise=60.0)
    plain = estimate_residual_flow(data, 1, 2, window_sigma=2.0, **KW).pe_displacement()
    kept = estimate_residual_flow(
        data, 1, 2, guard=GuardOptions(mode, patches=(24,)), **KW
    ).pe_displacement()
    assert float(_fast(kept).pow(2).mean()) < 0.1 * float(_fast(plain).pow(2).mean())


@pytest.mark.parametrize("mode", ["brake", "groups", "blend"])
def test_guard_follows_a_shared_shift(mode):
    t = np.arange(80)
    shape = 0.3 * np.cos(np.linspace(0, np.pi, 48))[:, None, None] + 0.4
    true = (shape * np.ones((48, 40, 3)))[..., None] * np.sign(np.sin(np.pi * (t + 0.5)))
    data = _run([true], noise=30.0)
    res = estimate_residual_flow(
        data, 1, 2, guard=GuardOptions(mode, patches=(24,)), refine_rounds=1, **KW
    )
    assert 0.85 < _slope(res.pe_displacement()[:, 6:-6], true[:, 6:-6]) < 1.1
    assert res.corrected_series().shape == data.shape
    before, after = (
        float(np.asarray(x)[:, 6:-6].std(-1).mean()) for x in (data, res.corrected_series())
    )
    assert after < 0.6 * before


@pytest.mark.parametrize("mode", ["brake", "groups", "blend"])
def test_guard_ignores_the_image_units(mode):
    """ds006206 stores brain at 0.004, where a fixed regulariser swallows the whole signal."""
    true = 0.5 * np.ones((48, 40, 2, 1)) * np.sign(np.sin(np.pi * (np.arange(64) + 0.5)))
    data = _run([true], noise=20.0)
    a, b = (
        estimate_residual_flow(
            x, 1, 2, guard=GuardOptions(mode, patches=()), **KW
        ).pe_displacement()
        for x in (data, data * 1e-6)
    )
    assert float((a - b).abs().max()) < 0.02


def test_brake_lets_a_local_shift_through():
    """A distortion narrower than the widest window must survive to the output."""
    x, y = np.meshgrid(np.arange(60), np.arange(48), indexing="ij")
    bump = 0.6 * np.exp(-((x - 30) ** 2 + (y - 24) ** 2) / (2 * 5.0**2))
    true = np.repeat(bump[..., None], 2, -1)[..., None] * np.sin(1.3 * np.arange(120))
    data = _run([true], noise=20.0)
    wide = GuardOptions("brake", windows=(16.0,))
    full = estimate_residual_flow(data, 1, 2, guard=GuardOptions("brake"), **KW)
    only = estimate_residual_flow(data, 1, 2, guard=wide, **KW)
    box = (slice(26, 35), slice(20, 29))
    assert _slope(full.pe_displacement()[box], true[box]) > 0.75
    assert _slope(only.pe_displacement()[box], true[box]) < 0.6
    assert full.guard_trust is not None
    assert full.guard_trust.shape == (60, 48, 2, 7)


def test_brake_solves_two_encode_axes_in_3d():
    t = np.arange(70)
    ones = np.ones((36, 30, 24, 1))
    true = [0.4 * ones * np.sin(0.9 * t), 0.3 * ones * np.cos(1.7 * t)]
    data = _run(true, noise=15.0, axes=(1, 2))
    res = estimate_residual_flow(
        data, 1, 2, is_3dacq=True, pe_axis2=2, guard=GuardOptions("brake"), **KW
    )
    inner = (slice(6, -6),) * 3
    for (_, _, est), tr in zip(res.pe_displacements(), true, strict=True):
        assert 0.85 < _slope(est[inner], tr[inner]) < 1.1


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["brake", "groups", "blend"])
def test_guard_with_brain_mask_on_the_accelerator(mode):
    """The soft mask is built on the CPU; it once met device frames unmoved."""
    from fastfuncstuff.utils import get_device

    data = _run([np.zeros((48, 40, 3, 64))], noise=20.0)
    kw = KW | {"automask": True, "device": get_device()}
    res = estimate_residual_flow(data, 1, 2, guard=GuardOptions(mode, patches=(24,)), **kw)
    assert bool(torch.isfinite(res.pe_displacement()).all())


def test_guard_refuses_what_it_does_not_cover():
    data = _run([np.zeros((48, 40, 3, 40))], noise=10.0)
    with pytest.raises(ValueError, match="only wired for 2-D"):
        estimate_residual_flow(data, 1, 2, is_3dacq=True, guard=GuardOptions("groups"), **KW)
    with pytest.raises(ValueError, match="-match"):
        estimate_residual_flow(data, 1, 2, match="localnorm", guard=GuardOptions("brake"), **KW)
    with pytest.raises(ValueError, match="wide to narrow"):
        estimate_residual_flow(data, 1, 2, guard=GuardOptions("brake", windows=(2, 8)), **KW)


def test_holdout_exposes_noise_fitting():
    """On pure noise a warp helps its own columns and hurts the ones it did not see."""
    data = _run([np.zeros((96, 40, 2, 60))], noise=60.0)

    def fit(sub):
        r = estimate_residual_flow(sub, 1, 2, window_sigma=2.0, **KW)
        return [(ax, f) for _, ax, f in r.pe_displacements()]

    out = holdout_score(data, fit, 0)
    assert out["fitted"] < -1.0 < 1.0 < out["unseen"]


def test_holdout_credits_a_real_shift():
    true = 0.4 * np.ones((96, 40, 2, 1)) * np.sin(0.9 * np.arange(60))
    data = _run([true], noise=5.0)

    def fit(sub):
        r = estimate_residual_flow(sub, 1, 2, window_sigma=4.0, **KW)
        return [(ax, f) for _, ax, f in r.pe_displacements()]

    assert holdout_score(data, fit, 0)["unseen"] < -50.0
    assert math.isfinite(holdout_score(data, fit, 0)["fitted"])


def _cli(tmp_path, data, *extra):
    from fastfuncstuff.cli.locomoco import main
    from fastfuncstuff.io.afni import save_nifti

    path = str(tmp_path / "in.nii.gz")
    save_nifti(data, path, affine=np.diag([2.0, 2.0, 3.0, 1.0]))
    base = ["-input", path, "-prefix", str(tmp_path / "out.nii.gz"), "-pe_dir", "j"]
    return main([*base, "-no_movie", "-refine", "0", "-device", "cpu", *extra])


def test_cli_writes_trust_and_holdout(tmp_path):
    true = 0.4 * np.ones((56, 40, 2, 1)) * np.sin(0.9 * np.arange(64))
    data = _run([true], noise=5.0)
    assert (
        _cli(tmp_path, data, "-noise_guard", "brake", "-guard_windows", "8", "4", "-holdout") == 0
    )
    assert (tmp_path / "out_locomoco_trust.nii.gz").exists()
    assert "never saw" in (tmp_path / "out_locomoco_holdout.txt").read_text()


@pytest.mark.parametrize(
    "extra",
    [
        ("-noise_guard", "brake", "-backend", "xcorr"),
        ("-noise_guard", "blend", "-is_3dacq"),
        ("-noise_guard", "brake", "-guard_windows", "2", "8"),
        ("-holdout", "-backend", "qwarp"),
    ],
)
def test_cli_refuses_unsupported_mixes(tmp_path, capsys, extra):
    data = _run([np.zeros((56, 40, 2, 20))], noise=5.0)
    assert _cli(tmp_path, data, *extra) == 2
    assert "❌" in capsys.readouterr().err
