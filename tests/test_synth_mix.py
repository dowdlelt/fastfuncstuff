"""synth's mixed nuisances and motion series: each must leave the stated truth true."""

import numpy as np
import pytest
import torch

from fastfuncstuff.synth.acquire import add_artifacts
from fastfuncstuff.synth.figures import pull_field
from fastfuncstuff.synth.geometry import rigid
from fastfuncstuff.synth.series import READOUTS, load_path, slice_offsets
from fastfuncstuff.synth.suites import (
    PRESETS,
    SUITES,
    build_moco,
    build_warp,
    case_seed,
    draw_cases,
    run_arm,
    seed_params,
)
from fastfuncstuff.synth.transforms import Chain, EpiDistortion, VelocityField
from tests.test_synth import _parent, _r

CPU = torch.device("cpu")


def _params(suite, **kw):
    p = {k: a.kind(a.default[0]) for k, a in SUITES[suite].items()}
    p.update(kw)
    return p


def test_a_chain_with_distortion_inverts():
    epi = EpiDistortion(
        rigid([3, -2, 4], [2, 1, -3], [0, 0, 0]), [[5, 5, 5]], [12.0], [4.0], [0, 1, 0]
    )
    svf = VelocityField(2.0, 15.0, [-30] * 3, [30] * 3, seed=1, spacing_mm=4)
    t = Chain(epi, svf)
    p = torch.from_numpy(np.random.default_rng(0).uniform(-20, 20, (200, 3)))
    torch.testing.assert_close(t.inverse(t.forward(p)), p, atol=1e-6, rtol=0)


def test_warp_truth_still_aligns_with_distortion_and_a_leftover_move():
    par = _parent()
    pr = build_warp(par, _params("warp", family="svf", amp=2.0, scale=15.0, dxyz="1.5", rot=3.0,
                                 shift=2.0, distort=4.0, noise=0.0), 7, CPU)  # fmt: skip
    best = _r(pr.base, pull_field(pr.source, pr.truth), pr.mask)
    assert best > 0.97
    for c in range(3):
        off = pr.truth.clone()
        off[c] += 0.7
        assert _r(pr.base, pull_field(pr.source, off), pr.mask) < best


def test_partial_cover_is_scored_only_where_the_source_has_data():
    pr = build_warp(
        _parent(), _params("warp", family="svf", amp=2.0, dxyz="1.5", cover=0.5, noise=0.0), 3, CPU
    )
    assert (pr.source.abs().sum((1, 2)) > 0).float().mean() <= 0.55
    assert 0 < int(pr.mask.sum())
    assert float((pull_field(pr.source, pr.truth)[pr.mask] > 0).float().mean()) > 0.97


@pytest.mark.parametrize("readout", sorted(READOUTS))
def test_moco_recovers_every_readout_and_its_truth_is_not_reversed(readout):
    par = _parent()
    pr = build_moco(
        par,
        _params("moco", trace="random:small", nvol=4, vox="3", readout=readout, noise=0.0),
        5,
        CPU,
    )
    m, _ = run_arm("moco", "moco", "", pr, CPU)
    assert m["moved_mean_mm"] > 0.4
    assert m["err_mean_mm"] < 0.15 * m["moved_mean_mm"]


def test_slicewise_truth_is_the_average_pose_and_reports_what_is_left(tmp_path):
    """Scored at mid-volume instead, a perfect estimate looks wrong by the asymmetry of the
    path; that mistake doubled moco's apparent error once."""
    trace = np.zeros((8, 6))
    trace[4:, 5] = 3.0  # a 3 mm step between volumes 3 and 4
    np.savetxt(tmp_path / "m.1D", trace)
    kw = dict(trace=str(tmp_path / "m.1D"), nvol=8, vox="3", noise=0.0)
    still = build_moco(_parent(), _params("moco", timing="volume", **kw), 0, CPU)
    slic = build_moco(_parent(), _params("moco", timing="slice", **kw), 0, CPU)
    assert still.info["left_mm"].max() == pytest.approx(0, abs=1e-9)
    left = slic.info["left_mm"]
    assert set(np.flatnonzero(left > 0.1)) == {3, 4}
    a = np.asarray(slic.source_header["affine"])
    shift = [np.linalg.norm((a @ t @ np.linalg.inv(a))[:3, 3]) for t in slic.truth]
    assert 0 < shift[3] < 1.0 < 2.0 < shift[4] < 3.0


def test_paths_and_slice_times(tmp_path):
    m = np.zeros((50, 6))
    m[30:, 3] = 2.0
    np.savetxt(tmp_path / "t.1D", m)
    q = load_path(str(tmp_path / "t.1D"), 10, np.zeros(3), np.random.default_rng(0))
    assert q.shape == (10, 6) and not q[0].any() and q[-1, 3] == 2.0  # the jerk is inside
    t = slice_offsets(12)
    assert t.mean() == pytest.approx(0) and np.abs(t).max() < 0.5


def test_a_dozen_mixed_axes_draw_without_listing_them():
    axes = {k: [str(i) for i in range(9)] for k in "abcdefghijkl"}  # 9^12
    got = draw_cases(axes, 5, seed=1)
    assert len(got) == 5 and all(list(c) == list(axes) for c in got)
    for suite, axis_grid, _ in PRESETS.values():
        assert set(axis_grid) <= set(SUITES[suite])


def test_seeds_pair_on_geometry_and_old_recipes_keep_theirs():
    a, b = _params("warp", noise=0.0), _params("warp", noise=0.1)
    s = lambda p, paired: case_seed("x", seed_params("warp", p, paired), 0)  # noqa: E731
    assert s(a, True) == s(b, True) and s(a, False) != s(b, False)
    old = {
        k: a[k]
        for k in ("family", "amp", "scale", "dxyz", "contrast", "bias", "noise", "noise_kind")
    }
    assert s(a, False) == case_seed("x", old, 0)


def test_artifacts_touch_what_they_say():
    par = _parent()
    img, m, g = par.image, par.mask, par.grid
    assert add_artifacts(img, m, "none", g, 0) is img
    gh = add_artifacts(img, m, "ghost:0.2", g, 0) - img
    torch.testing.assert_close(gh, 0.2 * torch.roll(img, img.shape[1] // 2, 1), atol=1e-6, rtol=0)
    st = add_artifacts(img, m, "stripe:0.1", g, 0)
    torch.testing.assert_close(st[1], 0.9 * img[1])
    torch.testing.assert_close(st[2], 1.1 * img[2])
    lost = (add_artifacts(img, m, "hole:8", g, 0) < 0.1 * img) & m
    assert 0.2 < float(lost.sum()) * float(np.prod(g.spacing)) / (4 / 3 * np.pi * 8**3) <= 1.05
    with pytest.raises(ValueError, match="unknown artifact"):
        add_artifacts(img, m, "gost", g, 0)


def test_qwarp_field_is_on_the_grid_and_points_the_right_way():
    """qwarp returns its padded work grid; uncropped or reversed it would score below 0."""
    pr = build_warp(
        _parent(),
        _params("warp", family="svf", amp=2.0, scale=20.0, dxyz="1.5", noise=0.01),
        7,
        CPU,
    )
    m, _ = run_arm("warp", "qwarp", "", pr, CPU)
    assert m["recovered"] > 0.3
