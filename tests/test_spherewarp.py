"""Icosphere location, the FreeSurfer atlas reader and spherical registration."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from fastfuncstuff.surface import spherewarp as sw
from fastfuncstuff.surface.icosphere import _inside_score, icosphere

CPU = torch.device("cpu")


def _random_dirs(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(n, 3, generator=g, dtype=torch.float64)
    return p / p.norm(dim=1, keepdim=True)


def test_locate_finds_the_containing_face_at_every_level():
    ico = icosphere(5)
    p = _random_dirs(20000)
    v, fs = ico.tensors(CPU, torch.float64)
    for lv in (0, 3, 5):
        face = ico.locate(p, lv)
        assert _inside_score(p, v[fs[lv][face]]).min() > -1e-12


def test_locating_through_the_table_agrees_with_the_descent():
    ico = icosphere(6)
    p = _random_dirs(200000, seed=2)
    # Middles of cube faces, edges and corners too, where the table's cells meet.
    ends = torch.cartesian_prod(*[torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)] * 3)
    p = torch.cat([p, ends[ends.abs().sum(1) > 0] + 1e-9])
    v, fs = ico.tensors(CPU, torch.float64)
    for lv in (3, 4, 6):
        table, down = ico.locate(p, lv), ico._descend(p, lv)
        one, two = (_inside_score(p, v[fs[lv][f]]) for f in (table, down))
        assert (one - two).abs().max() < 1e-12


def test_sampling_vertex_positions_reproduces_the_point():
    ico = icosphere(4)
    p = _random_dirs(5000, seed=1)
    v, _ = ico.tensors(CPU, torch.float64)
    s = ico.sample(v[: ico.n_vertices()], p)
    s = s / s.norm(dim=1, keepdim=True)
    assert (s - p).norm(dim=1).max() < 1e-12


def test_upsample_matrix_is_exact_on_shared_vertices_and_sums_to_one():
    ico = icosphere(4)
    up = ico.upsample_matrix(2, 4).to_dense()
    assert torch.allclose(up.sum(1), torch.ones(up.shape[0]), atol=1e-6)
    n2 = ico.n_vertices(2)
    assert torch.allclose(up[:n2], torch.eye(n2), atol=1e-6)  # coarse vertices are a prefix


def test_strain_energy_is_zero_at_rest_and_symmetric_in_log_area():
    j = torch.tensor([1.0, 2.0, 0.5])
    s = torch.tensor([2.0, 2.0, 2.0])  # R = 1: pure area change
    w = sw.strain_energy(j, s)
    assert w[0].abs() < 1e-7
    assert torch.allclose(w[1], w[2])  # doubling area costs what halving does


def test_triangle_distortion_of_a_known_stretch():
    ref = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=torch.float64)
    dfm = torch.tensor([[[0.0, 0, 0], [2, 0, 0], [0, 1, 0]]], dtype=torch.float64)
    j, r = sw.triangle_distortion(ref, dfm)
    assert torch.allclose(j, torch.tensor([2.0], dtype=torch.float64))
    assert torch.allclose(r, torch.tensor([2.0], dtype=torch.float64))


def _smooth_field(level, n_blobs=12, seed=0, width=0.05):
    rng = np.random.default_rng(seed)
    v = icosphere(level).vertices[: icosphere(level).n_vertices(level)]
    c = rng.normal(size=(n_blobs, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    amp = rng.normal(size=n_blobs)
    return (amp[None] * np.exp((v @ c.T - 1.0) / width)).sum(1).astype(np.float32)


@pytest.mark.slow  # 27s
def test_strain_terms_agree_with_the_distortion_and_count_flips():
    g = torch.Generator().manual_seed(0)
    out = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64).expand(500, 3)
    ref = torch.tensor([[0.0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=torch.float64).expand(500, 3, 3)
    ref = ref + 0.1 * torch.randn(500, 3, 3, generator=g, dtype=torch.float64)
    new = ref + 0.1 * torch.randn(500, 3, 3, generator=g, dtype=torch.float64)
    area = torch.ones(500, dtype=torch.float64)
    rest = sw._at_rest(ref, out)
    energy, fold, flips = sw._strain_terms(rest, new, area, out)
    j, r = sw.triangle_distortion(ref, new)
    assert energy.item() == pytest.approx(sw.strain_energy(j, r + 1 / r).mean().item(), rel=1e-9)
    assert fold.item() == 0 and flips.item() == 0
    new[:7] = new[:7, [0, 2, 1]]
    _, fold, flips = sw._strain_terms(rest, new, area, out)
    assert flips.item() == 7 and fold.item() > 0


def test_register_recovers_a_known_smooth_warp():
    """A smooth ~5 degree warp applied to a synthetic map is found again."""
    gl = 5
    ico = icosphere(gl)
    x = torch.as_tensor(ico.vertices[: ico.n_vertices(gl)], dtype=torch.float32)
    g = torch.Generator().manual_seed(3)
    up = ico.upsample_matrix(1, gl)
    vel = sw._tangent(torch.sparse.mm(up, 0.12 * torch.randn(ico.n_vertices(1), 3, generator=g)), x)
    truth = sw._exp(ico, vel, gl)  # template point -> moving point
    back = sw._exp(ico, -vel, gl)
    # A rich texture: a few broad blobs leave motion along their contours undetermined
    # (the aperture problem), and a fit can match the data perfectly with a wrong warp.
    t = _smooth_field(gl, n_blobs=200, width=0.01)
    # Moving data defined so that M(truth(X)) = T(X): M(Y) = T(truth^-1(Y)).
    m = ico.sample(torch.as_tensor(t)[:, None], back).numpy()
    tmpl = sw.TemplateData(names=["a"], mean=t[:, None], grid_level=gl)
    mov = sw.MovingData(names=["a"], data=m, grid_level=gl)
    levels = (
        sw.Level(control=2, fwhm=12.0, iters=80, strain=0.01),
        sw.Level(control=3, fwhm=4.0, iters=80, strain=0.005),
    )
    res = sw.register(tmpl, mov, levels, device=CPU, verbose=False)
    err = torch.arccos((torch.as_tensor(res.forward) * truth).sum(1).clamp(-1, 1))
    moved = torch.arccos((truth * x).sum(1).clamp(-1, 1))
    for h in res.history:  # each level's cost is at its own smoothing; compare within one
        assert h["data_after"] < 0.3 * h["data_before"]
    assert err.mean() < 0.4 * moved.mean()  # measured 0.23 (1.4 of 5.9 degrees)
    # The inverse field undoes the forward one.
    roundtrip = sw._compose(ico, torch.as_tensor(res.inverse), torch.as_tensor(res.forward), gl)
    assert torch.arccos((roundtrip * x).sum(1).clamp(-1, 1)).max() < 0.05 * moved.max()
    assert res.history[-1]["flipped"] == 0


def test_register_gives_the_same_warp_whatever_the_threads():
    """Torch's threads add gradients up in the order they arrive, and the fit makes much of
    the rounding: two runs of one command once gave regions of different size."""
    gl = 6
    t = _smooth_field(gl, n_blobs=100, width=0.01)[:, None]
    m = _smooth_field(gl, n_blobs=100, width=0.01, seed=1)[:, None]
    tmpl = sw.TemplateData(names=["a"], mean=t, grid_level=gl)
    mov = sw.MovingData(names=["a"], data=m, grid_level=gl)
    levels = (sw.Level(control=4, fwhm=4.0, iters=6, strain=0.01),)
    before = torch.get_num_threads()
    warps = []
    try:
        for threads in (4, 4, 3):  # the subject here is the threads, so not the usual one
            torch.set_num_threads(threads)
            res = sw.register(tmpl, mov, levels, device=CPU, verbose=False)
            warps.append(res.forward)
    finally:
        torch.set_num_threads(before)
    np.testing.assert_array_equal(warps[0], warps[1])
    np.testing.assert_array_equal(warps[0], warps[2])
    assert not torch.are_deterministic_algorithms_enabled()  # the caller's setting is back


_ATLAS = os.path.expandvars(
    "$FREESURFER_HOME/average/lh.folding.atlas.acfb40.noaparc.i12.2016-08-02.tif"
)
_FSAVG = os.path.expandvars("$FREESURFER_HOME/subjects/fsaverage/surf")


@pytest.mark.skipif(not os.path.exists(_ATLAS), reason="FreeSurfer atlas not installed")
def test_folding_atlas_fields_match_fsaverage():
    """Read in the wrong row order (Pillow's), sulc correlation falls from 0.94 to 0.2."""
    import nibabel.freesurfer as nfs

    from fastfuncstuff.io.freesurfer import read_folding_atlas

    atlas = read_folding_atlas(_ATLAS)
    v, _ = nfs.read_geometry(os.path.join(_FSAVG, "lh.sphere"))
    mean, var = atlas.sample(v)
    r = [np.corrcoef(mean[:, i], nfs.read_morph_data(os.path.join(_FSAVG, f"lh.{n}")))[0, 1]
         for i, n in enumerate(sw.FOLDING_CHANNELS)]  # fmt: skip
    assert r[0] > 0.7 and r[1] > 0.9 and r[2] > 0.7
    assert (var > 0).all()
