"""-lpc_edge: what signed lpc does with the bloks on the brain outline."""

import numpy as np
import pytest
import torch
from scipy import ndimage as ndi

from fastfuncstuff.processing.allineate import CostContext, _lpc_edge_adjust
from fastfuncstuff.processing.cost_blok import assign_bloks_points

CPU = torch.device("cpu")


def _blok_r(base, src, index):
    out = {}
    for k in np.unique(index[index >= 0]):
        m = index == k
        if m.sum() > 5 and base[m].std() > 0 and src[m].std() > 0:
            out[int(k)] = float(np.corrcoef(base[m], src[m])[0, 1])
    return out


def test_flip_negates_exactly_the_outline_bloks_and_drop_removes_them():
    """An elongated brain (so a swapped axis in the edge lookup flags other bloks): the
    bloks the helper treats must be the ones mostly within a blok radius of the edge,
    computed here independently, point by point."""
    nz, ny, nx = 24, 30, 60
    vd = (1.0, 1.5, 2.0)  # (x, y, z) mm: anisotropic, so mm/voxel mixups show too
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    dom = ((x - nx / 2) / 26) ** 2 + ((y - ny / 2) / 12) ** 2 + ((z - nz / 2) / 9) ** 2 < 1
    dist = ndi.distance_transform_edt(dom, sampling=(vd[2], vd[1], vd[0]))
    idx = np.argwhere(dom)  # (z, y, x)
    pts_xyz = torch.tensor(idx[:, ::-1].copy(), dtype=torch.float32)
    coords = pts_xyz * torch.tensor(vd)
    bs = assign_bloks_points(coords, "tohd", 4.0, device=CPU)
    rng = np.random.default_rng(0)
    base = torch.tensor(rng.normal(size=len(idx)), dtype=torch.float32)
    src = (0.5 * base + torch.tensor(rng.normal(size=len(idx)), dtype=torch.float32)).numpy()

    index = bs.index.numpy()
    near = dist[idx[:, 0], idx[:, 1], idx[:, 2]] < bs.blokrad
    frac = {k: near[index == k].mean() for k in np.unique(index[index >= 0])}
    edge = {k for k, f in frac.items() if f > 0.3}
    assert 0 < len(edge) < len(frac)  # both kinds present, or the test proves nothing

    ctx = CostContext(name="lpc", lpc_edge="flip", edge_mm=torch.tensor(dist, dtype=torch.float32))
    flipped, same_bs = _lpc_edge_adjust(ctx, pts_xyz, base, bs)
    r0, r1 = _blok_r(base.numpy(), src, index), _blok_r(flipped.numpy(), src, index)
    for k, r in r0.items():
        assert abs(r1[k] - (-r if k in edge else r)) < 1e-5

    ctx = CostContext(name="lpc", lpc_edge="drop", edge_mm=ctx.edge_mm)
    _, dropped = _lpc_edge_adjust(ctx, pts_xyz, base, bs)
    kept = set(np.unique(dropped.index.numpy()[dropped.index.numpy() >= 0]).tolist())
    assert kept == set(frac) - edge
    assert dropped.n_populated == bs.n_populated - len(edge)

    # lpa (|r| per blok) has nothing to fix: the helper leaves it alone.
    ctx = CostContext(name="lpa", lpc_edge="flip", edge_mm=ctx.edge_mm)
    assert _lpc_edge_adjust(ctx, pts_xyz, base, bs)[0] is base


def test_flipdrop_flips_on_the_work_grid_and_drops_on_the_final_rung(tmp_path, monkeypatch):
    """flipdrop must hand over: flip while searching on the coarse work grid, drop on the
    final base-grid rung. A run that never switched (or switched everywhere) is plain
    flip (or drop), which the hard tier showed lose different cases."""
    import importlib

    from fastfuncstuff.cli.allineate import main

    from .test_allineate_masks import _save, _textured

    A = importlib.import_module("fastfuncstuff.processing.allineate")
    seen = []
    real = A._lpc_edge_adjust

    def spy(ctx, pts, base_pts, bs):
        seen.append((ctx.lpc_edge, tuple(ctx.edge_mm.shape) if ctx.edge_mm is not None else None))
        return real(ctx, pts, base_pts, bs)

    monkeypatch.setattr(A, "_lpc_edge_adjust", spy)
    vol = _textured(n=40)
    _save(tmp_path / "base.nii", vol, np.eye(4))
    _save(tmp_path / "src.nii", vol[::2, ::2, ::2], np.diag([2.0, 2.0, 2.0, 1.0]))
    main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "src.nii"),
          "-prefix", str(tmp_path / "out.nii"), "-cost", "lpc", "-lpc_edge", "flipdrop",
          "-rigid", "-superfast", "-device", "cpu", "-verb", "0"])  # fmt: skip
    modes = {m for m, _ in seen}
    assert modes == {"flipdrop", "drop"}
    assert seen[-1][0] == "drop" and seen[-1][1] == (40, 40, 40)  # final rung, base grid
    assert all(shape != (40, 40, 40) for m, shape in seen if m == "flipdrop")


def test_source_sampled_stages_get_the_sources_edge_map(tmp_path, monkeypatch):
    """Under -cost auto a slab can be refined on its own points (the source fixed, the
    base moving). -lpc_edge must act there too, on the source's outline: it used to be
    skipped on that path, so the outline bloks came back on exactly the rung a slab is
    finished on."""
    import importlib

    from fastfuncstuff.cli.allineate import main

    from .test_allineate_masks import _save, _textured

    A = importlib.import_module("fastfuncstuff.processing.allineate")
    seen = []
    real = A._lpc_edge_adjust

    def spy(ctx, pts, base_pts, bs):
        seen.append(ctx.edge_mm is not None and ctx.edge_mm is ctx.src_edge_mm)
        return real(ctx, pts, base_pts, bs)

    monkeypatch.setattr(A, "_lpc_edge_adjust", spy)
    vol = _textured(n=40)
    _save(tmp_path / "base.nii", vol, np.eye(4))
    slab_aff = np.eye(4)
    slab_aff[2, 3] = 14.0
    _save(tmp_path / "slab.nii", vol[:, :, 14:24].max() - vol[:, :, 14:24], slab_aff)
    main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "slab.nii"),
          "-prefix", str(tmp_path / "out.nii"), "-cost", "auto", "-lpc_edge", "drop",
          "-rigid", "-superfast", "-device", "cpu", "-verb", "1"])  # fmt: skip
    assert any(seen), "no source-sampled stage saw the source's edge map"


def test_a_slabs_cut_faces_are_not_its_outline(tmp_path, monkeypatch):
    """The source edge map must not count the slab's cut faces as outline: the brain goes
    on past them in the base, so the bloks there carry tissue signal, not an edge. Counted
    as outline, the two cut faces of a 10-slice slab put ~25% of its points within 1.5 mm
    of an "edge" (measured 0.247); with only the true outline it is ~5% (0.055)."""
    import importlib

    from fastfuncstuff.cli.allineate import main

    from .test_allineate_masks import _save, _textured

    A = importlib.import_module("fastfuncstuff.processing.allineate")
    near = []
    real = A._lpc_edge_adjust

    def spy(ctx, pts, base_pts, bs):
        if ctx.edge_mm is not None and ctx.edge_mm is ctx.src_edge_mm:
            d, ijk = ctx.edge_mm, pts.round().long()
            v = d[
                ijk[:, 2].clamp(0, d.shape[0] - 1),
                ijk[:, 1].clamp(0, d.shape[1] - 1),
                ijk[:, 0].clamp(0, d.shape[2] - 1),
            ]
            near.append(float((v < 1.5).float().mean()))
        return real(ctx, pts, base_pts, bs)

    monkeypatch.setattr(A, "_lpc_edge_adjust", spy)
    vol = _textured(n=40)
    _save(tmp_path / "base.nii", vol, np.eye(4))
    slab_aff = np.eye(4)
    slab_aff[2, 3] = 14.0
    _save(tmp_path / "slab.nii", vol[:, :, 14:24].max() - vol[:, :, 14:24], slab_aff)
    main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "slab.nii"),
          "-prefix", str(tmp_path / "out.nii"), "-cost", "auto", "-lpc_edge", "drop",
          "-rigid", "-superfast", "-device", "cpu", "-verb", "0"])  # fmt: skip
    assert near and max(near) < 0.15


@pytest.mark.parametrize(
    ("edges", "apart", "fitted", "kept"),
    [
        ([0.40, 0.20, 0.10], 40.0, False, "lpc"),  # lpc wins: no extra fit
        ([0.20, 0.40, 0.10, 0.50], 40.0, True, "lpc-flip"),  # lpa beats it: flip fitted, best
        ([0.20, 0.40, 0.10, 0.30], 40.0, True, "lpa"),  # flip loses, the lpc fits disagree
        ([0.20, 0.40, 0.10, 0.30], 1.0, True, "lpc-flip"),  # they agree: lpa is set aside
        ([0.35, 0.40, 0.10, 0.30], 1.0, True, "lpc"),
        ([0.40, 0.20, 0.41], 40.0, False, "headers"),  # the fits walked off: headers stand
        ([0.40, 0.20, 0.41], 1.0, False, "lpc"),  # a fit that stayed near refined them
    ],
)
def test_auto_fits_lpc_flipped_only_when_lpa_beats_flipdrop(
    tmp_path, monkeypatch, capsys, edges, apart, fitted, kept
):
    """Under -lpc_edge flipdrop a lpa win on edges is the sign of a drop-polish runaway;
    only then does auto also fit lpc with the outline flipped throughout. When the two lpc
    fits land together there was no runaway, and lpa's win is edge agreement's slab bias."""
    import importlib

    import fastfuncstuff.processing.allineate as A
    from fastfuncstuff.cli.allineate import main

    from .test_allineate_masks import _save, _textured

    E = importlib.import_module("fastfuncstuff.processing.edge_agreement")
    it = iter(edges)
    monkeypatch.setattr(E, "edge_alignment", lambda *a, **k: next(it))
    monkeypatch.setattr(A, "_corner_motion_mm", lambda *a: apart)
    vol = _textured(n=40)
    _save(tmp_path / "base.nii", vol, np.eye(4))
    _save(tmp_path / "src.nii", vol.max() - vol, np.eye(4))
    main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "src.nii"),
          "-prefix", str(tmp_path / "o.nii"), "-cost", "auto", "-lpc_edge", "flipdrop",
          "-rigid", "-superfast", "-device", "cpu", "-verb", "1"])  # fmt: skip
    out = capsys.readouterr().out
    assert ("fitting lpc flipped" in out) == fitted
    assert f"-> keeping {kept}" in out
    assert next(it, None) is None


def test_auto_keeps_a_strong_lpa_whatever_the_edges_say(tmp_path, monkeypatch, capsys):
    """Same contrast: lpa correlates and lpc cannot. Edge agreement still preferred the
    untouched headers, 24-32 mm off, on two stripped heads."""
    import importlib

    from fastfuncstuff.cli.allineate import main

    from .test_allineate_masks import _save, _textured

    E = importlib.import_module("fastfuncstuff.processing.edge_agreement")
    it = iter([0.1, 0.2, 0.9])
    monkeypatch.setattr(E, "edge_alignment", lambda *a, **k: next(it))
    vol = _textured(n=40)
    _save(tmp_path / "base.nii", vol, np.eye(4))
    moved = np.eye(4)
    moved[0, 3] = 2.0
    _save(tmp_path / "src.nii", vol, moved)
    main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "src.nii"),
          "-prefix", str(tmp_path / "o.nii"), "-cost", "auto", "-lpc_edge", "flipdrop",
          "-rigid", "-superfast", "-device", "cpu", "-verb", "1"])  # fmt: skip
    out = capsys.readouterr().out
    assert "-> keeping lpa" in out
    assert "fitting lpc flipped" not in out
