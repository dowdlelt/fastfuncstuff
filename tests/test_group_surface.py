"""ffs_group on surfaces: mesh-edge clustering in mm^2, heat-kernel blur, GIfTI tables.

The clustering reference is surface_clustsim's own scipy connected components
over mesh edges (an independent algorithm from the batched GPU labeller that
SurfaceGeometry feeds), so agreement checks the neighbour table and the area
weighting together.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fastfuncstuff.cli.group import main
from fastfuncstuff.io.gifti import mesh_fingerprint, save_gifti_data, save_gifti_surface
from fastfuncstuff.stats.cluster_inference import SurfaceGeometry, max_fom_null
from fastfuncstuff.stats.surface_clustsim import max_cluster_areas
from fastfuncstuff.surface.mesh import vertex_areas
from fastfuncstuff.surface.smooth import HeatSmoother, mesh_edges
from fastfuncstuff.surface.statmap import load_surface_data

CPU = torch.device("cpu")


def _icosphere(level: int, radius: float = 60.0):
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t)]
    v += [(0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4)]
    f += [(11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8)]
    f += [(3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    faces = f
    for _ in range(level):
        mid: dict = {}

        def m(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                p = verts[a] + verts[b]
                verts.append(p / np.linalg.norm(p))
                mid[key] = len(verts) - 1
            return mid[key]

        faces = [g for a, b, c in faces for g in ((a, m(a, b), m(c, a)), (b, m(b, c), m(a, b)),
                                                   (c, m(c, a), m(b, c)), (m(a, b), m(b, c), m(c, a)))]  # fmt: skip
    return np.asarray(verts) * radius, np.asarray(faces, np.int64)


@pytest.fixture(scope="module")
def mesh():
    return _icosphere(4)  # 2562 vertices, ~4.7 mm spacing on a 60 mm sphere


def _smooth_fields(mesh, n, seed, fwhm=10.0):
    v, f = mesh
    rng = np.random.default_rng(seed)
    hs = HeatSmoother(v, f, fwhm)
    x = hs(rng.standard_normal((len(v), n)))
    return (x / x.std(0)).T.astype(np.float32)  # [n, V]


def test_neighbour_table_is_the_mesh_edges(mesh):
    v, f = mesh
    mask = np.ones(len(v), bool)
    mask[:100] = False
    geom = SurfaceGeometry(v, f, mask)
    tab = geom.neighbors(1, CPU).numpy()
    remap = np.full(len(v), -1)
    remap[mask] = np.arange(mask.sum())
    e = mesh_edges(f)
    e = e[mask[e[:, 0]] & mask[e[:, 1]]]
    want = {(min(a, b), max(a, b)) for a, b in remap[e]}
    got = {(min(i, j), max(i, j)) for i in range(tab.shape[0]) for j in tab[i] if j >= 0}
    assert got == want


@pytest.mark.parametrize("sided", ["1-sided", "2-sided", "bi-sided"])
def test_area_weighted_max_cluster_matches_scipy_reference(mesh, sided):
    v, f = mesh
    mask = np.ones(len(v), bool)
    fields = _smooth_fields(mesh, 6, 1)
    geom = SurfaceGeometry(v, f, mask)
    thr = np.array([2.3, 1.6])
    got = max_fom_null(lambda s, n: torch.from_numpy(fields[s : s + n]), 6, geom, {sided: thr},
                       nns=(1,), sideds=(sided,), device=CPU, verbose=False)  # fmt: skip
    ref = max_cluster_areas(fields.T.astype(np.float64), mesh_edges(f), vertex_areas(v, f),
                            thr, sided)  # fmt: skip
    np.testing.assert_allclose(got[(sided, 1, 0)], ref, rtol=1e-5)


def _write_subjects(tmp_path, mesh, n, effect=0.0, seed=0):
    v, f = mesh
    geo = tmp_path / "lh.midthickness.surf.gii"
    save_gifti_surface(geo, v, f)
    meta = {"mesh_fingerprint": mesh_fingerprint(f, len(v)), "geometry": geo.name}
    blob = np.exp(-np.sum((v - v[0]) ** 2, 1) / (2 * 12.0**2))
    paths = []
    for i, x in enumerate(_smooth_fields(mesh, n, seed)):
        p = tmp_path / f"s{i:02d}.shape.gii"
        save_gifti_data(p, (x + effect * blob).astype(np.float32), meta)
        paths.append(p)
    return paths


def test_cli_surface_clustsim_etac_and_blur(tmp_path, mesh):
    paths = _write_subjects(tmp_path, mesh, 10, effect=1.5)
    out = tmp_path / "grp"
    main(["-setA", *map(str, paths), "-labelA", "vis", "-prefix", str(out), "-device", "cpu",
          "-verb", "0", "-clustsim", "-etac", "-etac_blur", "0", "6", "-etac_pthr", "0.01",
          "0.002", "-niter", "120"])  # fmt: skip
    bucket = tmp_path / "grp.func.gii"
    data = load_surface_data(bucket)
    assert data.labels == ["vis_mean", "vis_Tstat"]
    tab = data.tables["bi-sided"]
    assert np.asarray(tab["area_mm2"]).shape == (len(tab["pthr"]), len(tab["athr"]))
    assert tab["null"] == "permutation"
    # The blur case carries its own (larger) area tables.
    blurred = load_surface_data(tmp_path / "grp.B6.0.func.gii").tables["bi-sided"]
    assert blurred["area_mm2"][0][1] > tab["area_mm2"][0][1]
    union = load_surface_data(tmp_path / "grp.etac" / "grp.ETACmask.global.2sid.5perc.func.gii").values[:, 0]  # fmt: skip
    assert union[0] == 1.0  # the blob's centre survives
    res = load_surface_data(tmp_path / "grp.ETAC.func.gii")
    assert res.labels == ["Z_B0.0", "ETAC_FWE_Z", "ETAC_FWE_p", "ETAC_clust_5perc"]
    assert np.array_equal(res.values[:, 2] <= 0.05, union > 0)
    rows = (tmp_path / "grp.ETAC.clusters.tsv").read_text().splitlines()
    assert rows[0].split("\t")[3:5] == ["n_vert", "area_mm2"] and len(rows) > 1
    assert (tmp_path / "grp.clustsim").is_dir()


def test_surface_input_without_a_mesh_is_refused(tmp_path, mesh, capsys):
    v, f = mesh
    for i in range(4):
        save_gifti_data(tmp_path / f"s{i}.shape.gii", np.random.default_rng(i).standard_normal(len(v)).astype(np.float32))  # fmt: skip
    with pytest.raises(SystemExit):
        main(["-setA", *[str(tmp_path / f"s{i}.shape.gii") for i in range(4)], "-clustsim",
              "-prefix", str(tmp_path / "x"), "-device", "cpu", "-verb", "0"])  # fmt: skip
    assert "-surf_geom" in capsys.readouterr().err


def test_cli_surface_mema_finds_tstat_in_gifti_buckets(tmp_path, mesh):
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.gifti import save_nifti_data_as_gifti

    paths = _write_subjects(tmp_path, mesh, 8, effect=1.0)
    rng = np.random.default_rng(3)
    buckets = []
    for i, p in enumerate(paths):
        img = load_nifti(p)
        b = np.asarray(img.dataobj, np.float32).reshape(-1)
        se = rng.uniform(0.4, 1.2, b.shape).astype(np.float32)
        out = tmp_path / f"stats{i}.func.gii"
        save_nifti_data_as_gifti(out, np.stack([b, b / se], -1)[:, None, None, :], img.header,
                                 brick_labels=["vis#0_Coef", "vis#0_Tstat"],
                                 brick_stataux={1: (3, (40.0,))})  # fmt: skip
        buckets.append(out)
    main(["-model", "mema", "-setA", *map(str, buckets), "-brick", "vis#0_Coef", "-prefix",
          str(tmp_path / "m"), "-device", "cpu", "-verb", "0", "-clustsim", "-niter", "60"])  # fmt: skip
    data = load_surface_data(tmp_path / "m.func.gii")
    assert data.labels[:2] == ["SetA:b", "SetA:t"]
    assert "bi-sided" in data.tables


def _template_subjects(tmp_path, mesh, n, *, hemis=("lh",), effect=0.0, midthickness=True):
    """Per-subject files on template ``tpl`` (FreeSurfer layout: fs/tpl beside fs/subj).

    Each file's ``geometry`` points at its own subject's cortex on the template's
    vertices -- here a sphere 4/3 the template's size -- as ffs_nwarp -surf writes.
    """
    import nibabel.freesurfer as nfs

    v, f = mesh
    fs = tmp_path / "fs"
    (fs / "tpl" / "surf").mkdir(parents=True)
    (fs / "subj" / "surf").mkdir(parents=True)
    for hemi in hemis:
        if midthickness:
            nfs.write_geometry(str(fs / "tpl" / "surf" / f"{hemi}.midthickness"), v, f)
        else:
            nfs.write_geometry(str(fs / "tpl" / "surf" / f"{hemi}.white"), 0.9 * v, f)
            nfs.write_geometry(str(fs / "tpl" / "surf" / f"{hemi}.pial"), 1.1 * v, f)
    blob = np.exp(-np.sum((v - v[0]) ** 2, 1) / (2 * 12.0**2))
    paths = {h: [] for h in hemis}
    for i, x in enumerate(_smooth_fields(mesh, n, 0)):
        for k, hemi in enumerate(hemis):
            geo = tmp_path / f"s{i:02d}.tpl.{hemi}.midthickness.surf.gii"
            save_gifti_surface(geo, v * (4 / 3 + 0.01 * i), f)
            meta = {"mesh_fingerprint": mesh_fingerprint(f, len(v)), "geometry": geo.name,
                    "mesh": "tpl", "subject": str(fs / "subj"), "white_sha1": f"w{i}"}  # fmt: skip
            p = tmp_path / f"s{i:02d}.tpl.{hemi}.func.gii"
            y = x if k == 0 else np.roll(x, 7)
            save_gifti_data(p, (y + effect * blob).astype(np.float32), meta)
            paths[hemi].append(p)
    return paths


def test_template_mesh_measures_areas_in_the_subjects_mean(tmp_path, mesh):
    """Adjacency on the template mesh, area per vertex the subjects' mean: an
    averaged template is shrunken (onavg-ico64 holds ~60% of real cortex), and one
    subject's cortex would size clusters by input order. The outputs point at both,
    so the viewer measures the same way."""
    from fastfuncstuff.io.gifti import load_gifti_data, load_gifti_surface

    v, f = mesh
    paths = _template_subjects(tmp_path, mesh, 8, effect=1.5)["lh"]
    out = tmp_path / "grp"
    main(["-setA", *map(str, paths), "-prefix", str(out), "-device", "cpu", "-verb", "0",
          "-etac", "-etac_pthr", "0.01", "-niter", "60"])  # fmt: skip
    geo = tmp_path / "grp.lh.midthickness.surf.gii"
    gv, gf, _ = load_gifti_surface(geo)
    np.testing.assert_allclose(gv, v, atol=1e-4)
    _, meta = load_gifti_data(tmp_path / "grp.func.gii")
    assert (tmp_path / meta["geometry"]).resolve() == geo.resolve()
    assert "subject" not in meta and "white_sha1" not in meta
    # subject i is the template scaled by 4/3 + 0.01 i, so its areas by that squared
    scale = np.mean([(4 / 3 + 0.01 * i) ** 2 for i in range(8)])
    area, am = load_gifti_data(meta["vertex_area"])
    np.testing.assert_allclose(area, scale * vertex_areas(v, f), rtol=1e-5)
    assert am["n_subjects"] == "8"
    rows = [r.split("\t") for r in (tmp_path / "grp.ETAC.clusters.tsv").read_text().splitlines()]
    n_vert, a_mm2 = int(rows[1][3]), float(rows[1][4])
    mean_area = vertex_areas(v, f).sum() / len(v)
    assert 0.8 * scale < a_mm2 / (n_vert * mean_area) < 1.2 * scale


def test_subject_area_counts_each_cortex_once_and_falls_back(tmp_path, mesh, capsys):
    """A paired design lists every subject twice; its cortex counts once. Inputs
    whose cortex cannot be read are left out, and with none the template stands."""
    from fastfuncstuff.io.gifti import load_gifti_data

    v, f = mesh
    import shutil

    paths = _template_subjects(tmp_path, mesh, 4)["lh"]
    second = [tmp_path / f"b{i}.tpl.lh.func.gii" for i in range(2)]  # same subjects' cortex
    for src, dst in zip(paths, second, strict=False):
        shutil.copy(src, dst)
    main(["-setA", str(paths[0]), str(paths[1]), "-setB", *map(str, second),
          "-paired", "-prefix", str(tmp_path / "p"), "-device", "cpu", "-verb", "0"])  # fmt: skip
    _, meta = load_gifti_data(tmp_path / "p.func.gii")
    area, am = load_gifti_data(meta["vertex_area"])
    want = np.mean([(4 / 3 + 0.01 * i) ** 2 for i in range(2)]) * vertex_areas(v, f)
    np.testing.assert_allclose(area, want, rtol=1e-5)
    assert am["n_subjects"] == "2"
    for i in range(4):
        (tmp_path / f"s{i:02d}.tpl.lh.midthickness.surf.gii").unlink()
    main(["-setA", *map(str, paths), "-prefix", str(tmp_path / "g"), "-device", "cpu",
          "-verb", "1"])  # fmt: skip
    _, meta = load_gifti_data(tmp_path / "g.func.gii")
    assert "vertex_area" not in meta
    assert "using the template's own" in capsys.readouterr().err


def test_template_without_midthickness_averages_white_and_pial(tmp_path, mesh):
    from fastfuncstuff.processing.surface_projection import template_midthickness

    v, f = mesh
    _template_subjects(tmp_path, mesh, 1, midthickness=False)
    got, faces, src = template_midthickness("tpl", tmp_path / "fs" / "subj", "lh")
    np.testing.assert_allclose(got, v, atol=1e-4)
    assert np.array_equal(faces, f) and src.name == "lh.white+pial"


def test_template_with_a_different_mesh_is_refused(tmp_path, mesh, capsys):
    import nibabel.freesurfer as nfs

    v, f = mesh
    paths = _template_subjects(tmp_path, mesh, 4)["lh"]
    nfs.write_geometry(str(tmp_path / "fs" / "tpl" / "surf" / "lh.midthickness"), v, f[:, ::-1])
    with pytest.raises(SystemExit):
        main(["-setA", *map(str, paths), "-clustsim", "-niter", "20", "-prefix",
              str(tmp_path / "x"), "-device", "cpu", "-verb", "0"])  # fmt: skip
    assert "not the tpl mesh" in capsys.readouterr().err


def test_paired_hemispheres_share_one_null_and_split_outputs(tmp_path, mesh):
    """lh named, rh found beside it: one permutation null whose maximum runs over
    both hemispheres. Run on the same seed, its cluster-area thresholds can only be
    at or above the lh-only ones (each permutation's maximum is over a superset) --
    the whole-cortex family-wise correction, rather than one per hemisphere."""
    from fastfuncstuff.io.gifti import load_gifti_data

    paths = _template_subjects(tmp_path, mesh, 8, hemis=("lh", "rh"), effect=1.5)
    args = ["-device", "cpu", "-verb", "0", "-clustsim", "-niter", "80", "-seed", "3"]
    main(["-setA", *map(str, paths["lh"]), "-prefix", str(tmp_path / "both.lh"), *args,
          "-etac", "-etac_pthr", "0.01"])  # fmt: skip
    main(["-setA", *map(str, paths["lh"]), "-prefix", str(tmp_path / "one"), *args,
          "-hemi_pair", "off"])  # fmt: skip
    assert not (tmp_path / "both.func.gii").exists()  # the merged file is gone
    lh, rh = (load_surface_data(tmp_path / f"both.{h}.func.gii") for h in ("lh", "rh"))
    one = load_surface_data(tmp_path / "one.func.gii")
    assert len(lh.values) == len(rh.values) == len(one.values) == len(mesh[0])
    np.testing.assert_allclose(lh.values, one.values, rtol=1e-5, atol=1e-6)  # same lh test
    joint = np.asarray(lh.tables["bi-sided"]["area_mm2"])
    assert np.array_equal(joint, np.asarray(rh.tables["bi-sided"]["area_mm2"]))
    alone = np.asarray(one.tables["bi-sided"]["area_mm2"])
    assert np.all(joint >= alone - 1e-6) and np.any(joint > alone)
    for h in ("lh", "rh"):
        _, meta = load_gifti_data(tmp_path / f"both.{h}.func.gii")
        assert meta["hemisphere"] == h and meta["inference_scope"] == "lh+rh"
        assert (tmp_path / meta["geometry"]).name == f"both.{h}.midthickness.surf.gii"
        assert Path(meta["vertex_area"]).name == f"both.{h}.vertex_area.shape.gii"
        assert (tmp_path / f"both.ETAC.{h}.func.gii").exists()
    peaks = [r.split("\t")[6] for r in (tmp_path / "both.ETAC.clusters.tsv").read_text().splitlines()[1:]]  # fmt: skip
    assert peaks and all(p.split(":")[0] in ("lh", "rh") for p in peaks)


def test_hemisphere_pairing_falls_back_and_refuses_mixed_lists(tmp_path, mesh, capsys):
    paths = _template_subjects(tmp_path, mesh, 4, hemis=("lh", "rh"))
    paths["rh"][2].unlink()
    main(["-setA", *map(str, paths["lh"]), "-prefix", str(tmp_path / "g"), "-device", "cpu",
          "-verb", "1"])  # fmt: skip
    assert (tmp_path / "g.func.gii").exists()  # one hemisphere, as given
    assert "testing the given hemisphere alone" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["-setA", str(paths["lh"][0]), str(paths["lh"][1]), str(paths["rh"][0]),
              str(paths["rh"][1]), "-prefix", str(tmp_path / "x"), "-device", "cpu"])  # fmt: skip
    assert "-hemi_pair off" in capsys.readouterr().err


def test_cli_surface_tfce(tmp_path, mesh):
    paths = _write_subjects(tmp_path, mesh, 10, effect=1.5)
    main(["-setA", *map(str, paths), "-labelA", "vis", "-prefix", str(tmp_path / "grp"),
          "-device", "cpu", "-verb", "0", "-tfce", "-niter", "120"])  # fmt: skip
    res = load_surface_data(tmp_path / "grp.TFCE.func.gii")
    assert res.labels == ["Z_vis_mean", "TFCE", "TFCE_FWE_Z", "TFCE_FWE_p"]
    assert res.values[0, 3] <= 0.05  # the blob's centre survives
    assert res.values[0, 1] > 0
