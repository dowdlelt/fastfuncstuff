"""ffs_connfield end to end: paired-hemisphere GIfTI runs in, per-hemisphere maps out."""

from __future__ import annotations

import numpy as np

from fastfuncstuff.io.gifti import (
    load_gifti_data,
    mesh_fingerprint,
    save_gifti_data,
    save_gifti_surface,
)


def _sheet(nx: int, ny: int):
    vertices = np.array([[x, y, 0.0] for y in range(ny) for x in range(nx)], np.float32)
    faces = []
    for y in range(ny - 1):
        for x in range(nx - 1):
            a = y * nx + x
            faces += [[a, a + 1, a + nx], [a + 1, a + nx + 1, a + nx]]
    return vertices, np.asarray(faces, np.int32)


def _planted_runs(tmp_path, locked: float = 0.0):
    """Paired-hemisphere runs whose right-half targets pool known left-half spots.

    ``locked`` is the share of the source's variance that repeats identically in every
    run, as a stimulus would; the rest is drawn afresh per run.
    """
    nx, ny, n_tps, n_runs = 24, 14, 120, 3
    v, f = _sheet(nx, ny)
    save_gifti_surface(tmp_path / "mesh.surf.gii", v, f)
    meta = {"TR_seconds": "1.0", "geometry": "mesh.surf.gii",
            "mesh_fingerprint": mesh_fingerprint(f, len(v))}  # fmt: skip
    source = v[:, 0] < 12  # left half is the source, right half the targets
    planted = {}
    rng = np.random.default_rng(0)
    d = np.linalg.norm(v[:, None, :2] - v[None, :, :2], axis=-1)
    smooth = np.exp(-(d**2) / 2.0)
    runs = {"lh": [], "rh": []}
    for hemi in ("lh", "rh"):
        targets = np.flatnonzero(~source)
        # Each target pools a source spot; the spot moves with the target's row, so
        # the right answer differs between targets and is known.
        centre = np.array([np.flatnonzero(source & (v[:, 1] == v[t, 1]) & (v[:, 0] == 6))[0]
                           for t in targets])  # fmt: skip
        sigma = np.where(v[targets, 0] < 18, 1.5, 3.0)
        planted[hemi] = (targets, centre, sigma)
        stim = rng.standard_normal((source.sum(), n_tps))
        for run in range(n_runs):
            fresh = rng.standard_normal((source.sum(), n_tps))
            src = smooth[source][:, source] @ (np.sqrt(locked) * stim + np.sqrt(1 - locked) * fresh)
            series = np.zeros((len(v), n_tps))
            series[source] = src
            w = np.exp(-(d[centre][:, source] ** 2) / (2 * sigma[:, None] ** 2))
            w[d[centre][:, source] > 3 * sigma[:, None]] = 0
            y = (w / w.sum(1, keepdims=True)) @ src
            series[targets] = y + 0.3 * y.std() * rng.standard_normal(y.shape)
            series += 100 + np.linspace(0, 3, n_tps)  # baseline and drift to remove
            path = tmp_path / f"run-{run}.{hemi}.func.gii"
            save_gifti_data(path, series.astype(np.float32), meta=meta, time_series=True)
            runs[hemi].append(str(path))
        save_gifti_data(tmp_path / f"{hemi}.rois.shape.gii",
                        np.where(source, 1, 2).astype(np.float32), meta=meta)  # fmt: skip
        save_gifti_data(tmp_path / f"{hemi}.x.shape.gii", v[:, 0], meta=meta)
        save_gifti_data(tmp_path / f"{hemi}.y.shape.gii", v[:, 1], meta=meta)

    return v, runs, planted


def test_recovers_planted_fields_per_hemisphere(tmp_path):
    from fastfuncstuff.cli.connfield import main

    v, runs, planted = _planted_runs(tmp_path)
    out = tmp_path / "out" / "cf"
    rois = str(tmp_path / "lh.rois.shape.gii")
    argv = ["-input", *runs["lh"], "-prefix", str(out), "-source", rois, "-source_label", "1",
            "-target", rois, "-target_label", "2", "-sigma_range", "0.5", "6", "12",
            "-source_prf", f"x={tmp_path / 'lh.x.shape.gii'}", f"y={tmp_path / 'lh.y.shape.gii'}",
            "-device", "cpu", "-verb", "0"]  # fmt: skip
    assert main(argv) == 0

    for hemi in ("lh", "rh"):
        targets, centre, sigma = planted[hemi]
        got_centre = load_gifti_data(f"{out}_centre.{hemi}.func.gii")[0].astype(int)[targets]
        got_sigma = load_gifti_data(f"{out}_sigma.{hemi}.func.gii")[0][targets]
        cv = load_gifti_data(f"{out}_cv_r2.{hemi}.func.gii")[0][targets]
        x = load_gifti_data(f"{out}_x.{hemi}.func.gii")[0][targets]
        # Centres are numbered on the hemisphere's own mesh.
        err = np.linalg.norm(v[got_centre, :2] - v[centre, :2], axis=1)
        assert np.median(err) <= 1.0
        assert np.median(got_sigma[sigma == 3.0]) > 1.5 * np.median(got_sigma[sigma == 1.5])
        assert np.median(cv) > 0.5
        assert np.median(np.abs(x - 6)) < 1.0  # the inherited x of the planted column


def test_volume_targets_take_the_label_nearest_each_bold_voxel(tmp_path):
    # aseg sits on a finer grid than the BOLD; each BOLD voxel reads the label at its centre.
    import nibabel as nib

    from fastfuncstuff.cli.connfield import _volume_targets

    bold_aff = np.diag([2.0, 2.0, 2.0, 1.0])
    rng = np.random.default_rng(0)
    runs = []
    for k in range(2):
        data = rng.standard_normal((6, 5, 4, 7)).astype(np.float32)
        p = tmp_path / f"run{k}.nii.gz"
        nib.save(nib.Nifti1Image(data, bold_aff), p)
        runs.append((str(p), data))
    lab = np.zeros((12, 10, 8), np.int16)  # 1 mm grid over the same box
    lab[4:6, 2:4, 2:4] = 10  # covers BOLD voxel (2, 1, 1)
    lab[8:10, 6:8, 4:6] = 49  # covers BOLD voxel (4, 3, 2)
    nib.save(nib.Nifti1Image(lab, np.diag([1.0, 1.0, 1.0, 1.0])), tmp_path / "aseg.nii.gz")
    ts, flat, world, (shape, _, _) = _volume_targets([p for p, _ in runs],
                                                     str(tmp_path / "aseg.nii.gz"), [10])  # fmt: skip
    assert shape == (6, 5, 4)
    assert list(flat) == [np.ravel_multi_index((2, 1, 1), shape)]
    np.testing.assert_allclose(world[0], [4.0, 2.0, 2.0])
    np.testing.assert_allclose(ts[0], np.r_[runs[0][1][2, 1, 1], runs[1][1][2, 1, 1]])
    ts2, flat2, _, grid = _volume_targets([p for p, _ in runs], str(tmp_path / "aseg.nii.gz"), None)
    assert len(flat2) == 2
    # The bucket puts each map back on its own voxel.
    from fastfuncstuff.cli.connfield import _save_volume_bucket

    _save_volume_bucket(str(tmp_path / "b.nii.gz"), {"r": np.array([0.5, 0.7])}, flat2, grid)
    out = np.asarray(nib.load(tmp_path / "b.nii.gz").dataobj)
    assert out[2, 1, 1, 0] == np.float32(0.5) and out[4, 3, 2, 0] == np.float32(0.7)


def test_cross_run_keeps_only_stimulus_locked_coupling(tmp_path):
    # Fresh source per run: the within-run fit finds the CF, the rotated-run fit
    # cannot. A source repeated identically every run: both find the same CF.
    from fastfuncstuff.cli.connfield import main

    for locked in (0.0, 1.0):
        d = tmp_path / f"locked{locked:g}"
        d.mkdir()
        v, runs, planted = _planted_runs(d, locked)
        rois = str(d / "lh.rois.shape.gii")
        out = d / "out" / "cf"
        argv = ["-input", *runs["lh"], "-prefix", str(out), "-source", rois,
                "-source_label", "1", "-target", rois, "-target_label", "2",
                "-sigma_range", "0.5", "6", "12", "-cv", "none", "-cross_run",
                "-device", "cpu", "-verb", "0"]  # fmt: skip
        assert main(argv) == 0
        targets = planted["lh"][0]
        r = load_gifti_data(f"{out}_r.lh.func.gii")[0][targets]
        xr = load_gifti_data(f"{out}_xrun_r.lh.func.gii")[0][targets]
        shift = load_gifti_data(f"{out}_xrun_shift.lh.func.gii")[0][targets]
        assert np.median(r) > 0.8
        if locked == 0.0:
            assert np.median(xr) < 0.4 * np.median(r)
        else:
            assert np.median(xr) > 0.9 * np.median(r)
            assert np.median(shift) <= 1.0


def test_conditions_with_no_difference_flag_few_targets(tmp_path):
    # The planted CFs are the same in both "conditions" (alternating 20-volume
    # blocks), so the block-label null should find nothing beyond chance.
    from fastfuncstuff.cli.connfield import main

    v, runs, planted = _planted_runs(tmp_path)
    labels = np.tile(np.repeat([1, 2], 20), 9)  # 3 runs x 120 volumes
    cond = tmp_path / "cond.1D"
    np.savetxt(cond, labels, fmt="%d")
    rois = str(tmp_path / "lh.rois.shape.gii")
    out = tmp_path / "out" / "cf"
    argv = ["-input", *runs["lh"], "-prefix", str(out), "-source", rois, "-source_label", "1",
            "-target", rois, "-target_label", "2", "-sigma_range", "0.5", "6", "12",
            "-cv", "none", "-conditions", str(cond), "-condition_perms", "39",
            "-device", "cpu", "-verb", "0"]  # fmt: skip
    assert main(argv) == 0
    targets = planted["lh"][0]
    p = load_gifti_data(f"{out}_cond_1v2_p_sigma.lh.func.gii")[0][targets]
    shift = load_gifti_data(f"{out}_cond_1v2_centre_shift.lh.func.gii")[0][targets]
    assert np.mean(p <= 0.05) < 0.15
    assert np.median(shift) <= 1.5  # both conditions find the same centre


def test_condition_file_names_its_factor_columns(tmp_path):
    from fastfuncstuff.cli.connfield import _read_conditions

    f = tmp_path / "cond.txt"
    f.write_text("stim task\n1 2\n# a comment\n3 0\n")
    labels, names = _read_conditions(str(f))
    assert names == ["stim", "task"] and labels.tolist() == [[1, 2], [3, 0]]
    f.write_text("1\n2\n0\n")
    labels, names = _read_conditions(str(f))
    assert names is None and labels.tolist() == [1, 2, 0]


def test_depths_fit_each_depth_of_every_target(tmp_path):
    # The same targets pool the same source spots at three depths, wider toward
    # the pial surface (as draining veins blur). One run of -depths all must give
    # each depth its own maps, sizes growing with depth and centres agreeing.
    from fastfuncstuff.cli.connfield import main

    nx, ny, n_tps = 24, 14, 150
    v, f = _sheet(nx, ny)
    save_gifti_surface(tmp_path / "mesh.surf.gii", v, f)
    meta = {"TR_seconds": "1.0", "geometry": "mesh.surf.gii",
            "mesh_fingerprint": mesh_fingerprint(f, len(v))}  # fmt: skip
    source = v[:, 0] < 12
    targets = np.flatnonzero(~source)
    d = np.linalg.norm(v[:, None, :2] - v[None, :, :2], axis=-1)
    centre = np.array([np.flatnonzero(source & (v[:, 1] == v[t, 1]) & (v[:, 0] == 6))[0]
                       for t in targets])  # fmt: skip
    sizes = {"0.10": 1.0, "0.50": 2.0, "0.90": 3.5}
    rng = np.random.default_rng(4)
    smooth = np.exp(-(d**2) / 2.0)
    for hemi in ("lh", "rh"):
        for run in range(2):
            src = smooth[source][:, source] @ rng.standard_normal((source.sum(), n_tps))
            for tag, sig in sizes.items():
                series = np.zeros((len(v), n_tps))
                series[source] = src + 0.05 * src.std() * rng.standard_normal(src.shape)
                w = np.exp(-(d[centre][:, source] ** 2) / (2 * sig**2))
                y = (w / w.sum(1, keepdims=True)) @ src
                series[targets] = y + 0.3 * y.std() * rng.standard_normal(y.shape)
                # Named and labelled as the projector writes them (surface_projection).
                save_gifti_data(tmp_path / f"run-{run}.{hemi}.depth-{tag}.func.gii",
                                (series + 100).astype(np.float32),
                                meta={**meta, "depth": tag, "depths": " ".join(sizes)},
                                time_series=True)  # fmt: skip
        save_gifti_data(tmp_path / f"{hemi}.rois.shape.gii",
                        np.where(source, 1, 2).astype(np.float32), meta=meta)  # fmt: skip
    rois = str(tmp_path / "lh.rois.shape.gii")
    out = tmp_path / "out" / "cf"
    argv = ["-input", *(str(tmp_path / f"run-{r}.lh.depth-0.50.func.gii") for r in range(2)),
            "-depths", "all", "-prefix", str(out), "-source", rois, "-source_label", "1",
            "-target", rois, "-target_label", "2", "-sigma_range", "0.5", "6", "12",
            "-device", "cpu", "-verb", "0"]  # fmt: skip
    assert main(argv) == 0
    med = []
    for tag in sizes:
        sigma = load_gifti_data(f"{out}_sigma.depth-{tag}.rh.func.gii")[0][targets]
        cv = load_gifti_data(f"{out}_cv_r2.depth-{tag}.rh.func.gii")[0][targets]
        c = load_gifti_data(f"{out}_centre.depth-{tag}.rh.func.gii")[0][targets]
        assert np.median(cv) > 0.5
        assert np.mean(c == centre) > 0.7
        med.append(np.median(sigma))
    np.testing.assert_allclose(med, list(sizes.values()), rtol=0.1)  # measured 1%, 2%, 4%
    assert not list((tmp_path / "out").glob("*_hemi"))  # the per-depth merges are cleaned
