"""Tests for ffs_util_concalc.

The integration test ('synthetic_roundtrip') builds a tiny synthetic dataset,
runs `ffs_reml` once *without* contrasts to populate the bucket and Rvar,
then runs `concalc` to add contrasts to that bucket. It compares the concalc
output against a second `ffs_reml` run *with* the same contrasts baked into
the spec — they should agree to within float32 round-off.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_select_non_contrast_subbricks_keeps_stim_drops_contrast():
    from fastfuncstuff.cli.util_concalc import _select_non_contrast_subbricks

    labels = [
        "Full_Fstat",  # keep (overall F)
        "DI#0_Coef",  # keep (stim coef)
        "DI#0_Tstat",  # keep (stim t)
        "PI#0_Coef",  # keep
        "PI#0_Tstat",  # keep
        "FvH_Coef",  # drop (old contrast)
        "FvH_Tstat",  # drop
        "anyOf_Fstat",  # drop (old F-test contrast)
        "DvP#0_Coef",  # drop (a contrast as ffs_reml / concalc name it now)
        "DvP#0_Tstat",  # drop
        "Mask",  # keep (unknown shape, preserved)
    ]
    keep = _select_non_contrast_subbricks(labels, stim_base_labels=["DI", "PI"])
    assert [labels[i] for i in keep] == [
        "Full_Fstat",
        "DI#0_Coef",
        "DI#0_Tstat",
        "PI#0_Coef",
        "PI#0_Tstat",
        "Mask",
    ]


def test_select_non_contrast_keeps_per_stim_zstat_drops_contrast_zstat():
    # ffs_util_updatedof -numcomps writes Coef/Tstat/Zstat triples per stim,
    # and a matching Zstat per contrast. Per-stim z must survive; contrast z
    # must be dropped like the other contrast bricks.
    from fastfuncstuff.cli.util_concalc import _select_non_contrast_subbricks

    labels = [
        "DI#0_Coef",  # keep
        "DI#0_Tstat",  # keep
        "DI#0_Zstat",  # keep (per-stim z)
        "FvH_Coef",  # drop
        "FvH_Tstat",  # drop
        "FvH_Zstat",  # drop (contrast z)
    ]
    keep = _select_non_contrast_subbricks(labels, stim_base_labels=["DI"])
    assert [labels[i] for i in keep] == ["DI#0_Coef", "DI#0_Tstat", "DI#0_Zstat"]


def test_select_non_contrast_keeps_full_zstat_omnibus():
    # ffs_util_updatedof -numcomps (NORDIC dof adjustment) adds a Full_Zstat
    # next to Full_Fstat. It is the omnibus, carries no '#N', and does not
    # change with the contrast set -- it used to be stripped as a stale
    # contrast, which made every re-run of concalc on a NORDIC bucket refuse.
    from fastfuncstuff.cli.util_concalc import (
        _select_non_contrast_subbricks,
        _unsafe_drops,
    )

    labels = [
        "Full_Fstat",
        "Full_Zstat",
        "faces#0_Coef",
        "faces#0_Tstat",
        "faces#0_Zstat",
        "FvO_Coef",
        "FvO_Tstat",
    ]
    keep = _select_non_contrast_subbricks(labels, stim_base_labels=["faces"])
    assert [labels[i] for i in keep] == [
        "Full_Fstat",
        "Full_Zstat",
        "faces#0_Coef",
        "faces#0_Tstat",
        "faces#0_Zstat",
    ]
    assert _unsafe_drops(labels, keep, new_contrast_labels={"FvO"}) == []


def test_contrast_base_name_strips_all_suffixes():
    from fastfuncstuff.cli.util_concalc import _contrast_base_name

    assert _contrast_base_name("face_vs_place#0_Coef") == "face_vs_place"
    assert _contrast_base_name("face_vs_place_Tstat") == "face_vs_place"
    assert _contrast_base_name("face_vs_place_Zstat") == "face_vs_place"
    assert _contrast_base_name("anyOf_Fstat") == "anyOf"
    assert _contrast_base_name("faces#0_Coef") == "faces"
    # Not a contrast-style label → None.
    assert _contrast_base_name("Full_Fstat") == "Full"  # (has _Fstat suffix)
    assert _contrast_base_name("Mask") is None


def test_unsafe_drops_flags_label_mismatch_but_allows_recompute():
    # The footgun: a spec built from singular `face` events against a bucket
    # fit with plural `faces#0_Coef`. Those betas fall out of keep_idx and are
    # NOT among the contrasts being recomputed → must be reported as unsafe.
    from fastfuncstuff.cli.util_concalc import (
        _select_non_contrast_subbricks,
        _unsafe_drops,
    )

    labels = [
        "Full_Fstat",
        "faces#0_Coef",
        "faces#0_Tstat",
        "places#0_Coef",
        "places#0_Tstat",
        "old_contrast_Coef",
        "old_contrast_Tstat",
    ]
    # Spec knows singular stim labels only.
    keep = _select_non_contrast_subbricks(labels, stim_base_labels=["face", "place"])

    # Recomputing a contrast that already exists → its old bricks drop, but
    # safely (same name is rebuilt).
    safe = _unsafe_drops(labels, keep, new_contrast_labels={"old_contrast"})
    assert "old_contrast_Coef" not in safe
    # The mislabelled betas are lost and not recomputed → flagged.
    assert set(safe) == {"faces#0_Coef", "faces#0_Tstat", "places#0_Coef", "places#0_Tstat"}

    # With correct labels nothing is unsafe.
    keep_ok = _select_non_contrast_subbricks(labels, stim_base_labels=["faces", "places"])
    assert _unsafe_drops(labels, keep_ok, new_contrast_labels={"old_contrast"}) == []


def test_brick_labels_extension_round_trip(tmp_path):
    """Our XML extension survives nibabel save/load + our reader recovers
    the original list."""
    from fastfuncstuff.cli.util_concalc import (
        _afni_brick_labels_extension,
        _read_brick_labels,
    )

    labels_in = ["Full_Fstat", "DI#0_Coef", "DI#0_Tstat", "FvH_Coef", "FvH_Tstat", "any_Fstat"]
    arr = np.zeros((4, 4, 4, len(labels_in)), dtype=np.float32)
    img = nib.Nifti1Image(arr, np.eye(4))
    img.header.extensions.append(_afni_brick_labels_extension(labels_in))
    out = tmp_path / "x.nii.gz"
    nib.save(img, out)
    loaded = nib.load(out)
    labels_out = _read_brick_labels(loaded)
    assert labels_out == labels_in


def test_stataux_parses_and_round_trips(tmp_path):
    """concalc's bucket carries STATAUX through save/load, and STATSYM in the AFNI
    semicolon form -- including the codes its own forked symbol table used to drop
    (a z-score or chi-square brick came out as "none")."""
    from fastfuncstuff.cli.util_concalc import _save_bucket
    from fastfuncstuff.io.headers import read_brick_stataux

    labels = ["Full_Fstat", "DI#0_Coef", "DI#0_Tstat", "FvH_Coef", "FvH_Z", "anyOf_Chisq"]
    stataux = {
        0: (4, (7.0, 1052.0)),  # Full_Fstat: Ftest(7,1052)
        2: (3, (1052.0,)),  # DI#0_Tstat: Ttest(1052)
        4: (5, ()),  # fizt: Zscore()
        5: (6, (4.0,)),  # fict: Chisq(4)
    }
    arr = np.zeros((2, 2, 2, len(labels)), dtype=np.float32)
    p = tmp_path / "bucket.nii.gz"
    _save_bucket(p, arr, labels, nib.Nifti1Image(arr, np.eye(4)), stataux=stataux)

    loaded = nib.load(p)
    assert read_brick_stataux(loaded) == stataux
    txt = "".join(e.get_content().decode("utf-8", "ignore") for e in loaded.header.extensions)
    assert '"Ftest(7,1052);none;Ttest(1052);none;Zscore();Chisq(4)"' in txt


def test_legacy_brick_labs_form_still_readable(tmp_path):
    """Older 3dDeconvolve outputs use plain ``BRICK_LABS=a~b~c\\x00``.
    The reader must accept that too."""
    from fastfuncstuff.cli.util_concalc import _read_brick_labels

    arr = np.zeros((2, 2, 2, 3), dtype=np.float32)
    img = nib.Nifti1Image(arr, np.eye(4))
    payload = b"BRICK_LABS=alpha~beta~gamma\x00"
    img.header.extensions.append(nib.nifti1.Nifti1Extension(4, payload))
    p = tmp_path / "legacy.nii.gz"
    nib.save(img, p)
    assert _read_brick_labels(nib.load(p)) == ["alpha", "beta", "gamma"]


def test_bin_index_groups_voxels_and_marks_invalid():
    from fastfuncstuff.cli.util_concalc import _bin_index

    a = np.array([0.5, 0.5, 0.5, 0.7, np.nan, 1.5], dtype=np.float32)
    b = np.array([0.1, 0.1, 0.2, 0.0, 0.0, 0.0], dtype=np.float32)
    bin_idx, unique_ab, valid = _bin_index(a, b)
    assert valid.tolist() == [True, True, True, True, False, False]
    # Three voxels share (0.5, 0.1), one is (0.5, 0.2), one is (0.7, 0.0).
    # _bin_index returns unique_ab limited to *valid* rows.
    assert unique_ab.shape[0] == 3
    # voxels 0 and 1 collapse to the same bin; voxel 2 is its own bin.
    assert bin_idx[0] == bin_idx[1]
    assert bin_idx[0] != bin_idx[2]
    # invalid voxels marked with -1.
    assert bin_idx[4] == -1
    assert bin_idx[5] == -1


@pytest.mark.slow
def test_synthetic_round_trip_matches_reml_to_floatprecision(tmp_path):
    """Run ffs_reml twice on the same synthetic data:

    1. Without contrasts → bucket A + Rvar.
    2. With contrasts in the spec → bucket B.

    Then run concalc on bucket A using the same spec → bucket C.
    Bucket C's contrast sub-bricks must match bucket B's.
    """
    # This test is heavy (full REML + concalc round trip). It exists to be
    # run on a developer's machine; not gated in CI by default.
    pytest.importorskip("torch")
    import subprocess
    import sys as _sys

    # Skip if the ffs_reml entry point isn't installed.
    res = subprocess.run(
        [_sys.executable, "-c", "from fastfuncstuff.cli import reml; print(reml.main)"],
        capture_output=True,
    )
    if res.returncode != 0:
        pytest.skip("ffs_reml entry point not importable")
    # Implementation deferred — the synthetic data plumbing needs the same
    # NIfTI-on-disk inputs that the real pipeline expects, which is more
    # boilerplate than belongs in a single unit test. Real-data validation
    # against the user's AFNI proc dir is the current acceptance gate.
    pytest.skip("synthetic round-trip plumbing TBD")


def _rvar_like(tmp_path, name, labels, data):
    """Write a 4-D NIfTI carrying AFNI sub-brick labels."""
    from fastfuncstuff.cli.util_concalc import _afni_brick_labels_extension

    img = nib.Nifti1Image(data.astype(np.float32), np.eye(4))
    img.header.extensions.append(_afni_brick_labels_extension(labels))
    path = tmp_path / name
    nib.save(img, str(path))
    return path


def test_concalc_refuses_a_stats_bucket_passed_as_rvar(tmp_path):
    """A bucket as -rvar read its F-stat as the ARMA `a` and said nothing.

    The two files differ by one suffix, and sub-bricks 0/1/3 of a bucket are
    finite floats, so nothing downstream complained: the ARMA covariance was
    built from an F-stat, and the contrasts came out as noise on the handful of
    voxels whose garbage (a, b) happened to land inside the unit square.
    """
    from fastfuncstuff.cli.util_concalc import _check_is_rvar

    rng = np.random.default_rng(0)
    shape = (6, 6, 4)
    bucket_labels = ["Full_Fstat", "face#0_Coef", "face#0_Tstat", "house#0_Coef"]
    bucket = np.abs(rng.normal(0, 3, (*shape, 4)))  # F-stats and coefs: continuous
    bpath = _rvar_like(tmp_path, "stats.nii.gz", bucket_labels, bucket)

    # 1) the same file for both -- the shape of the real mistake.
    assert _check_is_rvar(str(bpath), str(bpath), bucket_labels, bucket) == 1

    # 2) a *different* bucket: caught on the labels.
    other = _rvar_like(tmp_path, "other.nii.gz", bucket_labels, bucket)
    stats = tmp_path / "elsewhere.nii.gz"
    nib.save(nib.Nifti1Image(bucket, np.eye(4)), str(stats))
    assert _check_is_rvar(str(other), str(stats), bucket_labels, bucket) == 1

    # 3) unlabelled, so only the values can tell. Two independent tells, and
    #    neither depends on the dataset's size:
    #    (a) F-stats mostly sit outside the unit square an ARMA parameter lives in
    #        -- this is why the bad run showed almost no voxels at any threshold.
    assert _check_is_rvar(str(other), str(stats), [], bucket) == 1
    #    (b) in-range but continuous: ~one distinct pair per voxel, where a grid
    #        repeats itself however big the brain gets.
    big = (40, 40, 20)  # past the ratio arm's voxel floor
    cont = np.stack([rng.uniform(-0.9, 0.9, big) for _ in range(4)], axis=-1)
    assert _check_is_rvar(str(other), str(stats), [], cont) == 1

    # 4) a real Rvar passes: a and b come off a grid, so few distinct pairs.
    grid = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])
    a = rng.choice(grid, big)
    b = rng.choice(grid, big)
    real = np.stack([a, b, np.ones(big), np.full(big, 2.0)], axis=-1)
    labels = ["a", "b", "lambda", "StDev"]
    rpath = _rvar_like(tmp_path, "stats_ffsremlvar.nii.gz", labels, real)
    assert _check_is_rvar(str(rpath), str(stats), labels, real) == 0
    # ... and so must a small one, where every voxel may hold its own pair.
    tiny = np.stack(
        [rng.choice(grid, shape), rng.choice(grid, shape), np.ones(shape), np.ones(shape)],
        axis=-1,
    )
    assert _check_is_rvar(str(rpath), str(stats), labels, tiny) == 0


def test_rvar_companion_is_found_beside_the_bucket(tmp_path):
    """-rvar can be omitted: ffs_reml writes the companion under a fixed name,
    and the only wrong answer to guess was the bucket itself."""
    from fastfuncstuff.cli.util_concalc import _rvar_companion

    stats = tmp_path / "stage12.stats-reml.task-x.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, 2), np.float32), np.eye(4)), str(stats))
    assert _rvar_companion(str(stats)) is None

    comp = tmp_path / "stage12.stats-reml.task-x_ffsremlvar.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, 4), np.float32), np.eye(4)), str(comp))
    assert _rvar_companion(str(stats)) == str(comp)


def _clustsim_attr_names(path):
    import re

    txt = "".join(
        e.get_content().decode("utf-8", "replace") for e in nib.load(str(path)).header.extensions
    )
    return sorted(set(re.findall(r"AFNI_CLUSTSIM_\w+", txt)))


def test_bucket_rewrites_keep_the_clustsim_tables(tmp_path):
    """Rewriting a bucket must not silently un-cluster-correct it.

    Both concalc and the dof adjust rebuild a stats dataset. They own the
    sub-brick metadata they recompute; the AFNI_CLUSTSIM_* tables describe the
    dataset and belong to it. Dropping them leaves a bucket that looks fine and
    no longer reports cluster significance in the viewer.
    """
    from fastfuncstuff.cli.util_concalc import _CONCALC_OWNED_ATRS, _save_bucket
    from fastfuncstuff.io.afni import set_afni_atr

    labels = ["Full_Fstat", "face#0_Coef", "face#0_Tstat"]
    data = np.zeros((4, 4, 3, 3), np.float32)
    src = nib.Nifti1Image(data, np.eye(4))
    from fastfuncstuff.cli.util_concalc import _afni_brick_labels_extension

    src.header.extensions.append(_afni_brick_labels_extension(labels))
    set_afni_atr(src.header, "AFNI_CLUSTSIM_NN1_1sided", "<3dClustSim_NN1 />")
    set_afni_atr(src.header, "AFNI_CLUSTSIM_MASK", "abc123")
    spath = tmp_path / "stats.nii.gz"
    nib.save(src, str(spath))
    before = _clustsim_attr_names(spath)
    assert before == ["AFNI_CLUSTSIM_MASK", "AFNI_CLUSTSIM_NN1_1sided"]

    out = tmp_path / "out.nii.gz"
    _save_bucket(out, data, labels, nib.load(str(spath)))
    assert _clustsim_attr_names(out) == before

    # The labels concalc DOES own are the recomputed ones, not carried twice.
    assert "BRICK_LABS" in _CONCALC_OWNED_ATRS
    txt = "".join(
        e.get_content().decode("utf-8", "replace") for e in nib.load(str(out)).header.extensions
    )
    assert txt.count('atr_name="BRICK_LABS"') == 1


def test_dof_adjust_keeps_the_clustsim_tables(tmp_path):
    """Same property for ffs_util_updatedof / ffs_reml -adjust_dof."""
    from fastfuncstuff.io.afni import save_nifti, set_afni_atr
    from fastfuncstuff.stats.dof_adjust import resolve_dof_adjust_arg, update_dof_in_file

    data = np.abs(np.random.default_rng(1).normal(0, 2, (4, 4, 3, 2))).astype(np.float32)
    path = tmp_path / "stats.nii.gz"
    save_nifti(
        data,
        str(path),
        affine=np.eye(4),
        brick_labels=["face#0_Coef", "face#0_Tstat"],
        brick_stataux={1: (3, (40.0,))},  # fitt(40)
    )
    img = nib.load(str(path))
    set_afni_atr(img.header, "AFNI_CLUSTSIM_NN1_1sided", "<3dClustSim_NN1 />")
    nib.save(img, str(path))
    assert _clustsim_attr_names(path) == ["AFNI_CLUSTSIM_NN1_1sided"]

    update_dof_in_file(str(path), resolve_dof_adjust_arg("5"), str(path), verbose=False)
    assert _clustsim_attr_names(path) == ["AFNI_CLUSTSIM_NN1_1sided"]


def test_concalc_adds_a_contrast_to_a_surface_bucket(tmp_path, monkeypatch):
    """A .func.gii bucket and its .func.gii Rvar: concalc adds the contrast ffs_reml
    would have written, keeps the mesh, the stat codes and the ClustSim tables."""
    import json
    import sys

    from fastfuncstuff.cli import reml, util_concalc
    from fastfuncstuff.design.spec import (
        ConjunctionSpec,
        ContrastSpec,
        build_stub_spec,
        write_spec,
    )
    from fastfuncstuff.io.gifti import load_gifti_data, save_gifti_data

    v, t_n, tr = 400, 80, 2.0
    rng = np.random.default_rng(3)
    t = np.arange(t_n) * tr
    with open(tmp_path / "ev.tsv", "w") as f:
        f.write("onset\tduration\ttrial_type\n")
        for i, o in enumerate(np.arange(0, t_n * tr - 20, 20)):
            f.write(f"{o}\t10\t{'a' if i % 2 else 'b'}\n")
    a_on = (((t // 20) % 2 == 1) & (t % 20 < 10)).astype(float)
    sig = np.convolve(a_on, np.exp(-((np.arange(0, 20, tr) - 6) ** 2) / 8))[:t_n]
    amp = np.linspace(0, 3, v)
    data = 100 + amp[:, None] * sig[None] + rng.normal(0, 1, (v, t_n))
    save_gifti_data(tmp_path / "s.func.gii", data.astype(np.float32),
                    {"TR_seconds": "2", "mesh_fingerprint": "V_test"})  # fmt: skip
    bold = tmp_path / "shape.nii"
    nib.save(nib.Nifti1Image(np.zeros((1, 1, 1, t_n), np.float32), np.eye(4)), bold)
    nib.load(bold).header.set_zooms((1, 1, 1, tr))
    spec, _ = build_stub_spec([bold], [tmp_path / "ev.tsv"], tr=tr)
    write_spec(spec, tmp_path / "plain.toml")
    spec.contrasts = [ContrastSpec(label="a_vs_b", sym="SYM: +1*a -1*b")]
    # A conjunction rides the same surface plumbing as a contrast: the minimum
    # is taken in label space, before anything knows it is writing a mesh.
    spec.conjunctions = [ConjunctionSpec(label="aANDb", components=["a_vs_b", "a"])]
    write_spec(spec, tmp_path / "con.toml")

    def run(mod, prog, *argv):
        monkeypatch.setattr(sys, "argv", [prog, *argv, "-device", "cpu", "-verb", "0"])
        assert not mod.main()

    src = tmp_path / "s.func.gii"
    run(reml, "ffs_reml", "-input", str(src), "-spec", str(tmp_path / "plain.toml"),
        "-tout", "-Rbuck", str(tmp_path / "plain.func.gii"))  # fmt: skip
    run(reml, "ffs_reml", "-input", str(src), "-spec", str(tmp_path / "con.toml"),
        "-tout", "-Rbuck", str(tmp_path / "ref.func.gii"))  # fmt: skip
    plain = nib.load(str(tmp_path / "plain.func.gii"))
    plain.meta["ClustSim_bi-sided"] = json.dumps({"pthr": [0.01]})
    nib.save(plain, str(tmp_path / "plain.func.gii"))

    run(util_concalc, "ffs_util_concalc", "-stats", str(tmp_path / "plain.func.gii"),
        "-spec", str(tmp_path / "con.toml"))  # fmt: skip
    out = tmp_path / "plain_concalc.func.gii"
    got, meta = load_gifti_data(out)
    ref, _ = load_gifti_data(tmp_path / "ref.func.gii")
    names = [dict(a.meta)["Name"] for a in nib.load(str(out)).darrays]
    ref_names = [dict(a.meta)["Name"] for a in nib.load(str(tmp_path / "ref.func.gii")).darrays]
    # Named as ffs_reml and 3dREMLfit name it, so the two buckets read alike.
    assert names == ref_names
    assert not [n for n in names if "__conj__" in n]
    for con in ("a_vs_b", "aANDb"):
        for lab in ("Coef", "Tstat"):
            np.testing.assert_allclose(
                got[:, names.index(f"{con}#0_{lab}")],
                ref[:, ref_names.index(f"{con}#0_{lab}")],
                rtol=1e-3,
                atol=1e-3,
            )
    assert meta["mesh_fingerprint"] == "V_test" and "ClustSim_bi-sided" in meta
    t_arr = nib.load(str(out)).darrays[names.index("a_vs_b#0_Tstat")]
    assert t_arr.intent == 3 and dict(t_arr.meta)["StatCode"] == "3"
    ref_t = nib.load(str(tmp_path / "ref.func.gii")).darrays[ref_names.index("aANDb#0_Tstat")]
    conj_t = nib.load(str(out)).darrays[names.index("aANDb#0_Tstat")]
    assert dict(conj_t.meta)["StatParams"] == dict(ref_t.meta)["StatParams"]


def test_conjoin_by_label_signed_minimum():
    # The min-statistic rule: signed minimum of the component t's, and
    # separately of the component coefs (the two can come from different
    # components). A negated component flips both.
    from fastfuncstuff.glm.conjunction import ConjunctionPlan, conjoin_by_label

    plan = ConjunctionPlan(n_user=2, conjunctions=(("AandB", ((0, 1.0), (1, -1.0))),))
    labels = ["A", "B"]
    coef = {"A": np.array([2.0, 1.0]), "B": np.array([-5.0, -0.5])}
    tstat = {"A": np.array([4.0, 1.0]), "B": np.array([-3.0, -9.0])}
    ((label, c, t),) = conjoin_by_label(plan, labels, coef, tstat)
    assert label == "AandB"
    # voxel 0: min(2, 5) = 2 ; min(4, 3) = 3   → coef and t from different components
    # voxel 1: min(1, 0.5) = 0.5 ; min(1, 9) = 1
    assert np.allclose(c, [2.0, 0.5])
    assert np.allclose(t, [3.0, 1.0])

    # A component that never computed → the conjunction is skipped, never
    # treated as if the missing component passed.
    assert conjoin_by_label(plan, labels, {"A": coef["A"]}, tstat) == []


def test_concalc_recomputes_a_conjunction_like_reml(tmp_path, monkeypatch):
    """A [[conjunctions]] table is recomputed, not ignored: concalc's
    minimum-statistic bricks match the ones ffs_reml writes for the same spec,
    and the internal component GLTs never reach the bucket."""
    import sys

    from fastfuncstuff.cli import reml, util_concalc
    from fastfuncstuff.design.spec import (
        ConjunctionSpec,
        ContrastSpec,
        build_stub_spec,
        write_spec,
    )

    t_n, tr = 80, 2.0
    rng = np.random.default_rng(5)
    t = np.arange(t_n) * tr
    with open(tmp_path / "ev.tsv", "w") as f:
        f.write("onset\tduration\ttrial_type\n")
        for i, o in enumerate(np.arange(0, t_n * tr - 20, 20)):
            f.write(f"{o}\t10\t{'a' if i % 2 else 'b'}\n")
    a_on = (((t // 20) % 2 == 1) & (t % 20 < 10)).astype(float)
    hrf = np.exp(-((np.arange(0, 20, tr) - 6) ** 2) / 8)
    sig = np.convolve(a_on, hrf)[:t_n]
    amp = np.linspace(0, 3, 64).reshape(4, 4, 4)
    data = 100 + amp[..., None] * sig + rng.normal(0, 1, (4, 4, 4, t_n))
    src = tmp_path / "s.nii"
    img = nib.Nifti1Image(data.astype(np.float32), np.eye(4))
    img.header.set_zooms((1, 1, 1, tr))
    nib.save(img, src)

    spec, _ = build_stub_spec([src], [tmp_path / "ev.tsv"], tr=tr)
    write_spec(spec, tmp_path / "plain.toml")
    spec.contrasts = [ContrastSpec(label="a_vs_b", sym="SYM: +1*a -1*b")]
    # One component is a spec contrast, one a bare condition — the two routes
    # through plan_conjunctions (existing GLT vs internal one-row GLT).
    spec.conjunctions = [ConjunctionSpec(label="aANDb", components=["a_vs_b", "a"])]
    write_spec(spec, tmp_path / "con.toml")

    def run(mod, prog, *argv):
        monkeypatch.setattr(sys, "argv", [prog, *argv, "-device", "cpu", "-verb", "0"])
        assert not mod.main()

    run(reml, "ffs_reml", "-input", str(src), "-spec", str(tmp_path / "plain.toml"),
        "-tout", "-Rbuck", str(tmp_path / "plain.nii.gz"))  # fmt: skip
    run(reml, "ffs_reml", "-input", str(src), "-spec", str(tmp_path / "con.toml"),
        "-tout", "-Rbuck", str(tmp_path / "ref.nii.gz"))  # fmt: skip
    run(util_concalc, "ffs_util_concalc", "-stats", str(tmp_path / "plain.nii.gz"),
        "-spec", str(tmp_path / "con.toml"))  # fmt: skip

    from fastfuncstuff.cli.util_concalc import _read_brick_labels

    out = nib.load(str(tmp_path / "plain_concalc.nii.gz"))
    ref = nib.load(str(tmp_path / "ref.nii.gz"))
    names = _read_brick_labels(out)
    ref_names = _read_brick_labels(ref)
    assert "aANDb#0_Tstat" in names
    assert not [n for n in names if "__conj__" in n]
    got_a, ref_a = np.asarray(out.dataobj), np.asarray(ref.dataobj)
    for lab in ("Coef", "Tstat"):
        np.testing.assert_allclose(
            got_a[..., names.index(f"aANDb#0_{lab}")],
            ref_a[..., ref_names.index(f"aANDb#0_{lab}")],
            rtol=1e-3,
            atol=1e-3,
        )


def test_full_rank_rows_keeps_the_row_space():
    from fastfuncstuff.cli.util_concalc import full_rank_rows

    C = np.array([[1, -1, 0, 0], [0, 1, -1, 0], [1, 0, -1, 0]], float)  # row3 = row1 + row2
    R, k = full_rank_rows(C)
    assert k == 2 and R.shape == (2, 4)
    # same row space: each matrix's rows are combinations of the other's
    assert np.linalg.matrix_rank(np.vstack([R, C])) == 2
    assert full_rank_rows(np.zeros((2, 4)))[1] == 0


def test_concalc_dependent_f_rows_and_fout_stat_codes(tmp_path, monkeypatch):
    """A GLT with linearly dependent rows (A-B, B-C, A-C) used to give a singular
    C M C'; it must equal the F of its two independent rows, on (2, dof). And with
    -fout the t brick keeps its Ttest code while the F after it gets Ftest(1, dof)
    (tagging "the last brick" after appending the F swapped them)."""
    import sys

    from fastfuncstuff.cli import reml, util_concalc
    from fastfuncstuff.design.spec import ContrastSpec, build_stub_spec, write_spec
    from fastfuncstuff.io.headers import read_brick_labels, read_brick_stataux

    shape, t_n, tr = (4, 4, 3), 120, 2.0
    rng = np.random.default_rng(5)
    with open(tmp_path / "ev.tsv", "w") as f:
        f.write("onset\tduration\ttrial_type\n")
        for i, o in enumerate(np.arange(4, t_n * tr - 20, 12)):
            f.write(f"{o}\t4\t{'abc'[i % 3]}\n")
    data = 100 + rng.normal(0, 1, (*shape, t_n))
    img = nib.Nifti1Image(data.astype(np.float32), np.eye(4))
    img.header.set_xyzt_units("mm", "sec")
    img.header["pixdim"][4] = tr
    vol = tmp_path / "vol.nii"
    img.to_filename(str(vol))
    spec, _ = build_stub_spec([vol], [tmp_path / "ev.tsv"], tr=tr)
    write_spec(spec, tmp_path / "plain.toml")
    spec.contrasts = [
        ContrastSpec(label="a_vs_b", sym="SYM: +1*a -1*b"),
        ContrastSpec(label="dep", sym=["SYM: +1*a -1*b", "SYM: +1*b -1*c", "SYM: +1*a -1*c"]),
        ContrastSpec(label="ind", sym=["SYM: +1*a -1*b", "SYM: +1*b -1*c"]),
    ]
    write_spec(spec, tmp_path / "con.toml")

    def run(mod, prog, *argv):
        monkeypatch.setattr(sys, "argv", [prog, *argv, "-device", "cpu", "-verb", "0"])
        assert not mod.main()

    run(reml, "ffs_reml", "-input", str(vol), "-spec", str(tmp_path / "plain.toml"),
        "-Rbuck", str(tmp_path / "plain.nii"), "-Rvar", str(tmp_path / "plain_Rvar.nii"))  # fmt: skip
    run(util_concalc, "ffs_util_concalc", "-stats", str(tmp_path / "plain.nii"),
        "-rvar", str(tmp_path / "plain_Rvar.nii"), "-spec", str(tmp_path / "con.toml"),
        "-fout", "-out", str(tmp_path / "out.nii"))  # fmt: skip
    out = nib.load(str(tmp_path / "out.nii"))
    labels = read_brick_labels(out)
    stat = read_brick_stataux(out)
    v = np.asarray(out.dataobj, np.float64)
    dep, ind = labels.index("dep_Fstat"), labels.index("ind_Fstat")
    np.testing.assert_allclose(v[..., dep], v[..., ind], rtol=1e-4, atol=1e-5)
    assert v[..., dep].max() > 0
    dof = stat[ind][1][1]
    assert stat[dep] == stat[ind] == (4, (2.0, dof))
    t_i, f_i = labels.index("a_vs_b#0_Tstat"), labels.index("a_vs_b_Fstat")
    assert stat[t_i] == (3, (dof,)) and stat[f_i] == (4, (1.0, dof))
    np.testing.assert_allclose(v[..., f_i], v[..., t_i] ** 2, rtol=1e-5)
