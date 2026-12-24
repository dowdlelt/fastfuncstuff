"""Reference store: a reference command runs once per (version, command, input bytes)."""

from __future__ import annotations

import os
import stat
import sys

import pytest

from fastfuncstuff.benchmark import refstore
from fastfuncstuff.benchmark.checks.base import timed

TOOL = """import os, sys, pathlib
src, dst = map(pathlib.Path, sys.argv[1:3])
counter = pathlib.Path(os.environ["REFSTORE_TEST_COUNTER"])
dst.write_text(src.read_text().upper())
counter.write_text(str(int(counter.read_text() or 0) + 1) if counter.exists() else "1")
"""


@pytest.fixture
def unit(tmp_path, monkeypatch):
    monkeypatch.delenv(refstore.ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    work = tmp_path / "bench" / "units" / "moco" / "dsX" / "unit000001"
    (work / "ref").mkdir(parents=True)
    tool = tmp_path / "tool.py"
    tool.write_text(TOOL)
    src = tmp_path / "in.txt"
    src.write_text("abc")
    counter = tmp_path / "runs"  # counts real fits; passed by env so it stays out of the key
    monkeypatch.setenv("REFSTORE_TEST_COUNTER", str(counter))
    return work, tool, src, counter


def _run(work, tool, src, counter, threads=4, prov=None):
    out = work / "ref" / "out.txt"
    cmd = [sys.executable, str(tool), str(src), str(out)]
    return refstore.timed_ref(
        cmd, [out], work, work / "commands.log", version="v1", threads=threads, provenance=prov
    ), out


def _runs(counter):
    return int(counter.read_text()) if counter.exists() else 0


def test_second_call_is_served_from_the_store(unit):
    work, tool, src, counter = unit
    prov: dict = {}
    t1, out = _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "miss" and _runs(counter) == 1
    out.unlink()
    prov = {}
    t2, out = _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "hit" and _runs(counter) == 1
    assert out.read_text() == "ABC" and t2 == pytest.approx(t1)
    root = work.parents[3] / "refstore"
    stored = next(root.rglob("out0_out.txt"))
    assert not stored.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_a_big_output_that_refits_in_seconds_is_not_kept(unit, monkeypatch):
    """The store filled 1.5 TB with 0.7 GB moco series that refit in seconds (12-05).
    A fit too cheap for its size is refit on the next run; a costly one is kept."""
    work, tool, src, counter = unit
    monkeypatch.setattr(refstore, "SMALL_BYTES", 1)  # "abc" -> "ABC" counts as big
    monkeypatch.setattr(refstore, "SECONDS_PER_GB", 1e15)  # and no fit is slow enough
    prov: dict = {}
    _, out = _run(work, tool, src, counter, prov=prov)
    assert prov["store"].startswith("miss, not kept")
    out.unlink()  # a rerun on a fresh unit
    _run(work, tool, src, counter, prov=prov)
    assert _runs(counter) == 2
    monkeypatch.setattr(refstore, "SECONDS_PER_GB", 0.0)  # now worth keeping
    out.unlink()
    prov = {}
    _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "miss"
    out.unlink()
    _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "hit" and _runs(counter) == 3


def test_an_entry_whose_files_were_deleted_is_refilled(unit):
    work, tool, src, counter = unit
    _, out = _run(work, tool, src, counter)
    root = work.parents[3] / "refstore"
    next(root.rglob("out0_out.txt")).unlink()  # cleaned up by hand; meta.json stays
    out.unlink()
    _run(work, tool, src, counter)
    out.unlink()
    prov: dict = {}
    _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "hit" and _runs(counter) == 2


def test_an_entry_gzipped_by_hand_is_unpacked_not_refit(unit):
    """An 80 GB store of plain .nii can be gzipped in place without paying for the fits again."""
    import gzip

    work, tool, src, counter = unit
    out = work / "ref" / "out.nii"
    cmd = [sys.executable, str(tool), str(src), str(out)]

    def run():
        prov: dict = {}
        refstore.timed_ref(
            cmd, [out], work, work / "commands.log", version="v1", threads=4, provenance=prov
        )
        return prov["store"]

    assert run() == "miss"
    stored = next((work.parents[3] / "refstore").rglob("out0_out.nii"))
    gz = stored.with_name("out0_out.nii.gz")
    gz.write_bytes(b"half written")  # pigz still at work: the plain file is used
    assert run() == "hit" and out.read_text() == "ABC"
    gz.write_bytes(gzip.compress(stored.read_bytes()))
    stored.unlink()
    assert run() == "hit" and _runs(counter) == 1
    assert out.read_text() == "ABC"  # over the previous restore, a link into the store
    assert [p.name for p in out.parent.iterdir()] == ["out.nii"]


def test_compact_gzips_what_no_unit_links_and_the_entry_still_hits(unit):
    work, tool, src, counter = unit
    out = work / "ref" / "out.nii"
    cmd = [sys.executable, str(tool), str(src), str(out)]
    log = work / "commands.log"
    store = work.parents[3] / "refstore"
    refstore.timed_ref(cmd, [out], work, log, version="v1", threads=4)
    stored = next(store.rglob("out0_out.nii"))

    refstore.compact(store)
    assert stored.is_file()  # the unit's copy is the same inode: gzipping would add bytes

    out.unlink()  # pruned
    gz = stored.with_name("out0_out.nii.gz")
    gz.write_bytes(b"cut short")  # an interrupted pass
    gz.chmod(0o444)
    refstore.compact(store)
    assert not stored.exists() and gz.is_file()
    refstore.timed_ref(cmd, [out], work, log, version="v1", threads=4)
    assert out.read_text() == "ABC" and _runs(counter) == 1


def test_another_unit_with_the_same_input_reuses_the_fit(unit):
    work, tool, src, counter = unit
    _run(work, tool, src, counter)
    other = work.parent / "unit000002"
    (other / "ref").mkdir(parents=True)
    _, out = _run(other, tool, src, counter)
    assert _runs(counter) == 1 and out.read_text() == "ABC"


def test_changed_input_bytes_refit(unit):
    work, tool, src, counter = unit
    _run(work, tool, src, counter)
    src.write_text("xyz")
    _, out = _run(work, tool, src, counter)
    assert _runs(counter) == 2 and out.read_text() == "XYZ"


def test_other_machine_class_gets_no_reference_time(unit):
    work, tool, src, counter = unit
    _run(work, tool, src, counter, threads=4)
    t, _ = _run(work, tool, src, counter, threads=16)
    assert t is None and _runs(counter) == 1


def test_an_earlier_logged_run_is_adopted_without_refitting(unit):
    work, tool, src, counter = unit
    out = work / "ref" / "out.txt"
    cmd = [sys.executable, str(tool), str(src), str(out)]
    t_old = timed(cmd, work, work / "commands.log")  # a pre-store run of the unit
    prov: dict = {}
    t, _ = _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "adopted" and _runs(counter) == 1
    assert t == pytest.approx(t_old, abs=1e-3)


def test_input_newer_than_outputs_is_not_adopted(unit):
    work, tool, src, counter = unit
    out = work / "ref" / "out.txt"
    timed([sys.executable, str(tool), str(src), str(out)], work, work / "commands.log")
    later = out.stat().st_mtime + 10
    os.utime(src, (later, later))
    prov: dict = {}
    _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "miss" and _runs(counter) == 2


def test_store_off_always_fits(unit, monkeypatch):
    work, tool, src, counter = unit
    monkeypatch.setenv(refstore.ENV, "off")
    _run(work, tool, src, counter)
    _run(work, tool, src, counter)
    assert _runs(counter) == 2


def test_key_ignores_where_the_unit_lives_but_not_the_version(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    f = tmp_path / "in.nii"
    f.write_bytes(b"\0" * 10)
    keys = []
    for name, ver in (("a", "v1"), ("b", "v1"), ("c", "v2")):
        w = tmp_path / name
        w.mkdir()
        keys.append(
            refstore.ref_key(
                ["3dTshift", "-prefix", str(w / "o.nii"), "-tpattern", f"@{f}", f"{f}[2..$]"],
                [w / "o.nii"],
                w,
                ver,
            )
        )
    assert keys[0][0] == keys[1][0] != keys[2][0]
    assert keys[0][1][2] == "<out0>" and keys[0][1][4].startswith("@<in:")
    assert keys[0][1][5].endswith("[2..$]")


def test_motion_locked_variance_ranks_a_series_with_motion_left_in_it(tmp_path):
    import nibabel as nib
    import numpy as np

    from fastfuncstuff.benchmark.validation import motion_locked_variance

    rng = np.random.default_rng(0)
    n_t = 120
    motion = np.cumsum(rng.standard_normal((n_t, 6)), 0) * 0.05
    regs = np.c_[motion, np.r_[np.zeros((1, 6)), np.diff(motion, axis=0)]]
    shape = (12, 12, 10)
    from scipy.ndimage import gaussian_filter

    clean = 100 + gaussian_filter(rng.standard_normal((*shape, n_t)), (1, 1, 1, 0))
    dirty = clean + 3.0 * motion[:, 0]  # every voxel keeps a motion-locked component
    paths = {}
    for name, x in (("clean", clean), ("dirty", dirty)):
        paths[name] = tmp_path / f"{name}.nii"
        nib.save(nib.Nifti1Image(x.astype(np.float32), np.eye(4)), paths[name])
    mask = np.zeros(shape, bool)
    mask[2:-2, 2:-2, 2:-2] = True
    out = motion_locked_variance(paths, regs, 2.0, mask)
    assert out["motion_r2_dirty"] > 3 * out["motion_r2_clean"]
    assert set(out) == {"motion_r2_clean", "motion_r2_dirty", "fwhm_clean", "fwhm_dirty"}


def test_arm_tool_is_found_by_env_var_before_path(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.arms import NIIMATH, available

    exe = tmp_path / "niimath"
    exe.write_text('#!/bin/sh\necho "Chris Rorden\'s niimath version v1.2.3 test"\n')
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", "/nonexistent")
    monkeypatch.delenv(NIIMATH.env_var, raising=False)
    assert available(NIIMATH) == []
    monkeypatch.setenv(NIIMATH.env_var, str(exe))
    assert available(NIIMATH) == [NIIMATH]
    assert NIIMATH.version() == "v1.2.3"


def test_nifti_inputs_are_keyed_by_content_not_file_bytes(tmp_path, monkeypatch):
    import gzip
    import time

    import nibabel as nib
    import numpy as np

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    x = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    a, b = tmp_path / "a.nii.gz", tmp_path / "b.nii.gz"
    nib.save(nib.Nifti1Image(x, np.eye(4)), a)
    time.sleep(1.1)  # the gzip header's mtime differs
    img = nib.Nifti1Image(x, np.eye(4))
    img.header.extensions.append(nib.nifti1.Nifti1Extension(6, b"history: today"))
    nib.save(img, b)
    assert gzip.open(a).read() != gzip.open(b).read() or a.read_bytes() != b.read_bytes()
    assert refstore.file_sha256(a) == refstore.file_sha256(b)
    c = tmp_path / "c.nii.gz"
    nib.save(nib.Nifti1Image(x + 1, np.eye(4)), c)
    d = tmp_path / "d.nii.gz"
    nib.save(nib.Nifti1Image(x, np.diag([2.0, 1, 1, 1])), d)
    assert len({refstore.file_sha256(p) for p in (a, c, d)}) == 3


def test_niimath_matrix_goes_through_afnis_cardinal_frame(tmp_path):
    import json

    import numpy as np
    from scipy.spatial.transform import Rotation

    from fastfuncstuff.benchmark.checks.allineate import niimath_json_to_aff12

    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("x", 3, degrees=True).as_matrix()
    m[:3, 3] = [1.0, -2.0, 4.0]
    f = tmp_path / "al.json"
    f.write_text(json.dumps({"fixed_to_moving": m.tolist()}))
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    card = np.diag([2.0, 2.0, 3.0, 1.0])
    np.testing.assert_allclose(
        niimath_json_to_aff12(f, np.eye(4), card), flip @ m @ flip, atol=1e-12
    )
    # an oblique EPI header (ds000030 sub-50056 was 37 degrees): AFNI's frame drops the tilt
    obl = card.copy()
    obl[:3, :3] = Rotation.from_euler("x", 37, degrees=True).as_matrix() @ card[:3, :3]
    got = niimath_json_to_aff12(f, np.eye(4), obl)
    assert np.abs(got[:3, :3] - (flip @ m @ flip)[:3, :3]).max() > 0.3


def test_harvest_files_an_old_run_so_a_new_unit_reuses_it(tmp_path, monkeypatch):
    """A unit run before the store existed is harvested from its commands.log; a later unit
    with the same input then gets the fit without running the tool."""
    monkeypatch.delenv(refstore.ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    counter = tmp_path / "runs"
    monkeypatch.setenv("REFSTORE_TEST_COUNTER", str(counter))
    tool = tmp_path / "bin" / "3dTshift"  # outputs_of knows 3dTshift by name: -prefix
    tool.parent.mkdir()
    tool.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, pathlib\n"
        "a = sys.argv[1:]\n"
        "dst = pathlib.Path(a[a.index('-prefix') + 1])\n"
        "dst.write_text(pathlib.Path(a[-1]).read_text()[::-1])\n"
        "c = pathlib.Path(os.environ['REFSTORE_TEST_COUNTER'])\n"
        "c.write_text(str(int(c.read_text()) + 1) if c.exists() else '1')\n"
    )
    tool.chmod(0o755)
    monkeypatch.setattr(refstore, "version_of", lambda cmd: "v-test")
    src = tmp_path / "in.txt"
    src.write_text("abc")
    root = tmp_path / "bench"
    old = root / "units" / "slicetime" / "ds" / "unit000001"
    old.mkdir(parents=True)
    cmd = [str(tool), "-overwrite", "-prefix", str(old / "ref.txt"), str(src)]
    timed(cmd, old, old / "commands.log")  # the pre-store run
    store = root / "refstore"
    assert refstore.harvest([root / "units"], store, threads=4) == {
        "stored": 1,
        "present": 0,
        "skipped": 0,
    }
    assert refstore.harvest([root / "units"], store, threads=4)["present"] == 1
    new = root / "units" / "slicetime" / "ds" / "unit000002"
    new.mkdir()
    out = new / "ref.txt"
    cmd2 = [str(tool), "-overwrite", "-prefix", str(out), str(src)]
    prov: dict = {}
    t = refstore.timed_ref(
        cmd2, refstore.outputs_of(cmd2), new, new / "commands.log",
        version="v-test", threads=4, provenance=prov,
    )  # fmt: skip
    assert prov["store"] == "hit" and int(counter.read_text()) == 1
    assert out.read_text() == "cba" and t is not None


def test_harvest_skips_a_run_whose_input_was_pruned(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(refstore, "version_of", lambda cmd: "v-test")
    work = tmp_path / "units" / "slicetime" / "ds" / "unit000001"
    work.mkdir(parents=True)
    (work / "ref.txt").write_text("x")
    (work / "commands.log").write_text(
        f"$ 3dTshift -prefix {work / 'ref.txt'} /gone/cache/in.nii.gz\n# wall 2.0 s\n"
    )
    got = refstore.harvest([tmp_path / "units"], tmp_path / "store", threads=1)
    assert got == {"stored": 0, "present": 0, "skipped": 1}


def test_header_aff12_puts_each_base_voxel_where_the_headers_do():
    """The headers' pose as an aff12, read the AFNI way (cardinal frames, RAI): a base voxel
    must land on the source voxel the two headers' world coordinates give, oblique included
    (ds006947's EPI is tilted 11.9 deg)."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from fastfuncstuff.benchmark.checks.allineate import header_aff12
    from fastfuncstuff.processing.nwarpforge import compute_cardinal_affine

    base = np.diag([0.9, 0.9, 0.9, 1.0])
    base[:3, 3] = [-90.0, -110.0, -80.0]
    src = np.diag([2.0, 2.0, 2.0, 1.0])
    src[:3, :3] = Rotation.from_euler("xz", [11.9, -4.0], degrees=True).as_matrix() @ src[:3, :3]
    src[:3, 3] = [-95.0, -80.0, -20.0]
    m = header_aff12(base, src)
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    cb, cs = compute_cardinal_affine(base), compute_cardinal_affine(src)
    p = np.array([[10, 20, 30, 1], [100, 120, 90, 1], [5, 200, 150, 1]], dtype=float).T
    afni = np.linalg.inv(cs) @ flip @ m @ flip @ cb @ p
    world = np.linalg.inv(src) @ base @ p
    np.testing.assert_allclose(afni, world, atol=1e-9)


def test_edge_alignment_is_sign_free_and_prefers_the_right_pose():
    """A contrast-inverted, slab-cropped copy of the T1 (what a T1-weighted or contrast-free
    EPI looks like to an intensity judge) scores highest where it belongs."""
    import numpy as np
    from scipy import ndimage

    from fastfuncstuff.benchmark.checks.allineate import edge_alignment

    rng = np.random.default_rng(0)
    t1 = ndimage.gaussian_filter(rng.standard_normal((64, 64, 64)), 3.0)
    t1 = (t1 > 0).astype(np.float32) + 0.5 * (t1 > 0.05)  # sharp tissue edges
    brain = np.zeros(t1.shape, bool)
    brain[8:56, 8:56, 8:56] = True
    epi = np.zeros_like(t1)
    epi[:, :, 24:44] = 2.0 - t1[:, :, 24:44]  # inverted contrast, a 20-voxel slab
    vox = (1.6, 1.6, 1.6)
    right = edge_alignment(epi, t1, brain, vox)
    off = edge_alignment(np.roll(epi, 5, axis=1), t1, brain, vox)
    assert right > 0.8
    assert off < right - 0.3


def test_a_time_measured_with_gzip_on_the_clock_is_not_reused(unit):
    """Stored before compression left the clock: the outputs still serve, the time does not."""
    work, _, src, _ = unit
    out = work / "ref" / "mean.nii.gz"
    out.write_bytes(b"x")
    cmd = ["3dTstat", "-prefix", str(out), str(src)]
    key, norm = refstore.ref_key(cmd, [out], work, "v1", work, None)
    old = {"timings": {refstore.machine_class(4): 5.0}, "cmd": norm, "version": "v1"}
    assert refstore.put(work.parents[3] / "refstore", key, [out], old)
    out.unlink()
    t = refstore.timed_ref(cmd, [out], work, work / "commands.log", version="v1", threads=4)
    assert t is None and out.read_bytes() == b"x"  # served from the store, never run


def _by_value_run(work, tool, src, refit=False, keep_all=False):
    """A fake reference writing a big output (the 'series') and a small one (the params)."""
    series, params, mean = (
        work / "ref" / "moco.txt",
        work / "ref" / "params.txt",
        work / "ref" / "mean.txt",
    )
    cmd = [sys.executable, str(tool), str(src), str(series)]

    def make_params_and_mean():
        mean.write_text("mean of " + series.read_text())

    def run():
        t = refstore.timed_ref(
            cmd + [str(params)], [series, params], work, work / "commands.log", version="v1",
            threads=4, keep=None if keep_all else [params],
            derive=None if keep_all else ([mean], make_params_and_mean), refit=refit,
        )  # fmt: skip
        return t

    return run, series, params, mean


TOOL2 = TOOL + "pathlib.Path(sys.argv[3]).write_text('p')\n"


def test_by_value_reference_stores_params_and_derived_files_not_the_series(unit):
    work, tool, src, counter = unit
    tool.write_text(TOOL2)
    run, series, params, mean = _by_value_run(work, tool, src)
    run()
    assert _runs(counter) == 1 and mean.read_text() == "mean of ABC"
    root = work.parents[3] / "refstore"
    assert not list(root.rglob("*moco.txt")) and len(list(root.rglob("*mean.txt"))) == 1
    key = next(root.rglob("meta.json")).parent.name
    refstore.put_values(root, key, "realdata|s1", {"motion_r2_volreg": 0.1})
    for p in (series, params, mean):
        p.unlink()
    run()  # a hit: params and mean come back, the series does not
    assert _runs(counter) == 1 and params.exists() and mean.exists() and not series.exists()
    assert refstore.get_values(root, key, "realdata|s1") == {"motion_r2_volreg": 0.1}
    run_refit, *_ = _by_value_run(work, tool, src, refit=True)
    run_refit()  # scores for a new scorer: fit again, keep what was stored
    assert _runs(counter) == 2 and series.exists()
    assert refstore.get_values(root, key, "realdata|s1") == {"motion_r2_volreg": 0.1}


def test_derived_files_are_made_with_the_store_off(unit, monkeypatch):
    # Endless runs turn the store off; moco scores from the derived mean, so all failed.
    work, tool, src, counter = unit
    tool.write_text(TOOL2)
    monkeypatch.setenv(refstore.ENV, "off")
    run, series, params, mean = _by_value_run(work, tool, src)
    assert run() is not None
    assert series.exists() and params.exists() and mean.read_text() == "mean of ABC"


def test_an_old_full_entry_is_slimmed_on_its_first_by_value_hit(unit, monkeypatch):
    work, tool, src, counter = unit
    tool.write_text(TOOL2)
    monkeypatch.setattr(refstore, "worth_storing", lambda *a: True)  # stored like pre-12-05
    run_full, series, params, mean = _by_value_run(work, tool, src, keep_all=True)
    run_full()
    root = work.parents[3] / "refstore"
    assert list(root.rglob("*moco.txt"))
    series.unlink()
    run, *_ = _by_value_run(work, tool, src)
    run()
    assert _runs(counter) == 1 and series.exists() and mean.read_text() == "mean of ABC"
    assert not list(root.rglob("*moco.txt")) and list(root.rglob("*mean.txt"))


def test_a_calibration_unit_refits_a_stored_reference(unit, monkeypatch):
    work, tool, src, counter = unit
    _run(work, tool, src, counter)
    monkeypatch.setenv("FFS_BENCH_REFIT", "1")
    t, _ = _run(work, tool, src, counter)
    assert _runs(counter) == 2 and t is not None


def test_host_sets_share_the_machines_store_and_cache(tmp_path, monkeypatch):
    # A host set run on its own machine must find the references that machine's other
    # sets stored (Chronos refit coco GLMsingle for 4.5 h when each set had its own).
    monkeypatch.delenv(refstore.ENV, raising=False)
    base = tmp_path / "bench"
    hs = base / "hostsets" / "night1"
    work = hs / "units" / "glmsingle" / "dsX" / "unit000001"
    work.mkdir(parents=True)
    assert refstore.store_root(work) == (base / "refstore").resolve()
    assert (
        refstore.store_root(base / "units" / "moco" / "dsX" / "u1") == (base / "refstore").resolve()
    )
    assert refstore.cache_dir(hs) == base / "cache"
    (hs / "cache").mkdir()  # a set that already downloaded into its own cache keeps it
    assert refstore.cache_dir(hs) == hs / "cache"
    assert refstore.cache_dir(base) == base / "cache"
