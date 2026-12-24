"""benchmark.worklist + check planning: units, claims, records, pruning that spares originals."""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np

from fastfuncstuff.benchmark import census as C
from fastfuncstuff.benchmark.checks import CHECKS
from fastfuncstuff.benchmark.fetch import fetch
from fastfuncstuff.benchmark.worklist import Worklist


def test_add_is_idempotent_and_claims_in_order(tmp_path):
    wl = Worklist(tmp_path / "w.sqlite")
    units = [({"sub": "01", "run": "1"}, ["a.nii.gz"]), ({"sub": "02", "run": "1"}, ["b.nii.gz"])]
    assert wl.add_units("moco", "dsX", units) == 2
    assert wl.add_units("moco", "dsX", units + [({"sub": "03"}, ["c"])]) == 1  # "more subjects"
    u1 = wl.claim_next()
    u2 = wl.claim_next()
    assert json.loads(u1["unit_key"])["sub"] == "01" and u1["status"] == "running"
    assert json.loads(u2["unit_key"])["sub"] == "02"
    wl.record_metrics(u1["id"], "reference", {"r": 0.99})
    wl.record_timing(u1["id"], "ref", "cpu", 10.0, 8)
    wl.record_timing(u1["id"], "ffs", "cuda", 1.0)
    wl.finish(u1["id"])
    wl.finish(u2["id"], "failed", "boom")
    (row,) = wl.results("moco")
    assert row["reference.r"] == 0.99 and row["seconds.ref.cpu"] == 10.0
    assert wl.reset("failed") == 1
    assert {(r["status"], r["n"]) for r in wl.status()} == {("done", 1), ("pending", 2)}


def test_claims_round_robin_over_check_and_dataset(tmp_path):
    """A night cut off early must have touched every (check, dataset), not finished one."""
    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsA", [({"sub": f"{i}"}, []) for i in range(3)])
    wl.add_units("moco", "dsB", [({"sub": f"{i}"}, []) for i in range(2)])
    wl.add_units("blipflip", "dsA", [({"sub": "0"}, [])])
    order = [(u["check_name"], u["dataset"]) for u in iter(wl.claim_next, None)]
    assert order[:3] == [("moco", "dsA"), ("blipflip", "dsA"), ("moco", "dsB")]
    assert len(order) == 6
    wl.add_units("newcheck", "dsA", [({"sub": "0"}, [])])
    assert wl.claim_next(known_checks=["moco"]) is None  # unknown check stays pending
    assert wl.claim_next(known_checks=["moco", "newcheck"])["check_name"] == "newcheck"


def test_claims_can_be_limited_to_datasets(tmp_path):
    """A host that alone has some datasets (Chronos: the local-only ones) runs just those,
    leaving units other hosts take or have taken."""
    wl = Worklist(tmp_path / "w.sqlite")
    for ds in ("pub", "localA", "localB"):
        wl.add_units("fwhm", ds, [({"sub": f"{i}"}, []) for i in range(2)])
    got = [u["dataset"] for u in iter(lambda: wl.claim_next(datasets=["localA", "localB"]), None)]
    assert sorted(got) == ["localA", "localA", "localB", "localB"]
    assert wl.claim_next()["dataset"] == "pub"


def test_new_check_first_unit_jumps_the_queue(tmp_path):
    wl = Worklist(tmp_path / "w.sqlite")
    for ds in ("dsA", "dsB", "dsC"):
        wl.add_units("moco", ds, [({"sub": f"{i}"}, []) for i in range(2)])
    wl.add_units("reml", "dsC", [({"sub": f"{i}"}, []) for i in range(2)])
    first, second = wl.claim_next(), wl.claim_next()
    assert first["check_name"] == "moco" and second["check_name"] == "reml"  # smoke unit
    rest = [(u["check_name"], u["dataset"]) for u in iter(wl.claim_next, None)]
    assert rest[:2] == [("moco", "dsB"), ("moco", "dsC")]  # then round-robin resumes


def test_prune_removes_regenerable_only_and_keeps_rows(tmp_path):
    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsX", [({"sub": "01"}, [])])
    u = wl.claim_next()
    big, small = tmp_path / "big.nii", tmp_path / "small.1D"
    big.write_bytes(b"x" * 1000)
    small.write_text("1 2 3")
    wl.record_artifact(u["id"], big, "regenerable")
    wl.record_artifact(u["id"], small, "keep")
    assert wl.prune(u["id"]) == 1000
    assert not big.exists() and small.exists()
    rows = wl.db.execute("SELECT path, pruned_at FROM artifacts").fetchall()
    assert len(rows) == 2 and any(r["pruned_at"] for r in rows)


def _bids(root):
    for sub in ("01", "02", "03"):
        f = root / f"sub-{sub}" / "func"
        f.mkdir(parents=True)
        for run in ("1", "2"):
            for echo in ("1", "2"):
                p = f / f"sub-{sub}_task-rest_run-{run}_echo-{echo}_bold.nii.gz"
                nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, 3), np.int16), np.eye(4)), p)
    return root


def test_breadth_plan_spreads_subjects_and_is_stable(tmp_path):
    root = _bids(tmp_path / "ds")
    src = C.LocalSource(root)
    m = C.census(src)
    idx = C.Index(src.list_files())
    check = CHECKS["moco"]()
    two = check.plan(m, idx, 2)
    assert len({k["sub"] for k, _ in two}) == 2  # distinct subjects before repeats
    assert all(inp[0].endswith("echo-1_bold.nii.gz") for _, inp in two)  # first echo only
    four = check.plan(m, idx, 4)
    assert [k for k, _ in four][:2] == [k for k, _ in two]  # growing n keeps earlier picks
    assert len({k["sub"] for k, _ in four}) == 3


def test_local_fetch_never_offers_originals_for_pruning(tmp_path):
    root = _bids(tmp_path / "ds")
    m = C.census(C.LocalSource(root))
    rel = "sub-01/func/sub-01_task-rest_run-1_echo-1_bold.nii.gz"
    paths, downloaded = fetch(m, [rel], tmp_path / "cache")
    assert paths[rel] == root / rel and downloaded == []


def test_a_file_the_downloader_is_on_is_fetched_once(tmp_path, monkeypatch):
    """A unit claimed while its input is still downloading waits for it, not a second copy."""
    import threading

    from fastfuncstuff.benchmark import fetch as F

    started, calls = threading.Event(), []

    def slow_download(url, dest, parts=0):
        calls.append(url)
        started.set()
        threading.Event().wait(0.3)
        open(dest, "wb").write(b"stim")

    monkeypatch.setattr(F, "download", slow_download)
    m = {"dataset_id": "dsX", "source": {"kind": "s3", "uri": "s3://bucket/dsX"}}
    d = F.Downloader(tmp_path / "cache")
    d.want([(1, m, ["stimuli/a.mat"])])
    assert started.wait(10)
    paths, mine = F.fetch(m, ["stimuli/a.mat"], tmp_path / "cache")
    d.close()
    assert len(calls) == 1 and mine == []
    assert open(paths["stimuli/a.mat"], "rb").read() == b"stim"


def test_downloader_keeps_going_past_a_failure_and_other_workers_files(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark import fetch as F

    got = []

    def download(url, dest, parts=0):
        if "bad" in url:
            raise OSError("404")
        got.append(url.rsplit("/", 1)[1])
        open(dest, "wb").write(b"x")

    monkeypatch.setattr(F, "download", download)
    m = {"dataset_id": "dsX", "source": {"kind": "s3", "uri": "s3://bucket/dsX"}}
    cache = tmp_path / "cache"
    (cache / "dsX").mkdir(parents=True)
    (cache / "dsX" / "theirs.nii.gz.part999999-1").write_bytes(b"half")  # another worker's
    d = F.Downloader(cache)
    units = [(1, m, ["bad.nii.gz", "a.nii.gz"]), (2, m, ["theirs.nii.gz"]), (3, m, ["b.nii.gz"])]
    d.want(units)
    assert d.wait_idle(10)
    assert got == ["b.nii.gz"]  # a unit missing one input is not worth its others
    local = {"dataset_id": "dsY", "source": {"kind": "local", "uri": str(tmp_path)}}
    d.want([(4, local, ["c.nii.gz"])])
    assert d.wait_idle(10) and got == ["b.nii.gz"]
    d.close()


def test_reml_events_to_stim_times(tmp_path):
    """Fixed durations -> BLOCK(d,1), varying -> married dmBLOCK, n/a and singletons dropped."""
    from fastfuncstuff.benchmark.checks.reml import _conditions, _stim_args

    ev = tmp_path / "x_events.tsv"
    ev.write_text(
        "onset\tduration\ttrial_type\n"
        "0\t2\tface\n10\t2\tface\n"
        "5\t1\thouse\n15\t3\thouse\n"
        "20\t0\tn/a\n25\t0\tn/a\n"
        "30\t1\tlonely\n"
    )
    conds = _conditions(ev)
    assert set(conds) == {"face", "house", "event"}  # n/a pooled as 'event', singleton dropped
    args = _stim_args(conds, tmp_path)
    assert args[:2] == ["-num_stimts", "3"]
    models = {args[i + 3]: args[i + 6] for i, a in enumerate(args) if a.startswith("-stim_times")}
    by_label = dict(zip(models.values(), models.keys(), strict=True))
    assert by_label["face"] == "BLOCK(2,1)"
    assert by_label["house"] == "dmBLOCK(1)"
    assert by_label["event"] == "GAM"
    assert args[args.index("dmBLOCK(1)") - 3] == "-stim_times_AM1"  # 3dDeconvolve refuses plain
    house_file = next(p for p in tmp_path.glob("c*.1D") if ":" in p.read_text())
    assert house_file.read_text().split() == ["5.000:1.000", "15.000:3.000"]


def test_allineate_affine_distance(tmp_path):
    """A 2 mm shift reads as 2 mm RMS; the aff12 row parses as base->source 3x4."""
    from fastfuncstuff.benchmark.checks.allineate import read_aff12, rms_displacement

    f = tmp_path / "m.aff12.1D"
    f.write_text("# 3dAllineate matrix\n 1 0 0 2  0 1 0 0  0 0 1 0\n")
    m = read_aff12(f)
    assert m[0, 3] == 2 and m[3, 3] == 1
    pts = np.random.default_rng(0).normal(size=(100, 3)) * 50
    assert abs(rms_displacement(m, np.eye(4), pts) - 2.0) < 1e-9
    rot = np.eye(4)
    rot[:2, :2] = [[0, -1], [1, 0]]  # 90 degrees: displacement grows with distance
    assert rms_displacement(rot, np.eye(4), pts) > 50


def test_reml_events_non_bids_columns(tmp_path):
    from fastfuncstuff.benchmark.checks.reml import _conditions

    ev = tmp_path / "y_events.tsv"
    ev.write_text(
        "event_onset\tduration\tstimulus\n1\t20\tcheck\n60\t20\tcheck\n3\t0.4\tletter\n9\t0.4\tletter\n"
    )
    assert {k: len(v) for k, v in _conditions(ev).items()} == {"check": 2, "letter": 2}


def test_timed_cached_reuses_recorded_fit(tmp_path):
    """A rerun with the same command and outputs returns the recorded seconds, no refit."""
    from fastfuncstuff.benchmark.checks.base import timed_cached

    out, stamp, log = tmp_path / "out.txt", tmp_path / "fit.timing.json", tmp_path / "log"
    cmd = ["sh", "-c", f"echo x >> {out}"]
    t1 = timed_cached(cmd, stamp, [out], tmp_path, log)
    t2 = timed_cached(cmd, stamp, [out], tmp_path, log)
    assert t2 == t1 and out.read_text() == "x\n"
    timed_cached([*cmd[:2], cmd[2] + " "], stamp, [out], tmp_path, log)  # new command: refits
    assert out.read_text() == "x\nx\n"


def test_parse_allcost_reads_named_costs():
    from fastfuncstuff.benchmark.checks.allineate import parse_allcost

    text = "++ allcost output: init #0\n   ls   = 0.2856\n   nmi  = 0.946878\n   lpc+ = 1\n   hel  = -0.0854437\n"
    assert parse_allcost(text) == {"ls": 0.2856, "nmi": 0.946878, "hel": -0.0854437}


def test_trailing_noise_count_finds_rf_off_volumes():
    """HiHiFaces-like: ~5280 signal, 3 trailing volumes at ~449 (8%); nothing else dropped."""
    from fastfuncstuff.benchmark.checks.base import trailing_noise_count

    sig = [5280.0 + (i % 7) for i in range(100)]
    assert trailing_noise_count(sig + [449.7, 449.1, 448.8]) == 3
    assert trailing_noise_count(sig) == 0
    assert trailing_noise_count([449.0] + sig) == 0  # leading low volume is not trailing noise


def test_first_steady_volume_skips_a_bright_start():
    """ds004645-like: vol 0 ~40% bright, decaying; steady runs keep base 0."""
    from fastfuncstuff.benchmark.checks.base import first_steady_volume

    sig = [1000.0 + (i % 5) for i in range(200)]
    bright = [1000.0 * (1 + 0.4 * 0.75**i) for i in range(20)] + sig
    k = first_steady_volume(bright)
    assert 0 < k < 20 and bright[k] <= 1050 and bright[k - 1] > 1050
    assert first_steady_volume(sig) == 0
    assert first_steady_volume([1000.0 * (1 + i) for i in range(40)]) == 10  # never steady: capped


def test_unit_curation_and_read_meta_overrides(tmp_path):
    """Curated sidecar values beat the run's sidecar; per-acquisition entries beat the dataset's."""
    import json

    import pytest

    from fastfuncstuff.benchmark.census import apply_curation, unit_curation
    from fastfuncstuff.benchmark.checks.base import Check

    m = {"dataset_id": "X", "acquisitions": [], "curated": {
        "source": "dataset owner", "sidecar": {"RepetitionTime": 1.184},
        "noise_volumes": 3, "noise_volumes_acquisitions": {"task-b_bold": 0}}}  # fmt: skip
    a, b = unit_curation(m, "task-a_bold"), unit_curation(m, "task-b_bold")
    assert a == {"sidecar": {"RepetitionTime": 1.184}, "noise_volumes": 3,
                 "stimulus_model": None, "aperture": None, "sidecar_files": [], "events_columns": {},
                 "source": "dataset owner"}  # fmt: skip
    assert b["noise_volumes"] == 0
    side = tmp_path / "run_bold.json"
    side.write_text(json.dumps({"RepetitionTime": 0.037, "EchoTime": 0.02}))
    chk = Check()
    chk.curation = a
    assert chk.read_meta({"run_bold.json": side}) == {"RepetitionTime": 1.184, "EchoTime": 0.02}
    with pytest.raises(ValueError, match="source"):
        apply_curation({**m, "curated": {"sidecar": {"RepetitionTime": 1.0}}})


def test_events_columns_curated_beat_aliases(tmp_path):
    """MassedEvents writes event_onset/stimulus; the aliases find them, a curated mapping
    can pick another column, and trial_type None models every row as one condition."""
    import pytest

    from fastfuncstuff.benchmark.checks.reml import _conditions

    ev = tmp_path / "run_events.tsv"
    ev.write_text("event_onset\tduration\tstimulus\tblock\n"
                  "10\t20\tcheckerboard\tA\n40\t0.4\tletter\tA\n"
                  "70\t20\tcheckerboard\tB\n90\t0.4\tletter\tB\n")  # fmt: skip
    assert sorted(_conditions(ev)) == ["checkerboard", "letter"]
    assert _conditions(ev)["checkerboard"] == [(10.0, 20.0), (70.0, 20.0)]
    assert sorted(_conditions(ev, {"trial_type": "block"})) == ["A", "B"]
    assert list(_conditions(ev, {"trial_type": None})) == ["event"]
    assert _conditions(ev, {"duration": None})["letter"] == [(40.0, 0.0), (90.0, 0.0)]
    with pytest.raises(ValueError, match="not in the header"):
        _conditions(ev, {"trial_type": "trial_type"})


def test_unit_exclusion_matches_key_and_check():
    from fastfuncstuff.benchmark.census import unit_curation, unit_exclusion

    m = {"dataset_id": "X", "acquisitions": [], "curated": {
        "events_columns": {"trial_type": "stimulus"},
        "events_columns_acquisitions": {"task-b_bold": {"trial_type": None}},
        "exclude_units": [
            {"check": "blipflip", "match": {"sub": "2490", "ses": "01"}, "reason": "PA = AP"},
            {"match": {"acq": "task-movie_bold"}, "reason": "continuous features"}]}}  # fmt: skip
    assert (
        unit_exclusion(m, "blipflip", {"acq": "fmap-epi", "sub": "2490", "ses": "01"}) == "PA = AP"
    )
    assert unit_exclusion(m, "moco", {"acq": "fmap-epi", "sub": "2490", "ses": "01"}) is None
    assert unit_exclusion(m, "blipflip", {"acq": "fmap-epi", "sub": "2490", "ses": "02"}) is None
    assert (
        unit_exclusion(m, "reml", {"acq": "task-movie_bold", "sub": "1"}) == "continuous features"
    )
    assert unit_curation(m, "task-a_bold")["events_columns"] == {"trial_type": "stimulus"}
    assert unit_curation(m, "task-b_bold")["events_columns"] == {"trial_type": None}


def test_sinusoid_regressors_phase_free():
    """sin and cos at 0.05 Hz span any phase; zero before the block, HRF-delayed."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.reml import sinusoid_regressors

    tr, nt = 0.5, 600
    r = sinusoid_regressors([(14.0, 240.0)], 0.05, tr, nt)
    assert set(r) == {"block", "sin", "cos"} and all(v.shape == (nt,) for v in r.values())
    t = np.arange(nt) * tr
    assert np.abs(r["sin"][t < 14]).max() == 0 and r["block"][(t > 40) & (t < 250)].min() > 0
    # a 0.05 Hz drive at any phase is fit by the sin/cos pair
    shifted = sinusoid_regressors([(14.0, 240.0)], 0.05, tr, nt, dt=0.05)
    X = np.c_[r["sin"], r["cos"]]
    y = np.cos(0.7) * shifted["sin"] + np.sin(0.7) * shifted["cos"]
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.abs(resid).max() < 1e-9


def test_file_overrides_match_entities():
    """AP and PA fmaps of one acquisition get different PhaseEncodingDirection."""
    from fastfuncstuff.benchmark.checks.base import Check

    chk = Check()
    chk.curation = {"sidecar_files": [
        {"match": {"dir": "AP", "suffix": "epi"}, "set": {"PhaseEncodingDirection": "j-"}},
        {"match": {"dir": "PA", "suffix": "epi"}, "set": {"PhaseEncodingDirection": "j"}},
    ]}  # fmt: skip
    ap = "sub-01/ses-02/fmap/sub-01_ses-02_dir-AP_run-01_part-mag_epi.nii.gz"
    pa = ap.replace("dir-AP", "dir-PA")
    assert chk.file_overrides(ap) == {"PhaseEncodingDirection": "j-"}
    assert chk.file_overrides(pa) == {"PhaseEncodingDirection": "j"}
    assert chk.file_overrides("sub-01/func/sub-01_task-x_bold.nii.gz") == {}


def test_allineate_tissue_judge_separates_on_and_off_brain():
    import numpy as np

    from fastfuncstuff.benchmark.checks.allineate import boundary_contrast, epi_in_brain

    n = 48
    z, y, x = np.meshgrid(*(np.arange(n, dtype=np.float32),) * 3, indexing="ij")
    r = np.sqrt((z - 24) ** 2 + (y - 24) ** 2 + (x - 24) ** 2)
    brain = r < 16
    wm = np.clip(10.0 - r, 0.0, 1.0)  # WM core r < 9.5, boundary at r ~ 9.5
    epi = np.where(brain, np.where(r < 9.5, 60.0, 100.0), 0.0).astype(np.float32)  # GM > WM
    vox = (1.0, 1.0, 1.0)
    right = boundary_contrast(epi, wm, brain, vox)
    assert right["pos_frac"] > 0.9 and right["contrast"] > 0.2
    assert epi_in_brain(epi, brain, vox) > 0.95
    off = np.roll(epi, 30, axis=2)  # the data moved off the brain
    assert epi_in_brain(off, brain, vox) < 0.5
    flat = np.where(brain, 80.0, 0.0).astype(np.float32)  # no tissue contrast seen
    assert abs(boundary_contrast(flat, wm, brain, vox)["contrast"]) < 1e-3


def test_physio_recording_start_end_aligns_only_without_a_start_time():
    """ds000030: StartTime 0 on a log 8 s longer than the scan (dummy volumes discarded)
    means the log ends with the scan; a sidecar StartTime is believed as given."""
    from fastfuncstuff.benchmark.checks.physio import recording_start

    fs = {"SamplingFrequency": 1000.0}
    assert recording_start({**fs, "StartTime": 0}, 312_000, 304.0, 2.0)[0] == -8.0
    assert recording_start(fs, 312_000, 304.0, 2.0)[0] == -8.0
    assert recording_start({**fs, "StartTime": -8.18}, 166_400, 158.0, 2.0)[0] == -8.18
    assert recording_start({**fs, "StartTime": 0}, 305_000, 304.0, 2.0)[0] == 0.0  # within a TR


def test_allineate_partial_axes_follow_the_slab_not_its_bounding_box():
    """align_epi_anat's -partial_* choice: whole brain none, an axial slab z (even tilted
    20 deg, whose world box spans ~110 mm in z), a coronal slab y (Forest's occipital)."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.allineate import partial_axes, partial_flag

    mask = np.zeros((140, 170, 130), bool)  # 1 mm brain box
    mask[5:135, 5:165, 5:125] = True
    brain = np.eye(4)

    def epi(shape, vox, tilt_deg=0.0, slice_axis=2):
        r = np.radians(tilt_deg)
        rot = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        a = np.eye(4)
        a[:3, :3] = rot @ np.diag(vox)
        if slice_axis == 1:  # coronal slices: the third voxel axis points A-P
            a[:3, :3] = a[:3, :3][:, [0, 2, 1]]
        return a, shape

    assert partial_axes(*epi((64, 64, 48), (3, 3, 3)), brain, mask) == ""
    assert partial_axes(*epi((120, 120, 15), (2, 2, 2)), brain, mask) == "z"
    assert partial_axes(*epi((120, 120, 15), (2, 2, 2), tilt_deg=20), brain, mask) == "z"
    assert partial_axes(*epi((128, 160, 30), (1, 1, 1.25), slice_axis=1), brain, mask) == "y"
    assert partial_flag("") == [] and partial_flag("z") == ["-partial_axial"]
    assert partial_flag("y") == ["-partial_coronal"] and partial_flag("yz") == ["-partial_coverage"]


def test_allineate_t1_skips_mp2rage_inversions():
    from fastfuncstuff.benchmark.census import Index
    from fastfuncstuff.benchmark.checks.allineate import AllineateCheck

    bold = "sub-09/ses-tun/func/sub-09_ses-tun_task-x_bold.nii.gz"
    anat = "sub-09/ses-ret/anat/sub-09_ses-ret_acq-{}_T1w.nii.gz"
    idx = Index({bold: 1, **{anat.format(a): 1 for a in ("inv1", "inv2", "uni")}})
    bold_name = next(n for n in idx.names if n.rel == bold)
    assert AllineateCheck().unit_inputs([bold_name], idx) == [bold, anat.format("uni")]


def test_progress_counts_medians_and_flags_a_hung_unit(tmp_path):
    from fastfuncstuff.benchmark.work import format_progress

    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsA", [({"sub": f"{i}"}, []) for i in range(5)])
    for wall in (10.0, 30.0):  # two finished units, median 20 s
        u = wl.claim_next(check="moco")
        wl.finish(u["id"])
        wl.db.execute("UPDATE units SET claimed_at=0, finished_at=? WHERE id=?", (wall, u["id"]))
    hung = wl.claim_next(check="moco")
    wl.db.execute("UPDATE units SET claimed_at=0 WHERE id=?", (hung["id"],))
    wl.add_units("fwhm", "dsA", [({"sub": "0"}, [])])  # nothing finished: no median
    rows = {r["check"]: r for r in wl.progress(now=500.0)}
    m = rows["moco"]
    assert (m["pending"], m["running"], m["done"], m["median_s"]) == (2, 1, 2, 20.0)
    assert m["oldest_running_s"] == 500.0 and rows["fwhm"]["median_s"] is None
    text = format_progress(list(rows.values()))
    assert "<- slow" in text  # 500 s running against a 20 s median
    assert "ETA >0m40s" in text  # 2 pending x 20 s / 1 worker, fwhm unknown
    wl.reset("running")
    assert "4 units left, 0 running; ETA >1m00s" in format_progress(wl.progress())


def test_gpu_busy_returns_at_once_on_an_idle_card(monkeypatch):
    import subprocess
    import time

    from fastfuncstuff.benchmark import work

    calls, slept = [], []

    def smi(util, used):
        def run(*a, **kw):
            calls.append(1)
            return subprocess.CompletedProcess(a, 0, stdout=f"{util}, {used}, 16000\n")

        return run

    monkeypatch.setattr(time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(subprocess, "run", smi(0, 900))
    assert work.gpu_busy("cuda") is None and len(calls) == 1 and not slept
    calls.clear()
    monkeypatch.setattr(subprocess, "run", smi(95, 900))
    assert "sustained" in work.gpu_busy("cuda") and len(calls) == 5
    calls.clear()
    seq = iter([(60, 900), (3, 900)])  # our unit's tail, then idle

    def smi_seq(*a, **kw):
        calls.append(1)
        u, used = next(seq)
        return subprocess.CompletedProcess(a, 0, stdout=f"{u}, {used}, 16000\n")

    monkeypatch.setattr(subprocess, "run", smi_seq)
    assert work.gpu_busy("cuda") is None and len(calls) == 2


def test_rerun_only_skips_never_run_units(tmp_path):
    """A redo night on a root that exported most of its units must not start those."""
    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsA", [({"sub": f"{i}"}, []) for i in range(3)])
    u = wl.claim_next()
    wl.finish(u["id"])
    assert wl.claim_next(rerun_only=True) is None  # finished units stay done
    wl.db.execute("UPDATE units SET status='pending' WHERE id=?", (u["id"],))  # what -redo does
    assert wl.claim_next(rerun_only=True)["id"] == u["id"]
    assert wl.claim_next(rerun_only=True) is None
    assert wl.claim_next() is not None


def test_rerun_drops_scores_it_did_not_record(tmp_path):
    """An ffs-only rerun skips the reference comparison; the old comparison must not stay on
    a unit now marked as run on current code (12-02: moco kept 12-01 scores as current)."""
    import time

    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsX", [({"sub": "01"}, [])])
    u = wl.claim_next()
    wl.record_metrics(u["id"], "reference", {"motion_min_r": 0.99, "brain_coverage_ref": 0.9})
    wl.record_metrics(u["id"], "truth", {"aligned_ffs": 1.0, "aligned_ref": 1.0})
    wl.record_metrics(u["id"], "yardstick", {"mi_ffs_minus_ref": 0.1})  # depends on ffs
    wl.db.execute("UPDATE metrics SET recorded_at=recorded_at-10")  # the earlier run
    started = time.time() - 5
    wl.record_metrics(u["id"], "truth", {"aligned_ffs": 0.0})  # what the rerun scored
    assert wl.drop_metrics_before(u["id"], started, keep_suffixes=("ref",)) == 2
    left = {(r["judge"], r["metric"]): r["value"] for r in wl.db.execute("SELECT * FROM metrics")}
    assert left == {
        ("reference", "brain_coverage_ref"): 0.9,  # reference side: does not age with our code
        ("truth", "aligned_ref"): 1.0,
        ("truth", "aligned_ffs"): 0.0,  # the new score
    }
    assert wl.drop_metrics_before(u["id"], time.time() + 1) == 3  # a complete run keeps nothing old


def _serve(data: bytes, ranges: bool):
    import http.server
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            if ranges:
                self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range")
            if ranges and rng:
                a, b = (int(x) for x in rng.split("=")[1].split("-"))
                body = data[a : b + 1]
                self.send_response(206)
            else:
                body = data
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/f"


def test_download_in_ranges_reassembles_the_file(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark import fetch as F

    monkeypatch.setattr(F, "RANGE_MIN_BYTES", 1)
    data = np.random.default_rng(0).bytes(1_000_003)  # not a multiple of the part count
    for ranges in (True, False):
        srv, url = _serve(data, ranges)
        try:
            F.download(url, tmp_path / "out.bin", parts=8)
            assert (tmp_path / "out.bin").read_bytes() == data
        finally:
            srv.shutdown()


def test_downloaded_inputs_run_first_and_stay_while_needed(tmp_path):
    """One download serves every check of a run: units whose inputs are cached go next,
    and pruning keeps an input a pending unit still reads, until the size cap."""
    import os

    from fastfuncstuff.benchmark import work

    wl = Worklist(tmp_path / "w.sqlite")
    subs = [({"sub": s}, [f"s{s}.nii.gz"]) for s in "012"]
    wl.add_units("moco", "dsA", subs)
    wl.add_units("reml", "dsA", subs)
    for u in iter(wl.claim_next, None):
        wl.finish(u["id"])
    # -redo; sub 0 (each check's first unit, which always jumps the queue) stays done
    wl.db.execute("UPDATE units SET status='pending' WHERE unit_key NOT LIKE '%\"0\"%'")
    cache = tmp_path / "cache"
    (cache / "dsA").mkdir(parents=True)
    f2 = cache / "dsA" / "s2.nii.gz"
    f2.write_bytes(b"x" * 100)
    pref = work.cached_units(wl, cache)
    rows = wl.db.execute(f"SELECT check_name, inputs FROM units WHERE id IN ({','.join(map(str, pref))})")  # fmt: skip
    assert sorted((r[0], r[1]) for r in rows) == [("moco", '["s2.nii.gz"]'), ("reml", '["s2.nii.gz"]')]  # fmt: skip
    u = wl.claim_next(prefer=pref)
    assert json.loads(u["inputs"]) == ["s2.nii.gz"]

    wl.record_artifact(u["id"], f2, "regenerable")
    wl.finish(u["id"])
    assert wl.prune(u["id"], keep_pending_inputs=True) == 0 and f2.exists()  # reml still needs it
    v = wl.claim_next(prefer=work.cached_units(wl, cache))
    assert json.loads(v["inputs"]) == ["s2.nii.gz"] and v["check_name"] != u["check_name"]
    wl.record_artifact(v["id"], f2, "regenerable")
    wl.finish(v["id"])
    assert wl.prune(v["id"], keep_pending_inputs=True) == 100 and not f2.exists()

    # The cap: a file nobody needs goes before an older one that is still needed.
    old, spare = cache / "dsA" / "s1.nii.gz", cache / "dsA" / "spare.nii.gz"
    old.write_bytes(b"x" * 100)
    spare.write_bytes(b"x" * 100)
    os.utime(old, (1, 1))
    assert work.trim_cache(cache, 150, wl.inputs_of()) == 100
    assert old.exists() and not spare.exists()
    assert work.trim_cache(cache, 0, wl.inputs_of()) == 100 and not old.exists()


def test_volume_means_reads_a_file_once(tmp_path, monkeypatch):
    import subprocess

    from fastfuncstuff.benchmark.checks import base

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    img = tmp_path / "run.nii"
    img.write_bytes(b"x")
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="1.5\n2.5\n")

    monkeypatch.setattr(base.subprocess, "run", fake)
    assert base.volume_means(img) == [1.5, 2.5] == base.volume_means(img) and len(calls) == 1
    img.write_bytes(b"xy")  # a new file at the same path is read again
    assert base.volume_means(img) == [1.5, 2.5] and len(calls) == 2


def test_reference_metric_names():
    from fastfuncstuff.benchmark.report_spec import is_reference_metric as ref

    refs = ("ref", "affine", "3dqwarp")
    assert ref("aligned_ref", refs) and ref("brain_coverage_ref", refs) and ref("dice_affine", refs)
    assert not ref("mi_ffs_minus_ref", refs) and not ref("ffs_affine", refs)
    assert not ref("aligned_ffs", refs) and not ref("motion_min_r", refs)


def test_entry_scope_ignores_imported_modules():
    """-stale_scope entry: only the tool's own modules age a run, not shared ones it imports."""
    from fastfuncstuff.benchmark.report import code_files, entry_files

    entries = ("fastfuncstuff.cli.util_tproject",)
    assert entry_files(entries) == ("fastfuncstuff/cli/util_tproject.py",)
    assert len(code_files(entries)) > 1


def test_headline_is_the_pair_where_the_time_is():
    """group: the 1 s t-test must not headline over the 850 s -clustsim."""
    import pandas as pd

    from fastfuncstuff.benchmark.report import headline_pairs

    sp = pd.DataFrame({
        "check": ["group"] * 4 + ["moco"] * 2,
        "pair": ["t", "t", "clustsim", "clustsim", "m", "m"],
        "ref_s": [1.3, 1.4, 850.0, 900.0, 10.0, 12.0],
    })  # fmt: skip
    assert list(headline_pairs(sp)) == [False, False, True, True, True, True]


def test_upcoming_units_are_the_ones_claimed_next(tmp_path, monkeypatch):
    """Downloads ahead must be for the units the runner then claims, and leave them pending,
    even while it works through units that were already downloaded."""
    from fastfuncstuff.benchmark import work as W

    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsA", [({"sub": f"{i}"}, [f"sub-{i}.nii.gz"]) for i in range(5)])
    wl.add_units("moco", "dsB", [({"sub": "0"}, ["sub-0.nii.gz"])])
    cache = tmp_path / "cache"
    (cache / "dsA").mkdir(parents=True)
    monkeypatch.setattr(W, "_manifest", lambda _m, ds: {"dataset_id": ds})
    monkeypatch.setattr(W, "disk_low", lambda _p: None)
    wl.claim_next()
    (cache / "dsA" / "sub-3.nii.gz").write_bytes(b"x")  # already here, so it goes first
    coming = W.upcoming(wl, tmp_path, cache, 3, prefer=W.cached_units(wl, cache))
    assert len(coming) == 3 and coming[0][2] == ["sub-3.nii.gz"]
    claimed = []
    for _ in range(3):
        for _, m, rels in coming:
            for r in rels:
                (cache / m["dataset_id"]).mkdir(exist_ok=True)
                (cache / m["dataset_id"] / r).write_bytes(b"x")
        claimed.append(wl.claim_next(prefer=W.cached_units(wl, cache))["id"])
    assert set(claimed) == {i for i, _, _ in coming}

    monkeypatch.setenv("FFS_BENCH_CACHE_GB", "1e-9")  # one byte: no room to work ahead
    (cache / "dsA" / "sub-4.nii.gz").write_bytes(b"xx")
    assert W.upcoming(wl, tmp_path, cache, 3) == []
    monkeypatch.delenv("FFS_BENCH_CACHE_GB")
    monkeypatch.setattr(W, "disk_low", lambda _p: "full")
    assert W.upcoming(wl, tmp_path, cache, 3) == []


def test_trim_cache_spares_downloads_in_progress(tmp_path):
    from fastfuncstuff.benchmark.work import trim_cache

    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "a.nii.gz.part123").write_bytes(b"x" * 100)
    (tmp_path / "ds" / "b.nii.gz").write_bytes(b"x" * 100)
    assert trim_cache(tmp_path, 0, set()) == 100
    assert (tmp_path / "ds" / "a.nii.gz.part123").exists()


def test_trim_cache_never_deletes_a_running_units_inputs(tmp_path):
    import os

    # EPYC endless 12-24: over the cap, the oldest file went first even though another
    # worker was reading it (a sidecar the whole dataset shares).
    from fastfuncstuff.benchmark.work import trim_cache

    (tmp_path / "ds").mkdir()
    shared, later = tmp_path / "ds" / "task_bold.json", tmp_path / "ds" / "b.nii.gz"
    for p in (shared, later):
        p.write_bytes(b"x" * 100)
    os.utime(shared, (1, 1))
    needed = {("ds", "task_bold.json"), ("ds", "b.nii.gz")}
    assert trim_cache(tmp_path, 0, needed, in_use={("ds", "task_bold.json")}) == 100
    assert shared.exists() and not later.exists()


def test_prune_leaves_the_input_cache_to_the_cap(tmp_path):
    """Inputs outlive their unit (the next check, a -redo, the next night); outputs go."""
    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsA", [({"sub": "0"}, ["a.nii.gz"])])
    u = wl.claim_next()
    cache, out = tmp_path / "cache", tmp_path / "units"
    (cache / "dsA").mkdir(parents=True)
    out.mkdir()
    (cache / "dsA" / "a.nii.gz").write_bytes(b"x")
    (out / "moco.nii").write_bytes(b"x")
    wl.record_artifact(u["id"], cache / "dsA" / "a.nii.gz", "regenerable")
    wl.record_artifact(u["id"], out / "moco.nii", "regenerable")
    wl.finish(u["id"])
    wl.prune(u["id"], skip_under=cache)
    assert (cache / "dsA" / "a.nii.gz").exists() and not (out / "moco.nii").exists()


def test_disk_reserve_shrinks_the_cache_cap_and_stops_the_run(tmp_path, monkeypatch):
    import shutil
    from collections import namedtuple

    from fastfuncstuff.benchmark import work as W

    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: Usage(1000, 900, 100))
    (tmp_path / "ds").mkdir()
    for n in ("a", "b", "c"):
        (tmp_path / "ds" / n).write_bytes(b"x" * 50)
    # cap 1e9 would keep all 150 bytes; a 200-byte reserve with 100 free allows 50
    assert W.trim_cache(tmp_path, 1e9, set(), reserve_bytes=200) == 100
    monkeypatch.setenv("FFS_BENCH_DISK_RESERVE_GB", str(150 / 1e9))
    assert W.disk_low(tmp_path) is not None
    monkeypatch.setenv("FFS_BENCH_DISK_RESERVE_GB", str(50 / 1e9))
    assert W.disk_low(tmp_path) is None


def test_watch_finds_roots_and_summarises_a_finished_check(tmp_path):
    import io

    from fastfuncstuff.benchmark.watch import Watch, find_worklists

    hs = tmp_path / "hostsets"
    a = Worklist(hs / "epycA" / "worklist.sqlite")
    Worklist(hs / "epycB" / "worklist.sqlite").close()
    a.add_units("moco", "dsA", [({"sub": f"{i}"}, []) for i in range(3)])
    a.add_units("fwhm", "dsA", [({"sub": "0"}, [])])
    u = a.claim_next(check="fwhm")
    a.finish(u["id"])  # finished before the watch starts: in the table, no bar
    assert set(find_worklists([hs])) == {"epycA", "epycB"}
    assert set(find_worklists([hs / "epycA"])) == {"epycA"}

    out = io.StringIO()
    w = Watch([hs], out=out)
    assert w.tick() == [] and set(w.bars) == {("epycA", "moco")}
    for status in ("done", "done", "failed"):
        u = a.claim_next(check="moco")
        a.finish(
            u["id"], status, "Traceback ...\nRuntimeError: boom" if status == "failed" else None
        )
    (line,) = w.tick()
    assert "2 done, 1 failed" in line and "RuntimeError: boom" in line
    assert w.idle() and w.tick() == []  # said once
    w.close()


def test_run_resolves_a_relative_root_and_finds_tools(tmp_path, monkeypatch):
    """A service starts elsewhere: a relative -root and a bare PATH failed every unit."""
    import os
    import sys
    from pathlib import Path

    from fastfuncstuff.benchmark import work
    from fastfuncstuff.benchmark.worklist import Worklist

    seen = {}

    def fake_run(wl, root, manifests, *a, **k):
        seen["root"], seen["manifests"] = root, manifests
        seen["path"] = os.environ["PATH"].split(os.pathsep)

    monkeypatch.setattr(work, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "/usr/bin")
    (tmp_path / "b").mkdir()
    Worklist(tmp_path / "b" / "worklist.sqlite").close()
    work.main(["-root", "b", "-run", "-device", "cpu"])
    assert seen["root"] == tmp_path / "b" and seen["root"].is_absolute()
    assert seen["manifests"] == tmp_path / "b" / "manifests"
    assert str(Path(sys.executable).parent) in seen["path"]


def test_service_carries_tool_settings_and_drops_its_own_flags():
    """A bare service lacked PATH, then FFS_TPM: every unit failed for the environment."""
    from fastfuncstuff.benchmark.work import _drop_flag, service_env

    env = service_env({"PATH": "/x", "FFS_TPM": "/t.nii", "FSLDIR": "/f", "DISPLAY": ":0"})
    assert env == {"PATH": "/x", "FFS_TPM": "/t.nii", "FSLDIR": "/f"}
    argv = ["-run", "-service", "pyrf-a", "-memory-max", "8G", "-check", "pyrf"]
    assert _drop_flag(_drop_flag(argv, "service"), "memory_max") == ["-run", "-check", "pyrf"]


def test_finished_unit_keeps_what_its_judges_read_and_drops_undeclared_scratch(
    tmp_path, monkeypatch
):
    """The 12-16 audit found 246 GB no check declared: a finished unit keeps its keep/host
    files, the outputs its judges read and small files, and loses every other big file.
    A failed unit keeps everything for debugging."""
    from fastfuncstuff.benchmark import census, fetch, work
    from fastfuncstuff.benchmark.checks.base import Check, UnitResult
    from fastfuncstuff.benchmark.report_spec import ReportSpec

    big = b"x" * (2 << 20)
    fail = []

    class Toy(Check):
        name = "toy"
        report = ReportSpec(summary="toy", tools={}, timing={"ffs": "f"}, references=("ref",))

        def run(self, key, inputs, work_dir, device):
            (work_dir / "ffs").mkdir(parents=True, exist_ok=True)
            for n in ("scratch.BRIK", "ffs/out.npz", "kept.nii", "warp.nii"):
                (work_dir / n).write_bytes(big)
            (work_dir / "commands.log").write_text("$ tool\n")
            with open(work_dir / "ffs" / "out.npz", "rb") as f:  # the judge reads it
                f.read(10)
            if fail:
                raise RuntimeError("boom")
            res = UnitResult()
            res.metrics["reference"] = {"r_ffs": 1.0}
            res.artifacts += [(work_dir / "kept.nii", "keep"), (work_dir / "warp.nii", "host")]
            return res

    monkeypatch.setattr(work, "_load_checks", lambda prev: {"toy": Toy})
    monkeypatch.setattr(work, "_manifest", lambda m, d: {"source": {"uri": "x"}})
    monkeypatch.setattr(fetch, "fetch", lambda m, inputs, cache: ({}, None))
    monkeypatch.setattr(census, "unit_exclusion", lambda *a: None)
    monkeypatch.setattr(census, "unit_curation", lambda *a: {
        "sidecar": None, "noise_volumes": None, "events_columns": None})  # fmt: skip
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": "01"}, [])])
    unit = root / "units" / "toy" / "dsA" / "unit000001"

    fail.append(1)
    work.run(wl, root, root / "manifests", None, 1, "cpu", False, warm=False)
    assert (unit / "scratch.BRIK").exists()  # failed: left for debugging

    fail.clear()
    wl.db.execute("UPDATE units SET status='pending'")
    wl.db.commit()
    work.run(wl, root, root / "manifests", None, 1, "cpu", False, warm=False)
    left = {p.relative_to(unit).as_posix() for p in unit.rglob("*") if p.is_file()}
    assert left == {"ffs/out.npz", "kept.nii", "warp.nii", "commands.log"}
    judged = wl.db.execute("SELECT path FROM artifacts WHERE retention='judged'").fetchall()
    assert [r[0].endswith("ffs/out.npz") for r in judged] == [True]


def test_timed_keeps_compression_off_the_clock(tmp_path, monkeypatch):
    """An output named .nii.gz is written as .nii and gzipped after the clock; an FSL tool
    told NIFTI_GZ writes NIFTI. Either side's gzip would otherwise time the compressor."""
    import gzip
    import os

    from fastfuncstuff.benchmark.checks.base import timed

    fsl = tmp_path / "fsl"
    (fsl / "bin").mkdir(parents=True)
    tool = fsl / "bin" / "faketool"
    # writes whatever its -prefix / -o / ANTs list names, as plain bytes, and the type it saw
    tool.write_text(
        "#!/bin/sh\n"
        'while [ $# -gt 0 ]; do case "$1" in\n'
        # like optiwarp/3dQwarp, a sidecar named from the prefix: nl -> nl_WARP
        '  -prefix) printf plain > "$2"; b="${2%.gz}"; b="${b%.nii}"; e="${2#"$b"}";'
        ' printf warp > "${b}_WARP$e"; shift;;\n'
        '  -o) for f in $(echo "$2" | tr -d "[]" | tr , " "); do printf plain > "$f"; done; shift;;\n'
        '  -fsl) printf "$FSLOUTPUTTYPE" > "fsl$( [ "$FSLOUTPUTTYPE" = NIFTI ] && echo .nii || echo .nii.gz)";;\n'
        "esac; shift; done\n"
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fsl / 'bin'}{os.pathsep}{os.environ['PATH']}")
    log = tmp_path / "log"

    (tmp_path / "a_input.nii").write_bytes(b"untouched")  # same stem, not written by the run
    timed(["faketool", "-prefix", "a.nii.gz", "-o", "[w_,w_Warped.nii.gz]"], tmp_path, log)
    for name in ("a.nii.gz", "w_Warped.nii.gz"):
        assert gzip.open(tmp_path / name).read() == b"plain"
        assert not (tmp_path / name[:-3]).exists()
    assert gzip.open(tmp_path / "a_WARP.nii.gz").read() == b"warp"  # 12-16 warp_mni failure
    assert (tmp_path / "a_input.nii").read_bytes() == b"untouched"

    monkeypatch.setenv("FSLDIR", str(fsl))
    timed(["faketool", "-fsl"], tmp_path, log, env={"FSLOUTPUTTYPE": "NIFTI_GZ"})
    assert gzip.open(tmp_path / "fsl.nii.gz").read() == b"NIFTI"
    assert "faketool -prefix a.nii.gz" in log.read_text()  # logged as given: adoption matches


def test_history_keeps_every_pass_while_the_tables_hold_the_latest(tmp_path):
    """A warm pass after a cold one overwrote the cold scores (12-16), so a daemon state
    leak could not be checked; history keeps both, tagged by run."""
    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsX", [({"sub": "01"}, [])])
    uid = wl.claim_next()["id"]
    for run, r, sec in (("1 cold", 0.9, 5.0), ("2 warm", 0.8, 3.0)):
        wl.run = run
        wl.record_metrics(uid, "reference", {"r": r})
        wl.record_timing(uid, "ffs", "cuda", sec, 6)
    assert [r[0] for r in wl.db.execute("SELECT value FROM metrics")] == [0.8]
    hist = wl.db.execute("SELECT run, value FROM metrics_history ORDER BY recorded_at").fetchall()
    assert [tuple(h) for h in hist] == [("1 cold", 0.9), ("2 warm", 0.8)]
    assert wl.db.execute("SELECT COUNT(*) FROM timings_history").fetchone()[0] == 2


def test_a_full_disk_or_quota_stops_the_run_and_fails_nothing(tmp_path, monkeypatch):
    """epyc9 (12-03) failed 174 units on 'Disk quota exceeded', one after another: the
    quota is invisible to statvfs. The first such unit now goes back to pending and the run
    stops; the units after it are never claimed."""
    from fastfuncstuff.benchmark import census, fetch, work
    from fastfuncstuff.benchmark.checks.base import Check
    from fastfuncstuff.benchmark.report_spec import ReportSpec

    class Toy(Check):
        name = "toy"
        report = ReportSpec(summary="toy", tools={}, timing={"ffs": "f"}, references=("ref",))

        def run(self, key, inputs, work_dir, device):
            raise RuntimeError("3dvolreg exited 1:\n** ERROR: write failed: Disk quota exceeded")

    monkeypatch.setattr(work, "_load_checks", lambda prev: {"toy": Toy})
    monkeypatch.setattr(work, "_manifest", lambda m, d: {"source": {"uri": "x"}})
    monkeypatch.setattr(fetch, "fetch", lambda m, inputs, cache: ({}, None))
    monkeypatch.setattr(census, "unit_exclusion", lambda *a: None)
    monkeypatch.setattr(census, "unit_curation", lambda *a: {
        "sidecar": None, "noise_volumes": None, "events_columns": None})  # fmt: skip
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, []) for s in ("01", "02", "03")])
    work.run(wl, root, root / "manifests", None, 10, "cpu", False, warm=False)
    rows = wl.db.execute("SELECT status, claimed_at FROM units").fetchall()
    assert [r["status"] for r in rows] == ["pending"] * 3
    assert sum(r["claimed_at"] is not None for r in rows) == 1
    assert work.out_of_space(OSError(28, "No space left on device"))
    assert not work.out_of_space(RuntimeError("3dvolreg exited 1: bad input"))


def test_old_times_are_seeded_into_history_and_new_ones_carry_their_method(tmp_path):
    """A calibration refit overwrites a unit's old (gzip-inclusive) reference time in
    timings; the seeded history keeps it to compare against."""
    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsX", [({"sub": "01"}, [])])
    uid = wl.claim_next()["id"]
    # a worklist from before 12-16: an old time, no history yet
    wl.db.execute("INSERT INTO timings VALUES (?, 'ref', 'cpu', 96.0, 6, 1.0, NULL)", (uid,))
    wl.db.execute("DELETE FROM meta WHERE key='history_seeded'")
    wl.close()
    wl = Worklist(tmp_path / "w.sqlite")
    wl.record_timing(uid, "ref", "cpu", 80.0, 6, "gz-after-clock")
    hist = wl.db.execute("SELECT run, seconds, protocol FROM timings_history ORDER BY recorded_at")
    assert [tuple(r) for r in hist] == [("seeded", 96.0, None), (None, 80.0, "gz-after-clock")]
    assert wl.db.execute("SELECT seconds, protocol FROM timings").fetchone()[:] == (
        80.0, "gz-after-clock")  # fmt: skip
    Worklist(tmp_path / "w.sqlite")  # seeding happens once
    assert wl.db.execute("SELECT COUNT(*) FROM timings_history").fetchone()[0] == 2
