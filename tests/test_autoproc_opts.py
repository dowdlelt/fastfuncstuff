"""Per-stage option overrides (-<stage>_opts) and input-path absolutization.

The bug of record for the paths: a relative -grand_reference was baked into the
script verbatim, so moving the script (or running it from any other cwd) made
stage09 point at nothing."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from fastfuncstuff.autoproc import config, optcheck
from fastfuncstuff.autoproc.bids import BoldRun, Session, Subject
from fastfuncstuff.autoproc.emit import write_script
from fastfuncstuff.autoproc.plan import Options, build_plan
from fastfuncstuff.cli.autoproc import (
    _absolutize_inputs,
    _glue_opt_values,
    _resolve_slicetiming,
    build_parser,
)


def _subject():
    run = BoldRun(
        subject="X",
        session="01",
        task="foo",
        run="1",
        mag_path=Path("/bids/sub-X/ses-01/func/sub-X_ses-01_task-foo_run-1_bold.nii.gz"),
        json={"RepetitionTime": 2.0, "PhaseEncodingDirection": "j-"},
    )
    return Subject("X", [Session("01", [run])])


@pytest.mark.parametrize("key", config.STAGE_OPT_KEYS)
def test_every_default_opts_key_has_a_cli_flag(key):
    """DEFAULT_OPTS is what the emitter reads; a key without a flag is a stage
    the user silently cannot tune."""
    args = build_parser().parse_args(
        ["-bids_dir", "/bids", "-subject", "X", f"-{key}_opts", "-made -up"]
    )
    assert getattr(args, f"{key}_opts") == "-made -up"
    dashed = build_parser().parse_args(
        ["-bids_dir", "/bids", "-subject", "X", f"-{key.replace('_', '-')}-opts", "-made -up"]
    )
    assert getattr(dashed, f"{key}_opts") == "-made -up"


@pytest.mark.parametrize(
    ("key", "opts", "needle", "options"),
    [
        (
            "nordic",
            "-mppca -kernel_size_PCA 9 9 9",
            "-kernel_size_PCA 9 9 9",
            {"want_nordic": True},
        ),
        ("tshift", "-tzero 0 -interp fourier", "-interp fourier", {"slicetiming_method": "first"}),
        ("segment", "-niter 42 -samp 3.0", "-niter 42", {"anat_nonlin": True, "tpm": "/t.nii"}),
        ("moco", "-cost lpa", "-cost lpa", {}),
    ],
)
def test_stage_opts_reach_the_emitted_command(monkeypatch, key, opts, needle, options):
    monkeypatch.setitem(config.DEFAULT_OPTS, key, opts)
    plan = build_plan(_subject(), Options(go_to_anat=True, **options))
    script = write_script(plan, "wd", bids_root="/bids")
    assert needle in script
    assert config.DEFAULT_OPTS[key].split()[0] in script


def test_fs_tpm_segment_uses_its_own_opts_key(monkeypatch):
    """The FS-built TPM has 8 hard-edge classes and needs different ngaus than an
    SPM-style TPM — the two tunings must not share one override."""
    monkeypatch.setitem(config.DEFAULT_OPTS, "segment", "-niter 42")
    monkeypatch.setitem(config.DEFAULT_OPTS, "segment_fstpm", "-ngaus 9 9")
    plan = build_plan(
        _subject(), Options(go_to_anat=True, anat_nonlin=True, fs_tpm=True, tpm="/t.nii")
    )
    script = write_script(plan, "wd", bids_root="/bids")
    assert "-ngaus 9 9" in script
    assert "-niter 42" not in script


def test_anat_tpm_build_segments_the_head_with_the_t2_aligned_onto_it():
    """The no-FreeSurfer path to subject priors: segment the anat against a group
    TPM, stack its posteriors, and feed THAT to the EPI fit. The T2 is a second
    channel, so it has to be resampled onto the head's grid first — ffs_segment
    aligns its input to the template, never one channel to another."""
    plan = build_plan(
        _subject(),
        Options(
            go_to_anat=True,
            anat_nonlin=True,
            anat_skull=True,
            anat_tpm=True,
            tpm="tpm_work/sub_specific_anatTPM.nii.gz",
            spm_tpm="/t/TPM.nii",
            anat_t2="/bids/sub-X/ses-01/anat/sub-X_T2w.nii.gz",
        ),
    )
    script = write_script(plan, "wd", bids_root="/bids")
    build = script.split("build subject TPM from the anat")[1].split("\nfi")[0]
    # T2 onto the head's grid (base = the head), then both channels into segment.
    assert '-base "stage09.anat_head.nii.gz"' in build
    assert "-source /bids/sub-X/ses-01/anat/sub-X_T2w.nii.gz" in build
    assert '-prefix "stage09.anat_t2.nii.gz"' in build  # kept in the results dir
    assert '-input "stage09.anat_head.nii.gz" "stage09.anat_t2.nii.gz"' in build
    assert "-tpm /t/TPM.nii" in build and "-tcat" in build
    # ...and the EPI fit reads the stack, with the head as its anat-in-EPI QC source.
    epi = script.split("-pe_axis y")[1]
    assert "-tpm tpm_work/sub_specific_anatTPM.nii.gz" in epi
    assert "-tpm_source stage09.anat_head.nii.gz" in epi
    # The head and the T2 are the inputs stage09 cannot start without.
    assert "/t/TPM.nii" in script.split("stage: preflight")[1].split("stage")[0]


@pytest.mark.parametrize("value", ["-save_numcomps", "-nordic -save_numcomps", "-x"])
def test_single_flag_override_is_not_eaten_as_an_option(value):
    """argparse only tolerates a '-'-leading value when it contains a space, so a
    one-flag override used to die with "expected one argument"."""
    argv = _glue_opt_values(["-bids_dir", "/bids", "-subject", "X", "-nordic_opts", value])
    assert build_parser().parse_args(argv).nordic_opts == value


@pytest.mark.parametrize("key", sorted(optcheck.STAGE_TOOL))
def test_every_stage_default_passes_its_own_tools_parser(key):
    """The shipped defaults are the pipeline's opinion — they must at minimum be
    spelled the way the tool spells them. Doubles as a rename alarm."""
    if key == "glm":  # -glm_opts has no DEFAULT_OPTS entry (it appends, not replaces)
        pytest.skip("no default string")
    assert optcheck.check_opts(key, config.DEFAULT_OPTS[key]) == []


def test_every_opts_key_is_mapped_to_a_tool():
    # "synthstrip" (FreeSurfer) is an external tool with no parser of ours to ask.
    external = {"synthstrip"}
    unmapped = set(config.STAGE_OPT_KEYS) - set(optcheck.STAGE_TOOL) - external
    assert not unmapped, f"no tool mapping (so no typo check) for: {sorted(unmapped)}"


def test_typo_is_caught_with_a_suggestion():
    errs = optcheck.check_opts("nordic", "-nordic -nodric")
    assert len(errs) == 1
    assert "-nodric" in errs[0]
    assert "-nordic" in errs[0].split("did you mean")[1]


def test_either_spelling_of_a_flag_passes():
    """FfsArgumentParser accepts both separators, but only adds the twin at parse
    time — the validator once rejected -gfactor_patch_overlap that ffs_nordic
    would have taken (it registers -gfactor-patch-overlap)."""
    assert optcheck.check_opts("nordic", "-gfactor_patch_overlap 6") == []
    assert optcheck.check_opts("nordic", "-gfactor-patch-overlap 6") == []
    assert optcheck.check_opts("nordic", "-gfactor_patch_overlapp 6") != []


def test_negative_number_values_are_not_mistaken_for_flags():
    """Values may start with '-' (ranges like -0.9,0.9,65); AFNI-style
    digit-leading flags (-1Dfile) still get checked."""
    assert optcheck.check_opts("glm", "-a_grid -0.9,0.9,65") == []
    assert optcheck.check_opts("moco", "-cost wls -1Dfile m.1D") == []
    assert optcheck.check_opts("moco", "-1Dfle m.1D") != []


def test_unknown_stage_and_external_tool_are_skipped():
    assert optcheck.check_opts("synthstrip", "--whatever") == []
    assert optcheck.check_opts("not_a_stage", "-whatever") == []


def test_unwrap_opts_are_checked_and_old_romeo_flags_are_caught():
    # the stage was Julia ROMEO (no parser); its "-t epi" must not pass silently now
    assert optcheck.check_opts("unwrap", "-anchor_frames 4") == []
    assert any("-t" in e for e in optcheck.check_opts("unwrap", "-t epi -v"))


def test_input_paths_are_absolutized(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ref.results").mkdir()
    args = build_parser().parse_args(
        [
            "-bids_dir",
            "bids",
            "-subject",
            "X",
            "-grand_reference",
            "ref.results/",
            "-ref_transforms",
            "a.1D",
            "b.1D",
        ]
    )
    _absolutize_inputs(args)
    assert args.grand_reference == str(tmp_path / "ref.results")
    assert args.bids_dir == str(tmp_path / "bids")
    assert args.ref_transforms == [str(tmp_path / "a.1D"), str(tmp_path / "b.1D")]


def test_absolutize_leaves_unset_paths_alone():
    args = build_parser().parse_args(["-bids_dir", "/bids", "-subject", "X"])
    _absolutize_inputs(args)
    assert args.anat is None
    assert args.grand_reference is None
    assert args.events is None


# --- slice timing / TR ------------------------------------------------------
# Bug of record: STC is on by default and 3D acquisitions have no SliceTiming in
# their sidecars, so the script died inside ffs_nwarp on data that scanned fine.


def _st_subject(*, slice_timing, tr=2.0):
    json = {"RepetitionTime": tr, "PhaseEncodingDirection": "j-"}
    runs = []
    for i, st in enumerate(slice_timing, start=1):
        j = dict(json)
        if st:
            j["SliceTiming"] = [0.0, 0.5]
        runs.append(
            BoldRun(
                subject="X",
                session="01",
                task="foo",
                run=str(i),
                mag_path=Path(f"/bids/sub-X/ses-01/func/sub-X_ses-01_task-foo_run-{i}_bold.nii.gz"),
                json=j,
            )
        )
    return Subject("X", [Session("01", runs)])


def _resolve(subject, argv):
    args = build_parser().parse_args(["-bids_dir", "/bids", "-subject", "X", *argv])
    return _resolve_slicetiming(args, lambda f, d: d, subject)


def test_slicetiming_disabled_when_no_sidecar_has_it(capsys):
    assert _resolve(_st_subject(slice_timing=[False, False]), []) == "none"
    assert "slice timing disabled" in capsys.readouterr().err


def test_slicetiming_disabled_when_only_some_runs_have_it():
    assert _resolve(_st_subject(slice_timing=[True, False]), []) == "none"


def test_slicetiming_kept_when_every_sidecar_has_it():
    assert _resolve(_st_subject(slice_timing=[True, True]), []) == "integrate"


def test_explicit_slicetiming_file_overrides_the_missing_sidecars():
    subj = _st_subject(slice_timing=[False, False])
    assert _resolve(subj, ["-slicetiming", "/st.1D"]) == "integrate"


def test_slicetiming_file_is_the_tpattern_for_every_run(tmp_path):
    st = tmp_path / "st.1D"
    st.write_text("0\n0.5\n")
    subj = _st_subject(slice_timing=[False])
    opt = Options(slicetiming_file=str(st), slicetiming_method="first", tr=3.2)
    s = write_script(build_plan(subj, opt), "wd", bids_root="/bids")
    assert f"-tpattern {st}" in s
    assert '-tpattern "${JSON[$k]}"' not in s


def test_global_tr_replaces_the_sidecar_tr_and_reaches_the_glm():
    subj = _st_subject(slice_timing=[True], tr=0.056)
    s = write_script(build_plan(subj, Options(tr=3.2)), "wd", bids_root="/bids")
    assert "TR[01:foo:1]=3.2" in s
    assert "0.056" not in s
    assert "-TR 3.2" in s  # ffs_reml


def test_no_global_tr_leaves_the_glm_reading_the_header():
    subj = _st_subject(slice_timing=[True], tr=2.0)
    s = write_script(build_plan(subj, Options()), "wd", bids_root="/bids")
    assert "TR[01:foo:1]=2.0" in s
    assert "-TR 2.0" not in s


def test_slicetiming_none_emits_no_timing_flags():
    subj = _st_subject(slice_timing=[False])
    s = write_script(build_plan(subj, Options(slicetiming_method="none")), "wd", bids_root="/bids")
    assert "-tpattern" not in s
    assert 'st_str=""' in s


def test_device_option_sets_the_scripts_DEVICE():
    """Every stage reads $DEVICE, so the one variable is the whole knob."""
    s = write_script(build_plan(_subject(), Options(device="cpu")), "wd", bids_root="/bids")
    assert "\nDEVICE=cpu " in s
    assert f"DEVICE={config.DEFAULT_DEVICE}\n" not in s


def test_device_flag_is_validated_and_reaches_options():
    p = build_parser()
    assert (
        p.parse_args(["-bids_dir", "/bids", "-subject", "X", "-device", "CUDA,0"]).device
        == "cuda,0"
    )
    for bad in ("gpu", "cuda,x"):
        with pytest.raises(SystemExit):
            p.parse_args(["-bids_dir", "/bids", "-subject", "X", "-device", bad])


def _minimal_bids(tmp_path):
    """One-run BIDS tree with no anat -- enough for `main()` to write a script
    (bare_bones recipe, EPI space) without hitting anatomical preflight."""
    func = tmp_path / "sub-Y/ses-01/func"
    func.mkdir(parents=True)
    mag = func / "sub-Y_ses-01_task-foo_run-1_bold.nii.gz"
    mag.write_bytes(b"")
    mag.with_suffix("").with_suffix(".json").write_text(
        '{"RepetitionTime": 2.0, "PhaseEncodingDirection": "j-"}'
    )
    return tmp_path


def test_main_prints_the_tee_command_without_exec(tmp_path, monkeypatch, capsys):
    """The generated script's run command is always printed, unprompted, as the
    last thing ffs_autoproc says -- so it's on screen right when it's needed."""
    from fastfuncstuff.cli.autoproc import main

    bids = _minimal_bids(tmp_path)
    out = tmp_path / "proc.sh"
    monkeypatch.chdir(tmp_path)
    rc = main(
        [
            "-bids_dir",
            str(bids),
            "-subject",
            "Y",
            "-recipe",
            "bare_bones",
            "-no_anat",
            "-out",
            str(out),
            "-work_dir",
            str(tmp_path / "work"),
        ]
    )
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == "  read it, edit it, then run it:"
    assert lines[-1].strip() == f"bash {out} 2>&1 | tee {out.with_suffix('.log')}"


def test_main_exec_runs_the_script_and_returns_its_status(tmp_path, monkeypatch, capsys):
    """-exec shells out to `bash OUT 2>&1 | tee OUT.log` (pipefail, so the
    script's own exit status survives the pipe) and returns that status."""
    from fastfuncstuff.cli.autoproc import main

    bids = _minimal_bids(tmp_path)
    out = tmp_path / "proc.sh"
    monkeypatch.chdir(tmp_path)

    calls = []

    class _FakeCompleted:
        returncode = 3

    def _fake_run(cmd, **kw):
        calls.append(cmd)
        return _FakeCompleted()

    monkeypatch.setattr("fastfuncstuff.cli.autoproc.subprocess.run", _fake_run)

    rc = main(
        [
            "-bids_dir",
            str(bids),
            "-subject",
            "Y",
            "-recipe",
            "bare_bones",
            "-no_anat",
            "-out",
            str(out),
            "-work_dir",
            str(tmp_path / "work"),
            "-exec",
        ]
    )
    assert rc == 3
    assert len(calls) == 1
    cmd = calls[0]
    assert cmd[0] == "bash" and cmd[1] == "-c"
    assert "set -o pipefail" in cmd[2]
    assert f"bash {shlex.quote(str(out))}" in cmd[2]
    assert f"tee {shlex.quote(str(out.with_suffix('.log')))}" in cmd[2]
    out_lines = capsys.readouterr().out.splitlines()
    assert out_lines[-1].startswith("  running: bash ")


@pytest.mark.parametrize("method", ["first", "integrate"])
def test_tzero_reaches_slice_timing_and_the_glm_sample_time(method):
    subj = _st_subject(slice_timing=[True], tr=2.0)
    s = write_script(
        build_plan(subj, Options(slicetiming_method=method, tzero=0.8)), "wd", bids_root="/bids"
    )
    assert "-tzero 0.8" in s and "-tzero 0 " not in s
    assert "-microtime_offset 0.8" in s  # ffs_reml samples the model at tzero


def test_default_tzero_zero_adds_no_glm_offset():
    subj = _st_subject(slice_timing=[True], tr=2.0)
    s = write_script(build_plan(subj, Options(slicetiming_method="first")), "wd", bids_root="/bids")
    assert "-tzero 0" in s
    assert "-microtime_offset" not in s


def test_phasereg_without_phase_proc_is_refused(tmp_path, monkeypatch, capsys):
    from fastfuncstuff.cli.autoproc import main

    bids = _minimal_bids(tmp_path)
    monkeypatch.chdir(tmp_path)
    rc = main(
        ["-bids_dir", str(bids), "-subject", "Y", "-recipe", "bare_bones", "-no_anat",
         "-phasereg", "-out", str(tmp_path / "p.sh"), "-work_dir", str(tmp_path / "w")]
    )  # fmt: skip
    assert rc != 0
    cap = capsys.readouterr()
    assert "-phasereg needs -phase_proc" in cap.out + cap.err


def test_default_device_is_cuda_only_where_a_card_exists(monkeypatch):
    """A CPU-only Linux server got DEVICE=cuda and every stage died in seconds."""
    monkeypatch.setattr(config, "DEFAULT_DEVICE", "cuda")
    monkeypatch.setattr(config, "nvidia_driver_present", lambda: True)
    assert config.default_device() == "cuda"
    monkeypatch.setattr(config, "nvidia_driver_present", lambda: False)
    assert config.default_device() == "auto"
    monkeypatch.setattr(config, "DEFAULT_DEVICE", "auto")  # the Mac default stands
    assert config.default_device() == "auto"


def test_show_plan_is_read_only(tmp_path, capsys):
    import json

    from fastfuncstuff.cli.autoproc import main

    out = tmp_path / "proc.sh"
    work = tmp_path / "results"
    dest = tmp_path / "preview.json"
    assert (
        main(
            [
                "-bids_dir",
                str(_minimal_bids(tmp_path)),
                "-subject",
                "Y",
                "-recipe",
                "bare_bones",
                "-device",
                "cpu",
                "-show_plan",
                "-save_plan",
                str(dest),
                "-work_dir",
                str(work),
                "-out",
                str(out),
                "-motsim",
                "-glm_ortvec",
                "motion",
            ]
        )
        == 0
    )
    family = json.loads(dest.read_text())["families"][0]
    assert family["runs"][0]["transforms"] == ["moco"]
    assert family["models"][0]["sources"]["motsim"] == "saved for inspection"
    assert "skipped (no events)" in capsys.readouterr().out
    assert not work.exists() and not out.exists()


def test_plan_figures_use_resolved_chain_and_escape_labels():
    from xml.etree import ElementTree

    from fastfuncstuff.autoproc import figure, report

    plan = build_plan(_subject(), Options(go_to_anat=False, locomoco=True, device="cpu"))
    details = report.describe(plan, "/bids", "project & analysis")
    details["subject"] = "subject <example>"
    root = ElementTree.fromstring(figure.svg(details))
    assert "Rigid + locomoco" in "".join(root.itertext())
    page = figure.page(details)
    assert "project &amp; analysis" in page and "subject &lt;example&gt;" in page
    assert "stage02.moco." in page


def test_project_cli_wins_and_run_defaults_do_not_leak(tmp_path):
    import json

    from fastfuncstuff.cli.autoproc import main

    _minimal_bids(tmp_path)
    project = tmp_path / "study.toml"
    project.write_text(
        'bids_dir = "."\nrecipe = "extreme"\nfinal_format = "gz"\nmoco_opts = "-twopass"\nlocomoco = false\nsession = ["02"]\n'
    )
    dest = tmp_path / "preview.json"
    assert (
        main(
            [
                "-config",
                str(project),
                "-subject",
                "Y",
                "-ses",
                "01",
                "-device",
                "cpu",
                "-show_plan",
                "-save_plan",
                str(dest),
                "-format",
                "zst",
            ]
        )
        == 0
    )
    data = json.loads(dest.read_text())
    assert data["formats"] == ["nii.zst"] * 3
    assert data["recipe"] == "extreme"
    assert data["families"][0]["runs"][0]["transforms"] == ["moco"]
    assert data["stage_options"]["moco"] == "-twopass"
    assert "-cost wls" in config.DEFAULT_OPTS["moco"]


def test_physio_options_reach_glm_stage_and_guard_resume():
    import subprocess

    from fastfuncstuff.cli.autoproc import _physio_errors

    flags = "-waveforms -resp_amplitude source -card_smooth"
    opt = Options(physio=True, stage_overrides={"physio": flags})
    assert not _physio_errors(opt, _subject(), [])
    script = write_script(build_plan(_subject(), opt), "wd", bids_root="/bids")
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    stage = script.split("== stage00: physio ==", 1)[1].split("\ndone", 1)[0]
    assert ".regs.waveforms.tsv" in stage and ".regs.options" in stage
    command = stage.split("ffs_physio", 1)[1]
    assert "-resp_amplitude source" in command and "-card_smooth" in command
    assert "-waveforms" in command and "-tzero" in command
    for invalid in ("-resp_amplitude field", "-prefix elsewhere", "-tzero 1"):
        opt.stage_overrides["physio"] = invalid
        assert _physio_errors(opt, _subject(), [])
