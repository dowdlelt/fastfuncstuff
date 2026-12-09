"""ffs_single forwards flags it does not own to the stages that have them."""

import pytest

from fastfuncstuff.cli import single


@pytest.fixture(scope="module")
def parsers():
    return single._stage_parsers()


def _run(monkeypatch, tmp_path, *extra):
    calls = {}

    def fake_stage(module, argv):
        calls[module.rsplit(".", 1)[-1]] = argv
        return 0.0

    monkeypatch.setattr(single, "_stage", fake_stage)
    (tmp_path / "a.nii").touch()
    (tmp_path / "a.tsv").touch()
    base = ["-input", str(tmp_path / "a.nii"), "-events", str(tmp_path / "a.tsv")]
    base += ["-prefix", str(tmp_path / "s")]
    single.main([*base, *extra])
    return calls


def test_shared_design_flag_reaches_every_stage(monkeypatch, tmp_path):
    """-round_durations was rejected outright, so the design could not be matched
    to the standalone runs; now one flag sets it for all three."""
    calls = _run(monkeypatch, tmp_path, "-round_durations", "0", "-event_ignore", "fix", "null")
    for stage in ("hrfopt", "denoise", "ridge"):
        argv = calls[stage]
        i = argv.index("-round_durations")
        assert argv[i + 1] == "0"
        j = argv.index("-event_ignore")
        assert argv[j + 1 : j + 3] == ["fix", "null"]


def test_flag_goes_only_to_stages_that_have_it(parsers):
    only = {s for s, p in parsers.items() if "-zero_event" in p._option_string_actions}
    assert only and only != set(parsers)
    routed = single.route_extra_flags(["-zero_event", "x"], parsers)
    assert {s for s, argv in routed.items() if argv} == only


def test_per_stage_opts_come_last_and_stay_in_their_stage(monkeypatch, tmp_path):
    calls = _run(monkeypatch, tmp_path, "-denoise_opts", "-brainthresh 95 0.2")
    argv = calls["denoise"]
    # After ffs_single's own -brainthresh 99 0.1, so argparse keeps the user's.
    last = len(argv) - 1 - argv[::-1].index("-brainthresh")
    assert argv[last + 1 : last + 3] == ["95", "0.2"]
    assert "-brainthresh" not in calls["ridge"]


def test_unknown_and_wiring_flags_are_refused(monkeypatch, tmp_path, parsers):
    with pytest.raises(SystemExit, match="not a flag"):
        single.route_extra_flags(["-no_such_flag", "1"], parsers)
    with pytest.raises(SystemExit, match="set by ffs_single"):
        single.route_extra_flags(["-hrf_opt", "x"], parsers)
    with pytest.raises(SystemExit, match="set by ffs_single"):
        _run(monkeypatch, tmp_path, "-ridge_opts", "-denoise other")


def test_negative_value_and_twin_spelling(parsers):
    routed = single.route_extra_flags(["-round-durations", "-1"], parsers)
    assert routed["ridge"] == ["-round-durations", "-1"]


def test_unexpanded_pattern_is_named_before_anything_runs(monkeypatch, tmp_path):
    """fish passes run-{01..12}.nii.gz through literally; the old message was only
    '1 runs but 12 events files', after the flag routing had already printed."""
    monkeypatch.setattr(single, "_stage", lambda *a: pytest.fail("a stage ran"))
    (tmp_path / "e.tsv").touch()
    lit = str(tmp_path / "run-{01..12}.nii.gz")
    with pytest.raises(SystemExit, match=r"no such file: .*run-\{01\.\.12\}[\s\S]*not expanded"):
        single.main(
            ["-input", lit, "-events", str(tmp_path / "e.tsv"), "-prefix", str(tmp_path / "p")]
        )
