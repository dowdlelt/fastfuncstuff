"""site_config: one lookup order, a file that round-trips, and reruns that lose nothing."""

import os
from pathlib import Path

import pytest

from fastfuncstuff import site_config as sc
from fastfuncstuff.cli import util_config


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """An empty machine: no variables, no PATH, a home of its own, its own config file."""
    for s in sc.SETTINGS.values():
        monkeypatch.delenv(s.env, raising=False)
    monkeypatch.delenv("AFNI_ATLAS_PATH", raising=False)
    for v in ("XDG_DATA_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(v, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("sys.prefix", str(tmp_path / "env"))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("FFS_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setattr(sc, "_MATLAB_INSTALLS", (f"{tmp_path}/apps/R*/matlab",))
    real = sc._glob  # /usr/local and /opt belong to the machine running the tests
    monkeypatch.setattr(
        sc, "_glob", lambda *p: [f for f in real(*p) if f.startswith(str(tmp_path))]
    )
    monkeypatch.setattr(sc, "_package_parents", lambda name: [])
    monkeypatch.setattr(util_config, "_version", lambda key, path: "")
    return tmp_path


def _exe(p: Path) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("#!/bin/sh\n")
    p.chmod(0o755)
    return str(p)


def _file(p: Path) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()
    return str(p)


def test_order_is_environment_then_file_then_search(machine, monkeypatch):
    """mac12 2026-12-20: 32 units failed on a Linux MATLAB path and an unset FFS_TPM."""
    _exe(machine / "apps/R2024b/matlab")
    newest = _exe(machine / "apps/R2025a/matlab")
    assert sc.source("matlab") == (newest, "search")
    assert sc.configured("matlab") is None  # tools never act on a search
    on_path = _exe(machine / "bin/matlab")
    assert sc.get("matlab") == on_path
    mine = _exe(machine / "mine/matlab")
    sc.save({"matlab": mine})
    assert sc.source("matlab") == (mine, "config") and sc.configured("matlab") == mine
    monkeypatch.setenv("FFS_MATLAB", "/not/there/matlab")  # fails by name, not silently
    assert sc.source("matlab") == ("/not/there/matlab", "environment")


@pytest.mark.parametrize("tool", ["tedana", "autoflatten"])
def test_a_python_tool_is_found_in_an_environment_of_its_own(machine, tool):
    _exe(machine / f"env/envs/movies/bin/{tool}")
    own = _exe(machine / f"env/envs/py312_{tool}/bin/{tool}")
    assert sc.source(tool) == (own, "search")
    on_path = _exe(machine / f"bin/{tool}")
    assert sc.get(tool) == on_path


def test_a_configured_fireants_is_the_one_used(machine):
    from fastfuncstuff.external import locate

    _file(machine / "src/fireants/__init__.py")
    sc.save({"fireants": str(machine / "src")})
    assert locate("fireants") == str(machine / "src/fireants")


def test_a_configured_path_that_is_gone_falls_back_to_the_search(machine):
    old = _exe(machine / "old/matlab")
    found = _exe(machine / "bin/matlab")
    sc.save({"matlab": old})
    os.unlink(old)
    assert sc.source("matlab") == (found, "search")


def test_tpm_is_found_inside_spm(machine):
    spm = machine / "home/matlab_toolboxes/spm25"
    _file(spm / "spm.m")
    tpm = _file(spm / "tpm/TPM.nii")
    assert sc.get("spm") == str(spm) and sc.get("tpm") == tpm


def test_template_is_found_when_the_afni_in_use_ships_none(machine):
    """Chronos 2026-12-20: a source-built AFNI on PATH had no template beside it, and every
    MNI check failed though ~/abin still held one."""
    _exe(machine / "bin/3dinfo")
    kept = _file(machine / "home/abin" / sc.MNI_TEMPLATE)
    assert sc.find_afni_file(sc.MNI_TEMPLATE) == kept
    other = _file(machine / "t" / sc.MNI_TEMPLATE)
    sc.save({"mni_template": other})
    assert sc.find_afni_file(sc.MNI_TEMPLATE) == other


def test_file_round_trips_awkward_paths(machine):
    odd = _file(machine / 'it\'s "odd" \\ spåce/TPM.nii')
    sc.save({"tpm": odd})
    assert sc.load() == {"tpm": odd}


def test_a_broken_file_is_ignored_with_a_message(machine, capsys):
    Path(os.environ["FFS_CONFIG"]).write_text("[programs\nafni = ")
    assert sc.load() == {} and "ignoring" in capsys.readouterr().err


def test_apply_puts_the_configured_afni_first(machine, monkeypatch):
    _exe(machine / "bin/3dinfo")
    new = Path(_exe(machine / "new/3dinfo")).parent
    sc.save({"afni": str(new)})
    before = dict(os.environ)
    try:
        sc.apply_environment()
        assert os.environ["PATH"].split(os.pathsep)[0] == str(new)
        assert os.environ["FFS_AFNI_DIR"] == str(new)
        path = os.environ["PATH"]
        sc.apply_environment()  # a bench parent and its workers both apply it
        assert os.environ["PATH"] == path
    finally:
        os.environ.clear()
        os.environ.update(before)


def test_apply_never_lets_a_tool_folder_take_over_python(machine):
    _exe(machine / "env/bin/antsRegistration")
    _exe(machine / "env/bin/python3")
    sc.save({"ants": str(machine / "env/bin")})
    before = dict(os.environ)
    try:
        sc.apply_environment()
        assert os.environ["PATH"].split(os.pathsep)[-1] == str(machine / "env/bin")
    finally:
        os.environ.clear()
        os.environ.update(before)


def test_rerun_keeps_a_working_entry_unless_told(machine, capsys):
    mine = _exe(machine / "mine/matlab")
    assert util_config.main(["-set", f"matlab={mine}"]) == 0
    found = _exe(machine / "bin/matlab")
    niimath = _exe(machine / "bin/niimath")
    assert util_config.main(["-yes"]) == 0
    assert sc.load() == {"matlab": mine, "niimath": niimath}  # gap filled, choice kept
    assert f"kept; also found {found}" in capsys.readouterr().out
    assert util_config.main(["-yes", "-redetect"]) == 0
    assert sc.load()["matlab"] == found


def test_set_refuses_a_path_that_is_not_the_thing(machine, capsys):
    (machine / "empty").mkdir()
    with pytest.raises(SystemExit):
        util_config.main(["-set", f"afni={machine / 'empty'}"])
    assert "3dinfo" in capsys.readouterr().err
    assert not Path(os.environ["FFS_CONFIG"]).exists()


def test_dry_run_and_show_write_nothing(machine):
    _exe(machine / "bin/matlab")
    util_config.main(["-dry_run"])
    util_config.main(["-show"])
    assert not Path(os.environ["FFS_CONFIG"]).exists()


def test_segment_takes_the_configured_tpm(machine):
    from fastfuncstuff.cli.segment import parse_args

    with pytest.raises(SystemExit):
        parse_args(["-input", "t1.nii", "-prefix", "o"])
    tpm = _file(machine / "TPM.nii")
    sc.save({"tpm": tpm})
    assert parse_args(["-input", "t1.nii", "-prefix", "o"]).tpm == tpm
    assert parse_args(["-input", "t1.nii", "-prefix", "o", "-tpm", "x.nii"]).tpm == "x.nii"


def test_set_takes_the_folder_or_the_program(machine, capsys):
    """2026-12-21: afni wants its folder and niimath its binary; nobody should have to know."""
    afni = _exe(machine / "abin/3dinfo")
    fsl = machine / "fsl"
    _file(fsl / "etc/fslversion")
    mcflirt = _exe(fsl / "share/fsl/bin/mcflirt")
    niimath = _exe(machine / "nii/niimath")
    tpm = _file(machine / "spm25/tpm/TPM.nii")
    sets = [
        f"afni={afni}",
        f"fsl={mcflirt}",
        f"niimath={machine / 'nii'}",
        f"tpm={machine / 'spm25'}",
    ]
    assert util_config.main(["-set", *sets]) == 0
    assert sc.load() == {
        "afni": str(machine / "abin"), "fsl": str(fsl), "niimath": niimath, "tpm": tpm
    }  # fmt: skip
    with pytest.raises(SystemExit):
        util_config.main(["-set", f"niimath={machine / 'abin'}"])
    assert "niimath wants a program" in capsys.readouterr().err
