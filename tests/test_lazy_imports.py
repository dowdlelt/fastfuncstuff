"""Regression tests for lazy subpackage exports and torch-free CLI startup."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest


def _import_probe(code: str) -> set[str]:
    """Run ``code`` in a fresh interpreter and return imported top-level/submodule names."""
    probe = (
        f"{code}\n"
        "import sys\n"
        "print('\\n'.join(sorted(sys.modules)))\n"
    )
    out = subprocess.check_output([sys.executable, "-c", probe], text=True)
    return set(out.splitlines())


def test_cli_utils_is_torch_free() -> None:
    mods = _import_probe("import fastfuncstuff.cli_utils")
    assert "torch" not in mods
    assert "scipy" not in mods
    assert "matplotlib" not in mods


def test_cli_autoproc_is_torch_free() -> None:
    mods = _import_probe("import fastfuncstuff.cli.autoproc")
    assert "torch" not in mods
    assert "matplotlib" not in mods


def test_cli_info_is_nibabel_and_torch_free() -> None:
    mods = _import_probe("import fastfuncstuff.cli.info")
    assert "torch" not in mods
    assert "nibabel" not in mods


def test_denoise_subpackage_does_not_eagerly_import_nordic() -> None:
    mods = _import_probe("import fastfuncstuff.denoise")
    assert "fastfuncstuff.denoise.nordic" not in mods
    assert "scipy.signal" not in mods


def test_decomposition_subpackage_does_not_eagerly_import_icasso() -> None:
    mods = _import_probe("import fastfuncstuff.decomposition")
    assert "fastfuncstuff.decomposition.icasso" not in mods
    assert "scipy.cluster" not in mods


@pytest.mark.parametrize(
    "pkg_name",
    [
        "fastfuncstuff.autoproc",
        "fastfuncstuff.complex_me",
        "fastfuncstuff.decomposition",
        "fastfuncstuff.denoise",
        "fastfuncstuff.dynamics",
        "fastfuncstuff.glm",
        "fastfuncstuff.laminar",
        "fastfuncstuff.otalign",
        "fastfuncstuff.phasereg",
        "fastfuncstuff.simulation",
        "fastfuncstuff.waves",
    ],
)
def test_lazy_subpackage_exports_resolve(pkg_name: str) -> None:
    pkg = importlib.import_module(pkg_name)
    assert hasattr(pkg, "__all__")
    for name in pkg.__all__:
        assert getattr(pkg, name) is not None
    with pytest.raises(AttributeError):
        _ = pkg.__definitely_not_an_export__
