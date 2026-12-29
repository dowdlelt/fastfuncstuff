"""Where this machine keeps the outside things ffs uses: AFNI, FSL, MATLAB, SPM's TPM, ...

One file, ``~/.config/fastfuncstuff/config.toml`` (``$XDG_CONFIG_HOME`` respected),
written by ``ffs_util_config`` and safe to edit by hand. Every lookup goes in one order:

    command-line flag  >  environment variable  >  config file  >  search

The environment stays above the file so one job can still point elsewhere. Tools ask
:func:`configured` (never searches, so a result does not depend on what happens to be
installed); the benchmark and the demo, which only want to find a reference program, ask
:func:`get`. ``FFS_CONFIG`` names another file, or ``none`` for no file.

Standard library only and nothing read at import: every CLI can afford to import it.
"""

from __future__ import annotations

import functools
import glob
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

MNI_TEMPLATE = "MNI152_2009_template_SSW.nii.gz"


@dataclass(frozen=True)
class Setting:
    key: str
    section: str
    env: str  # the variable that overrides the file
    kind: str  # dir | exe | file | place (a folder that need not exist yet)
    what: str
    signature: tuple[str, ...] = ()  # a dir is right when it holds one of these


# what to give for each kind, as shown to the user
KIND = {"dir": "folder", "exe": "program", "file": "file", "place": "folder"}

SETTINGS: dict[str, Setting] = {
    s.key: s
    for s in (
        Setting("afni", "programs", "FFS_AFNI_DIR", "dir",
                "AFNI's folder of programs (abin)", ("3dinfo",)),
        Setting("fsl", "programs", "FSLDIR", "dir", "FSL's folder", ("etc/fslversion",)),
        Setting("ants", "programs", "FFS_ANTS_DIR", "dir",
                "ANTs' folder of programs", ("antsRegistration",)),
        Setting("freesurfer", "programs", "FREESURFER_HOME", "dir",
                "FreeSurfer's folder", ("SetUpFreeSurfer.sh", "bin/recon-all")),
        Setting("matlab", "programs", "FFS_MATLAB", "exe", "the matlab program"),
        Setting("niimath", "programs", "FFS_BENCH_NIIMATH", "exe", "the niimath program"),
        Setting("tedana", "programs", "FFS_TEDANA", "exe", "the tedana program"),
        Setting("autoflatten", "programs", "FFS_AUTOFLATTEN", "exe",
                "the autoflatten program"),
        Setting("fireants", "programs", "FFS_FIREANTS_DIR", "dir",
                "the folder holding FireANTs' fireants package", ("fireants/__init__.py",)),
        Setting("romeo", "programs", "ROMEO_PATH", "exe", "the ROMEO phase unwrapper"),
        Setting("glmsingle_python", "programs", "FFS_GLMSINGLE_PYTHON", "exe",
                "a python with GLMsingle installed"),
        Setting("spm", "matlab_toolboxes", "FFS_SPM_DIR", "dir", "SPM's folder", ("spm.m",)),
        Setting("nordic", "matlab_toolboxes", "NORDIC_MATLAB_PATH", "dir",
                "the NORDIC_Raw folder", ("NIFTI_NORDIC.m",)),
        Setting("analyzeprf", "matlab_toolboxes", "ANALYZEPRF_DIR", "dir",
                "the analyzePRF folder", ("analyzePRF.m",)),
        Setting("tpm", "files", "FFS_TPM", "file", "SPM's tissue priors, TPM.nii"),
        Setting("mni_template", "files", "FFS_MNI_TEMPLATE", "file",
                f"AFNI's {MNI_TEMPLATE}"),
        Setting("subjects_dir", "folders", "SUBJECTS_DIR", "dir", "FreeSurfer subjects"),
        Setting("benchmark_data", "folders", "FFS_BENCHMARK_DATA_DIR", "place",
                "benchmark test data"),
        Setting("bench_root", "folders", "FFS_BENCH_ROOT", "place",
                "benchmark worklist, cache and units"),
        Setting("demo_cache", "folders", "FFS_DEMO_CACHE", "place", "ffs_demo's downloads"),
    )
}  # fmt: skip


# ---------------------------------------------------------------- the file


def config_path() -> Path | None:
    env = os.environ.get("FFS_CONFIG", "").strip()
    if env:
        return None if env.lower() == "none" else Path(env).expanduser()
    root = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(root).expanduser() / "fastfuncstuff" / "config.toml"


@functools.lru_cache(maxsize=4)
def _parse(path: str, mtime_ns: int, size: int) -> dict[str, str]:
    import tomllib

    try:
        doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        # a typo in this file must not stop a tool that may not need it
        print(f"fastfuncstuff: ignoring {path}: {exc}", file=sys.stderr)
        return {}
    out = {}
    for s in SETTINGS.values():
        table = doc.get(s.section)
        v = table.get(s.key) if isinstance(table, dict) else None
        if isinstance(v, str) and v.strip():
            out[s.key] = os.path.expanduser(os.path.expandvars(v.strip()))
    return out


def load() -> dict[str, str]:
    """``{key: value}`` from the file; ``{}`` without one. Reread when it changes, so a
    long-lived worker follows an edit."""
    p = config_path()
    if p is None:
        return {}
    try:
        st = p.stat()
    except OSError:
        return {}
    return _parse(str(p), st.st_mtime_ns, st.st_size)


def render(values: dict[str, str]) -> str:
    lines = [
        "# Where this machine keeps what fastfuncstuff uses. Written by ffs_util_config;",
        "# edit freely, or rerun it when something moves. The environment variable named",
        "# beside each entry overrides it. FOLDER, PROGRAM or FILE says what to point at.",
    ]
    section = None
    for s in SETTINGS.values():
        if s.section != section:
            section = s.section
            lines += ["", f"[{section}]"]
        lines.append(f"# {KIND[s.kind].upper()}: {s.what} (${s.env})")
        v = values.get(s.key)
        # JSON's string escapes are a subset of TOML's basic strings
        lines.append(f"{s.key} = {json.dumps(v, ensure_ascii=False)}" if v else f'# {s.key} = ""')
    return "\n".join(lines) + "\n"


def save(values: dict[str, str]) -> Path:
    p = config_path()
    if p is None:
        raise ValueError("FFS_CONFIG=none: there is no config file to write")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp{os.getpid()}")
    tmp.write_text(render(values), encoding="utf-8")
    tmp.replace(p)
    return p


# ---------------------------------------------------------------- lookups


def valid(key: str, value: str | None) -> bool:
    """Whether ``value`` really is what ``key`` names, on this machine, now."""
    s = SETTINGS[key]
    if not value:
        return False
    p = Path(value)
    if s.kind == "place":
        return True
    if s.kind == "file":
        return p.is_file()
    if s.kind == "exe":
        return p.is_file() and os.access(p, os.X_OK)
    return p.is_dir() and (not s.signature or any((p / f).exists() for f in s.signature))


def coerce(key: str, value: str) -> str:
    """``value`` as the kind of path ``key`` wants: a program given for a folder becomes the
    folder holding it (``~/abin/afni`` -> ``~/abin``), a folder given for a program or file
    the one inside it. Unchanged when neither fits, so the caller can refuse it by name."""
    if valid(key, value):
        return value
    s, p = SETTINGS[key], Path(value)
    if s.kind == "dir":
        tries = [p.parent, p.parent.parent, *p.parents[2:4]] if p.is_file() else []
    else:
        names = {"tpm": ("TPM.nii", "tpm/TPM.nii"), "mni_template": (MNI_TEMPLATE,),
                 "glmsingle_python": ("bin/python", "python")}  # fmt: skip
        tries = [p / n for n in names.get(key, (key, f"bin/{key}"))]
    return next((str(t) for t in tries if valid(key, str(t))), value)


def source(key: str) -> tuple[str | None, str]:
    """``(value, where it came from)``: environment, config, search or missing."""
    env = os.environ.get(SETTINGS[key].env, "").strip()
    if env:  # taken as given: a wrong path should fail by name, not be papered over
        return os.path.expanduser(env), "environment"
    v = load().get(key)
    if valid(key, v):
        return v, "config"
    found = next(iter(candidates(key)), None)
    return (found, "search") if found else (None, "missing")


def configured(key: str) -> str | None:
    """The environment's or the config file's value; never a search."""
    env = os.environ.get(SETTINGS[key].env, "").strip()
    if env:
        return os.path.expanduser(env)
    v = load().get(key)
    return v if valid(key, v) else None


def get(key: str) -> str | None:
    """The value to use, searching the usual places when nobody named one."""
    return source(key)[0]


# ---------------------------------------------------------------- the search

_MATLAB_INSTALLS = ("/Applications/MATLAB_R*.app/bin/matlab", "/usr/local/MATLAB/R*/bin/matlab",
                    "/opt/MATLAB/R*/bin/matlab")  # fmt: skip
# folders people keep MATLAB toolboxes in, under the home folder
_TOOLBOX_ROOTS = ("Dropbox/Resources/code/matlab_toolboxes", "matlab_toolboxes",
                  "*/matlab_toolboxes", "Documents/MATLAB", "MATLAB", "matlab", "toolboxes", "")  # fmt: skip


def _on_path(exe: str) -> list[Path]:
    """Every copy of ``exe`` on PATH, first match first (``shutil.which`` gives only one)."""
    out = []
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = Path(d) / exe
        if d and p.is_file() and os.access(p, os.X_OK):
            out.append(p)
    return out


def _glob(*patterns: str) -> list[str]:
    """Matches per pattern, the highest version (last by name) first."""
    return [p for pat in patterns for p in sorted(glob.glob(os.path.expanduser(pat)), reverse=True)]


def _package_parents(name: str) -> list[str]:
    """The folders this python would import package ``name`` from."""
    from importlib.util import find_spec

    spec = find_spec(name)
    places = spec.submodule_search_locations if spec is not None else None
    return [str(Path(d).parent) for d in places or ()]


def _toolbox(*names: str) -> list[str]:
    # not resolved: the paths enter the reference store's keys as written
    home = Path.home()
    beside = [str(Path(v).parent) for k in ("spm", "nordic", "analyzeprf") if (v := configured(k))]
    roots = beside + [r for pat in _TOOLBOX_ROOTS for r in _glob(str(home / pat))]
    return [p for r in roots for n in names for p in _glob(f"{glob.escape(r)}/{n}")]


def _afni_dirs() -> list[str]:
    dirs = [str(p.parent) for exe in ("afni", "3dinfo") for p in _on_path(exe)]
    return dirs + _glob("~/abin", "~/afni/abin", "/usr/local/abin", "/opt/abin", "/opt/afni")


def _data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "fastfuncstuff"


def downloaded_tpm() -> Path:
    """Where ``ffs_util_config -fetch_tpm`` puts SPM's priors."""
    return _data_home() / "TPM.nii"


def _search(key: str) -> list[str]:
    if key == "afni":
        return _afni_dirs()
    if key == "fsl":  # share/fsl/bin in new installs, bin in old: climb to the root
        up = [str(d) for p in _on_path("mcflirt") for d in p.parents]
        return up + _glob("~/fsl", "/usr/local/fsl", "/opt/fsl", "/usr/share/fsl/*")
    if key == "ants":
        return [str(p.parent) for p in _on_path("antsRegistration")] + _glob(
            "~/ants/bin", "~/ANTs/bin", "/opt/ANTs/bin", "/opt/ants/bin", "/usr/local/ants/bin"
        )
    if key == "freesurfer":
        return [str(p.parent.parent) for p in _on_path("recon-all")] + _glob(
            "/usr/local/freesurfer", "/usr/local/freesurfer/*", "/Applications/freesurfer",
            "/Applications/freesurfer/*", "/opt/freesurfer", "~/freesurfer"
        )  # fmt: skip
    if key == "matlab":
        return [str(p) for p in _on_path("matlab")] + _glob(*_MATLAB_INSTALLS)
    if key in ("niimath", "romeo"):
        return [str(p) for p in _on_path(key)]
    if key in (
        "glmsingle_python",
        "tedana",
        "autoflatten",
    ):  # they often live in an environment of their own
        prefix = Path(sys.prefix)
        envs = prefix.parent if prefix.parent.name == "envs" else prefix / "envs"
        if key != "glmsingle_python":
            return [str(p) for p in _on_path(key)] + _glob(
                f"{prefix}/bin/{key}", f"{envs}/*{key}*/bin/{key}", f"{envs}/*/bin/{key}"
            )
        return _glob(f"{envs}/py312_glmsingle/bin/python", f"{envs}/*glmsingle*/bin/python")
    if key == "fireants":
        return _package_parents("fireants")
    if key == "spm":
        tpm = configured("tpm")
        return ([str(Path(tpm).parent.parent)] if tpm else []) + _toolbox("spm[0-9]*", "spm")
    if key == "nordic":
        return _toolbox("NORDIC_Raw", "NORDIC*")
    if key == "analyzeprf":
        return _toolbox("analyzePRF", "analyzePRF*")
    if key == "tpm":
        spm = get("spm")
        cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        demo = configured("demo_cache") or f"{cache}/ffs_demo"
        return ([f"{spm}/tpm/TPM.nii"] if spm else []) + [
            str(downloaded_tpm()), f"{demo}/spm_tpm/TPM.nii"
        ]  # fmt: skip
    if key == "mni_template":
        return [f"{d}/{MNI_TEMPLATE}" for d in _afni_data_dirs()]
    return []  # folders: only the user knows


def candidates(key: str) -> list[str]:
    """Every place on this machine that holds what ``key`` names, best first."""
    return [p for p in dict.fromkeys(_search(key)) if valid(key, p)]


def _afni_data_dirs() -> list[str]:
    """Where AFNI's own data files may be: a build from source has none beside its programs,
    so an older abin still matters."""
    dirs = [configured("afni")]
    if t := configured("mni_template"):
        dirs.append(str(Path(t).parent))
    dirs += [d for d in _afni_dirs()] + [str(Path(d).resolve()) for d in _afni_dirs()]
    dirs += [os.path.expanduser(d) for d in os.environ.get("AFNI_ATLAS_PATH", "").split(":")]
    dirs.append(str(Path.home() / ".afni" / "atlases"))
    return [d for d in dict.fromkeys(dirs) if d]


def find_afni_file(name: str) -> str | None:
    """A file AFNI ships (a template, the refacer shell): the configured one, else beside
    AFNI's programs, else where ``@FindAfniDsetPath`` also looks."""
    if name == MNI_TEMPLATE and (t := configured("mni_template")):
        return t
    return next((f"{d}/{name}" for d in _afni_data_dirs() if (Path(d) / name).is_file()), None)


# ---------------------------------------------------------------- for runners


def apply_environment() -> None:
    """Hand the settings to programs this process starts: each variable not already set,
    and the AFNI, FSL and ANTs folders on PATH. For the benchmark and the demo, whose
    checks call reference programs by bare name."""
    for s in SETTINGS.values():
        if s.section != "folders" and not os.environ.get(s.env) and (v := get(s.key)):
            os.environ[s.env] = v
    if os.environ.get("FSLDIR"):
        os.environ.setdefault("FSLOUTPUTTYPE", "NIFTI_GZ")
    if not shutil.which("matlab") and (m := os.environ.get("FFS_MATLAB")):
        if Path(m).name == "matlab":  # the old stages call it by name
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(Path(m).parent)
    for key, probe, subs in (("afni", "3dinfo", ("",)), ("ants", "antsRegistration", ("",)),
                             ("fsl", "mcflirt", ("share/fsl/bin", "bin"))):  # fmt: skip
        root = os.environ.get(SETTINGS[key].env)
        d = next((Path(root) / b for b in subs if (Path(root) / b / probe).exists()), None) if root else None  # fmt: skip
        here = shutil.which(probe)
        if d is None or (here and Path(here).parent.resolve() == d.resolve()):
            continue
        path = os.environ.get("PATH", "")
        # a folder with its own python (a conda env, /usr/local/bin) must not take over ours
        shared = any((d / n).exists() for n in ("python", "python3"))
        os.environ["PATH"] = os.pathsep.join([path, str(d)] if shared else [str(d), path])
