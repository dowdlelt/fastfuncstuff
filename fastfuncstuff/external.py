"""Other people's registration programs as engines inside ours.

An engine only *estimates*: 3dvolreg, 3dAllineate, niimath, FireANTs, SynthMorph, 3dQwarp or
ANTs find the motion, the matrix or the warp, and what they report becomes the one convention
the rest of the toolbox reads (AFNI's: base -> source, DICOM mm, the de-obliqued frame).
The images are then resampled by the calling tool. So a step's files keep their names and
meaning whichever engine ran it, and a matrix from one can sit in a chain with a warp from
another.

Images reach the engines as plain float32 .nii in a temporary folder: none of them reads
.nii.zst, and only AFNI's read sub-brick selectors. What was handed over is exactly what our
own estimator would have been given (volumes dropped, echoes averaged, spikes repaired).
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])  # RAS <-> LPS (= DICOM), its own inverse


class ExternalToolError(RuntimeError):
    """An engine is missing or failed; the message is meant for the user as it is."""


@dataclass(frozen=True)
class Engine:
    name: str  # as typed after -engine
    program: str  # an executable; for FireANTs a python package
    setting: str  # ffs_util_config entry that locates it
    threads: bool = True  # False: one core however many it is given


ENGINES = {
    e.name: e
    for e in (
        Engine("3dvolreg", "3dvolreg", "afni", threads=False),
        Engine("3dAllineate", "3dAllineate", "afni"),
        Engine("3dQwarp", "3dQwarp", "afni"),
        Engine("niimath", "niimath", "niimath"),
        Engine("ants", "antsRegistration", "ants"),
        Engine("fireants", "fireants", "fireants"),
        Engine("synthmorph", "mri_synthmorph", "freesurfer"),
        Engine("tedana", "tedana", "tedana", threads=False),
    )
}
MOTION_ENGINES = ("3dvolreg", "niimath")
LINEAR_ENGINES = ("3dAllineate", "niimath", "fireants", "synthmorph")
WARP_ENGINES = ("fireants", "3dQwarp", "ants", "synthmorph")


def locate(engine: str) -> str | None:
    """The engine's program (for FireANTs its package folder), or None when not installed."""
    from . import site_config

    e = ENGINES[engine]
    where = site_config.get(e.setting)
    if engine == "fireants":
        ok = where and (Path(where) / "fireants" / "__init__.py").is_file()
        return str(Path(where) / "fireants") if where and ok else None
    if where:
        p = Path(where)
        for cand in (p, p / e.program, p / "bin" / e.program):
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return shutil.which(e.program)


def require(engine: str) -> str:
    path = locate(engine)
    if path is None:
        e = ENGINES[engine]
        fix = f"ffs_util_config -set {e.setting}=/path/to/it"
        if engine == "fireants":
            fix = "install that python package beside fastfuncstuff, or " + fix
        raise ExternalToolError(f"-engine {engine}: {e.program} was not found here; {fix}")
    return path


def run_program(
    cmd: Sequence[str | Path],
    cwd: Path,
    threads: int,
    verb: int = 1,
    extra_env: dict[str, str] | None = None,
) -> str:
    """Run one engine command; its output, or an error carrying the end of it."""
    argv = [str(c) for c in cmd]
    if verb >= 1:
        print("  Engine: " + shlex.join([Path(argv[0]).name, *argv[1:]]))
    from .benchmark.workers import thread_env

    env = {
        **os.environ,
        **thread_env(threads),
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": str(threads),
        "AFNI_DONT_LOGFILE": "YES",
        "AFNI_NIFTI_TYPE_WARN": "NO",
        "AFNI_AUTOGZIP": "NO",
        "FSLOUTPUTTYPE": "NIFTI",
        **(extra_env or {}),
    }
    if Path(argv[0]).name == "mri_synthmorph":  # it finds its python and weights by this
        env["FREESURFER_HOME"] = str(Path(argv[0]).parents[1])
        env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    r = subprocess.run(
        argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace",
    )  # fmt: skip
    if verb >= 2:
        print(r.stdout)
    if r.returncode != 0:
        tail = "\n    ".join(r.stdout.strip().splitlines()[-8:])
        raise ExternalToolError(f"{Path(argv[0]).name} exited {r.returncode}:\n    {tail}")
    return r.stdout


def _made(path: Path, engine: str, said: str) -> Path:
    # AFNI programs can print an error and still exit 0
    if not path.exists() or path.stat().st_size == 0:
        tail = "\n    ".join(said.strip().splitlines()[-8:])
        raise ExternalToolError(f"{engine} wrote no {path.name}:\n    {tail}")
    return path


def write_plain(data, path: Path, affine: np.ndarray, tr: float = 1.0) -> Path:
    """(z, y, x) or (t, z, y, x) data as an uncompressed float32 NIfTI."""
    import nibabel as nib
    import torch

    if isinstance(data, torch.Tensor):
        data = data.detach().to("cpu", torch.float32).numpy()
    arr = np.asarray(data, dtype=np.float32)
    img = nib.Nifti1Image(arr.T, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    img.header.set_xyzt_units("mm", "sec")
    if arr.ndim == 4:  # only tedana's report uses the TR, but a 0 one is refused
        img.header.set_zooms((*img.header.get_zooms()[:3], tr))
    nib.save(img, str(path))
    return path


# ------------------------------------------------------------------ conventions


def world_to_aff12(m: np.ndarray, base_affine: np.ndarray, source_affine: np.ndarray) -> np.ndarray:
    """A fixed-world -> moving-world map (NIfTI RAS mm) as AFNI's base -> source aff12, which
    works in each dataset's cardinal (de-obliqued) frame and in DICOM RAI."""
    from .io.dsetinfo import cardinal_affine

    cb, cs = cardinal_affine(base_affine), cardinal_affine(source_affine)
    ras = cs @ np.linalg.inv(source_affine) @ m @ base_affine @ np.linalg.inv(cb)
    return _LPS @ ras @ _LPS


def niimath_json_to_aff12(path, base_affine: np.ndarray, source_affine: np.ndarray) -> np.ndarray:
    """niimath -allineate -savemat (fixed world -> moving world, true NIfTI RAS mm) as AFNI's
    base -> source aff12. On an oblique EPI the two frames differ by the obliquity (37 degrees
    on ds000030 sub-50056), so a plain axis flip is not enough."""
    m = np.asarray(json.loads(Path(path).read_text())["fixed_to_moving"], dtype=float)
    return world_to_aff12(m, base_affine, source_affine)


def lta_to_aff12(path, base_affine: np.ndarray, source_affine: np.ndarray) -> np.ndarray:
    """A FreeSurfer .lta of the source moved to the base (type 1, RAS mm to RAS mm) as AFNI's
    base -> source aff12: the other direction, so inverted."""
    lines = Path(path).read_text().splitlines()
    kind = next((ln.split("=")[1].split()[0] for ln in lines if ln.startswith("type")), None)
    at = next((i for i, ln in enumerate(lines) if ln.split() == ["1", "4", "4"]), None)
    if kind != "1" or at is None:
        raise ValueError(f"{path}: expected one RAS-to-RAS matrix (LTA type 1), got type {kind}")
    m = np.array([[float(v) for v in ln.split()] for ln in lines[at + 1 : at + 5]])
    return world_to_aff12(np.linalg.inv(m), base_affine, source_affine)


def itk_to_afni_warp(
    itk_path: str,
    out_path: str,
    affine: np.ndarray | None = None,
    crop: tuple[slice, slice, slice] | None = None,
) -> None:
    """An ITK displacement field, stored (x, y, z, 1, 3) in LPS mm, as AFNI's three
    sub-bricks of DICOM mm: the same numbers. ``affine``: the header to write instead, when
    the images were handed to ITK de-obliqued and the dataset is not. ``crop``: the (x, y, z)
    block to keep, which ``affine`` then describes."""
    import nibabel as nib

    img = nib.Nifti1Image.from_filename(itk_path)
    d = np.asarray(img.dataobj, dtype=np.float32)
    if d.ndim != 5 or d.shape[3:] != (1, 3):
        raise ValueError(f"{itk_path}: expected an ITK (x, y, z, 1, 3) field, got {d.shape}")
    d = d[:, :, :, 0, :]
    if crop is not None:
        d = d[crop]
    aff = img.affine if affine is None else affine
    out = nib.Nifti1Image(d, aff)
    out.header.set_qform(aff, code=int(img.header["qform_code"]) or 1)
    out.header.set_sform(aff, code=int(img.header["sform_code"]) or 1)
    nib.save(out, out_path)


# ------------------------------------------------------------------ motion


# as the benchmark runs them
MOTION_DEFAULTS = {"3dvolreg": "-heptic", "niimath": ""}


def estimate_motion(
    engine: str,
    series,
    affine: np.ndarray,
    base,
    *,
    threads: int,
    twopass: bool = False,
    opts: Sequence[str] | None = None,
    verb: int = 1,
) -> np.ndarray:
    """Per-volume rigid motion of ``series`` (t, z, y, x) onto ``base``, a volume index or a
    (z, y, x) image on the same grid: (t, 4, 4) DICOM base -> source matrices."""
    from .processing.affine import read_aff12_rows
    from .processing.ffs_moco import afni_motion_to_dicom_matrix

    exe = require(engine)
    words = shlex.split(MOTION_DEFAULTS[engine]) if opts is None else list(opts)
    nt, grid = series.shape[0], tuple(series.shape[1:])
    with tempfile.TemporaryDirectory(prefix="ffs_engine_") as tmp:
        d = Path(tmp)
        src = write_plain(series, d / "series.nii", affine)
        if isinstance(base, int):
            ref = str(base)
        else:
            if tuple(base.shape) != grid:
                raise ExternalToolError(
                    f"-engine {engine}: the base {tuple(base.shape)} is not on the series' "
                    f"grid {grid}"
                )
            ref = str(write_plain(base, d / "base.nii", affine))
        if engine == "3dvolreg":
            out = d / "motion.aff12.1D"
            said = run_program(
                [exe, "-prefix", "NULL", "-base", ref, "-1Dmatrix_save", out,
                 *(["-twopass"] if twopass else []), *words, src],
                d, 1, verb,
            )  # fmt: skip
            m = read_aff12_rows(_made(out, engine, said))
        else:
            out = d / "motion.1D"
            said = run_program(
                [exe, src, "-p", str(threads), "-moco", "-ref", ref, *words, "-estimate", out],
                d, threads, verb,
            )  # fmt: skip
            motion = np.loadtxt(_made(out, engine, said), comments="#", ndmin=2)
            m = np.stack([afni_motion_to_dicom_matrix(r, affine, grid) for r in motion])
        if len(m) != nt or not np.isfinite(m).all():
            raise ExternalToolError(f"{engine} gave {len(m)} poses for {nt} volumes")
        return m


# ------------------------------------------------------------------ one matrix

# ffs_allineate's transform -> each engine's word for it
_WARP_WORD = {
    "3dAllineate": {
        "rigid": ["-warp", "shift_rotate"],
        "srs": ["-warp", "shift_rotate_scale"],
        "epi": ["-EPI"],
        "affine": ["-warp", "affine_general"],
    },
    "niimath": {"rigid": ["-warp", "shr"], "srs": ["-warp", "srs"], "affine": ["-warp", "aff"]},
    "synthmorph": {"rigid": ["-m", "rigid"], "affine": ["-m", "affine"]},
}
_NIIMATH_COSTS = {"ls", "lpa", "lpc", "hel", "nmi"}


def estimate_linear(
    engine: str,
    base,
    source,
    base_affine: np.ndarray,
    source_affine: np.ndarray,
    *,
    transform: str = "rigid",  # rigid | srs | epi | affine
    cost: str | None = None,  # None: the engine's own default
    shared: Sequence[str] = (),  # flags 3dAllineate spells as ffs_allineate does
    opts: Sequence[str] = (),
    threads: int = 1,
    device=None,
    verb: int = 1,
) -> np.ndarray:
    """One base -> source matrix (4 x 4, DICOM mm) between two (z, y, x) images."""
    exe = require(engine)
    if engine == "fireants":
        if transform not in ("rigid", "affine") or cost or opts:
            raise ExternalToolError(
                "-engine fireants: -rigid or -affine, on its own local correlation; "
                "no -cost or -engine_opts"
            )
        with _quiet(verb):
            return _fireants_linear(
                base, source, base_affine, source_affine, transform, device, verb
            )
    words = _WARP_WORD[engine].get(transform)
    if words is None:
        raise ExternalToolError(f"-engine {engine} has no {transform} transform")
    if engine == "synthmorph" and cost is not None:
        raise ExternalToolError("-engine synthmorph is a trained network and has no -cost")
    if engine == "niimath" and cost is not None and cost not in _NIIMATH_COSTS:
        raise ExternalToolError(
            f"-engine niimath has no -cost {cost}; choose {', '.join(sorted(_NIIMATH_COSTS))}, "
            "or leave -cost out for its own default"
        )
    with tempfile.TemporaryDirectory(prefix="ffs_engine_") as tmp:
        d = Path(tmp)
        b = write_plain(base, d / "base.nii", base_affine)
        s = write_plain(source, d / "source.nii", source_affine)
        if engine == "synthmorph":
            out = d / "al.lta"
            said = run_program(
                [exe, "register", *words, "-j", str(threads), *opts, "-t", out, s, b],
                d, threads, verb,
            )  # fmt: skip
            return lta_to_aff12(_made(out, engine, said), base_affine, source_affine)
        cost_words = [] if cost is None else ["-cost", cost]
        if engine == "3dAllineate":
            out = d / "al.aff12.1D"
            said = run_program(
                [exe, "-base", b, "-source", s, "-prefix", "NULL", "-1Dmatrix_save", out,
                 *words, *cost_words, *shared, *opts],
                d, threads, verb,
            )  # fmt: skip
            from .processing.affine import read_aff12_rows

            return read_aff12_rows(_made(out, engine, said))[-1]
        out = d / "al.json"
        said = run_program(
            [exe, s, "-gz", "0", "-p", str(threads), "-allineate", b, *words, *cost_words,
             *opts, "-savemat", out, d / "al.nii"],
            d, threads, verb,
        )  # fmt: skip
        return niimath_json_to_aff12(_made(out, engine, said), base_affine, source_affine)


def _import_fireants() -> None:
    """Make ``import fireants`` find the configured copy, without putting the folder it is in
    (another environment's site-packages, perhaps) on the path for everything else."""
    import sys
    from importlib.util import module_from_spec, spec_from_file_location

    if "fireants" in sys.modules:
        return
    pkg = Path(require("fireants"))
    spec = spec_from_file_location(
        "fireants", pkg / "__init__.py", submodule_search_locations=[str(pkg)]
    )
    assert spec is not None and spec.loader is not None
    sys.modules["fireants"] = module = module_from_spec(spec)
    spec.loader.exec_module(module)


def _fireants_images(d: Path, device, *images: Path) -> list:
    _import_fireants()
    from fireants.io.image import BatchedImages, Image

    return [BatchedImages([Image.load_file(str(p), device=device)]) for p in images]


@contextlib.contextmanager
def _quiet(verb: int):
    """FireANTs prints on import and draws bars it has no switch for."""
    if verb >= 2:
        yield
        return
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        with contextlib.redirect_stderr(null):
            yield


def _fireants_linear(base, source, base_affine, source_affine, transform, device, verb):
    import torch

    _import_fireants()
    from fireants.registration.affine import AffineRegistration
    from fireants.registration.rigid import RigidRegistration

    dev = str(device or "cpu")
    # One Adam step moves every parameter by about the learning rate, and FireANTs keeps
    # translations in mm beside rotations in radians: a rate that turns sensibly barely
    # shifts. In units of 100 mm the two are of a size (0.003 is 0.3 mm and 0.3 degrees).
    unit = np.diag([0.01, 0.01, 0.01, 1.0])
    with tempfile.TemporaryDirectory(prefix="ffs_engine_") as tmp:
        d = Path(tmp)
        F, M = _fireants_images(
            d, dev,
            write_plain(base, d / "base.nii", unit @ base_affine),
            write_plain(source, d / "source.nii", unit @ source_affine),
        )  # fmt: skip
        scales, iters = [4, 2, 1], [200, 100, 100]
        kw = {"fixed_images": F, "moving_images": M, "loss_type": "cc", "cc_kernel_size": 5,
              "optimizer": "Adam", "progress_bar": verb >= 2}  # fmt: skip

        def descend(reg, rate: float) -> None:
            # Full resolution three times, each at a third of the rate: Adam hovers about
            # one step from the answer, so the last rate is the precision.
            for scale, n, lr in [
                *((c, n, rate) for c, n in zip(scales[:-1], iters[:-1], strict=True)),
                *((scales[-1], 100, rate / 3**i) for i in range(4)),
            ]:
                for group in reg.optimizer.param_groups:
                    group["lr"] = lr
                reg.scales, reg.iterations = [scale], [n]
                reg.optimize()

        rigid = RigidRegistration(scales=scales, iterations=iters, **kw)
        descend(rigid, 3e-3)
        m = rigid.get_rigid_matrix().detach()
        if transform == "affine":
            full = AffineRegistration(scales=scales, iterations=iters, init_rigid=m, **kw)
            descend(full, 1e-3)
            m = full.get_affine_matrix().detach()
        lps = m[0].to("cpu").to(torch.float64).numpy()
    lps[:3, 3] *= 100.0
    return world_to_aff12(_LPS @ lps @ _LPS, base_affine, source_affine)


# ------------------------------------------------------------------ warps

# Between two EPIs of one head (crossrun_warp's recipes). 3dQwarp must not blur: it clips its
# cost at r = 0.99933, two smoothed runs start above that, and it then returns no warp.
WARP_DEFAULTS = {
    "fireants": "",
    "3dQwarp": "-minpatch 9 -blur 0 0",
    "synthmorph": "",
    "ants": "-t SyN[0.1,3,0] -c [70x50x20,1e-6,10] -f 4x2x1 -s 2x1x0vox",
}


def estimate_warp(
    engine: str,
    base,
    source,
    affine: np.ndarray,
    out: str | Path,
    *,
    opts: Sequence[str] | None = None,
    threads: int = 1,
    device=None,
    verb: int = 1,
) -> None:
    """The warp taking ``source`` onto ``base``, two (z, y, x) images on one grid, written to
    ``out`` in AFNI's layout (base -> source displacement, DICOM mm, de-obliqued frame)."""
    from .io.dsetinfo import cardinal_affine

    exe = require(engine)
    words = shlex.split(WARP_DEFAULTS[engine]) if opts is None else list(opts)
    with tempfile.TemporaryDirectory(prefix="ffs_engine_") as tmp:
        d = Path(tmp)
        # ITK works in the true frame and AFNI in the de-obliqued one: handed de-obliqued
        # images, every engine answers in the frame the warp file is read in.
        flat = cardinal_affine(affine)
        crop = None
        if engine == "fireants":
            base, source, flat, crop = _at_least_32(base, source, flat)
        b = write_plain(base, d / "base.nii", flat)
        s = write_plain(source, d / "source.nii", flat)
        itk = d / "w_0Warp.nii.gz"
        if engine == "3dQwarp":
            said = run_program(
                [exe, "-base", b, "-source", s, "-prefix", d / "w.nii", *words], d, threads, verb
            )
            made = _made(d / "w_WARP.nii", engine, said)
            _qwarp_to_grid(made, out, flat, affine, tuple(base.shape)[::-1])
            return
        if engine == "synthmorph":
            # deform: the pair is lined up already, which is what this tool asks of its input
            field = d / "w.nii"
            said = run_program(
                [exe, "register", "-m", "deform", "-j", str(threads), *words, "-t", field, s, b],
                d, threads, verb,
            )  # fmt: skip
            _ras_to_afni_warp(_made(field, engine, said), out, affine)
            return
        if engine == "ants":
            said = run_program(
                [exe, "-d", "3", "-o", f"[{d / 'w_'},{d / 'w.nii.gz'}]", "-n", "Linear",
                 "-u", "0", "-z", "1", "-w", "[0.005,0.995]", "-m", f"CC[{b},{s},1,4]", *words],
                d, threads, verb,
            )  # fmt: skip
            _made(itk, engine, said)
        else:
            if words:
                raise ExternalToolError("-engine fireants takes no -engine_opts")
            with _quiet(verb):
                _fireants_syn(d, b, s, str(itk), str(device or "cpu"), verb)
        itk_to_afni_warp(str(itk), str(out), affine, crop)


def _ras_to_afni_warp(field: Path, out: str | Path, affine: np.ndarray) -> None:
    """SynthMorph's displacement on the base grid, RAS mm, as AFNI's DICOM mm. It is stored
    (x, y, z, 1, 3) in a .nii and (x, y, z, 3) elsewhere."""
    import nibabel as nib

    d = np.asarray(nib.Nifti1Image.from_filename(str(field)).dataobj, dtype=np.float32)
    if d.ndim == 5 and d.shape[3] == 1:
        d = d[:, :, :, 0]
    if d.ndim != 4 or d.shape[3] != 3:
        raise ExternalToolError(f"synthmorph: expected an (x, y, z, 3) field, got {d.shape}")
    new = nib.Nifti1Image(d * np.array([-1, -1, 1], np.float32), affine)
    new.set_qform(affine, code=1)
    new.set_sform(affine, code=1)
    nib.save(new, str(out))


def _at_least_32(base, source, affine: np.ndarray):
    """Both images padded to 32 samples an axis; also their affine and the block to crop back.

    FireANTs keeps every axis of its warps at 32 or more. On a stack of fewer slices the
    inverse half of SyN then has another size than the image, and get_warp_parameters
    replaces it with the half that was not inverted: a 30-slice pair came out three times
    worse than it went in, without a word (2026-12-22)."""
    import torch

    pads = [(max(0, 32 - n) // 2, (max(0, 32 - n) + 1) // 2) for n in base.shape]  # z y x
    arrays = [
        np.pad(
            v.detach().to("cpu", torch.float32).numpy() if isinstance(v, torch.Tensor) else v,
            pads, mode="edge",
        )
        for v in (base, source)
    ]  # fmt: skip
    crop = tuple(slice(lo, lo + n) for (lo, _), n in zip(pads, base.shape, strict=True))[::-1]
    moved = affine.copy()
    moved[:3, 3] -= affine[:3, :3] @ [lo for lo, _ in pads[::-1]]
    return *arrays, moved, crop


def _fireants_syn(d, base: Path, source: Path, itk: str, device: str, verb: int) -> None:
    _import_fireants()
    from fireants.registration.syn import SyNRegistration

    F, M = _fireants_images(d, device, base, source)
    # its authors' settings for T1 pairs (scripts/pairwise/test_lpba40.py)
    syn = SyNRegistration(scales=[4, 2, 1], iterations=[100, 75, 50], fixed_images=F,
                          moving_images=M, loss_type="cc", cc_kernel_size=5,
                          deformation_type="compositive", optimizer="adam", optimizer_lr=0.5, smooth_grad_sigma=1,
                          progress_bar=verb >= 2)  # fmt: skip
    syn.optimize()
    syn.save_as_ants_transforms(itk)


def _qwarp_to_grid(warp: Path, out: str | Path, flat: np.ndarray, affine: np.ndarray, shape):
    """3dQwarp pads its grid: its field cut to the base's (x, y, z) ``shape``, under the
    dataset's own (perhaps oblique) header. ``flat``: the affine 3dQwarp was given."""
    import nibabel as nib

    img = nib.Nifti1Image.from_filename(str(warp))
    d = np.asarray(img.dataobj, dtype=np.float32)
    d = d.reshape(*d.shape[:3], -1)
    to_warp = np.linalg.inv(img.affine) @ flat  # base voxel -> warp voxel
    lo = np.rint(to_warp[:3, 3]).astype(int)
    same_axes = np.allclose(to_warp[:3, :3], np.eye(3), atol=1e-3)
    if not same_axes or np.any(lo < 0) or np.any(lo + shape > d.shape[:3]):
        raise ExternalToolError("3dQwarp's warp grid does not hold the base's")
    d = d[tuple(slice(a, a + n) for a, n in zip(lo, shape, strict=True))]
    new = nib.Nifti1Image(d, affine)
    new.set_qform(affine, code=1)
    new.set_sform(affine, code=1)
    nib.save(new, str(out))


# ------------------------------------------------------------------ multi-echo ICA

# what ffs_micare sets itself
_TEDANA_OURS = ("-d", "-e", "--out-dir", "--prefix", "--convention", "--mask", "--dummy-scans")


def run_tedana(
    echoes: Sequence,
    tes_s: Sequence[float],
    mask,
    affine: np.ndarray,
    tr: float,
    folder: Path,
    *,
    opts: Sequence[str] = (),
    verb: int = 1,
) -> Path:
    """tedana on (t, z, y, x) echoes, everything it writes (BIDS names) left in ``folder``.
    Echo times in seconds."""
    exe = require("tedana")
    ours = [o for o in opts if o.split("=")[0].replace("_", "-") in _TEDANA_OURS]
    if ours:
        raise ExternalToolError(f"-engine_opts: {', '.join(ours)} is set by ffs_micare itself")
    threads = 1  # its own default; more tends to slow it down
    words = [w for o in opts for w in o.split("=", 1)]
    for flag in ("--n-threads", "--n_threads"):
        if flag in words[:-1] and words[words.index(flag) + 1].isdigit():
            threads = int(words[words.index(flag) + 1])
    with tempfile.TemporaryDirectory(prefix="ffs_engine_") as tmp:
        d = Path(tmp)
        files = [write_plain(e, d / f"echo{i}.nii", affine, tr) for i, e in enumerate(echoes, 1)]
        m = write_plain(mask, d / "mask.nii", affine)
        said = run_program(
            [exe, "-d", *files, "-e", *(f"{t:.6g}" for t in tes_s), "--mask", m,
             "--out-dir", folder, *opts],
            d, threads, verb,
        )  # fmt: skip
    for name in ("desc-ICA_mixing.tsv", "desc-tedana_metrics.tsv", "desc-denoised_bold.nii.gz"):
        _made(folder / name, "tedana", said)
    return folder


# ------------------------------------------------------------------ FreeSurfer subjects


@contextlib.contextmanager
def freesurfer_subject(subject: str | Path, home: str):
    """``(folder, name, environment)`` in which FreeSurfer's programs find ``subject`` by name.

    They look subjects up under one folder, fsaverage beside them, wherever they really are: so
    this is a folder of links.
    """
    subject = Path(subject).resolve()
    with tempfile.TemporaryDirectory(prefix="ffs_engine_") as tmp:
        d = Path(tmp)
        (d / subject.name).symlink_to(subject)
        if subject.name != "fsaverage":
            (d / "fsaverage").symlink_to(Path(home) / "subjects" / "fsaverage")
        yield (
            d,
            subject.name,
            {
                "FREESURFER_HOME": home,
                "SUBJECTS_DIR": str(d),
                "PATH": f"{home}/bin:{os.environ.get('PATH', '')}",
            },
        )


def _table_commands(subject: Path, name: str, home: str, hemis: Sequence[str]) -> dict:
    """What to run for each table in ``stats/`` that depends on the pial surface."""
    commands: dict[str, list[str]] = {}
    of = f"--subject {name}"
    if (subject / "stats" / "synthseg.tiv.dat").exists():
        of += " --stiv stats/synthseg.tiv.dat"
    common = (
        "--seed 1234 --pv mri/norm.mgz --excludeid 0 --brainmask mri/brainmask.mgz --in mri/norm.mgz"
        f" --in-intensity-name norm --in-intensity-units MR --etiv --surf-wm-vol {of}"
    )
    commands["aseg.stats"] = (
        f"mri_segstats --seg mri/aseg.mgz --sum stats/aseg.stats {common} --empty"
        " --brain-vol-from-seg --excl-ctxgmwm --supratent --subcortgray --surf-ctx-vol --totalgray"
        f" --euler --ctab {home}/ASegStatsLUT.txt"
    ).split(" ")
    commands["wmparc.stats"] = (
        f"mri_segstats --seg mri/wmparc.mgz --sum stats/wmparc.stats {common}"
        f" --ctab {home}/WMParcStatsLUT.txt"
    ).split(" ")
    for h in hemis:
        for annot in sorted((subject / "label").glob(f"{h}.*.annot")):
            atlas = annot.name[3:-6]
            on_cortex = [] if atlas.startswith("BA_") else ["-cortex", f"label/{h}.cortex.label"]
            for surface in ("white", "pial"):
                table = f"{h}.{atlas}.stats" if surface == "white" else f"{h}.{atlas}.pial.stats"
                commands[table] = [
                    "mris_anatomical_stats", "-th3", "-mgz", *on_cortex, "-f", f"stats/{table}",
                    "-b", "-a", f"label/{annot.name}", name, h, surface,
                ]  # fmt: skip
    return {k: c for k, c in commands.items() if (subject / "stats" / k).exists()}


def update_freesurfer_tables(
    subject: str | Path,
    hemis: Sequence[str] = ("lh", "rh"),
    workers: int = 4,
    whole_brain: bool = True,
) -> list[str]:
    """Have FreeSurfer count its ``stats/`` tables again; the names of those it wrote.

    Only tables the subject has, by the commands that FreeSurfer's own log of a subject shows.
    ``whole_brain`` includes aseg.stats and wmparc.stats, 60 to 100 s where the rest take 5.
    """
    from . import site_config

    home = site_config.get("freesurfer")
    if not home or not (Path(home) / "bin" / "mris_anatomical_stats").is_file():
        raise ExternalToolError("the tables in stats/ need FreeSurfer, which was not found here")
    subject = Path(subject).resolve()
    done = []
    with freesurfer_subject(subject, home) as (d, name, env):

        def run(command):
            run_program([f"{home}/bin/{command[0]}", *command[1:]], d / name, 1, 0, env)

        # The others copy the volumes of the whole brain from this one.
        if (subject / "stats" / "brainvol.stats").exists():
            run(["mri_brainvol_stats", "--subject", name])
            done.append("brainvol.stats")
        commands = _table_commands(subject, name, home, hemis)
        if not whole_brain:
            commands = {k: c for k, c in commands.items() if c[0] != "mri_segstats"}
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(run, commands.values()))
    return done + list(commands)


def find_autoflatten() -> tuple[str, str] | None:
    """``(autoflatten, FreeSurfer's folder)``, or None: it carries its cuts over with FreeSurfer."""
    from . import site_config

    exe, home = site_config.get("autoflatten"), site_config.get("freesurfer")
    ready = exe and home and (Path(home) / "bin" / "mri_label2label").is_file()
    if not ready or not (Path(home) / "subjects" / "fsaverage" / "surf").is_dir():
        return None
    return exe, home


def run_autoflatten(
    subject: str | Path, hemis: Sequence[str] = ("lh", "rh"), threads: int = 4, verb: int = 1
) -> list[str]:
    """Cut and flatten a FreeSurfer subject with autoflatten; the names of the maps in its surf/.

    The Gallant lab's program (doi 10.5281/zenodo.17933205), which lays out the surface halfway
    between white and pial, ``?h.fiducial``, and writes that one too where it is missing.
    """
    found = find_autoflatten()
    if found is None:
        raise ExternalToolError(
            "autoflatten needs its own program and FreeSurfer with fsaverage; "
            "ffs_util_config shows what was found, -set autoflatten=/path/to/it adds one"
        )
    exe, home = found
    surf = Path(subject).resolve() / "surf"
    maps = [f"{h}.autoflatten.flat.patch.3d" for h in hemis]
    with freesurfer_subject(subject, home) as (d, name, env):
        # Not its own --n-cores: that sets an XLA flag newer jax (0.11) dies on.
        env["NPROC"] = str(threads)
        for h, made in zip(hemis, maps, strict=True):
            said = run_program(
                [exe, "run", d / name, "--output-dir", d / name / "surf", "--hemispheres", h],
                d, threads, verb, env,
            )  # fmt: skip
            _made(surf / made, "autoflatten", said)
    return maps
