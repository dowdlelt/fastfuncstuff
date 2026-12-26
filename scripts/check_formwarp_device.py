"""Do ffs_formwarp and the resampling kernels give a GPU the CPU's answer, and how fast?

The CPU route is the one checked against ANTs (wiki: "Matching antsRegistration"), so a
GPU that agrees with it agrees with ANTs. Every kind of fit the tool offers is run on
both devices from one pair of images; -against TREE also times the tool in another
checkout, taking turns with this one.

Usage:  python scripts/check_formwarp_device.py -base na01.nii.gz -source na02.nii.gz -device cuda -against ~/fastfuncstuff
        python scripts/check_formwarp_device.py ... -only cc mi     # some of the fits

The images need about the same pose; ``-allineate`` lines them up first. The fits run on
images of half the resolution, two at a time, and take about a minute; the kernels and the
timing use the images as they are. ``-part`` runs one of the three. Lines marked CHECK are
outside what rounding does on a Mac's GPU.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from fastfuncstuff.processing.interp import LABEL, WARP_INTERP_MODES, warp_image  # noqa: E402

LEVELS = "-shrink 4x2x1 -smooth 2x1x0 -iters 70x50x20"
FEW = "-shrink 4x2x1 -smooth 2x1x0 -iters 8x6x4"  # autograd fits, slow on some devices
# name: (flags, mm of rounding to allow, which copy of the images)
FITS = {
    "default": (LEVELS, 0.02, ""),
    "ants": (f"-style ants {LEVELS}", 0.02, ""),
    "cc radius 2": (f"-style ants -cc_radius 2 {LEVELS}", 0.03, ""),
    "mse": (f"-style ants -metric mse {LEVELS}", 0.005, ""),
    "demons": (f"-style ants -metric demons {LEVELS}", 0.005, ""),
    "mi": (f"-style ants -metric mi {LEVELS}", 0.04, ""),
    "cc + mi": (f"-style ants -pair mi,{{base}},{{source}},0.5,32 {LEVELS}", 0.02, ""),
    "bspline": (f"-style ants -update_knots 26mm {LEVELS}", 0.02, ""),
    "winsor, hist": (f"-style ants -winsorize 0.005 0.995 -hist_match {LEVELS}", 0.02, ""),
    "masks": (f"-style ants -base_mask {{bmask}} -source_mask {{smask}} {LEVELS}", 0.02, ""),
    # ANTs moves 0.03 to 0.13 from itself here when its source changes in the last digit
    "masks, mi": (
        f"-style ants -metric mi -base_mask {{bmask}} -source_mask {{smask}} {LEVELS}",
        0.2,
        "",
    ),
    "total var": (f"-style ants -total_var 0.5 -axis_weight 0.1 1 0.3 {LEVELS}", 0.01, ""),
    "uneven voxels": (f"-style ants {LEVELS}", 0.02, "uneven"),
    "tilted": (f"-style ants {LEVELS}", 0.02, "tilted"),
    "lpa": (f"-metric lpa {FEW}", 0.05, ""),
    "legacy": (f"-style legacy {FEW}", 0.05, ""),
}


def run(tree: Path, base: Path, source: Path, out: Path, device: str, flags: str) -> tuple:
    cmd = [sys.executable, "-m", "fastfuncstuff.cli.formwarp", "-base", str(base)]
    cmd += ["-source", str(source), "-prefix", str(out), "-save_warp", "-device", device]
    t = time.perf_counter()
    r = subprocess.run(
        [*cmd, *flags.split()],
        capture_output=True,
        text=True,
        cwd=tree,
        env=dict(os.environ, PYTHONPATH=str(tree)),
    )
    took = time.perf_counter() - t
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout)[-1500:])
    warp = np.asarray(nib.load(str(out).replace(".nii.gz", "_WARP.nii.gz")).dataobj, np.float32)
    steps = [int(n) for n in re.findall(r"L\d+: (\d+) iters", r.stdout + r.stderr)]
    return warp.reshape(*warp.shape[:3], 3), steps, took


def half_size(path: Path, out: Path) -> None:
    """Each 2 x 2 x 2 block of voxels averaged into one."""
    im = nib.load(path)
    v = torch.from_numpy(np.asarray(im.dataobj, np.float32))
    v = torch.nn.functional.avg_pool3d(v[None, None], 2)[0, 0].numpy()
    a = im.affine @ np.diag([2, 2, 2, 1])
    a[:3, 3] = (im.affine @ [0.5, 0.5, 0.5, 1])[:3]
    nib.save(nib.Nifti1Image(v, a), out)


def other_poses(path: Path, folder: Path) -> None:
    """The image with 1 x 1 x 2.5 times its voxel size, and turned about two axes."""
    im = nib.load(path)
    c, s, d, e = np.cos(0.3), np.sin(0.3), np.cos(0.2), np.sin(0.2)
    turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ np.array(
        [[d, 0, e], [0, 1, 0], [-e, 0, d]]
    )
    for name, m in (("uneven", np.diag([1, 1, 2.5])), ("tilted", turn)):
        a = im.affine.copy()
        a[:3] = m @ a[:3]
        nib.save(
            nib.Nifti1Image(np.asarray(im.dataobj, np.float32), a), folder / f"{name}_{path.name}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("-base", type=Path, required=True)
    p.add_argument("-source", type=Path, required=True)
    p.add_argument("-device", default="cuda")
    p.add_argument("-allineate", action="store_true", help="line the source up with the base first")
    p.add_argument("-against", type=Path, help="another checkout to time beside this one")
    p.add_argument("-rounds", type=int, default=3)
    p.add_argument("-part", choices=("fits", "kernels", "timing"), help="run only this")
    p.add_argument("-only", nargs="+", help="fits whose name starts with one of these")
    a = p.parse_args()

    work = Path(tempfile.mkdtemp(prefix="formwarp_device_"))
    images = {}
    for role, path in (("base", a.base), ("source", a.source)):
        im = nib.load(path)
        images[role] = work / f"{role}.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(im.dataobj, np.float32), im.affine), images[role])
    if a.allineate:
        subprocess.run(
            [sys.executable, "-m", "fastfuncstuff.cli.allineate", "-base", str(images["base"])]
            + ["-source", str(images["source"]), "-prefix", str(work / "aligned.nii.gz")]
            + ["-cost", "lpa", "-device", a.device],
            check=True,
            capture_output=True,
            cwd=HERE,
        )
        images["source"] = work / "aligned.nii.gz"
    if a.part in (None, "fits"):
        fits(a, work, images)
    if a.part in (None, "kernels"):
        kernels(a, images["source"])
    if a.against and a.part in (None, "timing"):
        timing(a, work, images)
    print(f"files are in {work}")


def fits(a: argparse.Namespace, work: Path, images: dict) -> None:
    names = {}
    for role, path in images.items():
        names[role] = work / f"half_{role}.nii.gz"
        half_size(path, names[role])
        other_poses(names[role], work)
        im = nib.load(names[role])
        v = np.asarray(im.dataobj)
        names[f"{role[0]}mask"] = work / f"{role}_mask.nii.gz"
        mask = (v > 0.2 * np.percentile(v, 98)).astype(np.float32)
        nib.save(nib.Nifti1Image(mask, im.affine), names[f"{role[0]}mask"])
    brain = np.asarray(nib.load(names["bmask"]).dataobj) > 0

    def one(item: tuple) -> str:
        name, (flags, allow, pose) = item
        pair = [
            names[r].with_name(f"{pose}_{names[r].name}" if pose else names[r].name) for r in images
        ]
        tag = re.sub(r"\W+", "_", name)
        try:
            (cw, cs, _), (gw, gs, _) = (
                run(HERE, *pair, work / f"{tag}_{i}.nii.gz", d, flags.format(**names))
                for i, d in enumerate(("cpu", a.device))
            )
        except RuntimeError as err:
            return f"  {name:14s} FAILED\n{err}"
        off = np.linalg.norm(cw - gw, axis=-1)[brain]
        size = np.linalg.norm(cw, axis=-1)[brain].mean()
        line = f"  {name:14s} {off.mean():.4f} (worst {off.max():.2f}, warp {size:.2f})  steps {cs} {gs}"
        return line + ("" if off.mean() <= allow else "   CHECK")

    print(f"warps, {a.device} against cpu: mean distance over the brain in mm", flush=True)
    todo = [f for f in FITS.items() if not a.only or f[0].startswith(tuple(a.only))]
    with ThreadPoolExecutor(2) as pool:
        for line in pool.map(one, todo):
            print(line, flush=True)


def kernels(a: argparse.Namespace, source: Path) -> None:
    print(f"kernels, {a.device} against cpu: largest difference, share of the image's peak; ms")
    dev = torch.device(a.device)
    v = torch.from_numpy(np.asarray(nib.load(source).dataobj, np.float32)).permute(2, 1, 0)
    v = v.contiguous() / v.max()
    gen = torch.Generator().manual_seed(0)
    # smooth random fields of a few voxels, as a warp is
    coarse = 3 * torch.randn((3, 1, 8, 8, 8), generator=gen)
    shift = torch.nn.functional.interpolate(coarse, tuple(v.shape), mode="trilinear")[:, 0]
    for mode in (*WARP_INTERP_MODES, LABEL):
        image = (v * 40).round() if mode == LABEL else v
        out, ms = [], []
        for d in (torch.device("cpu"), dev):
            args = [image.to(d), *(s.to(d) for s in shift)]
            for _ in range(4):  # the last one is timed: compiled and warm
                t = time.perf_counter()
                r = warp_image(*args, mode=mode)
                float(r.sum())
                took = 1e3 * (time.perf_counter() - t)
            out.append(r.cpu())
            ms.append(took)
        off = (out[0] - out[1]).abs()
        worst = float((off > 0).float().mean()) if mode in (LABEL, "nearest") else float(off.max())
        what = "voxels differ" if mode in (LABEL, "nearest") else ""
        flag = "" if worst < 1e-4 else "   CHECK"
        print(f"  {mode:9s} {worst:.1e} {what:13s} {ms[0]:7.1f} {ms[1]:7.1f}{flag}", flush=True)


def timing(a: argparse.Namespace, work: Path, images: dict) -> None:
    print(f"whole command on {a.device}, s: this tree, {a.against}")
    for flags in ("-style ants", "-style ants -metric mse"):
        took = [[], []]
        for _ in range(a.rounds + 1):  # the first round warms the caches
            for i, tree in enumerate((HERE, a.against.expanduser().resolve())):
                pair = (images["base"], images["source"])
                took[i].append(run(tree, *pair, work / "t.nii.gz", a.device, flags)[2])
        shown = ["  ".join(f"{s:.2f}" for s in t[1:]) for t in took]
        print(f"  {flags:25s} {shown[0]}   |   {shown[1]}", flush=True)


if __name__ == "__main__":
    main()
