"""The scans of one head, as they come: one T1 or repeats of it, an MP2RAGE, a T2.

:func:`one_t1` makes the image the surfaces are made from, on the voxels it was scanned in:
the T1, the mean of its repeats, or the UNI of an MP2RAGE without the noise around the head.
:func:`t2_on_t1` and :func:`mp2rage_on_t1` bring the rest to it, and :func:`gather` does it all.

Everything is lined up by a rigid fit and read once, straight from the voxels it was scanned
in. A scan stays where it was given when the fit hardly moves it or matches the T1 no better,
so what has been lined up already (across scanners, say, where a rigid fit is not enough) is
not spoiled.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from nibabel.affines import apply_affine
from scipy import ndimage

from fastfuncstuff.surface.line_up import fit, moved_by

#: Fits that move the brain less than this on average, mm, are not used: two runs of one person
#: fitted one by one agree no better.
_STAYS = 0.12
#: Share of border voxel pairs a T2 must have the right way round, gray brighter than white.
#: Lined up it is 0.96 or more, by chance 0.5.
_LINED_UP = 0.8
#: Repeats of one scan with voxels below this, mm, are fitted on averages of 2 x 2 x 2 of them.
#: Moved by a known amount, a 0.8 mm T1 was found back to 0.08 mm (0.04 on all its voxels) in
#: 1.5 s instead of 7 to 17. At 1 mm that gave up to 0.13 mm and saves 2 s, and a T2 fitted to a
#: T1 this way was up to 0.9 mm off.
_FINE = 0.9


def read_scan(path: str | Path) -> nib.Nifti1Image:
    """One volume as float32, NIfTI (also zstd) or MGH."""
    from fastfuncstuff.io.afni import load_nifti

    image: Any = nib.load(path) if str(path).endswith((".mgz", ".mgh")) else load_nifti(path)
    data = np.asarray(image.dataobj, np.float32)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim == 4:
        raise ValueError(f"{path} holds {data.shape[3]} volumes; name one, as in '{path}[0]'")
    if data.ndim != 3 or min(data.shape) < 2:
        raise ValueError(f"{path} must be one volume, not {data.shape}")
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if data.min() == data.max():
        raise ValueError(f"{path} is empty: every voxel is {data.min():g}")
    return nib.Nifti1Image(data, np.asarray(image.affine, np.float64))


def _to_fit(image, device, inside=None) -> tuple[torch.Tensor, dict]:
    data = np.asarray(image.dataobj, np.float32)
    if inside is not None:
        data = np.where(inside, data, 0)
    return torch.from_numpy(data.T.copy()).to(device), {"affine": image.affine}


def _onto(base, moving, device, cost, inside=None) -> np.ndarray:
    return fit(*_to_fit(base, device, inside), *_to_fit(moving, device), cost=cost)


def _halved(scan: torch.Tensor, header: dict) -> tuple[torch.Tensor, dict]:
    """Averages of 2 x 2 x 2 voxels, on their own grid."""
    to_first = np.diag([2.0, 2.0, 2.0, 1.0])
    to_first[:3, 3] = 0.5
    small = torch.nn.functional.avg_pool3d(scan[None, None], 2)[0, 0]
    return small, {"affine": header["affine"] @ to_first}


def _repeat_onto(first, other, device) -> np.ndarray:
    """:func:`_onto` for two scans of one kind, which small voxels only make slower."""
    scans = [_to_fit(first, device), _to_fit(other, device)]
    if max(np.linalg.norm(h["affine"][:3, :3], axis=0).max() for _, h in scans) < _FINE:
        scans = [_halved(*s) for s in scans]
    return fit(*scans[0], *scans[1], cost="lpa")


def _sample(image, to_image: np.ndarray, shape, affine) -> np.ndarray:
    """``image`` at the voxels of another grid; ``to_image`` takes that grid's mm to the image's."""
    m = np.linalg.inv(image.affine) @ to_image @ affine
    data = np.asarray(image.dataobj)
    if shape == data.shape and np.allclose(m, np.eye(4), atol=1e-4):
        return data
    return ndimage.affine_transform(data, m[:3, :3], m[:3, 3], shape, order=3)


def _mean_of(
    images: Sequence, maps: Sequence[np.ndarray], shape, affine, floor: float = 0.0
) -> np.ndarray:
    """The images averaged on one grid, each first scaled to the brightness of the first."""
    # Side by side, scipy uses one core for each; a few at a time, as each holds a whole head.
    with ThreadPoolExecutor(min(4, len(images))) as pool:
        sampled = pool.map(
            lambda x: _sample(x[0], x[1], shape, affine), zip(images, maps, strict=True)
        )
        first = next(sampled)
        if len(images) == 1:
            return np.maximum(first, floor)
        head = first > first.mean()
        total = first.astype(np.float64)
        for other in sampled:
            total += other * (np.median(first[head]) / max(float(np.median(other[head])), 1e-6))
    return np.maximum(total / len(images), floor).astype(np.float32)


def average_t1(
    paths: Sequence[str | Path], device: torch.device
) -> tuple[nib.Nifti1Image, list[float], int]:
    """Repeats of one T1 averaged, how far each of the others lay off, mm, and whose voxels it has.

    Those are the voxels of the scan with the smallest ones, of the first where they are equal.
    """
    images = [read_scan(p) for p in paths]
    size = [abs(np.linalg.det(x.affine[:3, :3])) for x in images]
    at = next(i for i, s in enumerate(size) if s < 1.01 * min(size))
    images.insert(0, images.pop(at))
    first = images[0]
    maps = [np.eye(4)] + [_repeat_onto(first, other, device) for other in images[1:]]
    data = np.asarray(first.dataobj)
    head = apply_affine(first.affine, np.argwhere(data > data.mean())[::997])
    away = [moved_by(m, head) for m in maps[1:]]
    mean = _mean_of(images, maps, first.shape, first.affine)
    return nib.Nifti1Image(mean, first.affine), away, at


def _likeness(image, to_image: np.ndarray, t1, brain, affine) -> float:
    """How much one of image and T1 tells about the other over the brain, in nats (mutual information).

    Not their correlation: from white over gray to fluid a T1 only falls while a T2 rises, but a coil
    and vessels do as they like, and on one person it was .120 before a fit that took 4 mm out and
    .113 after. This was .15 and .35, and lower again half a millimetre beside the fit.
    """
    at = np.argwhere(brain)[::37]
    m = np.linalg.inv(image.affine) @ to_image @ affine
    there = ndimage.map_coordinates(np.asarray(image.dataobj), apply_affine(m, at).T, order=1)
    here = t1[tuple(at.T)]
    if there.std() == 0 or here.std() == 0:
        return 0.0
    bins = 48
    # As many voxels in each bin, so that a few bright vessels do not squeeze the rest into one.
    level = [
        np.searchsorted(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]), x) for x in (here, there)
    ]
    joint = np.bincount(level[0] * bins + level[1], minlength=bins * bins).reshape(bins, bins)
    joint = joint / joint.sum()
    alone = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
    seen = joint > 0
    return float((joint[seen] * np.log(joint[seen] / alone[seen])).sum())


def border_order(scan: np.ndarray, white: np.ndarray, gray: np.ndarray) -> float:
    """How often gray is the brighter one of gray and white near their border, 0 to 1."""

    def beside(tissue, other):
        close = ndimage.binary_dilation(other, iterations=2)
        return scan[tissue & close & ~ndimage.binary_dilation(other)]

    w, g = np.sort(beside(white, gray)), beside(gray, white)
    if not (len(w) and len(g)):
        raise ValueError("white and gray matter have no border with each other")
    return float(np.mean(np.searchsorted(w, g) / len(w)))


def _found(image, t1, brain, affine, device, cost) -> tuple[np.ndarray, float]:
    """From the T1's scanner coordinates to ``image``'s, and how far that is from as given, mm.

    Without ``brain`` the whole head is fitted, and what is brighter than its mean compared.
    """
    as_given = np.eye(4), 0.0
    seen = t1 > t1.mean() if brain is None else brain
    if not seen.any():
        return as_given
    base = nib.Nifti1Image(np.asarray(t1, np.float32), affine)
    fitted = _onto(base, image, device, cost, brain)
    moved = moved_by(fitted, apply_affine(affine, np.argwhere(seen)[::997]))
    given, now = (_likeness(image, m, t1, seen, affine) for m in (as_given[0], fitted))
    return (fitted, moved) if moved >= _STAYS and now > given else as_given


def t2_on_t1(
    paths: Sequence[str | Path],
    t1: np.ndarray,
    affine: np.ndarray,
    device: torch.device,
    brain: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """The T2 (repeats averaged) on the T1's voxels, and how far the fit moved it, mm.

    ``brain`` is a mask on the T1's voxels, if there is one already. :func:`check_t2` tells
    later whether the two lie on each other.
    """
    images = [read_scan(p) for p in paths]
    to_first, moved = _found(images[0], t1, brain, affine, device, "lpc")
    maps = [to_first] + [_repeat_onto(images[0], x, device) @ to_first for x in images[1:]]
    return _mean_of(images, maps, t1.shape, affine), moved


def check_t2(t2: np.ndarray, white: np.ndarray, gray: np.ndarray) -> None:
    """Stop if ``t2`` does not lie on the T1 that the masks of white matter and cortex came from."""
    right = border_order(t2, white, gray)
    if right < _LINED_UP:
        raise ValueError(
            "the T2 does not line up with the T1 or is no T2: beside white matter, gray is "
            f"the brighter one only {100 * right:.0f}% of the time (by chance: 50%)"
        )


@dataclass
class Mp2rage:
    """The files of one MP2RAGE of the whole head, as they came off the scanner."""

    uni: str | Path | None = None
    inv1: str | Path | None = None
    inv2: str | Path | None = None

    def files(self) -> dict[str, str | Path]:
        named = {"uni": self.uni, "inv1": self.inv1, "inv2": self.inv2}
        return {name: path for name, path in named.items() if path is not None}


def _from_zero(uni: np.ndarray) -> np.ndarray:
    """A UNI whose values start at 0. Some come centred on it, from -0.5 to 0.5.

    Times INV2, air would then be as gray as tissue, and cortex below 0 darker than fluid.
    """
    return uni - uni.min() if uni.min() < 0 else uni


def clean_t1(scans: Mp2rage, tpm: str | Path, device: torch.device) -> nib.Nifti1Image:
    """The T1 an MP2RAGE gives without the noise around the head: presurfer's MPRAGEised UNI.

    UNI times INV2, once INV2 is rid of the receive coil's brightness (``ffs_util_presurf``).
    """
    from fastfuncstuff.processing.presurf import inv2_without_coil, mprageise

    if scans.uni is None or scans.inv2 is None:
        raise ValueError("a T1 from an MP2RAGE takes the UNI and INV2")
    uni, inv2 = read_scan(scans.uni), read_scan(scans.inv2)
    if uni.shape != inv2.shape or not np.allclose(uni.affine, inv2.affine, atol=1e-3):
        raise ValueError("UNI and INV2 are not on one grid; they must come from one MP2RAGE")
    uni = nib.Nifti1Image(_from_zero(np.asarray(uni.dataobj)), uni.affine)
    volume, header = _to_fit(inv2, device)
    even = inv2_without_coil(volume, header["affine"], tpm, device)
    out = mprageise(_to_fit(uni, device)[0], even)
    return nib.Nifti1Image(out.cpu().numpy().T.copy(), uni.affine)


def one_t1(
    t1: Sequence[str | Path],
    mp2rage: Mp2rage | None,
    tpm: str | Path | None,
    device: torch.device,
) -> tuple[nib.Nifti1Image, str]:
    """The image to make the surfaces from, out of whatever there is, and a line on how it came.

    A T1 goes before an MP2RAGE. A UNI without INV2 is taken as it is, noise and all. ``tpm``,
    SPM's tissue template, is only needed for UNI with INV2.
    """
    mp2rage = mp2rage or Mp2rage()
    if len(t1) == 1:
        return read_scan(t1[0]), f"{t1[0]} as it is"
    if len(t1):
        mean, away, at = average_t1(t1, device)
        off = ", ".join(f"{d:.1f}" for d in away)
        return mean, f"{len(t1)} T1s averaged on {t1[at]}; the others lay {off} mm from it"
    if mp2rage.uni is None:
        raise ValueError("give a T1 or the UNI of an MP2RAGE")
    if mp2rage.inv2 is None:
        uni = read_scan(mp2rage.uni)
        data = _from_zero(np.asarray(uni.dataobj))
        return nib.Nifti1Image(data, uni.affine), f"{mp2rage.uni}; without INV2 its noise stays"
    if tpm is None:
        raise ValueError("a T1 from UNI and INV2 takes SPM's tissue template")
    return clean_t1(mp2rage, tpm, device), "UNI times INV2, as presurfer makes it"


def mp2rage_on_t1(
    scans: Mp2rage,
    t1: np.ndarray,
    affine: np.ndarray,
    device: torch.device,
    brain: np.ndarray | None = None,
) -> tuple[dict[str, nib.Nifti1Image], float]:
    """The MP2RAGE's images with affines that put them where the T1 is, and how far that moved them.

    Their voxels are left alone. ``brain`` marks the T1's brain, if it is known already.
    """
    from fastfuncstuff.processing.presurf import mprageise

    images = {name: read_scan(path) for name, path in scans.files().items()}
    first = next(iter(images.values()))
    for name, image in images.items():
        if image.shape != first.shape or not np.allclose(image.affine, first.affine, atol=1e-3):
            raise ValueError(f"the MP2RAGE's {name} is not on the grid of its other images")
    seen = first
    if "uni" in images and "inv2" in images:
        clean = mprageise(
            torch.from_numpy(_from_zero(np.asarray(images["uni"].dataobj))),
            torch.from_numpy(np.asarray(images["inv2"].dataobj)),
        )
        seen = nib.Nifti1Image(clean.numpy(), first.affine)
    to_scan, moved = _found(seen, t1, brain, affine, device, "lpa")
    if moved == 0:
        return images, 0.0
    back = np.linalg.inv(to_scan)
    return {
        n: nib.Nifti1Image(np.asarray(i.dataobj), back @ i.affine) for n, i in images.items()
    }, moved


@dataclass
class HeadScans:
    """The scans of one head on the voxels of one T1. ``others`` may hold T2, inv1, inv2, uni."""

    t1: nib.Nifti1Image
    others: dict[str, nib.Nifti1Image] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def gather(
    t1: Sequence[str | Path] = (),
    t2: Sequence[str | Path] = (),
    mp2rage: Mp2rage | None = None,
    tpm: str | Path | None = None,
    device: torch.device | str = "cpu",
    brain: np.ndarray | None = None,
) -> HeadScans:
    """Everything there is of one head, lined up: see :func:`one_t1` for what the T1 is made of.

    The T1 keeps the voxels, scanner coordinates and brightness it was scanned with.
    """
    device, mp2rage = torch.device(device), mp2rage or Mp2rage()
    image, how = one_t1(t1, mp2rage, tpm, device)
    out = HeadScans(image, notes=[f"T1: {how}"])
    data, affine = np.asarray(image.dataobj), image.affine
    if len(t2):
        scan, moved = t2_on_t1(t2, data, affine, device, brain)
        out.others["T2"] = nib.Nifti1Image(scan, affine)
        out.notes.append(f"T2: {_how_far(moved)}")
    if not mp2rage.files():
        return out
    if len(t1):
        images, moved = mp2rage_on_t1(mp2rage, data, affine, device, brain)
        out.notes.append(f"MP2RAGE: {_how_far(moved)}")
    else:  # the T1 is made of them, so they lie on it
        images = {name: read_scan(path) for name, path in mp2rage.files().items()}
    for name, scan in images.items():
        out.others[name] = nib.Nifti1Image(_sample(scan, np.eye(4), data.shape, affine), affine)
    return out


def _how_far(moved: float) -> str:
    return f"moved {moved:.1f} mm to fit the T1" if moved else "left where it was given"
