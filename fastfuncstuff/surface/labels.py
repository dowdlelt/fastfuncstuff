"""Surface ROIs: FreeSurfer .annot / .label (or per-vertex files) as one label per vertex.

Shared by ``ffs_util_prfplot`` and ``ffs_util_surfplot``. A label set is read for one
hemisphere, on whichever mesh is being drawn: a file on the subject's own mesh is
carried onto a template mesh through ``?h.sphere.reg``, taking the nearest corner so
two labels are never blended into a third.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

__all__ = ["load_rois", "pick_labels", "read_labels", "roi_files", "short_names"]

#: Annotation entries that name no region: never drawn, never named.
_NOT_REGIONS = {"unknown", "???", "medial_wall", "corpuscallosum"}


def read_labels(path: str) -> tuple[np.ndarray, dict[int, str], dict[int, tuple[int, int, int]]]:
    """A label file's integer per vertex (0 = none), its names and colours.

    ``.annot`` keeps its own colour table; a ``.label`` is one region (value 1) and
    has no colour; anything else (.mgz, .gii, a morph file) is taken as integers.
    """
    import nibabel as nib

    name = os.path.basename(path)
    if name.lower().endswith(".annot"):
        values, ctab, names = nib.freesurfer.read_annot(path)
        names = [n.decode() if isinstance(n, bytes) else n for n in names]
        named = {i + 1: n for i, n in enumerate(names) if n.lower() not in _NOT_REGIONS}
        colours = {
            k: (int(ctab[k - 1, 0]), int(ctab[k - 1, 1]), int(ctab[k - 1, 2])) for k in named
        }
        values = np.where(values < 0, 0, values + 1)
        values[~np.isin(values, list(named))] = 0
        return values.astype(np.int64), short_names(named), colours
    if name.lower().endswith(".label"):
        ids = np.asarray(nib.freesurfer.read_label(path), np.int64)
        values = np.zeros(int(ids.max()) + 1, np.int64)
        values[ids] = 1
        stem = name.removesuffix(".label")
        stem = stem.split(".", 1)[1] if stem[:3] in ("lh.", "rh.") else stem
        return values, {1: stem.replace(".", "_").split("_")[0]}, {}
    return _per_vertex(path).astype(np.int64), {}, {}


def _per_vertex(path: str) -> np.ndarray:
    import nibabel as nib

    from fastfuncstuff.io.gifti import is_gifti, load_gifti_data

    if is_gifti(path):
        values = np.asarray(load_gifti_data(path)[0])
        return values[:, 0] if values.ndim == 2 else values
    if path.lower().endswith((".mgz", ".mgh", ".nii", ".nii.gz")):
        return np.asarray(nib.load(path).dataobj).reshape(-1)  # ty: ignore[missing-attribute]
    return np.asarray(nib.freesurfer.read_morph_data(path))


def short_names(named: dict[int, str]) -> dict[int, str]:
    """Drop the suffix every name shares (``_exvivo.thresh``, ``.mpm.vpnl``)."""
    names = list(named.values())
    if len(names) < 2:
        return named
    rev = os.path.commonprefix([n[::-1] for n in names])[::-1]
    cut = min((rev.find(c) for c in "_." if c in rev), default=-1)
    if cut < 0:
        return named
    suffix = rev[cut:]
    return {k: v.removesuffix(suffix) or v for k, v in named.items()}


def pick_labels(wanted: list[str], names: dict[int, str], where: str) -> list[int]:
    """Label values for names (exact, or a name's first ``_`` / ``.`` part) or numbers."""
    out = []
    for want in wanted:
        if want.isdigit():
            out.append(int(want))
            continue
        hits = [k for k, n in names.items() if n == want or re.split(r"[_.]", n)[0] == want]
        if not hits:
            raise ValueError(f"{where} has no label {want!r}; it has "
                             f"{', '.join(names.values()) or 'no names'}")  # fmt: skip
        out += hits
    return out


def load_rois(
    specs: list[str],
    hemi: str,
    n_vertices: int,
    owner: Path | None,
    target_sphere: np.ndarray | None,
    keep: list[str] | None = None,
) -> tuple[np.ndarray, dict[int, str], dict[int, tuple[int, int, int]]]:
    """``(label per drawn vertex, names, colours)`` from label files of one hemisphere.

    ``owner`` is the FreeSurfer subject whose ``?h.sphere.reg`` carries labels on its
    own mesh; ``target_sphere`` is the drawn mesh on the registered sphere when that
    mesh is *not* the subject's own (a template), else None. Several files stack, each
    numbered after the last.
    """
    from fastfuncstuff.processing.surface_projection import subject_lookup_on_mesh

    labels = np.zeros(n_vertices, np.int64)
    names: dict[int, str] = {}
    colours: dict[int, tuple[int, int, int]] = {}
    for spec in specs:
        values, these, cols = read_labels(spec)
        # A .label lists vertex ids, so its length says nothing about its mesh: one in
        # the subject's own folder is on the subject's mesh, any other on the drawn one.
        is_label = spec.lower().endswith(".label")
        in_subject = owner is not None and Path(spec).resolve().is_relative_to(owner.resolve())
        on_drawn = (
            len(values) <= n_vertices and not (in_subject and target_sphere is not None)
            if is_label
            else len(values) == n_vertices
        )
        if on_drawn:
            values = np.pad(values, (0, n_vertices - len(values)))
        else:
            if owner is None or target_sphere is None:
                raise ValueError(f"{spec} has {len(values)} vertices, the drawn mesh "
                                 f"{n_vertices}, and no sphere.reg to carry it over")  # fmt: skip
            look = subject_lookup_on_mesh(owner, hemi, target_sphere)
            n_native = int(look.faces.max()) + 1
            if is_label and len(values) <= n_native:
                values = np.pad(values, (0, n_native - len(values)))
            if len(values) != n_native:
                raise ValueError(f"{spec} is on neither the drawn mesh nor {owner}'s")
            values = look.nearest(values)
        if not these:
            these = {int(v): str(int(v)) for v in np.unique(values) if v}
        offset = max(names, default=0)
        mask = values > 0
        labels[mask] = values[mask] + offset
        names.update({k + offset: n for k, n in these.items()})
        colours.update({k + offset: c for k, c in cols.items()})
    if keep:
        chosen = pick_labels(keep, names, " ".join(specs))
        labels[~np.isin(labels, chosen)] = 0
        names = {k: n for k, n in names.items() if k in chosen}
        colours = {k: c for k, c in colours.items() if k in chosen}
    return labels, names, colours


def roi_files(rois: list[str], hemi: str, subject: Path | None) -> list[str]:
    """One hemisphere's label files for ``-rois``.

    Each entry is a file or a name. A file names one hemisphere (``lh.V1.label``,
    ``my_rois.rh.annot``); the other hemisphere's is the same name with lh/rh
    swapped, and a hemisphere without one gets no ROIs from that entry. A file
    naming no hemisphere is used for every hemisphere drawn. A name is looked up in
    the subject's ``label/`` as ``?h.NAME``, ``?h.NAME.annot`` or ``?h.NAME.label``
    (``aparc``, ``aparc.a2009s``, ``BA_exvivo.thresh``, ``V1_exvivo``).
    """
    from fastfuncstuff.processing.ribbon_sample import hemisphere_of, hemisphere_partner

    found = []
    for roi in rois:
        if os.path.isfile(roi):
            got = hemisphere_of(roi)
            if got is None:
                found.append(roi)
                continue
            mine = roi if got[0] == hemi else hemisphere_partner(roi, hemi)
            if os.path.isfile(mine) and mine not in found:
                found.append(mine)
            continue
        if os.sep in roi:
            raise ValueError(f"-rois {roi}: no such file")
        if subject is None:
            raise ValueError(f"-rois {roi}: not a file, and no subject to look it up in")
        tries = [subject / "label" / f"{hemi}.{roi}{ext}" for ext in ("", ".annot", ".label")]
        hit = next((p for p in tries if p.is_file()), None)
        if hit is None:
            other = "rh" if hemi == "lh" else "lh"
            if any(
                (subject / "label" / f"{other}.{roi}{e}").is_file()
                for e in ("", ".annot", ".label")
            ):
                continue  # this one exists for the other hemisphere only
            raise ValueError(f"-rois {roi}: not found ({', '.join(str(p) for p in tries)})")
        found.append(str(hit))
    return found
