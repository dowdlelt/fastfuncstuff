"""CLI: retinotopic maps from an ffs_pyrf bucket, on an equal-area view of the sphere.

Command: ffs_util_prfplot

Usage:
    ffs_util_prfplot -input prf.lh.func.gii -fs_subj /fs/sub-01 -prefix prf_maps.png
    ffs_util_prfplot -input prf.lh.func.gii -fs_subj /fs/sub-01 -center medial \
        -radius 60 -maps angle eccentricity rfsize -units deg -prefix medial.png
    ffs_util_prfplot -input prf.nii.gz -fs_subj /fs/sub-01 -prefix prf_maps.png \
        -surf_save prf_surf
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser

_DESCRIPTION = """\
Draws polar angle, eccentricity, R2 (or any sub-brick) of an ffs_pyrf surface
bucket on the subject's sphere, flattened by an equal-area (Lambert) projection:
nothing is cut, neighbours stay neighbours, and area is not distorted. One row per
map, one column per hemisphere; the .lh / .rh partner of -input is found beside it.

The view looks at the sphere from outside, dorsal up, so every subject and both
hemispheres come out the same way round. Where it looks:
  -center visual      (default) early visual cortex: the centre of V1+V2 on the
                      registered sphere (fsaverage's labels), medial and below the
                      pole -- the same place for every subject and every map
  -center auto        the R2-weighted centre of the vertices that pass -r2_min --
                      the responsive cortex, found without labels
  -center posterior | anterior | dorsal | ventral | lateral | medial
  -center rois        the centre of the -rois labels
  -center_xyz X Y Z   any direction on the sphere (FreeSurfer: x right, y anterior,
                      z superior)
-radius is how far the view reaches, in degrees of arc on the sphere (the zoom).
-align rois turns the view so the labelled region's long axis is horizontal (with
V1 alone in -rois, the calcarine runs left-right); -rotate then turns it further.

Surfaces come from the bucket itself: ffs_pyrf records the mesh it was fitted on
and the FreeSurfer subject. On the subject's own mesh, its ?h.sphere and ?h.sulc are
used; on a template (onavg-ico64, ...) the template's ?h.sphere.reg, with the
subject's sulcal depth carried onto it through ?h.sphere.reg for the grey underlay.
-fs_subj, -sphere and -underlay override what the bucket says.

Visual-area labels are optional: -rois draws their borders, named, from FreeSurfer
.annot / .label, .mgz or GIfTI files -- one per hemisphere, or names found in the
subject's label/ folder for both (-rois BA_exvivo.thresh.annot -roi_labels V1 V2
MT). Labels on the subject's own mesh are carried onto a template bucket's mesh
through ?h.sphere.reg.

A volume bucket (ffs_pyrf fitted on voxels, .nii / .nii.gz / .nii.zst) is sampled
onto -fs_subj's surfaces first, then drawn exactly like a surface bucket. It must
already be in register with the subject's anatomy (the chain is the identity, as
for ffs_pyrf -fs_subj). Fitted parameters are not a time series, so they are
neither interpolated nor simply averaged. Each vertex reads its own patch of cortex
at the -surf_depths (the footprints ffs_nwarp -surf uses), every read takes the
value of the voxel it lands in (never a blend of two fits), and:
  - polar angle is a circular mean (350 and 10 make 0, not 180);
  - x, y, eccentricity, size and the rest are a weighted median (-surf_stat mean
    for the weighted mean): a stray fit at the screen's edge does not move it;
  - a read's weight is its footprint share times its R2, and nothing below
    -r2_min (-surf_weight none: footprint shares only);
  - R2 is the plain ribbon mean, so -r2_min asks how much of the column the model
    explains.
-surf_save keeps the sampled buckets as PREFIX.lh/rh.func.gii, which this tool
then reads directly with no resampling.

Polar angle uses a colour wheel (0 = right horizontal meridian, 90 = up), coloured
flat per face, because smooth shading would sweep the whole wheel between 350 and
10 degrees. Spatial values are in the bucket's units: degrees when ffs_pyrf had
-screen_extent, aperture pixels otherwise, as the bucket records.
"""

_MAP_STYLE = {
    # name: (colormap, log scale, cyclic period)
    "angle": ("hsv", False, 360.0),
    "eccentricity": ("viridis", False, None),
    "r2": ("magma", False, None),
    "rfsize": ("plasma", True, None),
    "sigma": ("plasma", True, None),
    "exponent": ("cividis", True, None),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_util_prfplot", description=_DESCRIPTION)
    p.add_argument("-input", nargs="+", required=True, metavar="PRF",
                   help="ffs_pyrf surface bucket(s). One hemisphere's file is enough when its "
                   ".lh/.rh partner sits beside it. Or one volume bucket (.nii*), sampled "
                   "onto -fs_subj's surfaces first.")  # fmt: skip
    p.add_argument("-prefix", required=True, metavar="OUT.png",
                   help="Figure to write; the extension picks the format (.png, .pdf, .svg).")  # fmt: skip
    surf = p.add_argument_group("surfaces")
    surf.add_argument("-fs_subj", metavar="DIR", default=None,
                      help="FreeSurfer subject, or a template folder (onavg-ico64): surf/?h.sphere "
                      "(else ?h.sphere.reg) and surf/?h.sulc are used unless -sphere / "
                      "-underlay name others. Default: the subject the bucket records. "
                      "Required for a volume -input: the subject it is sampled onto.")  # fmt: skip
    surf.add_argument("-sphere", nargs="+", metavar="SPHERE", default=None,
                      help="Sphere per hemisphere, in -input's hemisphere order (FreeSurfer "
                      "or .surf.gii), on the bucket's mesh.")  # fmt: skip
    surf.add_argument("-underlay", nargs="+", metavar="MORPH", default=None,
                      help="Sulcal depth or curvature per hemisphere (FreeSurfer morph or "
                      ".shape.gii), drawn grey underneath. 'none' to omit.")  # fmt: skip
    surf.add_argument("-rois", nargs="+", metavar="LABELS", default=None,
                      help="Area labels whose borders are drawn: a file per hemisphere "
                      "(.annot, .label, .mgz, .gii), or one or more names in the subject's "
                      "label/ folder, read as ?h.NAME for each hemisphere (BA_exvivo.thresh.annot, "
                      "V1_exvivo.label V2_exvivo.label).")  # fmt: skip
    vol = p.add_argument_group("volume input (sampled onto -fs_subj's surfaces)")
    vol.add_argument("-surf_mesh", default="native",
                     help="Mesh to sample onto: 'native' or a template folder (onavg-ico64).")  # fmt: skip
    vol.add_argument("-surf_hemi", nargs="+", default=["lh", "rh"], choices=["lh", "rh"],
                     help="Hemispheres to sample and draw.")  # fmt: skip
    vol.add_argument("-surf_depths", nargs="+", type=float, default=None, metavar="FRAC",
                     help="Equivolume depths read, 0 = white and 1 = pial. Default: the five "
                     "equivolume bin centres (0.1 .. 0.9).")  # fmt: skip
    vol.add_argument("-surf_sample_mode", choices=["footprint", "point"], default="footprint",
                     help="footprint reads each vertex's own patch of cortex; point one "
                     "interpolated value per vertex and depth.")  # fmt: skip
    vol.add_argument("-surf_stat", choices=["median", "mean"], default="median",
                     help="Statistic across a vertex's reads for every map but angle (a "
                     "circular mean) and r2 (the plain mean).")  # fmt: skip
    vol.add_argument("-surf_weight", choices=["r2", "none"], default="r2",
                     help="r2: each read weighted by its R2, none under -r2_min; none: "
                     "footprint and depth shares only.")  # fmt: skip
    vol.add_argument("-surf_save", metavar="PREFIX", default=None,
                     help="Also write the sampled buckets as PREFIX.lh.func.gii / "
                     "PREFIX.rh.func.gii.")  # fmt: skip
    maps = p.add_argument_group("maps")
    maps.add_argument("-maps", nargs="+", default=["angle", "eccentricity", "r2"], metavar="MAP",
                      help="Sub-bricks to draw, one row each: angle, eccentricity, r2, rfsize, "
                      "sigma, exponent, or any label in the bucket.")  # fmt: skip
    maps.add_argument("-r2_min", type=float, default=10.0, metavar="PCT",
                      help="Colour only vertices with R2 at or above this (percent).")  # fmt: skip
    maps.add_argument("-ecc_max", type=float, default=None, metavar="E",
                      help="Top of the eccentricity scale. Default: the screen's edge, which "
                      "ffs_pyrf records in the bucket (older buckets: the 95th percentile of "
                      "the best-fit quarter).")  # fmt: skip
    maps.add_argument("-units", default="", metavar="TEXT",
                      help="Label for spatial values. Default: what the bucket records (deg "
                      "or px).")  # fmt: skip
    view = p.add_argument_group("view")
    view.add_argument("-center", default="visual",
                      choices=["auto", "rois", "visual", "posterior", "anterior", "dorsal",
                               "ventral", "lateral", "medial"],
                      help="Where the view looks (see above).")  # fmt: skip
    view.add_argument("-center_xyz", nargs=3, type=float, metavar=("X", "Y", "Z"), default=None,
                      help="Look along this direction instead (overrides -center).")  # fmt: skip
    view.add_argument("-radius", type=float, default=42.0, metavar="DEG",
                      help="How far the view reaches from its centre, in degrees of arc.")  # fmt: skip
    view.add_argument("-align", choices=["none", "rois"], default="none",
                      help="rois: turn the view so the labelled region's long axis is "
                      "horizontal.")  # fmt: skip
    view.add_argument(
        "-roi_labels",
        nargs="+",
        default=None,
        metavar="LABEL",
        help="Keep only these labels of -rois, by name (V1 matches "
        "V1_exvivo.thresh) or value; the rest are not drawn.",
    )
    view.add_argument("-roi_subset", nargs="+", default=None, metavar="LABEL",
                      help="Labels -center rois and -align rois use, by name or value (e.g. V1, "
                      "or 1 in a V1-V4 file). Default: every label drawn.")  # fmt: skip
    view.add_argument("-rotate", type=float, default=0.0, metavar="DEG",
                      help="Turn the view counter-clockwise by this much.")  # fmt: skip
    out = p.add_argument_group("figure")
    out.add_argument("-panel_size", type=float, default=3.2, metavar="IN",
                     help="Width of one panel, inches.")  # fmt: skip
    out.add_argument("-dpi", type=int, default=150, help="Resolution of raster output.")
    out.add_argument("-title", default=None, help="Figure title. Default: the input's name.")
    return p.parse_args(argv)


def _load_surface(path: str) -> tuple[np.ndarray, np.ndarray]:
    import nibabel as nib

    from fastfuncstuff.io.gifti import is_gifti, load_gifti_surface

    if is_gifti(path):
        vertices, faces, _ = load_gifti_surface(path)
        return vertices, faces
    vertices, faces = nib.freesurfer.read_geometry(path)
    return np.asarray(vertices, np.float64), np.asarray(faces, np.int64)


def _load_per_vertex(path: str, n_vertices: int) -> np.ndarray:
    """A morph or label file as one value per vertex."""
    import nibabel as nib

    from fastfuncstuff.io.gifti import is_gifti, load_gifti_data

    lower = path.lower()
    if is_gifti(path):
        values = np.asarray(load_gifti_data(path)[0])
        values = values[:, 0] if values.ndim == 2 else values
    elif lower.endswith((".mgz", ".mgh", ".nii", ".nii.gz")):
        values = np.asarray(nib.load(path).dataobj).reshape(-1)  # ty: ignore[unresolved-attribute]
    elif lower.endswith(".annot"):
        values = nib.freesurfer.read_annot(path)[0]
        values = np.where(values < 0, 0, values + 1)  # unlabelled -> 0
    elif lower.endswith(".label"):
        values = np.zeros(n_vertices)
        values[nib.freesurfer.read_label(path)] = 1
    else:
        values = nib.freesurfer.read_morph_data(path)
    values = np.asarray(values)
    if n_vertices >= 0 and values.shape[0] != n_vertices:
        raise ValueError(f"{path} has {values.shape[0]} values, the mesh {n_vertices} vertices")
    return values


def _registered_center(
    direction: np.ndarray, hemi: str, sphere: str, vertices: np.ndarray
) -> np.ndarray:
    """A direction on the registered sphere, as seen on the sphere being drawn.

    A template bucket is drawn on sphere.reg itself. A subject's own ?h.sphere is
    not registered, so the vertices within 10 degrees of ``direction`` on the
    ?h.sphere.reg beside it (same mesh) are found and their mean taken on ?h.sphere.
    """
    if "sphere.reg" in os.path.basename(sphere):
        return direction
    reg_path = Path(sphere).with_name(f"{hemi}.sphere.reg")
    if reg_path.is_file():
        reg, _ = _load_surface(str(reg_path))
        if len(reg) == len(vertices):
            reg_unit = reg / np.linalg.norm(reg, axis=1, keepdims=True)
            near = reg_unit @ direction >= np.cos(np.deg2rad(10))
            if near.any():
                unit = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
                return unit[near].mean(axis=0)
    print(f"{hemi}: no {reg_path.name} beside {sphere}; -center visual is approximate")
    return direction


def _subjects(fs_subj: str | None, meta: dict[str, str]) -> list[Path]:
    """FreeSurfer folders to look in: -fs_subj, then the subject the bucket records."""
    out: list[Path] = []
    for name in (fs_subj, meta.get("subject")):
        if name and Path(name, "surf").is_dir() and Path(name) not in out:
            out.append(Path(name))
    return out


def _resolve_surfaces(
    hemi: str,
    n_vertices: int,
    meta: dict[str, str],
    bucket_path: str,
    fs_subj: str | None,
    sphere: str | None,
    underlay: str | None,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray | None, str]:
    """``(sphere path, vertices, faces, underlay values, underlay source)`` for a bucket.

    Explicit -sphere / -fs_subj come first, then what ffs_pyrf recorded: the template
    folder named by ``mesh`` and the ``subject``. A folder's ?h.sphere, else its
    ?h.sphere.reg, is taken when it has the bucket's vertex count. Without a sulc on
    that mesh, the subject's is carried onto a registered sphere through sphere.reg.
    """
    from fastfuncstuff.processing.surface_projection import resolve_mesh, subject_morph_on_mesh

    subjects = _subjects(fs_subj, meta)
    if sphere is not None:
        candidates = [Path(sphere)]
    else:
        folders = list(subjects[:1])
        mesh = meta.get("mesh", "native")
        if mesh != "native":
            for anchor in subjects or [Path(".")]:
                try:
                    folder = resolve_mesh(mesh, anchor)
                except FileNotFoundError:
                    continue
                if folder is not None:
                    folders.append(folder)
                    break
        folders += subjects[1:]
        candidates = [f / "surf" / f"{hemi}.{n}" for f in folders for n in ("sphere", "sphere.reg")]
    tried = []
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        vertices, faces = _load_surface(str(path))
        if len(vertices) == n_vertices:
            break
        tried.append(f"{path} ({len(vertices)})")
    else:
        if tried:
            raise SystemExit(
                f"ffs_util_prfplot: {bucket_path} has {n_vertices} vertices, "
                f"{'; '.join(tried)}: not the same mesh"
            )
        looked = ", ".join(str(c) for c in candidates) or "nothing: the bucket names no subject"
        raise SystemExit(f"ffs_util_prfplot: no {hemi} sphere found (looked at {looked}); "
                         "give -fs_subj or -sphere")  # fmt: skip

    if underlay == "none":
        return str(path), vertices, faces, None, "none"
    if underlay is not None:
        return str(path), vertices, faces, _load_per_vertex(underlay, n_vertices), underlay
    on_mesh = path.parent / f"{hemi}.sulc"
    if sphere is None and on_mesh.is_file():
        values = _load_per_vertex(str(on_mesh), n_vertices)
        return str(path), vertices, faces, values, str(on_mesh)
    for subject in subjects:
        sulc = subject / "surf" / f"{hemi}.sulc"
        if not sulc.is_file():
            continue
        import nibabel as nib

        values = np.asarray(nib.freesurfer.read_morph_data(sulc))
        if len(values) == n_vertices:
            return str(path), vertices, faces, values, str(sulc)
        if "sphere.reg" in path.name and (subject / "surf" / f"{hemi}.sphere.reg").is_file():
            values = subject_morph_on_mesh(subject, hemi, vertices)
            return str(path), vertices, faces, values, f"{sulc} via sphere.reg"
    return str(path), vertices, faces, None, "none found"


def _pick_labels(wanted: list[str], names: dict[int, str], where: str) -> list[int]:
    from fastfuncstuff.surface.labels import pick_labels

    try:
        return pick_labels(wanted, names, where)
    except ValueError as e:
        raise SystemExit(f"ffs_util_prfplot: {e}") from None


def _load_rois(
    specs: list[str],
    hemi: str,
    n_vertices: int,
    subjects: list[Path],
    sphere: str,
    vertices: np.ndarray,
    keep: list[str] | None,
) -> tuple[np.ndarray, dict[int, str]]:
    """``(label per bucket vertex, names)``: :func:`surface.labels.load_rois`, with a
    template bucket (drawn on its sphere.reg) as the mesh labels are carried onto."""
    from fastfuncstuff.surface.labels import load_rois

    owner = next((s for s in subjects if (s / "surf" / f"{hemi}.sphere.reg").is_file()), None)
    target = vertices if "sphere.reg" in os.path.basename(sphere) else None
    try:
        labels, names, _ = load_rois(specs, hemi, n_vertices, owner, target, keep)
    except ValueError as e:
        raise SystemExit(f"ffs_util_prfplot: {e}") from None
    return labels, names


def _roi_specs(rois: list[str], hemis: list[str], hemi: str, subjects: list[Path]) -> list[str]:
    """One hemisphere's label files: :func:`surface.labels.roi_files`."""
    from fastfuncstuff.surface.labels import roi_files

    subject = next(
        (s for s in subjects if (s / "label").is_dir()), subjects[0] if subjects else None
    )
    try:
        return roi_files(rois, hemi, subject)
    except ValueError as e:
        raise SystemExit(f"ffs_util_prfplot: {e}") from None


def _load_bucket(path: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.gifti import surface_meta

    image = load_nifti(path)
    meta = surface_meta(image.header) or {}
    labels = meta.get("brick_labels", "").split("\t")
    data = np.asarray(image.dataobj, np.float64).reshape(image.shape[0], -1)
    if len(labels) != data.shape[1] or not all(labels):
        raise ValueError(f"{path} has no sub-brick labels; is it an ffs_pyrf bucket?")
    return dict(zip(labels, data.T, strict=True)), meta


def _is_volume(path: str) -> bool:
    from fastfuncstuff.io.gifti import is_gifti

    return not is_gifti(path) and path.lower().endswith((".nii", ".nii.gz", ".nii.zst"))


def _sample_volume(args) -> list[tuple[str, str, dict[str, np.ndarray], dict[str, str]]]:
    """``[(hemi, source, bucket, meta), ...]`` from one volume bucket, sampled."""
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.headers import read_brick_labels
    from fastfuncstuff.processing.prf_surface_sample import sample_prf_bucket
    from fastfuncstuff.processing.surface_projection import DEFAULT_DEPTHS

    if len(args.input) != 1:
        raise SystemExit("ffs_util_prfplot: a volume -input is one bucket (both hemispheres)")
    if not args.fs_subj:
        raise SystemExit("ffs_util_prfplot: a volume -input needs -fs_subj to sample onto")
    if args.surf_depths is not None and not all(0 <= f <= 1 for f in args.surf_depths):
        raise SystemExit("ffs_util_prfplot: -surf_depths are fractions, 0 (white) to 1 (pial)")
    path = args.input[0]
    image = load_nifti(path)
    labels = read_brick_labels(image)
    data = np.asarray(image.dataobj, np.float32)
    data = data.reshape((*data.shape[:3], -1))
    if len(labels) != data.shape[-1] or not all(labels):
        raise SystemExit(f"ffs_util_prfplot: {path} has no sub-brick labels; is it an "
                         "ffs_pyrf bucket?")  # fmt: skip
    bucket = dict(zip(labels, np.moveaxis(data, -1, 0), strict=True))
    if "r2" not in bucket:
        raise SystemExit(f"ffs_util_prfplot: {path} has no r2 to weight and threshold by")
    missing = [name for name in args.maps if name not in bucket]
    if missing:
        raise SystemExit(f"ffs_util_prfplot: {path} has no {', '.join(missing)}; it has "
                         f"{', '.join(labels)}")  # fmt: skip
    try:
        sampled = sample_prf_bucket(
            bucket,
            image.affine,
            tuple(float(z) for z in image.header.get_zooms()[:3]),
            args.fs_subj,
            labels=[*args.maps, "r2"],
            r2_min=args.r2_min / 100.0,  # the bucket's r2 is a fraction
            weight=args.surf_weight,
            stat=args.surf_stat,
            mesh=args.surf_mesh,
            hemis=tuple(args.surf_hemi),
            fractions=tuple(args.surf_depths) if args.surf_depths else DEFAULT_DEPTHS,
            sample=args.surf_sample_mode,
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"ffs_util_prfplot: {error}") from error
    out = []
    for part in sampled:
        out.append((part.hemi, path, part.maps, part.meta))
        print(f"{part.hemi}: sampled {int(part.covered.sum())} of {part.covered.size} vertices "
              f"({args.surf_weight}-weighted {args.surf_stat}, depths {part.meta['depths']})")  # fmt: skip
        if args.surf_save:
            _save_sampled(f"{args.surf_save}.{part.hemi}.func.gii", part.maps, part.meta)
    return out


def _save_sampled(path: str, maps: dict[str, np.ndarray], meta: dict[str, str]) -> None:
    """A sampled bucket as a GIfTI this tool (and the viewer) reads like ffs_pyrf's own."""
    import nibabel as nib

    from fastfuncstuff.io.gifti import save_nifti_data_as_gifti, set_surface_meta

    labels = list(maps)
    values = np.stack([maps[k] for k in labels], axis=1).astype(np.float32)
    header = nib.Nifti2Image(np.zeros((len(values), 1, 1, 1), np.float32), np.eye(4)).header
    set_surface_meta(header, meta)
    save_nifti_data_as_gifti(path, values[:, None, None, :], header=header, brick_labels=labels)
    print(f"Wrote {path}")


def _pair_inputs(inputs: list[str]) -> list[tuple[str, str]]:
    """``[(hemi, path), ...]`` in lh, rh order."""
    from fastfuncstuff.processing.ribbon_sample import group_hemisphere_files, hemisphere_of

    if len(inputs) == 1:
        try:
            grouped = group_hemisphere_files(inputs)
        except FileNotFoundError:
            grouped = None
        if grouped is not None:
            return list(zip(grouped[1], grouped[0][0], strict=True))
    pairs = []
    for path in inputs:
        found = hemisphere_of(path)
        if found is None:
            raise ValueError(
                f"cannot tell which hemisphere {path} is: name it ...lh... or ...rh..."
            )
        pairs.append((found[0], path))
    return sorted(pairs, key=lambda pair: pair[0])


def _per_hemi(option: list[str] | None, name: str, hemis: list[str]) -> list[str | None]:
    if option is None:
        return [None] * len(hemis)
    if len(option) != len(hemis):
        raise ValueError(f"-{name} needs one file per hemisphere ({len(hemis)}), got {len(option)}")
    return list(option)


def _style(name: str, values: np.ndarray, shown: np.ndarray, r2: np.ndarray, args) -> tuple:
    """``(cmap, norm, period, colorbar label)`` for one map."""
    from matplotlib.colors import LogNorm, Normalize

    cmap, log, period = _MAP_STYLE.get(name, ("viridis", False, None))
    units = f" ({args.units})" if args.units else ""
    finite = values[shown & np.isfinite(values)]
    if name == "angle":
        return cmap, Normalize(0, 360), period, "polar angle (deg)"
    if name == "r2":
        top = float(np.nanpercentile(finite, 99)) if finite.size else 100.0
        return cmap, Normalize(args.r2_min, max(top, args.r2_min + 1)), None, "R² (%)"
    if name == "eccentricity":
        # From the best-fit quarter: off-screen fits (centres a screen width out,
        # weak R2) otherwise set the top and crush the on-screen gradient.
        top = args.ecc_max
        if top is None and finite.size:
            best = shown & np.isfinite(values) & (r2 >= np.nanpercentile(r2[shown], 75))
            top = float(np.nanpercentile(values[best], 95))
        return cmap, Normalize(0, top or 1.0), None, f"eccentricity{units}"
    positive = finite[finite > 0] if log else finite
    if positive.size == 0:
        return cmap, Normalize(0, 1), None, name
    low, high = np.nanpercentile(positive, [5, 95])
    high = high if high > low else low * 1.01 + 1e-12
    label = f"{name}{units}" if name in ("rfsize", "sigma", "x", "y") else name
    return cmap, (LogNorm(low, high) if log else Normalize(low, high)), None, label


def _angle_wheel(ax) -> None:
    """The visual field as a colour wheel: the legend for polar angle."""
    edges = np.linspace(0, 2 * np.pi, 361)
    t, r = np.meshgrid(edges, [0.45, 1.0])
    centres = np.rad2deg(edges[:-1] + np.pi / 360)[None, :]
    ax.pcolormesh(r * np.cos(t), r * np.sin(t), centres, cmap="hsv", vmin=0, vmax=360,
                  shading="flat")  # fmt: skip
    for degrees, text in ((0, "R"), (90, "up"), (180, "L"), (270, "down")):
        angle = np.deg2rad(degrees)
        ax.text(1.3 * np.cos(angle), 1.3 * np.sin(angle), text, ha="center", va="center",
                fontsize=7)  # fmt: skip
    ax.set_aspect("equal")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_axis_off()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fastfuncstuff.surface.flatmap import center_direction, draw_flat_map, sphere_view

    if _is_volume(args.input[0]):
        entries = _sample_volume(args)
    else:
        entries = [(hemi, path, *_load_bucket(path)) for hemi, path in _pair_inputs(args.input)]
    hemis = [hemi for hemi, *_ in entries]
    spheres = _per_hemi(args.sphere, "sphere", hemis)
    underlays = (
        ["none"] * len(hemis)
        if args.underlay == ["none"]
        else _per_hemi(args.underlay, "underlay", hemis)
    )
    if (args.center == "rois" or args.align == "rois") and args.rois is None:
        raise SystemExit("ffs_util_prfplot: -center rois and -align rois need -rois")

    panels = []
    panel_r2: list[np.ndarray] = []
    for (hemi, path, bucket, bucket_meta), sphere, underlay in zip(
        entries, spheres, underlays, strict=True
    ):
        n_vertices = len(next(iter(bucket.values())))
        sphere, vertices, faces, underlay_values, underlay_from = _resolve_surfaces(
            hemi, n_vertices, bucket_meta, path, args.fs_subj, sphere, underlay
        )
        print(f"{hemi}: sphere {sphere}; underlay {underlay_from}")
        if not args.units:
            args.units = bucket_meta.get("prf_units", "")
        if args.ecc_max is None and bucket_meta.get("prf_stimulus_radius"):
            args.ecc_max = float(bucket_meta["prf_stimulus_radius"])
        missing = [name for name in args.maps if name not in bucket]
        if missing:
            raise SystemExit(f"ffs_util_prfplot: {path} has no {', '.join(missing)}; it has "
                             f"{', '.join(bucket)}")  # fmt: skip
        subjects = _subjects(args.fs_subj, bucket_meta)
        roi_files = _roi_specs(args.rois, hemis, hemi, subjects) if args.rois else []
        labels, label_names, chosen = None, {}, None
        if roi_files:
            labels, label_names = _load_rois(roi_files, hemi, n_vertices, subjects, sphere,
                                             vertices, args.roi_labels)  # fmt: skip
            print(f"{hemi}: rois {', '.join(label_names.values())} from {' '.join(roi_files)}")
            subset = (
                None
                if args.roi_subset is None
                else _pick_labels(args.roi_subset, label_names, " ".join(roi_files))
            )
            chosen = labels > 0 if subset is None else np.isin(labels, subset)
            if (args.center == "rois" or args.align == "rois") and not chosen.any():
                raise SystemExit(f"ffs_util_prfplot: {' '.join(roi_files)} has none of "
                                 f"labels {args.roi_subset}")  # fmt: skip
        r2 = 100.0 * bucket["r2"] if "r2" in bucket else np.full(n_vertices, 100.0)
        shown = np.isfinite(r2) & (r2 >= args.r2_min)
        if args.center_xyz is not None:
            center = np.asarray(args.center_xyz, float)
        elif args.center == "rois":
            assert chosen is not None
            unit = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
            center = unit[chosen].mean(axis=0)
        elif args.center == "auto":
            unit = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
            weights = np.where(shown, r2, 0.0)
            center = (
                (unit * weights[:, None]).sum(axis=0)
                if shown.sum() >= 10
                else center_direction("posterior")
            )
        elif args.center == "visual":
            center = _registered_center(center_direction("visual", hemi), hemi, sphere, vertices)
        else:
            center = center_direction(args.center, hemi)
        view = sphere_view(
            vertices,
            faces,
            center,
            radius_deg=args.radius,
            rotate_deg=args.rotate,
            align=None if args.align == "none" else chosen,
        )
        panels.append((hemi, view, bucket, shown, underlay_values, labels, label_names))
        panel_r2.append(r2)

    n_rows, n_cols = len(args.maps), len(panels)
    size = args.panel_size
    # A narrow last column holds each row's colorbar or angle wheel, so every map
    # panel keeps the same size.
    fig = plt.figure(figsize=(size * (n_cols + 0.35), size * n_rows + 0.5))
    grid = fig.add_gridspec(n_rows, n_cols + 1, width_ratios=[1.0] * n_cols + [0.35])
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(n_cols)] for r in range(n_rows)])
    for row, name in enumerate(args.maps):
        values_all = [
            100.0 * bucket[name] if name == "r2" else bucket[name]
            for _, _, bucket, _, _, _, _ in panels
        ]
        pooled = np.concatenate(values_all)
        pooled_shown = np.concatenate([shown for _, _, _, shown, _, _, _ in panels])
        pooled_r2 = np.concatenate([r2 for r2 in panel_r2])
        cmap, norm, period, label = _style(name, pooled, pooled_shown, pooled_r2, args)
        mappable = None
        for col, (hemi, view, _, shown, underlay_values, labels, names) in enumerate(panels):
            drawn = draw_flat_map(
                axes[row, col],
                view,
                values_all[col],
                cmap=cmap,
                norm=norm,
                mask=shown,
                underlay=underlay_values,
                borders=labels,
                border_names=names,
                period=period,
                title=f"{label} · {hemi}",
            )
            mappable = mappable or drawn
        side = fig.add_subplot(grid[row, n_cols])
        if name == "angle":
            _angle_wheel(side.inset_axes((0.0, 0.25, 1.0, 0.5)))
            side.set_axis_off()
        elif mappable is not None:
            fig.colorbar(mappable, cax=side.inset_axes((0.25, 0.15, 0.18, 0.7)), label=label)
            side.set_axis_off()
        else:
            side.set_axis_off()
    title = args.title if args.title is not None else os.path.basename(entries[0][1])
    fig.suptitle(f"{title}   (R² ≥ {args.r2_min:g}%)", fontsize=10)
    fig.savefig(args.prefix, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.prefix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
