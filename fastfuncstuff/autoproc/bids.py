"""Lightweight BIDS scanner for ffs_autoproc.

Deliberately *not* pybids: we walk the tree with pathlib, parse entities from
filenames with a regex, and read JSON sidecars ourselves. This keeps the
dependency surface at zero and — more importantly — lets us encode explicit
fallbacks for the real-world non-compliance we hit in practice (see the
``# quirk:`` notes below), which a strict validator-driven indexer chokes on.

Scope for this milestone: magnitude BOLD, optional per-run phase, magnitude
SBRef, fieldmaps of either flavour — reverse-PE (conventional ``fmap/*_epi`` or
task-tagged ``fmap/*_bold``/``*_sbref``) and dual-echo GRE (``*_phasediff``,
``*_phase1``/``*_phase2``, or a ready-made ``*_fieldmap``) — and a single anat
T1w. Everything is returned as plain dataclasses; reference/warp logic lives in
``plan.py``.
"""

from __future__ import annotations

import functools
import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# BIDS entity = value tokens: ``key-value`` separated by underscores. Value is
# alphanumeric (BIDS forbids separators inside a value).
_ENTITY_RE = re.compile(r"(?:^|_)(?P<key>[a-zA-Z0-9]+)-(?P<val>[a-zA-Z0-9]+)")
# The suffix is the final ``_<suffix>`` before the extension (bold, sbref, epi,
# T1w, ...). ``part``/``dir``/etc. are entities, not suffixes.
_SUFFIX_RE = re.compile(r"_(?P<suffix>[a-zA-Z0-9]+)\.(?:nii\.gz|nii|nii\.zst)$")
_NIFTI_RE = re.compile(r"\.(?:nii\.gz|nii|nii\.zst)$")


def parse_entities(filename: str) -> dict[str, str]:
    """Return the BIDS ``key-value`` entities present in ``filename``."""
    return {m.group("key"): m.group("val") for m in _ENTITY_RE.finditer(filename)}


def parse_suffix(filename: str) -> str | None:
    m = _SUFFIX_RE.search(filename)
    return m.group("suffix") if m else None


def sidecar_path(nifti: Path) -> Path:
    """The ``.json`` sidecar path for a NIfTI (``.nii[.gz|.zst]`` → ``.json``)."""
    return nifti.parent / (_NIFTI_RE.sub("", nifti.name) + ".json")


# ---------------------------------------------------------------------------
# JSON sidecar loading with BIDS inheritance
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def load_sidecar(nifti: Path, bids_root: Path) -> dict:
    """Load a sidecar with BIDS inheritance (dataset-root → subject → session).

    BIDS lets metadata live at coarser levels (e.g. a dataset-root
    ``task-foo_bold.json`` that applies to every ``task-foo`` run — this is how
    ds001555 stores TR/SliceTiming). More-specific files override less-specific
    ones, so we merge from the root down and let the local sidecar win.
    """
    ents = parse_entities(nifti.name)
    suffix = parse_suffix(nifti.name)
    merged: dict = {}
    # Inheritance search dirs, coarse → fine.
    search_dirs = [bids_root]
    sub = ents.get("sub")
    ses = ents.get("ses")
    if sub:
        search_dirs.append(bids_root / f"sub-{sub}")
        if ses:
            search_dirs.append(bids_root / f"sub-{sub}" / f"ses-{ses}")
    search_dirs.append(nifti.parent)
    for d in search_dirs:
        if not d.is_dir():
            continue
        for jf in sorted(d.glob("*.json")):
            jents = parse_entities(jf.name)
            jsuffix = parse_suffix(jf.name + ".nii")  # suffix regex needs an ext
            if jsuffix is None:
                jsuffix = jf.stem.rsplit("_", 1)[-1] if "_" in jf.stem else None
            # An inherited sidecar applies only if its entities are a subset of
            # ours and the suffix matches (BIDS inheritance principle).
            if jsuffix is not None and suffix is not None and jsuffix != suffix:
                continue
            if any(ents.get(k) != v for k, v in jents.items()):
                continue
            merged.update(_load_json(jf))
    # The exact sidecar (same-name) always wins last.
    exact = sidecar_path(nifti)
    if exact.is_file():
        merged.update(_load_json(exact))
    return merged


def find_bids_root(path: Path) -> Path | None:
    """The BIDS dataset root above a file: the nearest dir with dataset_description.json,
    else the parent of the enclosing ``sub-*`` dir. Not ``resolve()``d, so a datalad
    symlink into the annex still finds the dataset it sits in."""
    parents = Path(path).absolute().parents
    for d in parents:
        if (d / "dataset_description.json").is_file():
            return d
    for d in parents:
        if d.name.startswith("sub-"):
            return d.parent
    return None


def inherited_sidecar(nifti: str | Path) -> dict:
    """A NIfTI's sidecar merged with BIDS inheritance, for tools given a bare path."""
    nifti = Path(nifti)
    root = find_bids_root(nifti)
    if root is not None:
        return load_sidecar(nifti, root)
    exact = sidecar_path(nifti)
    return _load_json(exact) if exact.is_file() else {}


# ---------------------------------------------------------------------------
# Events lookup
# ---------------------------------------------------------------------------

# Entities an ``_events.tsv`` may carry, in BIDS filename order. Everything else
# on the BOLD name (part, echo, inv, ...) describes the *image*, not the task, so
# it must be dropped: a `part-mag_bold.nii.gz` run pairs with a `..._events.tsv`
# that has no `part-` at all. Naively swapping `_bold`→`_events` misses it.
_EVENTS_ENTITIES = ("sub", "ses", "task", "acq", "ce", "dir", "rec", "run")
# Preference order for dropping entities to widen the search, finest first.
# `task` is never dropped — an events file without it belongs to a different
# task. Any *subset* is tried, not just prefixes of this list: a hand-written
# `task-X_run-01_events.tsv` sitting next to the runs drops sub and ses while
# keeping run, which no finest-first prefix ever produces.
_EVENTS_DROP_ORDER = ("rec", "ce", "dir", "acq", "run", "ses", "sub")


def find_events(bold_path: Path, bids_root: Path | str | None = None) -> Path | None:
    """The events TSV for a BOLD run, following BIDS inheritance.

    Searches the run's own directory first, then each parent up to ``bids_root``
    (session → subject → dataset root), trying every subset of the droppable
    entities so both a shared ``task-<T>_events.tsv`` and a partly-stripped
    ``task-<T>_run-<N>_events.tsv`` are found, most specific first.
    Returns None when the task has no events anywhere (a resting-state run, or a
    dataset where the timing simply was not shared).
    """
    ents = parse_entities(bold_path.name)
    keys = [k for k in _EVENTS_ENTITIES if k in ents]
    if "task" not in keys:
        return None

    droppable = [k for k in _EVENTS_DROP_ORDER if k in keys]
    subsets = [
        combo for n in range(len(droppable) + 1) for combo in itertools.combinations(droppable, n)
    ]
    # Fewest entities dropped first (most specific match wins); ties broken by
    # dropping the finer entity, which `combinations` already emits in order.
    stems: list[str] = []
    for dropped in subsets:
        kept = [k for k in keys if k not in set(dropped)]
        stem = "_".join(f"{k}-{ents[k]}" for k in kept)
        if stem not in stems:
            stems.append(stem)

    # Walk up in the *given* form (relative stays relative, matching how the rest
    # of the scanner records paths); resolve only to test against bids_root.
    root = Path(bids_root).resolve() if bids_root else None
    dirs = [bold_path.parent]
    for d in bold_path.parent.parents:
        dirs.append(d)
        if root is not None and d.resolve() == root:
            break
        if root is None and len(dirs) > 4:  # func/ → ses → sub → root
            break

    for directory in dirs:
        for s in stems:
            cand = directory / f"{s}_events.tsv"
            if cand.is_file():
                return cand
    return None


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


def _acq_seconds(value) -> float | None:
    """Parse a BIDS ``AcquisitionTime`` into seconds-of-day for ordering.

    Accepts ``"HH:MM:SS[.ffffff]"`` or a full ``...THH:MM:SS`` datetime. Within a
    session (one visit/day) seconds-of-day orders acquisitions correctly.
    """
    if not value:
        return None
    s = str(value)
    if "T" in s:  # datetime → keep the time part
        s = s.split("T", 1)[1]
    try:
        h, m, sec = s.split(":")[:3]
        return int(h) * 3600 + int(m) * 60 + float(sec)
    except (ValueError, TypeError):
        return None


def task_unit(task: str, acq: str) -> str:
    """The task label a run carries once its task is split by acquisition:
    ``checkerboard`` + ``ge`` → ``checkerboardGe``. Alphanumeric, so it stays a
    valid BIDS label inside every ``task-<T>`` token the pipeline writes."""
    return f"{task}{acq[:1].upper()}{acq[1:]}" if acq else task


@dataclass
class BoldRun:
    subject: str
    session: str | None
    task: str
    run: str  # BIDS run entity as-found (may be non-contiguous); "" if absent
    mag_path: Path
    json: dict
    phase_path: Path | None = None
    sbref_path: Path | None = None  # magnitude SBRef, if present
    fmap_id: str | None = None  # assigned in plan.py
    acq: str = ""  # BIDS ``acq-`` entity as-found; "" if absent
    # Multi-echo (BIDS ``echo-`` entity): every echo, in echo order, with its TE in ms
    # from its own sidecar. Empty for single-echo data. ``mag_path`` / ``phase_path``
    # / ``sbref_path`` above are echo 1's, so a stage that only needs one image (moco
    # estimation, coregistration, the means) is unchanged by multi-echo.
    echo_mags: list[Path] = field(default_factory=list)
    echo_phases: list[Path | None] = field(default_factory=list)
    echo_tes: list[float] = field(default_factory=list)

    @property
    def n_echoes(self) -> int:
        return max(1, len(self.echo_mags))

    @property
    def is_multiecho(self) -> bool:
        return len(self.echo_mags) >= 2

    @property
    def tr(self) -> float | None:
        v = self.json.get("RepetitionTime")
        return float(v) if v is not None else None

    @property
    def pe_dir(self) -> str | None:
        return self.json.get("PhaseEncodingDirection")

    @property
    def readout(self) -> float | None:
        """TotalReadoutTime, derived from EffectiveEchoSpacing when the sidecar lacks it."""
        from fastfuncstuff.io.headers import total_readout_time

        return total_readout_time(self.json, self.mag_path)

    @property
    def has_slice_timing(self) -> bool:
        return bool(self.json.get("SliceTiming"))

    @property
    def mr_acquisition_type(self) -> str | None:
        """BIDS ``MRAcquisitionType`` ("2D" / "3D"), or None when absent."""
        v = self.json.get("MRAcquisitionType")
        return str(v).upper() if v else None

    @property
    def task_name(self) -> str:
        # quirk: TaskName is absent from every func sidecar in some
        # data; derive it from the entity so downstream (BIDS validator, GLM)
        # still has one.
        return self.json.get("TaskName") or self.task

    @property
    def rep(self) -> Path:
        """Representative 3D image for registration: SBRef if present, else the
        4D BOLD (the emitter takes a mean/base from it)."""
        return self.sbref_path or self.mag_path

    @property
    def acq_time(self) -> float | None:
        return _acq_seconds(self.json.get("AcquisitionTime"))


@dataclass
class FmapGroup:
    """A fieldmap and the runs it corrects — reverse-PE (``kind="pepolar"``) or
    dual-echo GRE (``kind="b0"``).

    **pepolar.** ``reverse_path`` is the blip-down (opposite PE) image. The
    forward (blip-up) image is ``forward_path`` when ``fmap/`` supplies its own
    matched-PE mate (the AP/PA pair case — the pair is self-contained, so the
    correction never borrows a data run); otherwise it is None and the emitter
    uses the first intended run's SBRef/mean.

    **b0.** ``reverse_path`` holds the primary field source, purely so a group
    always has one representative path; nothing reads it as a reverse-PE image
    (``field_source`` is the honest name for it). The field comes from ``phase_paths``
    (BIDS phase1/phase2), ``phasediff_path`` (Siemens) or ``fieldmap_path``
    (ready-made Hz), plus ``magnitude_paths``. There is no forward image in
    ``fmap/`` at all — a GRE acquisition is not an EPI — so ``forward_path``
    stays None and the emitter always borrows the intended run's rep, which is
    also what ``ffs_util_b0fmap -epi`` needs to put the warp on the EPI grid.

    Runs are associated via ``IntendedFor`` when present, else by task+session.

    ``json`` is the sidecar of the image whose distorted space the estimated
    field lives in: the forward image for a pepolar pair, the lone reverse image
    otherwise. For a b0 group it is the *phase* sidecar, which carries the echo
    times but no EPI geometry — hence ``pe_dir``/``readout`` are None there and
    the emitter reads them from the run (see :func:`plan.split_b0_by_polarity`).
    """

    session: str | None
    fmap_id: str  # human tag: task name, ``acq`` value, or ``dir-run`` fallback
    reverse_path: Path
    json: dict
    # (task, run) pairs — run numbers repeat across tasks, so the pair is the
    # unique run identity this fmap corrects.
    intended_runs: list[tuple[str, str]] = field(default_factory=list)
    forward_path: Path | None = None
    kind: str = "pepolar"  # pepolar | b0
    # --- b0 only ---
    phase_paths: list[Path] = field(default_factory=list)
    phasediff_path: Path | None = None
    fieldmap_path: Path | None = None
    magnitude_paths: list[Path] = field(default_factory=list)
    # Echo times in ms, in image order (b0 only). Empty when the sidecars didn't
    # give them — ffs_util_b0fmap then reads them itself and errors if it can't.
    te_ms: list[float] = field(default_factory=list)
    # PE direction this group's warp was built for, when the group was split by
    # run polarity (b0 only — a measured field serves either polarity, but the
    # warp it produces does not). None means "take it from the run".
    pe_override: str | None = None
    # The BIDS task entity a task-tagged fieldmap carries, and whether its runs came
    # from IntendedFor (authoritative) rather than from matching that task.
    task: str | None = None
    intended_explicit: bool = False

    @property
    def run_ids(self) -> list[str]:
        """Just the run entities (for display), de-duplicated in order."""
        seen: list[str] = []
        for _task, run in self.intended_runs:
            if run not in seen:
                seen.append(run)
        return seen

    @property
    def is_b0(self) -> bool:
        return self.kind == "b0"

    @property
    def field_source(self) -> Path:
        """The image the field is derived from (b0: phasediff/phase1/fieldmap)."""
        return self.reverse_path

    @property
    def readout(self) -> float | None:
        from fastfuncstuff.io.headers import total_readout_time

        if self.is_b0:  # the phase sidecar is not an EPI: no readout of its own
            v = self.json.get("TotalReadoutTime")
            return float(v) if v is not None else None
        meta = dict(self.json)
        if self.pe_override:
            meta["PhaseEncodingDirection"] = self.pe_override
        return total_readout_time(meta, self.reverse_path)

    @property
    def pe_dir(self) -> str | None:
        return self.pe_override or self.json.get("PhaseEncodingDirection")

    @property
    def acq_time(self) -> float | None:
        return _acq_seconds(self.json.get("AcquisitionTime"))


@dataclass
class Session:
    session: str | None
    bold_runs: list[BoldRun] = field(default_factory=list)
    fmaps: list[FmapGroup] = field(default_factory=list)
    anat: Path | None = None  # the T1w this session offers as THE anat
    anats: list[Path] = field(default_factory=list)  # every T1w found here

    @property
    def tasks(self) -> list[str]:
        seen: list[str] = []
        for r in self.bold_runs:
            if r.task not in seen:
                seen.append(r.task)
        return seen


@dataclass
class Subject:
    subject: str
    sessions: list[Session] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------


def _is_phase(nifti: Path, ents: dict[str, str], bids_root: Path) -> bool:
    """True if this file holds phase data.

    quirk: some acquisitions mislabel phase as ``part-sbref_bold``; the only
    reliable signal is the sidecar ``ImageType``: ``PHASE`` from newer dcm2niix,
    or the bare Siemens ``P`` token (vs ``M``) that older conversions keep alone
    -- HiHiFaces' ``_sbref_ph`` and pre-1.5 ``_phase`` fmaps carry only that.
    """
    if ents.get("part") == "phase":
        return True
    image_type = load_sidecar(nifti, bids_root).get("ImageType") or []
    return any("PHASE" in str(t).upper() or str(t).upper() == "P" for t in image_type)


def _norm_id(value: str, prefix: str) -> str:
    """Normalize a user-supplied subject/session id to the bare BIDS value.

    Accepts ``1`` → ``1`` (label ``sub-1``), ``sub-01`` → ``01``, ``SM`` → ``SM``.
    """
    value = str(value)
    return value[len(prefix) :] if value.startswith(prefix) else value


def scan_subject(
    bids_root: str | Path,
    subject: str,
    sessions: list[str] | None = None,
    tasks: list[str] | None = None,
    fmap_pe_dir: str | None = None,
    fmap_kind: str = "auto",
) -> Subject:
    """Scan one subject into a :class:`Subject` tree.

    ``sessions``/``tasks`` optionally restrict the scan (values may be bare
    labels or full ``ses-``/``task-`` forms). Returns sessions and runs in
    directory-sorted order; run numbers are taken as-found (never assumed
    contiguous).

    ``fmap_pe_dir`` names the ``dir`` label whose polarity matches the BOLD runs
    (e.g. ``AP``) — needed to pair opposite-PE fieldmaps when the sidecars omit
    ``PhaseEncodingDirection``. See :func:`_pick_pe_pair`.

    ``fmap_kind`` is ``auto`` | ``pepolar`` | ``b0`` — which fieldmap flavour to
    use from a ``fmap/`` that offers both. See :func:`_scan_fmaps`.
    """
    bids_root = Path(bids_root)
    sub_label = _norm_id(subject, "sub-")
    sub_dir = bids_root / f"sub-{sub_label}"
    if not sub_dir.is_dir():
        raise FileNotFoundError(f"subject dir not found: {sub_dir}")

    want_ses = {_norm_id(s, "ses-") for s in sessions} if sessions else None
    want_task = {_norm_id(t, "task-") for t in tasks} if tasks else None

    session_dirs = sorted(sub_dir.glob("ses-*"))
    if not session_dirs:
        session_dirs = [sub_dir]  # sessionless layout

    out = Subject(subject=sub_label)
    for sdir in session_dirs:
        ses_label = _norm_id(sdir.name, "ses-") if sdir.name.startswith("ses-") else None
        if want_ses is not None and ses_label not in want_ses:
            continue
        sess = _scan_session(
            sdir, bids_root, sub_label, ses_label, want_task, fmap_pe_dir, fmap_kind
        )
        if sess.bold_runs:
            out.sessions.append(sess)
    return out


def scan_all_anats(bids_root: str | Path, subject: str) -> list[Path]:
    """Every T1w this subject has, in EVERY session — including the ones with no
    BOLD runs, which never make it into a :class:`Subject`.

    A dedicated ``ses-anat`` (or an anat collected on a different visit) is the
    normal way a structural is filed, and it is invisible to the functional scan
    that :func:`scan_subject` does."""
    sub_dir = Path(bids_root) / f"sub-{_norm_id(subject, 'sub-')}"
    session_dirs = sorted(sub_dir.glob("ses-*")) or [sub_dir]
    return [p for sdir in session_dirs for p in _scan_anats(sdir)]


def _scan_session(
    sdir: Path,
    bids_root: Path,
    sub_label: str,
    ses_label: str | None,
    want_task: set[str] | None,
    fmap_pe_dir: str | None = None,
    fmap_kind: str = "auto",
) -> Session:
    sess = Session(session=ses_label)

    # ---- func: group by (task, acq, run) so mag/phase/sbref land on one BoldRun ----
    func_dir = sdir / "func"
    grouped: dict[tuple[str, str, str], dict] = {}
    if func_dir.is_dir():
        for nf in sorted(func_dir.glob("*.nii*")):
            if not _NIFTI_RE.search(nf.name):
                continue
            ents = parse_entities(nf.name)
            suffix = parse_suffix(nf.name)
            task = ents.get("task")
            if task is None:
                continue
            if want_task is not None and task not in want_task:
                continue
            run = ents.get("run", "")
            slot = grouped.setdefault((task, ents.get("acq", ""), run), {})
            if "echo" in ents:
                # one sub-slot per echo; without this every echo overwrote the last
                # and a multi-echo run was silently processed as its LAST echo
                try:
                    echo_no = int(ents["echo"])
                except ValueError:
                    continue
                slot = slot.setdefault("echoes", {}).setdefault(echo_no, {})
            if suffix == "sbref":
                if _is_phase(nf, ents, bids_root):
                    slot.setdefault("sbref_phase", nf)  # quirk file; unused now
                else:
                    slot["sbref"] = nf
            elif suffix == "bold":
                # The run's phase timeseries is an *explicit* part-phase bold.
                # A file that merely has PHASE ImageType but isn't part-phase
                # (e.g. the mislabeled part-sbref_bold) is a phase SBRef, not the
                # 4D phase — set it aside so it can't masquerade as the phase.
                if ents.get("part") == "phase":
                    slot["phase"] = nf
                elif _is_phase(nf, ents, bids_root):
                    slot.setdefault("phase_quirk", nf)
                else:
                    slot["mag"] = nf
            elif suffix == "phase":
                # Pre-1.5 BIDS named the phase timeseries ``_phase.nii.gz`` (now
                # ``part-phase_bold``); OpenNeuro still serves datasets in that form.
                slot["phase"] = nf

    # Two acquisitions of one task (acq-ge / acq-se, acq-mb4 / acq-mb1) number
    # their runs independently, so (task, run) alone collides and one silently
    # replaces the other. Such a task splits into one task unit per acquisition:
    # each gets its own runs, names and GLM, as two contrasts must.
    acqs_by_task: dict[str, set[str]] = {}
    for task, acq, _run in grouped:
        acqs_by_task.setdefault(task, set()).add(acq)

    for (task, acq, run), slot in sorted(grouped.items()):
        echoes = [slot["echoes"][n] for n in sorted(slot.get("echoes", {}))]
        if echoes:
            if any("mag" not in e for e in echoes):
                continue  # an echo without its magnitude: not a usable multi-echo run
            first = echoes[0]
            mag, phase, sbref = first["mag"], first.get("phase"), first.get("sbref")
            sbref = sbref or slot.get("sbref")
            jsons = [load_sidecar(e["mag"], bids_root) for e in echoes]
            tes = [float(j["EchoTime"]) * 1e3 for j in jsons if j.get("EchoTime") is not None]
        else:
            mag, phase, sbref = slot.get("mag"), slot.get("phase"), slot.get("sbref")
            if mag is None:
                continue  # no magnitude BOLD → nothing to process
        unit = task_unit(task, acq) if len(acqs_by_task[task]) > 1 else task
        run_obj = BoldRun(
            subject=sub_label,
            session=ses_label,
            task=unit,
            run=run,
            mag_path=mag,
            json=load_sidecar(mag, bids_root),
            phase_path=phase,
            sbref_path=sbref,
            acq=acq,
        )
        if len(echoes) >= 2:
            run_obj.echo_mags = [e["mag"] for e in echoes]
            run_obj.echo_phases = [e.get("phase") for e in echoes]
            run_obj.echo_tes = tes if len(tes) == len(echoes) else []
        sess.bold_runs.append(run_obj)

    # ---- fmap: reverse-PE images (conventional epi OR task-tagged bold/sbref) ----
    fmap_dir = sdir / "fmap"
    if fmap_dir.is_dir():
        sess.fmaps = _scan_fmaps(fmap_dir, bids_root, sess.bold_runs, fmap_pe_dir, fmap_kind)

    # ---- anat: prefer acq-uni T1w (MP2RAGE), else first T1w / MPRAGE ----
    sess.anats = _scan_anats(sdir)
    sess.anat = _pick_anat(sess.anats)
    return sess


def _scan_fmaps(
    fmap_dir: Path,
    bids_root: Path,
    bold_runs: list[BoldRun],
    fmap_pe_dir: str | None = None,
    fmap_kind: str = "auto",
) -> list[FmapGroup]:
    """Build FmapGroups from ``fmap/`` — reverse-PE images and/or GRE fieldmaps.

    ``fmap_kind`` picks between the two when a session has both: ``pepolar``
    wins under ``auto`` (it is the better-travelled path here and needs no
    ROMEO), and the two are never mixed — a session gets one kind of fieldmap,
    so every group in it lives in the same estimation framework.
    """
    kinds = ("pepolar", "b0") if fmap_kind == "auto" else (fmap_kind,)
    for kind in kinds:
        if kind == "pepolar":
            groups = _finalize_groups(
                _scan_pepolar_fmaps(fmap_dir, bids_root, bold_runs, fmap_pe_dir), bold_runs
            )
        else:
            groups = _finalize_groups(_scan_b0_fmaps(fmap_dir, bids_root, bold_runs), bold_runs)
        if groups:
            for g in groups:
                g.session = bold_runs[0].session if bold_runs else None
            return groups
    return []


# The image "forms" one fieldmap acquisition can appear as, best first. Also the
# only `acq` values that mean a form rather than a protocol label.
_FMAP_FORMS = ("sbref", "epi", "bold")


def _scan_pepolar_fmaps(
    fmap_dir: Path,
    bids_root: Path,
    bold_runs: list[BoldRun],
    fmap_pe_dir: str | None = None,
) -> list[FmapGroup]:
    """Build FmapGroups from the reverse-PE images in ``fmap/``.

    Preference order for the representative image within a group: SBRef > EPI >
    BOLD (SBRef is cleanest). Grouping key is the ``task`` entity when present
    (Fieldmaps could betask-tagged), else ``run`` (conventional epi). ``acq`` is
    *not* a group key: ``acq-bold``/``acq-sbref`` are two forms of one fieldmap,
    not two fieldmaps.

    ``dir`` is not a group key either, for the same reason one step out: when
    ``fmap/`` holds both PE polarities of the same acquisition (dir-AP + dir-PA),
    that opposite-PE *pair* is one fieldmap — a self-contained correction that no
    data run contributes to. Only when a polarity stands alone does ``dir`` split
    groups (the fmap is then the reverse image and a data run is the forward).
    """
    # tag -> dir (or "" when absent) -> form -> (path, sidecar)
    candidates: dict[str, dict[str, dict[str, tuple[Path, dict]]]] = {}
    task_of: dict[str, str | None] = {}
    for nf in sorted(fmap_dir.glob("*.nii*")):
        if not _NIFTI_RE.search(nf.name):
            continue
        ents = parse_entities(nf.name)
        if _is_phase(nf, ents, bids_root):
            continue  # phase fmap unused this milestone
        suffix = parse_suffix(nf.name)
        # One group per DISTINCT fieldmap = task and/or run, but NOT acq — those
        # are two forms of one fieldmap. A task-tagged fmap with a run (SKILLED:
        # task-skilled_dir-PA_run-1/2/3) is several fmaps, so the run must be in
        # the key or they'd collapse into one.
        task, run, d = ents.get("task"), ents.get("run"), ents.get("dir")
        tag = (task or "") + (f"-run{run}" if run else "")
        task_of[tag] = task
        # Form within the group: acq refines the plain suffix ONLY when it names a
        # form (acq-bold/acq-sbref), so the SBRef form wins the preference below
        # even for conventional epi fmaps. `acq` is otherwise a free-text protocol
        # label (acq-fMRI, acq-2mm, ...) that says nothing about the form — bug of
        # record: acq-fMRI_dir-AP_epi produced form "fMRI", which _pick_form does
        # not recognise, so the whole fieldmap was silently dropped.
        acq = (ents.get("acq") or "").lower()
        form = acq if acq in _FMAP_FORMS else (suffix or "epi").lower()
        if form not in _FMAP_FORMS:
            continue  # a GRE form (magnitude/fieldmap/...) — _scan_b0_fmaps' job
        candidates.setdefault(tag, {}).setdefault(d or "", {})[form] = (
            nf,
            load_sidecar(nf, bids_root),
        )

    groups: list[FmapGroup] = []
    for tag, by_dir in candidates.items():
        picks = {d: p for d, slot in by_dir.items() if (p := _pick_form(slot)) is not None}
        # Two opposite polarities can belong to distinct grids (ds001600).
        # Each then needs its own matching BOLD forward image.
        grids = {grid for nf, _ in picks.values() if (grid := _header_grid(str(nf)))}
        split = len(grids) > 1
        claimed = {
            key
            for _, js in picks.values()
            if js.get("IntendedFor")
            for key in _resolve_intended(js, None, bold_runs)[0]
        }
        targets = [r for r in bold_runs if (r.task, r.run) in claimed]
        pair = None if split else _pick_pe_pair(picks, targets or bold_runs, fmap_pe_dir)
        if pair is not None:
            fwd_dir, rev_dir = pair
            fwd_nf, fwd_js = picks[fwd_dir]
            rev_nf, _ = picks[rev_dir]
            gid = tag.lstrip("-") or f"{fwd_dir}-{rev_dir}"
            runs, explicit = _resolve_intended(fwd_js, task_of[tag], bold_runs)
            groups.append(
                FmapGroup(
                    session=bold_runs[0].session if bold_runs else None,
                    fmap_id=gid,
                    reverse_path=rev_nf,
                    json=fwd_js,
                    forward_path=fwd_nf,
                    intended_runs=runs,
                    task=task_of[tag],
                    intended_explicit=explicit,
                )
            )
            continue
        for d, (nf, js) in picks.items():
            # Unpaired: the dir carries real information (which polarity this is),
            # so it goes back into the id — unless a task already names the group.
            gid = tag if tag and not tag.startswith("-") else f"{d or 'x'}{tag}"
            runs, explicit = _resolve_intended(js, task_of[tag], bold_runs)
            if split:
                gid = f"{tag}-{d}" if tag else d
                matching = {
                    (r.task, r.run)
                    for r in bold_runs
                    if _header_grid(str(r.mag_path)) in (None, _header_grid(str(nf)))
                }
                runs = [key for key in runs if key in matching]
                if not matching or (explicit and not runs):
                    continue
            groups.append(
                FmapGroup(
                    session=bold_runs[0].session if bold_runs else None,
                    fmap_id=gid,
                    reverse_path=nf,
                    json=js,
                    intended_runs=runs,
                    task=task_of[tag],
                    intended_explicit=explicit,
                )
            )

    return groups


def _finalize_groups(groups: list[FmapGroup], bold_runs: list[BoldRun]) -> list[FmapGroup]:
    """Resolve which in-scope runs each group serves, dropping groups that serve
    none. Shared by both fieldmap kinds — the assignment rules are about runs and
    acquisition order, not about how the field was measured."""
    # Keep only (task, run) pairs that are actually in scope. Because the pair
    # carries the task, this drops an out-of-scope fmap (e.g. a task-floc fmap
    # when only -task primary was scanned) AND is immune to run-number collisions
    # across tasks (rest/run-01 vs skilled/run-01) — no task_tags bookkeeping.
    present = {(r.task, r.run) for r in bold_runs}
    run_of = {(r.task, r.run): r for r in bold_runs}
    for g in groups:
        g.intended_runs = [p for p in g.intended_runs if p in present]
        # An inferred claim never crosses acquisitions; a declared one stands.
        if not g.intended_explicit:
            g.intended_runs = [p for p in g.intended_runs if _same_acquisition(g, run_of[p])]
    groups = _split_task_claims(groups, bold_runs)
    served = [g for g in groups if g.intended_runs]
    if served:
        # A run no fieldmap claimed (a task with none of its own: SKILLED's rest)
        # takes the time-nearest of the task-matched ones, as the time fallback
        # gave it before task claims existed. IntendedFor groups stay as declared;
        # a run they leave out inherits the reference group in plan.py, as before.
        claimed = {p for g in groups for p in g.intended_runs}
        loose = [r for r in bold_runs if (r.task, r.run) not in claimed]
        matched = [g for g in groups if g.task and not g.intended_explicit]
        if loose and matched:
            _assign_by_time(matched, loose, reset=False)
        return [g for g in groups if g.intended_runs]
    # No explicit assignment (no IntendedFor, not task-tagged). Assign by
    # AcquisitionTime when available (conventional multi-fmap sessions), else the
    # single-geometry fallback.
    groups = [g for g in groups if not g.intended_explicit]
    if groups and bold_runs and _assign_by_time(groups, bold_runs):
        return [g for g in groups if g.intended_runs]
    if len(groups) == 1 and bold_runs:
        groups[0].intended_runs = [
            (r.task, r.run) for r in bold_runs if _same_acquisition(groups[0], r)
        ]
        return [g for g in groups if g.intended_runs]
    return served


@functools.cache
def _header_grid(path: str):
    from fastfuncstuff.autoproc.family import _grid

    return _grid(Path(path))


def _same_acquisition(g: FmapGroup, r: BoldRun) -> bool:
    """Whether a reverse-PE fieldmap was acquired with this run's protocol: same
    readout time and same voxel grid. Its field is the distortion of THAT
    readout on THAT grid, so a run of another acquisition cannot use it however
    close in time it was — sessions interleave acquisitions, and fieldmaps with
    them (MindsEye ME191678: one untagged fieldmap was serving floc and primary).
    Unknown on either side is permissive, as everywhere in the scan. A GRE field
    is measured in Hz and is rebuilt on each run's own grid, so it serves any."""
    if g.is_b0:
        return True
    ro_f, ro_r = g.readout, r.readout
    if ro_f is not None and ro_r is not None and abs(ro_f - ro_r) > 1e-4 * max(ro_f, 1e-9):
        return False
    gf, gr = _header_grid(str(g.reverse_path)), _header_grid(str(r.mag_path))
    return gf is None or gr is None or gf == gr


# The three BIDS GRE fieldmap forms, by suffix. All three end up as one Hz field
# inside ffs_util_b0fmap; what differs is what it has to do to get there.
_B0_SUFFIXES = (
    "phasediff",
    "phase1",
    "phase2",
    "fieldmap",
    "magnitude",
    "magnitude1",
    "magnitude2",
)


def _scan_b0_fmaps(fmap_dir: Path, bids_root: Path, bold_runs: list[BoldRun]) -> list[FmapGroup]:
    """Build FmapGroups from the dual-echo GRE fieldmaps in ``fmap/``.

    One group per distinct GRE acquisition, keyed on ``task``/``acq``/``run`` —
    the entities that name a separate acquisition. Unlike the reverse-PE scan
    there is no ``dir`` to reason about: a GRE fieldmap has no phase-encode
    polarity of its own (that is the whole point of it), which is why one group
    can serve runs of either polarity and why ``plan.split_b0_by_polarity``
    exists to give each polarity its own warp.

    The three forms are recognised in BIDS preference order: phasediff (one
    difference volume), phase1+phase2 (two echoes), fieldmap (ready-made Hz).
    """
    by_tag: dict[str, dict[str, tuple[Path, dict]]] = {}
    for nf in sorted(fmap_dir.glob("*.nii*")):
        if not _NIFTI_RE.search(nf.name):
            continue
        suffix = parse_suffix(nf.name)
        if suffix not in _B0_SUFFIXES:
            continue
        ents = parse_entities(nf.name)
        task, acq, run = ents.get("task"), ents.get("acq"), ents.get("run")
        tag = "-".join(p for p in (task, acq, f"run{run}" if run else None) if p)
        by_tag.setdefault(tag, {})[suffix] = (nf, load_sidecar(nf, bids_root))

    groups: list[FmapGroup] = []
    for tag, slot in by_tag.items():
        mags = [slot[s][0] for s in ("magnitude1", "magnitude2", "magnitude") if s in slot]
        phase_paths: list[Path] = []
        phasediff = fieldmap = None
        if "phasediff" in slot:
            source, js = slot["phasediff"]
            phasediff = source
        elif "phase1" in slot and "phase2" in slot:
            phase_paths = [slot["phase1"][0], slot["phase2"][0]]
            source, js = slot["phase1"]
        elif "fieldmap" in slot:
            source, js = slot["fieldmap"]
            fieldmap = source
        else:
            continue  # magnitudes with nothing to derive a field from
        if not mags and fieldmap is None:
            continue  # no magnitude → nothing to mask or match with
        # quirk: IntendedFor is required on the *fieldmap* image but some
        # datasets put it only on the magnitude. Take it from wherever it is.
        if "IntendedFor" not in js:
            for _s, (_p, mjs) in slot.items():
                if "IntendedFor" in mjs:
                    js = {**js, "IntendedFor": mjs["IntendedFor"]}
                    break
        runs, explicit = _resolve_intended(js, None, bold_runs)
        gid = tag or "b0"
        groups.append(
            FmapGroup(
                session=None,  # filled by the caller's session context
                fmap_id=gid,
                reverse_path=source,
                json=js,
                kind="b0",
                phase_paths=phase_paths,
                phasediff_path=phasediff,
                fieldmap_path=fieldmap,
                magnitude_paths=mags,
                te_ms=_b0_echo_times(slot),
                intended_runs=runs,
                intended_explicit=explicit,
            )
        )
    return groups


def _b0_echo_times(slot: dict[str, tuple[Path, dict]]) -> list[float]:
    """Echo times in ms for a GRE group, or [] when the sidecars don't say.

    BIDS stores EchoTime/EchoTime1/EchoTime2 in *seconds*; ``-te`` wants ms. An
    empty list is fine — ffs_util_b0fmap reads the same sidecars itself and
    errors clearly if they are absent.
    """
    js = slot.get("phasediff", (None, {}))[1]
    if "EchoTime1" in js and "EchoTime2" in js:
        return [float(js["EchoTime1"]) * 1e3, float(js["EchoTime2"]) * 1e3]
    tes = []
    for s in ("phase1", "phase2"):
        te = slot.get(s, (None, {}))[1].get("EchoTime")
        if te is None:
            return []
        tes.append(float(te) * 1e3)
    return tes


def _pick_form(slot: dict[str, tuple[Path, dict]]) -> tuple[Path, dict] | None:
    """Representative image for one fieldmap acquisition: SBRef > EPI > BOLD."""
    for key in _FMAP_FORMS:
        if key in slot:
            return slot[key]
    return None


def _pe_axis_sign(js: dict) -> tuple[str, int] | None:
    """``PhaseEncodingDirection`` as (axis letter, +1/-1), or None if absent."""
    pe = js.get("PhaseEncodingDirection")
    if not pe:
        return None
    pe = str(pe)
    return pe[0], (-1 if pe.endswith("-") else 1)


# Conventional opposite ``dir`` labels, used only to *recognise* a pair when the
# sidecars omit PhaseEncodingDirection. These names are convention, not BIDS.
_OPPOSITE_DIRS = {"ap": "pa", "pa": "ap", "lr": "rl", "rl": "lr", "is": "si", "si": "is"}


def _pick_pe_pair(
    picks: dict[str, tuple[Path, dict]],
    bold_runs: list[BoldRun],
    fmap_pe_dir: str | None = None,
) -> tuple[str, str] | None:
    """Find the opposite-PE pair among one tag's ``dir`` variants, as
    ``(forward_dir, reverse_dir)``; None when there is no usable pair.

    Forward is the polarity that matches the BOLD runs. This is not cosmetic:
    ffs_blipflip estimates the field in the *blip_up* image's distorted space, so
    naming the wrong side forward would apply the correction backwards and double
    the distortion instead of removing it. Three ways to know, in order:

    1. ``PhaseEncodingDirection`` on the fmap sidecars vs the runs' — the real answer.
    2. the runs' own ``dir`` entity (present on some datasets that omit the PE field).
    3. ``fmap_pe_dir`` (``-fmap_pe_dir``), the user naming the runs' polarity.

    quirk: some conversions write only ``InPlanePhaseEncodingDirectionDICOM``
    (axis, no sign) on *both* the fmaps and the runs — nothing there identifies a
    polarity. Such a pair is recognisable by its ``dir`` labels but not
    orientable, so it stays unmerged (one group per polarity, the pre-pairing
    behaviour) and ``pair_undetermined`` flags it for the caller to warn about.
    """
    if len(picks) < 2:
        return None
    axes = {d: _pe_axis_sign(js) for d, (_nf, js) in picks.items()}
    run_pe = next((pe for r in bold_runs if (pe := _pe_axis_sign(r.json)) is not None), None)
    if run_pe is not None and all(v is not None for v in axes.values()):
        fwd = [d for d, v in axes.items() if v == run_pe]
        rev = [d for d, v in axes.items() if v[0] == run_pe[0] and v[1] != run_pe[1]]
        return (fwd[0], rev[0]) if fwd and rev else None
    # No usable PE signs. Fall back to the dir labels, which only work as a pair.
    forward = fmap_pe_dir or next(
        (d for r in bold_runs if (d := parse_entities(r.mag_path.name).get("dir"))), None
    )
    if forward is None:
        return None
    fwd = [d for d in picks if d.lower() == forward.lower()]
    rev = [d for d in picks if d.lower() == _OPPOSITE_DIRS.get(forward.lower())]
    return (fwd[0], rev[0]) if fwd and rev else None


def pair_undetermined(session: Session) -> list[str]:
    """``dir`` labels that look like an opposite-PE pair the scanner could not
    orient — the sidecars carry no polarity and nothing named the runs'. Each such
    fieldmap fell back to borrowing a data run as its forward image, which works
    but wastes the acquired mate; ``-fmap_pe_dir`` resolves it.
    """
    labels = [f.fmap_id for f in session.fmaps if f.forward_path is None and not f.is_b0]
    bare = {lab.split("-")[0].lower() for lab in labels}
    return sorted(lab for lab in labels if _OPPOSITE_DIRS.get(lab.split("-")[0].lower()) in bare)


def _split_task_claims(groups: list[FmapGroup], bold_runs: list[BoldRun]) -> list[FmapGroup]:
    """Divide a task's runs among that task's fieldmaps by acquisition time.

    Task-matching gives every fieldmap of a task every run of it. A task usually
    has one fieldmap per block (MindsEye: task-floc_..._run-01 before floc run 1,
    _run-02 before run 2), so each run takes the latest of them acquired at or
    before it — the same rule :func:`_assign_by_time` applies to untagged ones —
    else the nearest. Bug of record: task-match used the group's TAG
    (``floc-run01``), so run-tagged task fieldmaps matched nothing, and a bare
    ``task-primary`` duplicate then claimed every primary run, which stopped the
    time assignment from ever running: runs 4-6 took a fieldmap 35 min old and
    floc took none of its own.

    Two task-matched fieldmaps of one task acquired in the same second are one
    acquisition converted twice; the run-tagged one is kept. IntendedFor claims
    are left exactly as declared.
    """
    kept: list[FmapGroup] = []
    seen: dict[tuple[str, float], int] = {}
    for g in groups:
        if g.intended_explicit or not g.task or g.acq_time is None:
            kept.append(g)
            continue
        key = (g.task, round(g.acq_time))
        if key in seen:
            if kept[seen[key]].fmap_id == g.task and g.fmap_id != g.task:
                kept[seen[key]] = g
            continue
        seen[key] = len(kept)
        kept.append(g)

    run_time = {(r.task, r.run): r.acq_time for r in bold_runs}
    claims: dict[tuple[str, str], list[FmapGroup]] = {}
    for g in kept:
        if not g.intended_explicit:
            for p in g.intended_runs:
                claims.setdefault(p, []).append(g)
    for p, gs in claims.items():
        timed = [g for g in gs if g.acq_time is not None]
        rt = run_time.get(p)
        if len(gs) < 2 or rt is None or not timed:
            continue
        before = [g for g in timed if (g.acq_time or 0.0) <= rt]
        win = (
            max(before, key=lambda g: g.acq_time or 0.0)
            if before
            else min(timed, key=lambda g: abs((g.acq_time or 0.0) - rt))
        )
        for g in gs:
            if g is not win:
                g.intended_runs = [q for q in g.intended_runs if q != p]
    return kept


def _assign_by_time(groups: list[FmapGroup], bold_runs: list[BoldRun], reset: bool = True) -> bool:
    """Assign each run to a fieldmap by AcquisitionTime, in place. Returns True if
    the time data was sufficient to assign anything.

    Fieldmaps are normally acquired *before* the runs they cover, so a run takes
    the most-recent fieldmap acquired at-or-before it; a run acquired before any
    fieldmap falls back to the nearest fieldmap in time.
    """
    timed = [(g, g.acq_time) for g in groups if g.acq_time is not None]
    if not timed or all(r.acq_time is None for r in bold_runs):
        return False
    if reset:
        for g in groups:
            g.intended_runs = []
    assigned = False
    for r in bold_runs:
        rt = r.acq_time
        if rt is None:
            continue
        mine = [(g, t) for g, t in timed if _same_acquisition(g, r)]
        if not mine:
            continue
        preceding = [(g, t) for g, t in mine if t <= rt]
        g = (
            max(preceding, key=lambda gt: gt[1])[0]
            if preceding
            else min(mine, key=lambda gt: abs(gt[1] - rt))[0]
        )
        g.intended_runs.append((r.task, r.run))
        assigned = True
    return assigned


def _resolve_intended(
    fmap_json: dict, task: str | None, bold_runs: list[BoldRun]
) -> tuple[list[tuple[str, str]], bool]:
    """Which BOLD runs does this fmap correct, as ``(task, run)`` pairs (run
    numbers repeat across tasks, so the pair is the unique run identity), and
    whether that came from ``IntendedFor``.

    ``IntendedFor`` when present; else task-match on the fmap's ``task`` entity —
    every run of that task, which :func:`_split_task_claims` then divides among the
    task's fieldmaps by acquisition time. No blanket "serves everything" here —
    that fallback is applied in ``_scan_fmaps`` only when a single candidate
    survives. quirk: ``IntendedFor`` is present on only *some* fmaps in some datasets.
    """
    intended = fmap_json.get("IntendedFor")
    if intended:
        if isinstance(intended, str):
            intended = [intended]
        pairs: list[tuple[str, str]] = []
        units = {r.task for r in bold_runs}
        for entry in intended:
            e = str(entry)
            # BIDS entities are alphanumeric (no separators) — don't let \w
            # swallow the trailing _part-mag etc. (would yield '01_part').
            rt = re.search(r"task-([A-Za-z0-9]+)", e)
            ra = re.search(r"acq-([A-Za-z0-9]+)", e)
            rr = re.search(r"run-([A-Za-z0-9]+)", e)
            if rr or rt:
                etask = rt.group(1) if rt else ""
                # A task split by acquisition (see _scan_session) answers to its unit.
                if ra and etask not in units and task_unit(etask, ra.group(1)) in units:
                    etask = task_unit(etask, ra.group(1))
                pairs.append((etask, rr.group(1) if rr else ""))
        if pairs:
            return pairs, True
    if not task:
        return [], False
    return [(r.task, r.run) for r in bold_runs if r.task == task], False


def _scan_anats(sdir: Path) -> list[Path]:
    """Every T1w in the session, in filename order.

    All of them, not just the one that gets picked: an MP2RAGE session holds
    inv1/inv2/uni under the same ``_T1w`` suffix, and a session can hold several
    runs of the same acquisition — which of those may be averaged together is a
    contrast question the caller answers (see ``anat_group`` in cli/autoproc)."""
    anat_dir = sdir / "anat"
    if not anat_dir.is_dir():
        return []
    return [
        p
        for p in sorted(anat_dir.glob("*.nii*"))
        # Case-blind: scanner exports and hand-renamed trees write _t1w / acq-UNI.
        if (parse_suffix(p.name) or "").lower() == "t1w"
        # quirk: skip non-BIDS derivatives (denoised/border/ROI) that lack sidecars.
        and not any(tok in p.name.lower() for tok in ("_denoised", "_border", "_roi"))
    ]


# `rec` labels that name the reconstruction you want and the one you don't. Both
# are filed as plain ``_T1w``, so alphabetical order decides between them by
# accident — and it gets "dist" before "undist" exactly backwards.
_REC_PREFERRED = ("norm", "corr", "corrected", "undist", "undistorted")
_REC_AVOIDED = ("orig", "dist", "distorted", "uncorr", "uncorrected", "raw")


def _anat_rank(p: Path) -> tuple[int, int, int, str]:
    """Sort key for "which of these _T1w is THE anat", best first."""
    ent = parse_entities(p.name)
    rec = (ent.get("rec") or "").lower()
    return (
        0 if (ent.get("acq") or "").lower() == "uni" else 1,  # the MP2RAGE UNI image
        # A multi-echo MPRAGE files each echo AND the combined image under _T1w;
        # the one without an `echo` entity is the combination, and is the anat.
        0 if "echo" not in ent else 1,
        0 if rec in _REC_PREFERRED else (2 if rec in _REC_AVOIDED else 1),
        p.name,  # tie-break: as found on disk
    )


def _pick_anat(t1s: list[Path]) -> Path | None:
    return min(t1s, key=_anat_rank) if t1s else None


_ACQ = re.compile(r"(?<=_)acq-[a-zA-Z0-9]+(?=_)")


def t2w_partner(t1: Path) -> Path | None:
    """The T2w beside a T1w that images the same head in the same state, or None.

    A second contrast is worth finding because the tissue classes a T1 alone
    cannot separate — bone from CSF, dura from grey — are exactly the ones a T2
    does, and ffs_segment takes several co-registered channels. Which T2w, when a
    session holds more than one, is the same question `rec`/`acq` answers for the
    T1w: an ``acq-corr`` T1w is the distortion-corrected reconstruction, and its
    mate is the ``acq-corr`` T2w, not the uncorrected one lying next to it."""
    anat_dir = t1.parent
    if not anat_dir.is_dir():
        return None
    ent1 = parse_entities(t1.name)
    cands = [
        p
        for p in sorted(anat_dir.glob("*.nii*"))
        if (parse_suffix(p.name) or "").lower() == "t2w"
        and not any(tok in p.name.lower() for tok in ("_denoised", "_border", "_roi"))
    ]
    if not cands:
        return None

    def rank(p: Path) -> tuple[int, int, int, str]:
        ent = parse_entities(p.name)
        rec = (ent.get("rec") or "").lower()

        def same(key: str) -> bool:
            return (ent.get(key) or "").lower() == (ent1.get(key) or "").lower()

        return (
            0 if same("acq") else 1,
            0 if same("run") else 1,
            0 if rec in _REC_PREFERRED else (2 if rec in _REC_AVOIDED else 1),
            p.name,
        )

    return min(cands, key=rank)


def mp2rage_partners(uni: Path) -> tuple[Path | None, Path | None]:
    """(inv2, inv1) filed beside an ``acq-uni`` T1w, or None for each one missing.

    Same name with only the ``acq`` label swapped, so a run/rec/ses entity pairs
    each UNI with its own inversions and never with another repeat's."""
    if (parse_entities(uni.name).get("acq") or "").lower() != "uni":
        return None, None
    rest = _ACQ.sub("acq-", uni.name, count=1).lower()
    found: dict[str, Path] = {}
    for p in sorted(uni.parent.glob("*.nii*")):
        acq = (parse_entities(p.name).get("acq") or "").lower()
        if acq in ("inv1", "inv2") and _ACQ.sub("acq-", p.name, count=1).lower() == rest:
            found.setdefault(acq, p)
    return found.get("inv2"), found.get("inv1")
