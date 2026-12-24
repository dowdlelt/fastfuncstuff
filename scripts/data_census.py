"""Local data census: what fMRI data exists, where, raw or processed (and by what), and its
acquisition details, as two CSVs plus a generated wiki table.

    python scripts/data_census.py            # scan census/roots.tsv, write census/*.csv
    python scripts/data_census.py -wiki PATH # also render the markdown summary there

Reads only file names, BIDS JSON sidecars and NIfTI headers, never image data. Output and
roots live in census/ (gitignored: the paths are personal). roots.tsv lines:

    host<TAB>path<TAB>level        level = raw (one study per child) or processed

Columns named in HAND are yours: a rescan keeps what you wrote there (merged by the row key)
and only fills them when empty. ``useful`` starts as '?' on folders whose names look like
scratch (testing, backup, tmp...) and blank otherwise; set it to yes / no."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

CENSUS = Path(__file__).resolve().parents[1] / "census"
HAND = ("useful", "origin", "notes", "pipeline_note")
SCRATCH = re.compile(r"(^|[_\-./ ])(test\w*|backup\w*|bak|tmp|scratch|old|junk)([_\-./ ]|$)", re.I)
ENT = re.compile(r"(?:^|_)([a-zA-Z]+)-([a-zA-Z0-9.]+)")
NII = (".nii", ".nii.gz", ".nii.zst")
FUNC_SUFFIX = {"bold", "cbv", "vaso", "sbref", "asl"}
BIDS_SUFFIX = FUNC_SUFFIX | {
    "T1w", "T2w", "PDw", "T2starw", "FLAIR", "inplaneT1", "inplaneT2", "angio", "UNIT1",
    "MP2RAGE", "T1map", "T2starmap", "MEGRE", "MESE", "VFA", "IRT1", "TB1map", "TB1EPI",
    "TB1DAM", "b1map", "epi", "phasediff", "phase1", "phase2", "magnitude", "magnitude1",
    "magnitude2", "fieldmap", "dwi", "m0scan", "physio", "events", "defacemask", "veno",
}  # fmt: skip
BLOCK_S, EVENT_S = 8.0, 3.0  # a median event duration at/over BLOCK_S reads as block design
DERIV_NAMES = {  # folder name pattern -> pipeline label
    r"global_?proc": "global_proc",
    r"afni_?reml|afni_proc|\.afni": "afni",
    r"glmdenoise": "glmdenoise",
    r"glmsingle": "glmsingle",
    r"fmriprep": "fmriprep",
    r"freesurfer|^fs_|presurf": "freesurfer",
    r"bsds": "bsds",
    r"nordic": "nordic",
    r"denoise": "ffs_denoise",
    r"hrfopt": "ffs_hrfopt",
    r"\.ica$|melodic|_ica": "ica",
}


def entities(name: str) -> tuple[dict[str, str], str]:
    stem = name
    for ext in (*NII, ".json", ".tsv.gz", ".tsv"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    parts = stem.split("_")
    suffix = parts[-1] if parts and "-" not in parts[-1] else ""
    return dict(ENT.findall(stem)), suffix


def nii_header(path: Path) -> dict:
    if path.name.endswith(".zst"):
        return {}
    try:
        import nibabel as nib

        h = nib.load(str(path)).header
        shape = tuple(int(x) for x in h.get_data_shape())
        zooms = tuple(round(float(z), 3) for z in h.get_zooms()[:3])
        return {"shape": shape, "vox": zooms}
    except Exception:
        return {}


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def walk(root: Path, max_depth: int = 12):
    """(dirpath, filenames, total bytes, newest mtime) per directory, skipping symlinks."""
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        files, size, newest = [], 0, 0.0
        for e in entries:
            try:
                if e.is_symlink():
                    continue
                if e.is_dir():
                    if depth < max_depth:
                        stack.append((Path(e.path), depth + 1))
                else:
                    st = e.stat()
                    files.append(e.name)
                    size += st.st_size
                    newest = max(newest, st.st_mtime)
            except OSError:
                continue
        yield d, files, size, newest


def _fmt(x) -> str:
    if x is None or x == "" or x == set():
        return ""
    if isinstance(x, (set, list, tuple)):
        return ";".join(str(v) for v in sorted(x, key=str))
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


# -- raw (BIDS-ish) studies ---------------------------------------------------------------


def _runs_per_task(func: list[dict]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for r in func:
        if r["task"]:
            out[r["task"]] += r["n_runs"]
    return out


def _ses_label(ent: dict[str, str]) -> str:
    """A named session (fast, fine, SM, coco) is its own acquisition; numbered ones (01, 02)
    are repeats of one, so they share a row."""
    ses = ent.get("ses", "")
    return "" if not ses or re.fullmatch(r"\d+", ses) else ses


def scan_study(host: str, study_dir: Path) -> tuple[dict, list[dict]]:
    acq: dict[tuple, dict] = {}
    subs, sess = set(), set()
    size = n_files = 0
    newest = 0.0
    events, physio = defaultdict(int), defaultdict(int)
    event_paths: dict[tuple, list[Path]] = defaultdict(list)
    for d, files, sz, nw in walk(study_dir):
        size += sz
        n_files += len(files)
        newest = max(newest, nw)
        for f in files:
            ent, suffix = entities(f)
            if "sub" not in ent:
                continue
            ses = _ses_label(ent)
            task_key = (ses, ent.get("task", ""), ent.get("acq", ""))
            if f.endswith("_events.tsv"):
                events[task_key] += 1
                event_paths[task_key].append(Path(d) / f)
                continue
            if f.endswith("_physio.tsv.gz"):
                physio[task_key] += 1
                continue
            if not f.endswith(NII):
                continue
            subs.add(ent["sub"])
            if "ses" in ent:
                sess.add(ent["ses"])
            dtype = d.name if d.name in ("anat", "func", "fmap", "dwi", "perf") else "?"
            key = (ses, dtype, suffix, ent.get("task", ""), ent.get("acq", ""), ent.get("dir", ""))
            a = acq.setdefault(key, {
                "files": 0, "runs": set(), "subs": set(), "echoes": set(), "parts": set(),
                "vols": [], "vox": set(), "matrix": set(), "tr": set(), "te": set(),
                "mb": set(), "pe": set(), "field": set(), "scanner": set(), "slicetiming": 0,
                "inplane": set(), "sample": "",
            })  # fmt: skip
            a["files"] += 1
            a["subs"].add(ent["sub"])
            a["runs"].add((ent["sub"], ent.get("ses", ""), ent.get("run", ""), ent.get("task", "")))
            if "echo" in ent:
                a["echoes"].add(ent["echo"])
            if "part" in ent:
                a["parts"].add(ent["part"])
            path = Path(d) / f
            first = not a["sample"]
            if first:
                a["sample"] = str(path)
            if suffix in FUNC_SUFFIX or first:
                h = nii_header(path)
                if h:
                    a["vox"].add("x".join(map(str, h["vox"])))
                    a["matrix"].add("x".join(map(str, h["shape"][:3])))
                    if len(h["shape"]) > 3:
                        a["vols"].append(h["shape"][3])
            side = path.with_name(re.sub(r"\.nii(\.gz|\.zst)?$", ".json", f))
            if side.exists() and (suffix in FUNC_SUFFIX or first or suffix == "epi"):
                j = read_json(side)
                for k, dst, fn in (
                    ("RepetitionTime", "tr", lambda v: round(float(v), 4)),
                    ("EchoTime", "te", lambda v: round(float(v) * 1000, 2)),
                    ("MultibandAccelerationFactor", "mb", int),
                    ("PhaseEncodingDirection", "pe", str),
                    ("MagneticFieldStrength", "field", lambda v: round(float(v), 1)),
                    ("ParallelReductionFactorInPlane", "inplane", lambda v: round(float(v), 2)),
                ):
                    if k in j:
                        try:
                            a[dst].add(fn(j[k]))
                        except (TypeError, ValueError):
                            pass
                if "SliceTiming" in j:
                    a["slicetiming"] += 1
                sc = " ".join(
                    str(j[k]) for k in ("Manufacturer", "ManufacturersModelName") if k in j
                )
                if sc:
                    a["scanner"].add(sc)
    rows = []
    for (ses, dtype, suffix, task, acqn, pedir), a in sorted(acq.items()):
        rows.append({
            "key": f"{host}:{study_dir}|{ses}|{dtype}|{suffix}|{task}|{acqn}|{pedir}",
            "study": study_dir.name, "host": host, "datatype": dtype, "suffix": suffix,
            "task": task, "acq": acqn, "dir": pedir, "ses_label": ses,
            "n_sub": len(a["subs"]), "n_runs": len(a["runs"]), "n_files": a["files"],
            "echoes": a["echoes"], "parts": a["parts"],
            "vols_median": statistics.median(a["vols"]) if a["vols"] else "",
            "vox_mm": a["vox"], "matrix": a["matrix"], "tr_s": a["tr"], "te_ms": a["te"],
            "mb": a["mb"], "inplane_accel": a["inplane"], "pe_dir": a["pe"],
            "field_T": a["field"], "scanner": a["scanner"],
            "slicetiming_runs": a["slicetiming"],
            "events_files": events.get((ses, task, acqn), "") if task else "",
            "physio_files": physio.get((ses, task, acqn), "") if task else "",
            "bids": suffix in BIDS_SUFFIX,
            **(design(event_paths.get((ses, task, acqn), [])) if task and dtype == "func" and suffix in FUNC_SUFFIX - {"sbref"} else {}),
            "sample": a["sample"],
        })  # fmt: skip
    fields = {f for r in rows for f in r["field_T"]}
    mods = {r["suffix"] for r in rows if r["suffix"] in BIDS_SUFFIX}
    func = [r for r in rows if r["suffix"] in FUNC_SUFFIX - {"sbref"}]
    ds = {
        "key": f"{host}:{study_dir}",
        "name": study_dir.name, "host": host, "path": str(study_dir),
        "level": "raw" if rows else "other", "pipeline": "",
        "n_sub": len(subs), "n_ses": len(sess),
        "n_func_runs": sum(r["n_runs"] for r in func),
        "tasks": {r["task"] for r in func if r["task"]},
        "runs_per_task": ";".join(f"{t}:{n}" for t, n in sorted(_runs_per_task(func).items())),
        "subjects": subs,
        "modalities": mods, "field_T": fields,
        "multiecho": any(r["echoes"] for r in func),
        "phase": any("phase" in r["parts"] or "pahse" in r["parts"] for r in func),
        "events": any(r["events_files"] for r in func),
        "physio": any(r["physio_files"] for r in func),
        "size_gb": round(size / 1e9, 1), "n_files": n_files,
        "newest": time.strftime("%Y-%m-%d", time.localtime(newest)) if newest else "",
        "origin": "openneuro" if re.match(r"ds\d{6}", study_dir.name) else "",
        "useful": "?" if not rows or SCRATCH.search(study_dir.name) else "",
    }  # fmt: skip
    return ds, rows


def design(paths: list[Path]) -> dict:
    """Timing summary of a task's events files: durations, block vs event, spacing, jitter,
    conditions and repeats. Empty when there are none."""

    def read(path: Path) -> str:
        try:
            return path.read_text(errors="replace")
        except OSError:
            return ""

    return design_texts(read(p) for p in paths)


def design_texts(texts) -> dict:
    """design() over the contents of events files."""
    import numpy as np

    durs: list[float] = []
    isis: list[float] = []
    per_run: list[int] = []
    run_len: list[float] = []
    conds_in_run: list[int] = []
    cond_counts: dict[str, int] = defaultdict(int)
    n_zero = n_bad = 0
    for text in texts:
        lines = text.splitlines()
        if not lines:
            continue
        head = lines[0].split("\t")
        col = {h.strip(): i for i, h in enumerate(head)}
        if "onset" not in col:
            n_bad += 1
            continue
        tt = col.get("trial_type", col.get("condition", col.get("stim_type")))
        ons, ds, labels = [], [], []
        for ln in lines[1:]:
            f = ln.split("\t")
            try:
                o = float(f[col["onset"]])
            except (ValueError, IndexError):
                continue
            try:
                dv = float(f[col["duration"]]) if "duration" in col else float("nan")
            except (ValueError, IndexError):
                dv = float("nan")
            label = f[tt].strip() if tt is not None and tt < len(f) else "(no trial_type)"
            if label.lower() in ("n/a", "", "nan") and tt is not None:
                label = "n/a"
            ons.append(o)
            ds.append(dv)
            cond_counts[label] += 1
            labels.append(label)
        if not ons:  # header only, or onsets all n/a (times in other columns)
            n_bad += 1
            continue
        conds_in_run.append(len(set(labels)))
        order = np.argsort(ons)
        o = np.asarray(ons)[order]
        dv = np.asarray(ds)[order]
        per_run.append(len(o))
        durs += [x for x in dv if np.isfinite(x)]
        n_zero += int(np.sum(dv == 0))
        if len(o) > 1:
            isis += list(np.diff(o))
        end = o[-1] + (dv[-1] if np.isfinite(dv[-1]) else 0)
        run_len.append(end)
    if not per_run:
        return (
            {"design": "events unusable", "events_parsed": 0, "events_unreadable": n_bad}
            if n_bad
            else {}
        )
    d = np.asarray(durs) if durs else np.asarray([np.nan])
    isi = np.asarray(isis) if isis else np.asarray([np.nan])
    med = float(np.nanmedian(d))
    frac_block = float(np.mean(d >= BLOCK_S)) if durs else float("nan")
    frac_event = float(np.mean(d < EVENT_S)) if durs else float("nan")
    if not durs:
        kind = "unknown (no durations)"
    elif frac_block >= 0.8:
        kind = "block"
    elif frac_event >= 0.8:
        kind = "event"
    else:
        kind = "mixed"
    conds = sorted(cond_counts.items(), key=lambda kv: -kv[1])
    reps = [c for _, c in conds]
    q = lambda a, p: round(float(np.nanpercentile(a, p)), 2)  # noqa: E731
    gaps = isi[isi > 0]
    return {
        "design": kind,
        "events_parsed": len(per_run),
        "events_per_run_median": float(np.median(per_run)),
        "conds_per_run_median": float(np.median(conds_in_run)),
        "conds_per_run_min": min(conds_in_run),
        "events_total": int(sum(per_run)),
        "dur_min_s": q(d, 0), "dur_p10_s": q(d, 10), "dur_median_s": round(med, 2),
        "dur_p90_s": q(d, 90), "dur_max_s": q(d, 100),
        "dur_unique": len(np.unique(np.round(d[np.isfinite(d)], 2))) if durs else 0,
        "dur_zero_frac": round(n_zero / max(1, len(durs)), 3),
        "block_frac": round(frac_block, 3), "event_frac": round(frac_event, 3),
        "isi_min_s": q(gaps, 0) if gaps.size else "", "isi_median_s": q(gaps, 50) if gaps.size else "",
        "isi_max_s": q(gaps, 100) if gaps.size else "",
        "isi_cv": round(float(np.std(gaps) / np.mean(gaps)), 3) if gaps.size > 1 else "",
        "overlap_frac": round(float(np.mean(isi == 0)), 3) if isis else "",
        "task_span_median_s": round(float(np.median(run_len)), 1),
        "n_conditions": len(conds),
        "repeats_per_cond_median": float(np.median(reps)),
        "repeats_per_cond_min": min(reps), "repeats_per_cond_max": max(reps),
        "conditions_top": ";".join(f"{k}({v})" for k, v in conds[:8]),
        "events_unreadable": n_bad or "",
    }  # fmt: skip


# -- processed outputs --------------------------------------------------------------------


def autoproc_header(sh: Path) -> dict:
    try:
        head = sh.read_text(errors="replace")[:4000]
    except OSError:
        return {}
    if "generated by ffs_autoproc" not in head:
        return {}
    out = {"pipeline": "ffs_autoproc"}
    m = re.search(r"ffs pipeline for (\S+)", head)
    if m:
        out["subject"] = m.group(1)
    for k in ("recipe", "reference session", "sessions"):
        m = re.search(rf"#\s+{k}\s*:\s*(.+)", head)
        if m:
            out[k.replace(" ", "_")] = m.group(1).strip()
    for k in ("NORDIC", "locomoco"):
        m = re.search(rf"{k}\s*:\s*(\w+)", head)
        if m:
            out[k.lower()] = m.group(1)
    return out


def scan_output(
    host: str, root: Path, study: str, d: Path, pipeline: str, raw_by_name: dict
) -> dict:
    size = n_files = 0
    newest = 0.0
    tasks, stages, info = set(), set(), {}
    for sub, files, sz, nw in walk(d, max_depth=6):
        size += sz
        n_files += len(files)
        newest = max(newest, nw)
        for f in files:
            if m := re.match(r"stage(\d\d)", f):
                stages.add(int(m.group(1)))
            if m := re.search(r"task-([a-zA-Z0-9]+)", f):
                tasks.add(m.group(1))
            if f.endswith(".sh") and not info and sub == d:
                info = autoproc_header(sub / f)
    if not info:  # the generated script often sits beside the .results folder
        for sh in sorted(d.parent.glob("*.sh")):
            h = autoproc_header(sh)
            try:
                names_it = d.name in sh.read_text(errors="replace")
            except OSError:
                names_it = False
            if h and names_it:
                info = h
                break
    pipe = info.get("pipeline") or pipeline
    detail = ";".join(f"{k}={v}" for k, v in info.items() if k not in ("pipeline", "subject"))
    return {
        "key": f"{host}:{d}",
        "name": study, "host": host, "path": str(d), "level": "processed",
        "pipeline": pipe, "pipeline_detail": detail, "subject": info.get("subject", ""),
        "stages": f"{min(stages):02d}-{max(stages):02d}" if stages else "",
        "tasks": tasks, "raw": raw_by_name.get(study.lower(), ""),
        "size_gb": round(size / 1e9, 1), "n_files": n_files,
        "newest": time.strftime("%Y-%m-%d", time.localtime(newest)) if newest else "",
        "useful": "?" if SCRATCH.search(str(d.relative_to(root))) else "",
    }  # fmt: skip


def find_outputs(root: Path):
    """(study, dir, pipeline guess) for each .results folder and each named derivative
    folder under each study; anything else at the study's top level is one 'other' row."""
    for study in sorted(p for p in root.iterdir() if p.is_dir()):
        claimed: list[Path] = []
        for d, _files, _sz, _nw in walk(study, max_depth=4):
            if d == study or any(c in d.parents or c == d for c in claimed):
                continue
            pipe = ""
            if d.name.endswith(".results"):
                pipe = "ffs_autoproc?"
            else:
                for pat, label in DERIV_NAMES.items():
                    if re.search(pat, d.name, re.I):
                        pipe = label
                        break
            if pipe:
                claimed.append(d)
                yield study.name, d, pipe
        for top in sorted(p for p in study.iterdir() if p.is_dir()):
            if not any(c == top or top in c.parents for c in claimed):
                yield study.name, top, "other"


def scan_freesurfer(host: str, d: Path, studies: dict[str, set[str]]) -> dict | None:
    """One FreeSurfer subject folder: how complete, which version, and the study whose raw
    subjects its name contains."""
    if not (d / "surf").is_dir() and not (d / "mri").is_dir():
        return None

    def has(rel: str) -> bool:
        return (d / rel).exists()

    try:
        stamp = (d / "scripts" / "build-stamp.txt").read_text().strip()
    except OSError:
        stamp = ""
    m = re.search(r"\d+\.\d+\.\d+", stamp)
    version = m.group(0) if m else stamp[:40]
    size, newest = 0, 0.0
    for _sub, _files, sz, nw in walk(d, max_depth=3):
        size += sz
        newest = max(newest, nw)
    flat = d.name.lower().replace("-", "").replace("_", "")
    # A study named in the folder wins (sub-pilot01_TASKFORCE); else the longest raw subject
    # id it contains (DNCpilot01 over pilot01, which several studies share).
    match = sorted(st for st in studies
                   if any(len(n) >= 5 and n in flat
                          for n in (st.lower().replace("_", ""), st.lower().split("_")[-1])))  # fmt: skip
    if not match:
        hits = {st: max(len(sub) for sub in subs if len(sub) >= 3 and sub.lower() in flat)
                for st, subs in studies.items()
                if any(len(sub) >= 3 and sub.lower() in flat for sub in subs)}  # fmt: skip
        best = max(hits.values(), default=0)
        match = sorted(st for st, n in hits.items() if n == best)
        if len(match) > 1:
            match = [m + "?" for m in match]
    complete = has("surf/lh.pial") and has("surf/rh.pial") and has("label/lh.aparc.annot")
    marks = (("pial", "surf/lh.pial"), ("white", "surf/lh.white"),
             ("aparc", "label/lh.aparc.annot"), ("aparc+aseg", "mri/aparc+aseg.mgz"),
             ("recon-all.done", "scripts/recon-all.done"), ("SUMA", "SUMA"))  # fmt: skip
    return {
        "key": f"{host}:{d}", "name": ";".join(match) or d.name, "host": host, "path": str(d),
        "level": "freesurfer", "pipeline": "freesurfer", "subject": d.name,
        "pipeline_detail": ";".join(k for k, rel in marks if has(rel)),
        "fs_version": version, "complete": complete,
        "size_gb": round(size / 1e9, 1),
        "newest": time.strftime("%Y-%m-%d", time.localtime(newest)) if newest else "",
        "useful": "?" if SCRATCH.search(d.name) or not complete else "",
    }  # fmt: skip


def aliases(path: Path) -> dict[str, str]:
    """census/aliases.tsv: other-name<TAB>study, for processed or FreeSurfer folders named
    differently from their raw study (TASKFORCE -> PROJECT_TASKFORCE)."""
    if not path.exists():
        return {}
    pairs = (
        ln.split("\t")
        for ln in path.read_text().splitlines()
        if "\t" in ln and not ln.startswith("#")
    )
    return {a.strip(): b.strip() for a, b in pairs}


def apply_aliases(row: dict, names: dict[str, str]) -> dict:
    parts = row["name"] if isinstance(row["name"], str) else ";".join(row["name"])
    row["name"] = ";".join(dict.fromkeys(names.get(n, n) for n in parts.split(";")))
    if row.get("subject") in names:  # a FreeSurfer folder named outright
        row["name"] = names[row["subject"]]
    if row.get("level") == "processed" and not row.get("raw"):
        row["raw"] = names.get(row["name"], "")
    return row


# -- Public S3 datasets: OpenNeuro, NSD (bench census manifests + sampled events) ----------

EVENTS_PER_TASK = 12  # events files fetched per task: spread over subjects, a few kB each


def bench_use(worklist: Path) -> dict[str, str]:
    """dataset -> 'check:done/total;...' over the bench worklist and every host set beside it
    (units exported to EPYC or a Mac finish there, not in the main list). Read-only."""
    import sqlite3

    dbs = [worklist, *sorted((worklist.parent / "hostsets").glob("*/worklist.sqlite"))]
    status: dict[tuple, set[str]] = defaultdict(set)  # (dataset, check, unit) -> statuses
    for path in dbs:
        if not path.exists():
            continue
        try:
            db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
            rows = db.execute("SELECT dataset, check_name, unit_key, status FROM units").fetchall()
            db.close()
        except sqlite3.Error:
            continue
        for ds, check, key, st in rows:
            status[(ds, check, key)].add(st)
    count: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for (ds, check, _key), sts in status.items():
        c = count[(ds, check)]
        c[0] += "done" in sts
        c[1] += 1
    out: dict[str, list[str]] = defaultdict(list)
    for (ds, check), (done, total) in sorted(count.items()):
        out[ds].append(f"{check}:{done}/{total}")
    return {k: ";".join(v) for k, v in out.items()}


def _sample_events(ds_id: str, uri: str, cache: Path) -> dict[tuple, list[str]]:
    """(ses_label, task, acq) -> events texts, EVENTS_PER_TASK per task, cached on disk."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fastfuncstuff.benchmark.census import open_source

    d = cache / ds_id
    listing = d / "listing.json"
    src = open_source(uri)
    if listing.exists():
        names = json.loads(listing.read_text())
    else:
        names = sorted(k for k in src.list_files() if k.endswith("_events.tsv"))
        d.mkdir(parents=True, exist_ok=True)
        listing.write_text(json.dumps(names))
    groups: dict[tuple, list[str]] = defaultdict(list)
    for rel in names:
        ent, _ = entities(rel.rsplit("/", 1)[-1])
        if "task" in ent:
            groups[(_ses_label(ent), ent["task"], ent.get("acq", ""))].append(rel)
    out: dict[tuple, list[str]] = {}
    for key, rels in groups.items():
        step = max(1, len(rels) // EVENTS_PER_TASK)
        texts = []
        for rel in rels[::step][:EVENTS_PER_TASK]:
            f = d / rel.replace("/", "__")
            if not f.exists():
                try:
                    f.write_bytes(src.read(rel))
                except OSError:
                    continue
            texts.append(f.read_text(errors="replace"))
        out[key] = texts
    return out


def scan_openneuro(
    manifests: Path, worklist: Path, fetch: bool, only: str | None = None
) -> tuple[list[dict], list[dict]]:
    import yaml

    use = bench_use(worklist)
    datasets, acqs = [], []
    for mf in sorted(manifests.glob("*.yaml")):
        m = yaml.safe_load(mf.read_text())
        source = m.get("source") or {}
        if source.get("kind") != "s3":  # a local tree: scanned from its own root
            continue
        host = "openneuro" if source["uri"].startswith("s3://openneuro.org/") else "aws"
        ds_id = m.get("dataset_id", mf.stem)
        if only and only.lower() not in ds_id.lower():
            continue
        print(f"on   {ds_id}", file=sys.stderr, flush=True)
        sampled: dict[tuple, list[str]] = {}
        if fetch:
            try:
                sampled = _sample_events(ds_id, source["uri"], CENSUS / "openneuro_events")
            except Exception as e:  # offline or throttled: the manifest facts still stand
                print(f"     events not fetched: {e}", file=sys.stderr)
        func, mods, fields = [], set(), set()
        for a in m.get("acquisitions") or []:
            ent = a.get("entities") or {}
            ses = _ses_label({k: str(v) for k, v in ent.items()})
            task, acqn = str(ent.get("task", "")), str(ent.get("acq", ""))
            suffix = a.get("suffix", "")
            mods.add(suffix)
            if a.get("field_T"):
                fields.add(a["field_T"])
            row = {
                "key": f"{host}:{ds_id}|{a.get('id')}",
                "study": ds_id, "host": host, "ses_label": ses, "datatype": "func",
                "suffix": suffix, "task": task, "acq": acqn, "dir": ent.get("dir", ""),
                "n_sub": a.get("n_subjects"), "n_runs": a.get("n_runs"),
                "echoes": len(a.get("te_ms") or []) if len(a.get("te_ms") or []) > 1 else "",
                "parts": "phase" if "phase" in (a.get("offers") or []) else "",
                "vols_median": a.get("n_vols"), "vox_mm": "x".join(map(str, a.get("voxel_mm") or [])),
                "matrix": "x".join(map(str, a.get("matrix") or [])), "tr_s": a.get("tr_s"),
                "te_ms": a.get("te_ms"), "mb": a.get("multiband"),
                "inplane_accel": a.get("inplane_accel"), "pe_dir": a.get("pe_dir"),
                "field_T": a.get("field_T"),
                "scanner": " ".join(str(a[k]) for k in ("manufacturer", "model") if a.get(k)),
                "events_files": a.get("n_runs_events"), "physio_files": a.get("n_runs_physio"),
                "acq_type": a.get("acq_type"), "gb": a.get("gb"),
                "offers": a.get("offers"), "bids": True, "sample": a.get("sampled"),
            }  # fmt: skip
            if task and suffix in FUNC_SUFFIX - {"sbref"}:
                texts = sampled.get((ses, task, acqn)) or [
                    t
                    for (_s, tk, aq), ts in sampled.items()
                    if (tk, aq) == (task, acqn)
                    for t in ts
                ]  # a manifest acquisition without a session spans all of them
                if not texts:  # events often omit the acq- label their bold files carry
                    texts = [t for (_s, tk, _aq), ts in sampled.items() if tk == task for t in ts]
                if texts:
                    row.update(design_texts(texts))
                    row["design_sampled_files"] = len(texts)
                func.append(row)
            acqs.append(row)
        cur = m.get("curated") or {}
        datasets.append({
            "key": f"{host}:{ds_id}", "name": ds_id, "host": host,
            "path": source["uri"], "level": "raw",
            "title": m.get("name", ""), "license": m.get("license", ""),
            "n_sub": m.get("n_subjects"), "size_gb": m.get("gb_total"),
            "n_func_runs": sum(int(r["n_runs"] or 0) for r in func),
            "tasks": {r["task"] for r in func if r["task"]},
            "runs_per_task": ";".join(f"{t}:{n}" for t, n in sorted(_runs_per_task(func).items())),
            "modalities": mods | set((m.get("anat") or {}).keys()) | set((m.get("fmap") or {}).keys()),
            "field_T": fields, "offers": m.get("offers"),
            "multiecho": any(r["echoes"] for r in func),
            "phase": "phase" in (m.get("offers") or []),
            "events": any(r["events_files"] for r in func),
            "physio": any(r["physio_files"] for r in func),
            "derivatives_online": m.get("derivatives"),
            "bench_use": use.get(ds_id, ""),
            "curated_exclusions": str(cur.get("exclude") or "") if isinstance(cur, dict) else "",
            "origin": host, "useful": "yes",
            "newest": m.get("census_date", ""),
        })  # fmt: skip
    return datasets, acqs


# -- merge + write ------------------------------------------------------------------------


def merge(path: Path, rows: list[dict], partial: bool = False) -> list[dict]:
    old = {}
    if path.exists():
        with path.open() as f:
            old = {r["key"]: r for r in csv.DictReader(f)}
    out = []
    for r in rows:
        r = {k: _fmt(v) for k, v in r.items()}
        prev = old.pop(r["key"], None)
        if prev:
            for h in HAND:
                if prev.get(h):
                    r[h] = prev[h]
        out.append(r)
    for r in old.values():  # gone from disk: kept, marked, so hand notes are not lost
        if partial:  # not scanned this time (-only, or another roots file): untouched
            out.append(r)
            continue
        r["level"] = (
            r.get("level", "") + " (missing)" if "missing" not in r.get("level", "") else r["level"]
        )
        out.append(r)
    return out


def write_csv(path: Path, rows: list[dict], first: list[str]) -> None:
    cols = list(dict.fromkeys([*first, *(k for r in rows for k in r), *HAND]))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    tmp.replace(path)


def wiki(datasets: list[dict], acqs: list[dict], out: Path) -> None:
    def table(rows, cols):
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows:
            lines.append(
                "| " + " | ".join(str(r.get(c, "")).replace("|", "/") for c in cols) + " |"
            )
        return "\n".join(lines)

    raw = [r for r in datasets if r["level"].startswith(("raw", "other"))]
    proc = [r for r in datasets if r["level"].startswith("processed")]
    dropped = {
        r["name"]
        for r in datasets
        if r.get("level") in ("raw", "other") and r.get("useful") == "no"
    }
    func = [a for a in acqs if a["suffix"] in FUNC_SUFFIX - {"sbref"} and a["study"] not in dropped]
    text = f"""---
generated: {time.strftime("%Y-%m-%d %H:%M")}
type: note
tags: [data, census, generated]
---
# Local data census

**Big picture:** [[How we know it's right]]

**Generated** by `scripts/data_census.py` from `{CENSUS}/datasets.csv` and
`{CENSUS}/acquisitions.csv` — edit the CSVs (columns {", ".join(HAND)}), not this page; rerun
the script to refresh. Rows with `useful=no` are left out below; `?` means not yet judged.

## Raw studies
{table([r for r in raw if r.get("useful") != "no"], ["name", "host", "n_sub", "n_ses", "n_func_runs", "runs_per_task", "field_T", "multiecho", "phase", "events", "physio", "size_gb", "useful", "notes"])}

## FreeSurfer subjects
{table([r for r in datasets if r["level"].startswith("freesurfer") and r.get("useful") != "no"], ["name", "subject", "fs_version", "complete", "pipeline_detail", "newest", "useful"])}

## Processed outputs
{table([r for r in proc if r.get("useful") != "no"], ["name", "pipeline", "subject", "pipeline_detail", "stages", "tasks", "size_gb", "newest", "useful", "path"])}

## Task designs
{table([a for a in func if a.get("design")], ["study", "ses_label", "task", "acq", "design", "events_per_run_median", "n_conditions", "conds_per_run_median", "repeats_per_cond_median", "dur_min_s", "dur_median_s", "dur_max_s", "dur_unique", "isi_median_s", "isi_cv", "task_span_median_s", "conditions_top"])}

## Functional acquisitions
{table(func, ["study", "ses_label", "task", "acq", "suffix", "n_sub", "n_runs", "tr_s", "te_ms", "echoes", "parts", "vox_mm", "matrix", "vols_median", "mb", "field_T", "events_files", "physio_files"])}

## Related

[[OpenNeuro 7T MP2RAGE datasets]] · [[Identical-repeat datasets]] · [[ffs_bigbench]]
"""
    out.write_text(text)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-roots", type=Path, default=CENSUS / "roots.tsv")
    p.add_argument("-wiki", type=Path, help="Write the markdown summary here.")
    p.add_argument("-only", help="Only studies whose name contains this (quick test).")
    p.add_argument(
        "-no_fetch",
        action="store_true",
        help="OpenNeuro rows from the manifests only; no events sampled from the bucket.",
    )
    p.add_argument(
        "-render",
        action="store_true",
        help="No scan: re-apply aliases.tsv to the CSVs and rewrite -wiki (after hand edits).",
    )
    args = p.parse_args(argv)
    CENSUS.mkdir(exist_ok=True)
    if args.render:
        names = aliases(CENSUS / "aliases.tsv")
        with (CENSUS / "datasets.csv").open() as f:
            datasets = [apply_aliases(r, names) for r in csv.DictReader(f)]
        with (CENSUS / "acquisitions.csv").open() as f:
            acqs = list(csv.DictReader(f))
        write_csv(CENSUS / "datasets.csv", datasets, ["name", "level", "pipeline", "host", "path"])
        if args.wiki:
            wiki(datasets, acqs, args.wiki)
        return 0
    roots = [ln.split("\t") for ln in args.roots.read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]  # fmt: skip
    datasets, acqs = [], []
    raw_by_name: dict[str, str] = {}
    raw_subjects: dict[str, set[str]] = {}
    for host, path, level in sorted(roots, key=lambda r: r[2] != "raw"):
        root = Path(path)
        for study in sorted(p for p in root.iterdir() if p.is_dir()):
            if args.only and args.only.lower() not in study.name.lower():
                continue
            if level == "raw":
                print(f"raw  {study}", file=sys.stderr, flush=True)
                ds, rows = scan_study(host, study)
                datasets.append(ds)
                acqs += rows
                raw_by_name[study.name.lower()] = ds["key"]
                raw_subjects[study.name] = set(ds["subjects"])
            elif level == "freesurfer":
                if row := scan_freesurfer(host, study, raw_subjects):
                    print(f"fs   {study}", file=sys.stderr, flush=True)
                    datasets.append(row)
        if level == "openneuro":
            rows_ds, rows_acq = scan_openneuro(
                root, root.parent / "worklist.sqlite", not args.no_fetch, args.only
            )
            datasets += rows_ds
            acqs += rows_acq
            continue
        if level == "processed":
            for study, d, pipe in find_outputs(root):
                if args.only and args.only.lower() not in study.lower():
                    continue
                print(f"proc {d}", file=sys.stderr, flush=True)
                datasets.append(scan_output(host, root, study, d, pipe, raw_by_name))
    datasets = [apply_aliases(r, aliases(CENSUS / "aliases.tsv")) for r in datasets]
    partial = bool(args.only) or args.roots != CENSUS / "roots.tsv"
    datasets = merge(CENSUS / "datasets.csv", datasets, partial)
    acqs = merge(CENSUS / "acquisitions.csv", acqs, partial)
    write_csv(CENSUS / "datasets.csv", datasets, ["name", "level", "pipeline", "host", "path"])
    write_csv(
        CENSUS / "acquisitions.csv", acqs, ["study", "ses_label", "datatype", "suffix", "task"]
    )
    if args.wiki:
        wiki(datasets, acqs, args.wiki)
    print(
        f"{len(datasets)} dataset rows, {len(acqs)} acquisition rows -> {CENSUS}", file=sys.stderr
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
