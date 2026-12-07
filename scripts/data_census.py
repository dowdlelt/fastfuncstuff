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
    import numpy as np

    durs: list[float] = []
    isis: list[float] = []
    per_run: list[int] = []
    run_len: list[float] = []
    conds_in_run: list[int] = []
    cond_counts: dict[str, int] = defaultdict(int)
    n_zero = n_bad = 0
    for path in paths:
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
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
            label = f[tt].strip() if tt is not None and tt < len(f) else ""
            if label.lower() in ("n/a", "", "nan") and tt is not None:
                label = "n/a"
            ons.append(o)
            ds.append(dv)
            cond_counts[label] += 1
            labels.append(label)
        if not ons:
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
        return {"events_parsed": 0, "events_unreadable": n_bad} if n_bad else {}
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


# -- merge + write ------------------------------------------------------------------------


def merge(path: Path, rows: list[dict]) -> list[dict]:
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
---
# Local data census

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
        if level == "processed":
            for study, d, pipe in find_outputs(root):
                if args.only and args.only.lower() not in study.lower():
                    continue
                print(f"proc {d}", file=sys.stderr, flush=True)
                datasets.append(scan_output(host, root, study, d, pipe, raw_by_name))
    datasets = [apply_aliases(r, aliases(CENSUS / "aliases.tsv")) for r in datasets]
    datasets = merge(CENSUS / "datasets.csv", datasets)
    acqs = merge(CENSUS / "acquisitions.csv", acqs)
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
