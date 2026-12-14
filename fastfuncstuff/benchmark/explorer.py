"""Interactive companion to the paper figures: every unit a clickable point.

``build_explorer`` writes one self-contained HTML page (data embedded as JSON, plotly.js
from its CDN) next to the static report, so it is rebuilt whenever ``work -paper`` runs.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import paper as P

# Provenance columns shown in the detail panel but never offered as an axis.
_META = ("host", "unit_id", "dataset", "unit_key", "finished_at", "stale", "unverified", "phase")
_META_PREFIX = ("ffs.", "host.", "run.", "scorer.", "versions.", "worker.")
PLOTLY = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, 6)


def _manifest_info(root: Path, datasets) -> tuple[dict, dict]:
    """Per dataset: name and subject count; per (dataset, acquisition id): its parameters."""
    import yaml

    ds_info, acq_info = {}, {}
    for ds in sorted(set(datasets)):
        mp = Path(root) / "manifests" / f"{ds}.yaml"
        m = (yaml.safe_load(mp.read_text()) if mp.is_file() else None) or {}
        ds_info[ds] = {"name": m.get("name"), "n_subjects": m.get("n_subjects"),
                       "license": m.get("license"), "gb": m.get("gb_total")}  # fmt: skip
        for a in m.get("acquisitions") or []:
            vox, mat = a.get("voxel_mm") or [], a.get("matrix") or []
            te = a.get("te_ms") or []
            acq_info[(ds, a.get("id"))] = {
                "acq": a.get("id"), "TR (s)": _num(a.get("tr_s")),
                "voxel (mm)": "×".join(f"{v:g}" for v in vox if v is not None) or None,
                "voxel_mm3": _num(np.prod(vox)) if len(vox) == 3 and None not in vox else None,
                "matrix": "×".join(str(v) for v in mat) or None,
                "n_vols": _num(a.get("n_vols")),
                "n_vox": _num(np.prod(mat)) if len(mat) == 3 and None not in mat else None,
                "field (T)": _num(a.get("field_T")), "vendor": a.get("manufacturer"),
                "model": a.get("model"), "TE (ms)": ", ".join(f"{t:g}" for t in te if t is not None) or None,
                "echoes": len(te) or None, "multiband": _num(a.get("multiband")),
                "in-plane accel": _num(a.get("inplane_accel")), "readout": a.get("acq_type"),
                "PE dir": a.get("pe_dir"), "subjects with this acq": a.get("n_subjects"),
                "runs with this acq": a.get("n_runs"),
            }  # fmt: skip
    return ds_info, acq_info


def _metric_labels(spec) -> dict:
    """Column -> {label, line, better} for the check's declared metrics, {tool} expanded."""
    out = {}
    for m in spec.metrics:
        tools = spec.tools if "{tool}" in m.key else {"": ""}
        for suffix, name in tools.items():
            col = m.key.format(tool=suffix)
            lab = f"{m.label} [{name}]" if name else m.label
            out[col] = {"label": lab, "line": m.line, "better": m.better, "headline": m.headline,
                        "note": m.note}  # fmt: skip
    return out


def explorer_data(root: Path, data: dict, sp: pd.DataFrame, orc: pd.DataFrame,
                  panels: pd.DataFrame, acq: pd.DataFrame, size: pd.Series) -> dict:  # fmt: skip
    ds_all = sorted({d for _, df, _ in data.values() for d in df.dataset})
    ds_info, acq_info = _manifest_info(root, ds_all)
    grade = {(c, u): g for c, u, g in P.unit_grades(data).itertuples(index=False)}
    units, checks = [], {}
    subj_in_check: dict[tuple, set] = {}
    for check, (spec, df, tim) in data.items():
        labels = _metric_labels(spec)
        metric_cols = [c for c in df.columns
                       if c not in _META and not c.startswith(_META_PREFIX)
                       and pd.api.types.is_numeric_dtype(df[c])]  # fmt: skip
        checks[check] = {
            "summary": spec.summary, "tools": spec.tools,
            "metrics": {c: labels.get(c, {"label": c}) for c in metric_cols},
            "order": sorted(metric_cols, key=lambda c: (c not in labels, not labels.get(c, {}).get("headline"), c)),
        }  # fmt: skip
        secs = (
            tim.pivot_table(index="unit_id", columns="side", values="seconds", aggfunc="median")
            if len(tim)
            else None
        )
        for r in df.to_dict("records"):
            key = json.loads(r["unit_key"]) if isinstance(r["unit_key"], str) else {}
            subj_in_check.setdefault((check, r["dataset"]), set()).add(key.get("sub"))
            a = acq_info.get((r["dataset"], key.get("acq")), {})
            t = {}
            if secs is not None and r["unit_id"] in secs.index:
                t = {
                    f"{s} s": _num(v)
                    for s, v in secs.loc[r["unit_id"]].items()
                    if _num(v) is not None
                }
            units.append({
                "id": f"{check}:{r['unit_id']}", "check": check, "uid": int(r["unit_id"]),
                "ds": r["dataset"], "key": key, "grade": grade.get((check, r["unit_id"]), "unscored"),
                "host": r.get("host"), "device": r.get("ffs.device"), "cpu": r.get("host.cpu_model"),
                "gpu": r.get("host.gpu"), "threads": r.get("worker.threads"),
                "sha": (r.get("ffs.ffs_sha") or "")[:10] or None,
                "finished": time.strftime("%Y-%m-%d %H:%M", time.localtime(r["finished_at"])) if _num(r.get("finished_at")) else None,
                "stale": bool(r.get("stale")), "unverified": bool(r.get("unverified")),
                "phase": None if "phase" not in r else bool(r["phase"]),
                "run_size": _num(size.get((check, r["unit_id"]))),
                "acq": a, "time": t,
                "m": {c: v for c in metric_cols if (v := _num(r.get(c))) is not None},
            })  # fmt: skip
    for u in units:
        info = ds_info.get(u["ds"], {})
        u["subjects"] = (
            f"{len(subj_in_check[(u['check'], u['ds'])] - {None})} of {info.get('n_subjects') or '?'}"
        )
    o = orc.merge(panels[["panel", "check", "title", "xlabel"]], on="panel", how="left")
    oracle = [{"panel": int(r["panel"]), "title": r["title"], "xlabel": r["xlabel"], "row": r["row"],
               "rank": _num(r.get("rank")) or 0, "role": r["role"], "v": _num(r["value"]),
               "id": f"{r['check']}:{r['unit_id']}", "ds": r.get("dataset")}
              for r in o.to_dict("records") if _num(r["value"]) is not None]  # fmt: skip
    speed = [{"id": f"{r['check']}:{r['unit_id']}", "pair": r["pair"], "arch": r["ffs_arch"],
              "ffs": _num(r["ffs_s"]), "ref": _num(r["ref_s"]), "x": _num(r["speedup"]),
              "ds": r["dataset"], "host": r["host"], "est": bool(r["estimated"])}
             for r in sp.to_dict("records") if _num(r["speedup"])]  # fmt: skip
    return {"built": time.strftime("%Y-%m-%d %H:%M"), "units": units, "checks": checks,
            "datasets": ds_info, "oracle": oracle, "speed": speed,
            "acq": json.loads(acq.to_json(orient="records")), "grade_colors": P.GRADE}  # fmt: skip


def build_explorer(root: Path, data: dict, sp, orc, panels, acq, size, out: Path) -> Path:
    payload = explorer_data(root, data, sp, orc, panels, acq, size)
    blob = json.dumps(payload, separators=(",", ":"), default=str).replace("</", "<\\/")
    page = (Path(__file__).parent / "assets" / "explorer.html").read_text()
    dest = Path(out) / "explore.html"
    dest.write_text(page.replace("__PLOTLY__", PLOTLY).replace("__DATA__", blob))
    return dest
