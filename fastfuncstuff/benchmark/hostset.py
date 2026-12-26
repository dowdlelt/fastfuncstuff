"""Host sets: run chosen units on another machine, bring the results back.

A host set is a self-contained bench root: its own ``worklist.sqlite`` holding copies of
units from the main worklist (same ids, keys and inputs), the manifests they need, and a
``meta`` table naming it. On the other host it runs like any root
(``FFS_BENCH_ROOT=hostset work -run ...``): units fetch their own inputs, outputs are kept
(only downloaded inputs are pruned), and every unit records the host it ran on.

Synced back, ``work -ingest DIR`` copies it under ``ROOT/hosts/<label>-<uuid8>/`` and
registers it; ingesting the same set again replaces it, so a re-sync after more units
finished is safe. The main worklist's own results are never touched: each host set stays
its own database, and ``-results`` reads them all side by side.
"""

from __future__ import annotations

import json
import shutil
import socket
import time
import uuid
from pathlib import Path

from .worklist import Worklist


def select_units(
    wl: Worklist,
    checks: list[str],
    n: int,
    manifests: dict[str, dict],
    datasets: list[str],
    include_pending: bool = False,
    bundle_local: bool = False,
    skip_ids: set[int] = frozenset(),  # type: ignore[assignment]
    only_ids: set[int] | None = None,
    refs: tuple[set[int], set[str]] | None = None,
) -> tuple[list, list[str]]:
    """Up to ``n`` units per check, distinct datasets first, leaving out ``skip_ids``.

    Finished units by default: the point is a comparison with what this host already
    measured; ``include_pending`` adds units not run here yet. ``only_ids`` (a
    :func:`query_units` answer) takes exactly those units, wherever they ran. Datasets on a
    local tree cannot be fetched elsewhere, so they are skipped unless ``bundle_local``
    copies their inputs into the host set. ``refs`` (:func:`units_with_refs`) leaves out
    units of a store-using check whose references the target machine has not stored."""
    picked, skipped = [], []
    states = ("done", "pending") if include_pending else ("done",)
    if only_ids is not None:
        states = ("done", "pending", "failed")  # a host's unit is pending here
    for check in checks:
        rows = wl.db.execute(
            f"SELECT * FROM units WHERE check_name=? AND status IN ({','.join('?' * len(states))})"
            " ORDER BY dataset, id",
            (check, *states),
        ).fetchall()
        by_ds: dict[str, list] = {}
        for r in rows:
            if datasets and r["dataset"] not in datasets:
                continue
            if only_ids is not None and r["id"] in only_ids:
                pass  # selected: rerunning it is the point, wherever it ran
            elif (
                r["id"] in skip_ids
                or only_ids is not None
                and not (include_pending and r["status"] == "pending")
            ):
                continue
            if refs is not None and check in refs[1] and r["id"] not in refs[0]:
                continue
            m = manifests.get(r["dataset"])
            if m is None or (m["source"]["kind"] != "s3" and not bundle_local):
                if r["dataset"] not in skipped:
                    skipped.append(r["dataset"])
                continue
            by_ds.setdefault(r["dataset"], []).append(r)
        chosen: list = []
        depth = 0
        while len(chosen) < n and any(len(v) > depth for v in by_ds.values()):
            for ds in sorted(by_ds):
                if len(chosen) < n and len(by_ds[ds]) > depth:
                    chosen.append(by_ds[ds][depth])
            depth += 1
        picked += chosen
    return picked, skipped


def export_hostset(
    wl: Worklist,
    manifests_dir: Path,
    out: Path,
    checks: list[str],
    n: int,
    label: str,
    datasets: list[str] = (),  # type: ignore[assignment]
    include_pending: bool = False,
    bundle_local: bool = False,
    prune_outputs: bool = True,
    repeat_elsewhere: bool = False,
    only_ids: set[int] | None = None,
    priority: dict[int, int] | None = None,
    calibrate: int = 0,
    refs: tuple[set[int], set[str]] | None = None,
) -> Path:
    """``priority`` ({unit id: 0 no current run, 1 unverified}; others 2, new coverage)
    orders the claims on the other host."""
    import yaml

    from .census import load_manifests

    out = Path(out)
    if (out / "worklist.sqlite").exists():
        raise FileExistsError(f"{out} already holds a worklist; pick a new directory")
    manifests = {m["dataset_id"]: m for m in load_manifests(manifests_dir, curated=False)}
    # A unit another host already finished adds nothing on the next one: sets grow by new units.
    # A new architecture is the exception: re-timing the same units is what it is for.
    # One another host found not applicable (a broken file, too few volumes) never helps.
    elsewhere = seen_on_hosts(wl, ("excluded",) if repeat_elsewhere else ("done", "excluded"))
    units, skipped = select_units(
        wl,
        checks,
        n,
        manifests,
        list(datasets),
        include_pending,
        bundle_local,
        elsewhere,
        only_ids,
        refs,
    )
    if not units:
        raise ValueError(f"no exportable units for {checks}")
    (out / "manifests").mkdir(parents=True)
    hs = Worklist(out / "worklist.sqlite")
    # select_units spreads each check's units over datasets: its first N span the sizes
    seen: dict[str, int] = {}
    cal = set()
    for u in units:
        if seen.get(u["check_name"], 0) < calibrate:
            seen[u["check_name"]] = seen.get(u["check_name"], 0) + 1
            cal.add(u["id"])
    with hs._tx():
        for u in units:
            hs.db.execute(
                "INSERT INTO units (id, check_name, dataset, unit_key, inputs, added_at, priority,"
                " calibrate) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (u["id"], u["check_name"], u["dataset"], u["unit_key"], u["inputs"], time.time(),
                 (priority or {}).get(u["id"], 2), int(u["id"] in cal)),
            )  # fmt: skip
    bundled_mb = 0.0
    for ds in sorted({u["dataset"] for u in units}):
        m = manifests[ds]
        if m["source"]["kind"] == "s3":
            shutil.copy2(manifests_dir / f"{ds}.yaml", out / "manifests" / f"{ds}.yaml")
            continue
        # Local tree: copy each unit's inputs (and same-stem sidecars) under DIR/data/<ds>/ and
        # point the manifest there; ${FFS_BENCH_ROOT} is expanded where the set runs.
        src_root = Path(m["source"]["uri"])
        for u in units:
            if u["dataset"] != ds:
                continue
            for rel in json.loads(u["inputs"]):
                for f in [src_root / rel, *(src_root / rel).parent.glob(_stem(rel) + ".json")]:
                    dst = out / "data" / ds / f.relative_to(src_root)
                    if f.is_file() and not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dst)
                        bundled_mb += f.stat().st_size / 1e6
        m = {
            **m,
            "source": {**m["source"], "uri": f"${{FFS_BENCH_ROOT}}/data/{ds}", "bundled": True},
        }
        (out / "manifests" / f"{ds}.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    hs.set_meta(
        hostset=uuid.uuid4().hex,
        label=label,
        exported_from=socket.gethostname(),
        exported_at=time.strftime("%Y-%m-%d %H:%M"),
        checks=json.dumps(checks),
        prune_outputs="yes" if prune_outputs else "no",
    )
    hs.close()
    by_check: dict[str, int] = {}
    for u in units:
        by_check[u["check_name"]] = by_check.get(u["check_name"], 0) + 1
    print(f"{out}: {len(units)} units  " + "  ".join(f"{c} {k}" for c, k in by_check.items()))
    if bundled_mb:
        print(f"bundled local inputs: {bundled_mb:.0f} MB under {out / 'data'}")
    if skipped:
        print(f"skipped local-only datasets (use -bundle_local): {' '.join(skipped)}")
    return out


def query_units(
    root: Path,
    checks: list[str],
    stale: bool = False,
    unverified: bool = False,
    from_hosts: tuple[str, ...] = (),
) -> dict[str, set[int]]:
    """Units to run again, per check, read from every worklist this root knows.

    A host set is only a view on the central worklist: any set, lost or deleted, can be
    rebuilt from its units here. ``from_hosts`` keeps units those hosts (labels as
    ``-hosts`` lists them) finished; ``stale`` keeps units with no run left on current
    code (every run aged by a MAJOR bump, or by ``since_arm`` for one method), ``unverified`` units whose current runs are all
    unverified. Given both, either qualifies; with neither, every unit of ``from_hosts``."""
    from . import report as R
    from .checks import CHECKS

    out: dict[str, set[int]] = {}
    for check in checks:
        spec = getattr(CHECKS[check], "report", None)
        if spec is None:
            continue
        runs, _, _ = R.load_check(
            root, check, spec.code, True, tuple(spec.references), spec.since,
            since_device=spec.since_device, since_arm=spec.since_arm,
        )  # fmt: skip
        if runs.empty:
            continue
        if from_hosts:
            mine = set(runs.loc[runs.host.isin(from_hosts), "unit_id"].astype(int))
            runs = runs[runs.unit_id.isin(mine)]
        st = runs.stale.astype(bool)
        st |= runs.get("aged_arm", st & False).astype(bool)
        uv = runs.get("unverified", st & False).astype(bool)
        per = (
            runs.assign(fresh=~st, verified=~st & ~uv)
            .groupby("unit_id")[["fresh", "verified"]]
            .any()
        )
        keep = ~per.fresh if stale else per.fresh & False
        if unverified:
            keep |= per.fresh & ~per.verified
        if not (stale or unverified):
            keep = per.fresh | True
        if ids := {int(u) for u in per.index[keep.to_numpy(bool)]}:
            out[check] = ids
    return out


# A run whose reference fit is in its machine's store afterwards (timed_ref provenance).
_STORED = ("hit", "miss", "adopted")


def units_with_refs(wl: Worklist, machine: str) -> tuple[set[int], set[str]]:
    """Units with a reference stored on machines whose CPU model contains ``machine``
    (case ignored; ``here`` is this machine), and the checks that store references at all.

    Read from the provenance of the central runs and of every ingested host set: each
    reference run records whether its fit entered the store, and the host's CPU model
    names the machine, whose store never moves (a pod's hostname changes, its CPU not)."""
    if machine.lower() == "here":
        from .arch import _get_cpu_model

        machine = _get_cpu_model()
    sql = (
        "SELECT s.unit_id, u.check_name, s.value, c.value AS cpu FROM provenance s"
        " JOIN units u ON u.id = s.unit_id"
        " LEFT JOIN provenance c ON c.unit_id = s.unit_id AND c.key = 'cpu_model'"
        " AND c.side = 'host' WHERE s.key = 'store'"
    )
    paths = [None] + [Path(h["path"]) / "worklist.sqlite" for h in hostsets(wl)]
    ids: set[int] = set()
    checks: set[str] = set()
    for f in paths:
        if f is not None and not f.exists():
            continue
        db = wl if f is None else Worklist(f)
        for r in db.db.execute(sql):
            checks.add(r["check_name"])
            if r["value"] in _STORED and machine.lower() in (r["cpu"] or "").lower():
                ids.add(r["unit_id"])
        if f is not None:
            db.close()
    return ids, checks


def seen_on_hosts(wl: Worklist, statuses: tuple[str, ...]) -> set[int]:
    """Ids of units that ended in one of ``statuses`` in any ingested host set."""
    ids: set[int] = set()
    for h in hostsets(wl):
        f = Path(h["path"]) / "worklist.sqlite"
        if f.exists():
            hs = Worklist(f)
            marks = ",".join("?" * len(statuses))
            rows = hs.db.execute(f"SELECT id FROM units WHERE status IN ({marks})", statuses)
            ids |= {r[0] for r in rows}
            hs.close()
    return ids


def _stem(rel: str) -> str:
    name = Path(rel).name
    for ext in (".nii.gz", ".nii.zst", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def _link_or_copy(src: str, dst: str) -> None:
    """Hard-link a host-set file into its ingested home; copy across filesystems.

    Unit outputs are never rewritten in place (rsync and the runner both write a new file
    and rename), so a link costs nothing and cannot alias a later change. The worklist is
    the exception: ingest rewrites its artifact paths, so it is always a real copy."""
    import os

    if Path(dst).exists():
        if os.path.samefile(src, dst):
            return
        os.unlink(dst)
    if not Path(src).name.startswith("worklist.sqlite"):
        try:
            os.link(src, dst)
            return
        except OSError:  # another filesystem, or links not supported
            pass
    shutil.copy2(src, dst)


def submit(root: Path, out: Path, checks: tuple[str, ...] = ()) -> Path:
    """Write what a host sends back: its worklist (every score, timing and provenance row)
    plus the ``keep`` files, the small set a new judge would need. ``host`` files (warp
    fields) and the input cache stay behind. ``work -ingest OUT`` reads it like the full
    set. With ``checks``, only those checks' files go (the worklist is always whole): ingest
    merges into the host's earlier copy, so a rerun of one check need not resend the rest.
    Returns OUT."""
    import sqlite3

    root, out = Path(root), Path(out)
    src = Worklist(root / "worklist.sqlite")
    if not src.meta("hostset"):
        raise ValueError(f"{root} is not a host set (no hostset id in its meta table)")
    out.mkdir(parents=True, exist_ok=True)
    dst = sqlite3.connect(out / "worklist.sqlite")
    src.db.backup(dst)  # consistent even while a runner writes
    if src.meta("keep") == "scores":  # an endless queue: only what ran, and no lists of files
        dst.execute("DELETE FROM units WHERE finished_at IS NULL")
        dst.execute(
            "DELETE FROM artifacts WHERE pruned_at IS NOT NULL OR path NOT LIKE '%/units/%'"
        )
        dst.commit()
        dst.execute("VACUUM")
    dst.close()
    if (root / "manifests").is_dir():
        shutil.copytree(root / "manifests", out / "manifests", dirs_exist_ok=True)
    sent = left = 0
    for a in src.db.execute("SELECT path, retention FROM artifacts WHERE pruned_at IS NULL"):
        f = Path(a["path"])
        if "/units/" not in a["path"] or not f.is_file():
            continue
        if checks and a["path"].split("/units/", 1)[1].split("/", 1)[0] not in checks:
            continue
        if a["retention"] != "keep":
            left += f.stat().st_size
            continue
        to = out / "units" / a["path"].split("/units/", 1)[1]
        to.parent.mkdir(parents=True, exist_ok=True)
        if not to.exists() or to.stat().st_size != f.stat().st_size:
            shutil.copy2(f, to)
        sent += f.stat().st_size
    src.close()
    print(f"{out}: worklist + {sent / 1e9:.2f} GB of keep files; "
          f"{left / 1e9:.2f} GB of host-only outputs left in {root}")  # fmt: skip
    return out


def ingest(wl: Worklist, root: Path, src: Path) -> Path:
    """Register a synced host set under ROOT/hosts/ (files hard-linked, not duplicated);
    returns where it lives."""
    src = Path(src)
    hs = Worklist(src / "worklist.sqlite")
    hid, label = hs.meta("hostset"), hs.meta("label") or "host"
    hs.close()
    if not hid:
        raise ValueError(f"{src} is not a host set (no hostset id in its meta table)")
    dest = Path(root) / "hosts" / f"{label}-{hid[:8]}"
    if src.resolve() != dest.resolve():
        shutil.copytree(
            src,
            dest,
            dirs_exist_ok=True,
            # melodic's FSL-style names link into outputs that pruning may have removed
            ignore_dangling_symlinks=True,
            ignore=shutil.ignore_patterns("cache"),
            copy_function=_link_or_copy,
        )
    hs = Worklist(dest / "worklist.sqlite")
    # Artifact paths were written on the other host; point them at the copy.
    for a in hs.db.execute("SELECT unit_id, path FROM artifacts").fetchall():
        if "/units/" in a["path"]:
            new = str(dest / "units" / a["path"].split("/units/", 1)[1])
            hs.db.execute(
                "UPDATE artifacts SET path=? WHERE unit_id=? AND path=?",
                (new, a["unit_id"], a["path"]),
            )
    mismatched = [
        u["id"]
        for u in hs.db.execute("SELECT id, check_name, dataset, unit_key FROM units")
        if wl.db.execute(
            "SELECT 1 FROM units WHERE id=? AND check_name=? AND dataset=? AND unit_key=?",
            (u["id"], u["check_name"], u["dataset"], u["unit_key"]),
        ).fetchone()
        is None
    ]
    counts = dict(
        hs.db.execute("SELECT status, COUNT(*) FROM units GROUP BY status").fetchall()  # type: ignore[arg-type]
    )
    host = {
        r["key"]: r["value"]
        for r in hs.db.execute(
            "SELECT key, value FROM provenance WHERE side IN ('host', 'worker')"
            " AND key IN ('hostname', 'cpu_model', 'n_physical_cores') LIMIT 3"
        )
    }
    hs.close()
    wl.db.execute(
        "INSERT OR REPLACE INTO hostsets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            hid,
            label,
            str(Path(dest).resolve()),
            host.get("hostname"),
            host.get("cpu_model"),
            counts.get("done", 0),
            counts.get("failed", 0),
            time.time(),
        ),
    )
    print(
        f"ingested {label} ({hid[:8]}) from {host.get('hostname') or '?'}: "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        + f" -> {dest}"
    )
    if mismatched:
        print(f"warning: units {mismatched} do not match the main worklist (ids reused?)")
    return dest


def hostsets(wl: Worklist) -> list:
    return wl.db.execute("SELECT * FROM hostsets ORDER BY ingested_at").fetchall()
