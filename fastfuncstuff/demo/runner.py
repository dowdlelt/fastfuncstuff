"""Run the demo items: fetch a unit, run its benchmark check live, keep what to draw.

Each item is a benchmark check (``benchmark/checks``) run exactly as the bench runs it, so
the commands, the timings (compression outside the clock) and the judges are the bench's.
What the demo adds is the telling: every command is printed as it starts and timed as it
ends, every ffs tool starts through a warm ``ffs_daemon``, and the results feed figures.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ITEMS_YAML = Path(__file__).with_name("items.yaml")


@dataclass
class Item:
    name: str
    title: str
    check: str
    dataset: str
    key: dict
    inputs: list[str]
    figure: str = "generic"
    blurb: str = ""
    needs: list[str] = field(default_factory=list)
    quick: bool = False
    ffs_only: bool = False
    movie: str = ""  # the ffs tool re-run with its movie on (figures.MOVIE_RECIPES)
    # one {seconds, tool, host} for the check's "ref" side, or a list of them naming their side
    bench_ref: dict | list | None = None
    pair: dict = field(default_factory=dict)
    requires: list[str] = field(default_factory=list)  # needed even to run ffs alone
    cohort: list[dict] = field(default_factory=list)  # more units: [{key, inputs}, ...]
    bench_cohort: dict = field(default_factory=dict)  # the bench's cohort scores, quoted
    options: dict = field(
        default_factory=dict
    )  # check attributes to set, e.g. ffs_arms  # figures.fig_pair's settings


def load_items(path: Path = ITEMS_YAML) -> tuple[dict, list[Item]]:
    import yaml

    doc = yaml.safe_load(path.read_text())
    return doc["datasets"], [Item(**it) for it in doc["items"]]


def manifest_for(datasets: dict, name: str) -> dict:
    """The part of a bench manifest that fetching and curation read."""
    return {"dataset_id": name, "source": {"kind": "s3", "uri": datasets[name]["source"]}}


def quoted_refs(item: Item) -> list[dict]:
    refs = item.bench_ref or []
    return [{"side": "ref"} | r for r in ([refs] if isinstance(refs, dict) else refs)]


def fetch_inputs(datasets: dict, name: str, rels: list[str], cache: Path):
    """``(paths, downloaded)`` for ``rels``: from OpenNeuro, or from a dataset published as
    one tarball (``archive: {url, bytes}``), downloaded once and unpacked only as far as the
    members asked for."""
    from ..benchmark.fetch import download, fetch

    ds = datasets[name]
    if "archive" not in ds:
        return fetch(manifest_for(datasets, name), rels, cache)
    import tarfile

    root = Path(cache) / name
    paths = {rel: root / rel for rel in rels}
    want = {rel for rel, p in paths.items() if not p.exists()}
    if not want:
        return paths, []
    arc = ds["archive"]
    tar = root / Path(arc["url"].rstrip("/")).name
    tar = root / f"{name}.tar.gz" if not tar.name.endswith((".tar.gz", ".tgz")) else tar
    got: list[Path] = []
    if not tar.exists() or tar.stat().st_size != int(arc.get("bytes", tar.stat().st_size)):
        root.mkdir(parents=True, exist_ok=True)
        part = tar.with_name(tar.name + f".part{os.getpid()}")
        say(f"      {DIM}{arc['url']} ({int(arc.get('bytes', 0)) / 1e6:.0f} MB, once){RESET}")
        download(arc["url"], part)
        if "bytes" in arc and part.stat().st_size != int(arc["bytes"]):
            raise OSError(f"{arc['url']}: got {part.stat().st_size} bytes, expected {arc['bytes']}")
        part.replace(tar)
        got.append(tar)
    with tarfile.open(tar) as tf:
        for m in tf:
            if m.name in want:
                tf.extract(m, root, filter="data")  # the data filter refuses paths leaving root
                want.discard(m.name)
                got.append(paths[m.name])
                if not want:
                    break
    if want:
        raise FileNotFoundError(f"not in {tar.name}: {sorted(want)}")
    return paths, got


# ---------------------------------------------------------------------------
# Live console
# ---------------------------------------------------------------------------

_TTY = sys.stdout.isatty()
DIM, BOLD, GREEN, GREY, CYAN, YELLOW, RED, RESET = (
    ("\033[2m", "\033[1m", "\033[32m", "\033[90m", "\033[36m", "\033[33m", "\033[31m", "\033[0m")
    if _TTY
    else ("",) * 8
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


SHOW_REPEATS = 2


class Console:
    """Prints each timed command as it starts, one running clock for whatever is running
    (on a terminal; a check may run two references at once, from threads), and each
    command's wall time when it ends. Paths are shown relative to the unit."""

    def __init__(self, roots: dict[str, Path]):
        self.roots = roots  # label -> folder, longest first when shortening
        self.commands: list[tuple[str, float]] = []
        self.raw: list[list[str]] = []
        self._running: dict[int, tuple[str, float]] = {}
        # a run of one tool back to back (40 per-volume registrations) shows its first
        # SHOW_REPEATS commands, then one line for the rest
        self._last = ""
        self._repeats = 0
        self._quiet: set[int] = set()
        self._quiet_n, self._quiet_s = 0, 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ticker: threading.Thread | None = None

    def short(self, cmd: list[str]) -> str:
        s = shlex.join(cmd)
        for label, root in sorted(self.roots.items(), key=lambda kv: -len(str(kv[1]))):
            s = s.replace(str(root) + "/", f"{label}/" if label else "")
        return s if len(s) < 400 else s[:397] + "..."

    def __call__(self, cmd: list[str], seconds: float | None) -> None:
        with self._lock:
            self._clear()
            if seconds is None:
                self._start(cmd)
            else:
                self._end(cmd, seconds)

    @staticmethod
    def _colour(cmd: list[str]) -> str:
        return GREEN if Path(cmd[0]).name.startswith("ffs_") else GREY

    def _clear(self) -> None:
        if _TTY and self._running:
            sys.stdout.write("\r\033[K")

    def _start(self, cmd: list[str]) -> None:
        name = Path(cmd[0]).name
        same = name == self._last and not self._running
        self._repeats = self._repeats + 1 if same else 0
        if self._repeats >= SHOW_REPEATS:
            self._quiet.add(id(cmd))
            self._quiet_n += 1
        else:
            self.flush()
            say(f"    {self._colour(cmd)}${RESET} {DIM}{self.short(cmd)}{RESET}")
        self._last = name
        self._running[id(cmd)] = (name, time.monotonic())
        if _TTY and self._ticker is None:
            self._stop = threading.Event()  # its own: a stopped ticker may not have seen its yet
            self._ticker = threading.Thread(target=self._tick, args=(self._stop,), daemon=True)
            self._ticker.start()

    def flush(self) -> None:
        """Print the line standing for the quiet repeats of the last tool, if any."""
        if self._quiet_n:
            say(f"      {DIM}... and {self._quiet_n} more {self._last}, "
                f"{self._quiet_s:.1f} s together{RESET}")  # fmt: skip
        self._quiet_n, self._quiet_s = 0, 0.0

    def _tick(self, stop: threading.Event) -> None:
        while not stop.wait(0.1):
            with self._lock:
                if stop.is_set():
                    return
                now = time.monotonic()
                line = "   ".join(f"{n} {now - t0:6.1f} s" for n, t0 in self._running.values())
                sys.stdout.write(f"\r      {CYAN}{line}{RESET}\033[K")
                sys.stdout.flush()

    def _end(self, cmd: list[str], seconds: float) -> None:
        self._running.pop(id(cmd), None)
        self.commands.append((self.short(cmd), seconds))
        self.raw.append(list(cmd))
        if id(cmd) in self._quiet:
            self._quiet.discard(id(cmd))
            self._quiet_s += seconds
        else:
            say(f"      {self._colour(cmd)}{Path(cmd[0]).name}{RESET} {BOLD}{seconds:.1f} s{RESET}")
        if not self._running and self._ticker is not None:
            self._stop.set()
            self._ticker = None  # it exits at its next wait; the lock keeps it from writing


# ---------------------------------------------------------------------------
# One item
# ---------------------------------------------------------------------------


@dataclass
class ItemResult:
    name: str
    title: str
    check: str
    status: str  # done | skipped | failed
    note: str = ""
    timings: list[dict] = field(default_factory=list)  # side, label, device, seconds
    speedups: list[dict] = field(default_factory=list)  # ffs, ref, labels, x
    headline: list[dict] = field(default_factory=list)  # label, value, line, better, ok
    metrics: dict = field(default_factory=dict)
    figures: list[str] = field(default_factory=list)
    movies: list[str] = field(default_factory=list)
    commands: list[tuple[str, float]] = field(default_factory=list)
    raw_commands: list[list[str]] = field(default_factory=list)
    work: str = ""
    warm: bool = False


def _speedups(spec, timings: dict[str, float]) -> list[dict]:
    out = []
    for ffs_sides, ref_sides in spec.speedup:
        f = [timings.get(s) for s in ffs_sides.split("+")]
        r = [timings.get(s) for s in ref_sides.split("+")]
        if None in f or None in r or sum(f) <= 0:  # type: ignore[arg-type]
            continue
        out.append({
            "ffs": ffs_sides, "ref": ref_sides,
            "ffs_label": spec.timing.get(ffs_sides, ffs_sides),
            "ref_label": spec.timing.get(ref_sides, ref_sides),
            "ffs_s": sum(f), "ref_s": sum(r), "x": sum(r) / sum(f),  # type: ignore[arg-type]
        })  # fmt: skip
    return out


def _headline(spec, metrics: dict[str, dict]) -> list[dict]:
    """The check's parity metric, else the first metric with a pass line that was scored."""
    flat = {f"{j}.{k}": v for j, vals in metrics.items() for k, v in vals.items()}
    picks = [m for m in spec.metrics if m.headline] or [
        m for m in spec.metrics if m.line is not None
    ]
    out = []
    for m in picks:
        keys = [m.key.replace("{tool}", t) for t in spec.tools] if "{tool}" in m.key else [m.key]
        for k in keys:
            v = flat.get(k)
            if v is None or v != v:
                continue
            ok = None
            if m.line is not None and m.better in ("lower", "higher"):
                ok = v <= m.line if m.better == "lower" else v >= m.line
            out.append({"key": k, "label": m.label, "value": float(v), "line": m.line,
                        "better": m.better, "ok": ok})  # fmt: skip
        if out:
            break
    return out


def run_item(
    item: Item,
    datasets: dict,
    out: Path,
    cache: Path,
    device: str,
    have: dict[str, str | None],
    daemon=None,
) -> ItemResult:
    from ..benchmark.census import unit_curation
    from ..benchmark.checks import base as check_base
    from . import all_checks

    res = ItemResult(item.name, item.title, item.check, "done")
    missing = [n for n in item.needs if not have.get(n)]
    chk = all_checks()[item.check]()
    # with a bench time to quote, an item runs ffs alone when its reference is missing
    if lacking := [n for n in item.requires if not have.get(n)]:
        res.status, res.note = "skipped", f"needs {', '.join(lacking)}"
        return res
    if missing and not (item.ffs_only or chk.ffs_only_ok or item.bench_ref):
        res.status, res.note = "skipped", f"needs {', '.join(missing)}"
        return res
    chk.with_reference = not (item.ffs_only or missing)
    m = manifest_for(datasets, item.dataset) if "source" in datasets[item.dataset] else None
    units = [(item.key, item.inputs), *((u["key"], u["inputs"]) for u in item.cohort)]
    where = "OpenNeuro" if m else datasets[item.dataset].get("host", "the web")
    say(f"    {DIM}inputs from {where} {item.dataset}:{RESET}")
    t = time.monotonic()
    paths, got = fetch_inputs(datasets, item.dataset, [r for _, ins in units for r in ins], cache)
    if got:
        mb = sum(p.stat().st_size for p in got) / 1e6
        say(
            f"      {DIM}downloaded {len(got)} file(s), {mb:.0f} MB in {time.monotonic() - t:.0f} s{RESET}"
        )
    else:
        say(f"      {DIM}{len(paths)} file(s) already in the cache{RESET}")
    if m is not None:
        chk.curation = unit_curation(m, item.key.get("acq"))
    for k, v in item.options.items():
        setattr(chk, k, tuple(v) if isinstance(v, list) else v)
    record = out / "inputs.json"
    known = json.loads(record.read_text()) if record.exists() else {}
    known[item.name] = {rel: str(p) for rel, p in paths.items()}
    record.write_text(json.dumps(known, indent=1))
    work = out / "units" / item.name
    work.mkdir(parents=True, exist_ok=True)
    res.work = str(work)
    console = Console({"": work, "cache": cache / item.dataset})
    check_base.COMMAND_HOOK = console
    served0 = daemon.ensure() if daemon is not None else 0
    runs, dirs = [], []
    try:
        for i, (key, ins) in enumerate(units):
            # a cohort's units each get a folder; a single unit keeps the item's own
            d = work / _unit_name(key) if item.cohort else work
            if item.cohort:
                say(f"    {BOLD}{_unit_name(key)}{RESET} {DIM}({i + 1} of {len(units)}){RESET}")
            runs.append(chk.run(key, {r: paths[r] for r in ins}, d, device))
            dirs.append(d)
    finally:
        check_base.COMMAND_HOOK = None
        console.flush()
    res.warm = daemon is not None and daemon.served() > served0
    res.commands, res.raw_commands = console.commands, console.raw
    spec = getattr(chk, "report")  # noqa: B009  # every check the demo runs declares one
    per_side: dict[str, list[tuple[str, float]]] = {}
    for r in runs:
        for side, dev, sec, _thr in r.timings:
            per_side.setdefault(side, []).append((dev, sec))
    times: dict[str, float] = {}
    for side, got_ in per_side.items():
        times[side] = float(np.median([sec for _, sec in got_]))  # a cohort: per unit
        res.timings.append({"side": side, "label": spec.timing.get(side, side),
                            "device": got_[0][0], "seconds": times[side]})  # fmt: skip
    if not chk.with_reference:
        for q in quoted_refs(item):
            if q["side"] in times:
                continue
            times[q["side"]] = float(q["seconds"])
            res.timings.append({"side": q["side"], "label": q["tool"], "device": "cpu",
                                "seconds": times[q["side"]], "from_bench": True,
                                "host": q.get("host", "")})  # fmt: skip
    res.speedups = _speedups(spec, times)
    res.metrics = runs[0].metrics
    if item.cohort:
        res.metrics = {"units": [r.metrics for r in runs], **chk.cohort_metrics(dirs)}
    # one unit's judges do not speak for a cohort: its figure carries the cohort's numbers
    res.headline = [] if item.cohort else _headline(spec, runs[0].metrics)
    return res


def _unit_name(key: dict) -> str:
    return str(key.get("subject") or key.get("sub") or "_".join(map(str, key.values())))


def run_all(
    items: list[Item],
    datasets: dict,
    out: Path,
    cache: Path,
    device: str,
    warm: bool = True,
    movies: bool = True,
) -> list[ItemResult]:
    from . import figures, tools

    have = tools.available()
    if any(it.check in ("allineate", "segment") for it in items):
        tpm = tools.tpm_path(cache)
        if tpm is None:
            say(f"  {DIM}SPM's tissue priors (TPM.nii) are needed to strip the T1w; downloading "
                f"them from {tools.TPM_URL}{RESET}")  # fmt: skip
            tpm = tools.fetch_tpm(cache)
        os.environ["FFS_TPM"] = str(tpm)
    if not os.environ.get("FFS_BENCH_REFSTORE"):
        os.environ["FFS_BENCH_REFSTORE"] = "off"  # the demo runs every reference live

    from ..benchmark.work import _BenchDaemon

    saved = {k: os.environ.get(k) for k in ("FFS_DAEMON", "FFS_DAEMON_SOCK")}
    daemon = _BenchDaemon() if warm else None
    os.environ["FFS_DAEMON"] = "1" if warm else "0"
    if daemon is not None:
        os.environ["FFS_DAEMON_SOCK"] = daemon.sock
        daemon.ensure()
    results: list[ItemResult] = []
    try:
        for i, it in enumerate(items, 1):
            say()
            say(f"{BOLD}[{i}/{len(items)}] {it.title}{RESET}  {DIM}({it.name}){RESET}")
            if it.blurb:
                say(f"    {DIM}{it.blurb}{RESET}")
            t0 = time.monotonic()
            try:
                r = run_item(it, datasets, out, cache, device, have, daemon)
            except Exception as e:  # one broken item must not end the show
                r = ItemResult(
                    it.name, it.title, it.check, "failed", note=f"{type(e).__name__}: {e}"
                )
                (out / "units" / it.name).mkdir(parents=True, exist_ok=True)
                (out / "units" / it.name / "error.txt").write_text(traceback.format_exc())
            if r.status == "done":
                try:
                    r.figures = [str(p) for p in figures.make(it, r, out)]
                    if movies and it.movie:
                        r.movies = [str(p) for p in figures.movie(it, r, out)]
                except Exception as e:
                    r.note = f"figure failed: {type(e).__name__}: {e}"
                    (out / "units" / it.name / "figure_error.txt").write_text(
                        traceback.format_exc()
                    )
            _report_item(r, time.monotonic() - t0)
            results.append(r)
            save_results(results, out)
    finally:
        if daemon is not None:
            daemon.stop()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return results


def _report_item(r: ItemResult, wall: float) -> None:
    if r.status == "skipped":
        say(f"    {YELLOW}skipped{RESET}: {r.note}")
        return
    if r.status == "failed":
        say(f"    {RED}failed{RESET}: {r.note.splitlines()[0][:300]}")
        return
    for s in r.speedups:
        say(f"    {BOLD}{GREEN}{s['x']:.1f}x{RESET} faster: {s['ffs_label']} {s['ffs_s']:.1f} s "
            f"vs {s['ref_label']} {s['ref_s']:.1f} s")  # fmt: skip
    for h in r.headline:
        mark = {True: f"{GREEN}pass{RESET}", False: f"{RED}outside{RESET}", None: ""}[h["ok"]]
        from .figures import fmt_value

        line = f" (line {h['line']:g})" if h["line"] is not None else ""
        say(f"    {h['label']}: {BOLD}{fmt_value(h)}{RESET}{line} {mark}")
    for f in r.figures + r.movies:
        say(f"    {DIM}-> {f}{RESET}")
    if r.note:
        say(f"    {YELLOW}{r.note}{RESET}")
    say(
        f"    {DIM}item wall {wall:.0f} s{' (ffs warm through ffs_daemon)' if r.warm else ''}{RESET}"
    )


def save_results(results: list[ItemResult], out: Path, extra: dict[str, Any] | None = None) -> Path:
    p = out / "results.json"
    doc = json.loads(p.read_text()) if p.exists() else {}
    doc["items"] = [asdict(r) for r in results]
    doc.update(extra or {})
    p.write_text(json.dumps(doc, indent=1, default=str))
    return p
