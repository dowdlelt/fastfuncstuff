"""The demo's summary: one speed figure, one compression figure, and an index.html."""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from ..qc import render, style
from .figures import BENCH_COLOUR, FFS_COLOUR


def speed_figure(results: list, out: Path, device: str) -> Path | None:
    from matplotlib.figure import Figure

    rows = []
    for r in results:
        if r.status != "done" or not r.speedups:
            continue
        s = max(r.speedups, key=lambda s: s["ref_s"])
        quoted = any(t.get("from_bench") for t in r.timings if t["side"] == s["ref"])
        rows.append((r.title, s, quoted))
    if not rows:
        return None
    rows.sort(key=lambda x: -x[1]["x"])
    h = 0.8 * len(rows) + 1.3
    with style.mpl_style():
        fig = Figure(figsize=(style.WIDTH / 100, h), dpi=100)
        ax = fig.add_axes((0.3, 0.9 / h, 0.62, 1 - 1.25 / h))
        y = np.arange(len(rows))
        xs = [s["x"] for _, s, _ in rows]
        ax.barh(y, xs, color=[BENCH_COLOUR if q else FFS_COLOUR for *_, q in rows], height=0.6)
        ax.set_xscale("log")
        ax.axvline(1, color=style.MUTED, lw=1)
        ax.set_xlim(0.8, max(xs) * 2.5)
        for yi, (_, s, _q) in zip(y, rows, strict=True):
            ax.text(s["x"] * 1.08, yi, f"{s['x']:.0f}x" if s["x"] >= 10 else f"{s['x']:.1f}x",
                    va="center", fontsize=13, fontweight="bold", color=style.INK)  # fmt: skip
        ax.set_yticks(y, [""] * len(rows))
        for yi, (title, s, q) in zip(y, rows, strict=True):
            ref = f"{s['ref_label']} {_secs(s['ref_s'])}" + (" (bench)" if q else "")
            ax.text(-0.015, yi - 0.13, title, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=12.5, color=style.INK)  # fmt: skip
            ax.text(-0.015, yi + 0.2, f"{ref}  ->  {s['ffs_label']} {_secs(s['ffs_s'])}",
                    transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5,
                    color=style.MUTED)  # fmt: skip
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("times faster than the reference (log scale)")
        ax.xaxis.set_major_formatter(_times_formatter())
        body = render.figure_image(fig)
    ref_total = sum(s["ref_s"] for _, s, q in rows if not q)
    ffs_total = sum(s["ffs_s"] for _, s, q in rows if not q)
    stats = [(f"references {ref_total / 60:.1f} min", None), (f"ffs {ffs_total:.0f} s", "ok")]
    img = render.compose(body, "fastfuncstuff, measured on this machine", device, stats,
                         "Each tool against its main reference on the same input, both timed "
                         "here, outputs uncompressed inside the clock. Dark bars quote the "
                         "bench's fastest reference time instead of waiting for it.")  # fmt: skip
    return render.save_png(img, out / "figures" / "speed.png")


def _secs(s: float) -> str:
    return f"{s / 60:.1f} min" if s >= 120 else f"{s:.1f} s" if s < 10 else f"{s:.0f} s"


def _times_formatter():
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda v, _: f"{v:g}x")


def compression_figure(res: dict, out: Path) -> Path:
    from matplotlib.figure import Figure

    with style.mpl_style():
        fig = Figure(figsize=(style.WIDTH / 100, 4.6), dpi=100)
        axes = [fig.add_axes((0.2, 0.17, 0.27, 0.72)), fig.add_axes((0.69, 0.17, 0.27, 0.72))]
        for ax, key, title in ((axes[0], "write", "Save"), (axes[1], "read", "Load into memory")):
            rows = res[key]
            y = np.arange(len(rows))
            secs = [r["seconds"] for r in rows]
            cols = [FFS_COLOUR if r["label"].startswith("ffs") else "#77766f" for r in rows]
            ax.barh(y, secs, color=cols, height=0.62)
            ax.set_xscale("log")
            for yi, r in zip(y, rows, strict=True):
                mbs = res["raw_bytes"] / r["seconds"] / 1e6
                size = f", {r['bytes'] / 1e6:.0f} MB" if "bytes" in r else ""
                ax.text(r["seconds"] * 1.1, yi, f"{r['seconds']:.2f} s ({mbs:.0f} MB/s{size})",
                        va="center", fontsize=9.5, color=style.INK)  # fmt: skip
            ax.set_yticks(y, [r["label"] for r in rows], fontsize=10)
            ax.set_xlim(min(secs) * 0.6, max(secs) * 12)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_title(title)
            ax.set_xlabel("seconds (log scale)")
        body = render.figure_image(fig)
    w = {r["label"]: r["seconds"] for r in res["write"]}
    slow = w.get("gzip -6, 1 thread") or w.get("nibabel .nii.gz (zlib, 1 thread)")
    fast = min(r["seconds"] for r in res["write"] if r["label"].startswith("ffs"))
    stats = [(f"{slow / fast:.0f}x faster saves", "ok")] if slow else []
    shape = "x".join(str(s) for s in res["shape"])
    img = render.compose(body, "Saving and loading a run", f"{res['file']}: {shape}, "
                         f"{res['raw_bytes'] / 1e6:.0f} MB, {res['threads']} threads", stats,
                         "The toolbox writes .nii.gz through ISA-L on every core and reads it "
                         "through rapidgzip; .nii.zst is its faster opt-in format. Any gzip reader "
                         "opens its .nii.gz. Each way timed in its own process from memory, best of "
                         "two (one when over 5 s).")  # fmt: skip
    return render.save_png(img, out / "figures" / "compression.png")


_CSS = """
body{background:#1a1a19;color:#f0efec;font-family:system-ui,sans-serif;max-width:1640px;margin:auto;padding:24px}
h1{font-size:30px;margin:0 0 4px} h2{font-size:22px;margin:40px 0 6px} .muted{color:#8f8e88}
img,video{max-width:100%;border-radius:6px;display:block;margin:10px 0}
code,pre{font-family:ui-monospace,monospace;font-size:12.5px;color:#c3c2b7}
pre{background:#20201f;padding:12px;border-radius:6px;overflow-x:auto;white-space:pre-wrap}
details summary{cursor:pointer;color:#c3c2b7} .tag{color:#199e70;font-weight:bold}
table{border-collapse:collapse} td{padding:2px 14px 2px 0}
"""


def index_html(results: list, out: Path, meta: dict) -> Path:
    def rel(p: str) -> str:
        return html.escape(str(Path(p).relative_to(out)))

    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>ffs_demo</title>"
             f"<style>{_CSS}</style></head><body>",
             "<h1>fastfuncstuff demo</h1>",
             f"<div class='muted'>{html.escape(meta['device'])} &middot; {html.escape(meta['when'])}"
             f" &middot; ffs {html.escape(meta.get('version', ''))}</div>"]  # fmt: skip
    have = meta.get("have", {})
    parts.append("<p class='muted'>References found here: " + ", ".join(
        f"<span class='{'tag' if v else ''}'>{html.escape(k)}</span>" for k, v in have.items()) + "</p>")  # fmt: skip
    for f in ("speed.png", "compression.png"):
        if (out / "figures" / f).exists():
            parts.append(f"<img src='figures/{f}'>")
    for r in results:
        parts.append(
            f"<h2>{html.escape(r.title)} <span class='muted'>({html.escape(r.check)})</span></h2>"
        )
        if r.status != "done":
            parts.append(f"<p class='muted'>{html.escape(r.status)}: {html.escape(r.note)}</p>")
            continue
        for f in r.figures:
            parts.append(f"<img src='{rel(f)}'>")
        for m in r.movies:
            tag = "video controls loop muted autoplay" if m.endswith(".mp4") else "img"
            parts.append(
                f"<{tag} src='{rel(m)}'>" + ("</video>" if tag.startswith("video") else "")
            )
        cmds = "\n".join(f"[{s:7.1f} s] $ {c}" for c, s in r.commands)
        parts.append(f"<details><summary>{len(r.commands)} commands, as run</summary>"
                     f"<pre>{html.escape(cmds)}</pre></details>")  # fmt: skip
    parts.append("<p class='muted'>Every comparison is a check from the toolbox's benchmark "
                 "(fastfuncstuff/benchmark/checks), run on public OpenNeuro data with the same "
                 "commands and judges. results.json holds every number.</p></body></html>")  # fmt: skip
    p = out / "index.html"
    p.write_text("\n".join(parts))
    return p


def write_meta(out: Path, meta: dict) -> None:
    p = out / "results.json"
    doc = json.loads(p.read_text()) if p.exists() else {}
    doc["meta"] = meta
    p.write_text(json.dumps(doc, indent=1, default=str))
