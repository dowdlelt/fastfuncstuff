"""Portable whiteboard diagram and run-by-run transform inspection."""

from html import escape
from pathlib import Path
from textwrap import wrap

INK = "#263139"
DATA = "#00766a"
FIT = "#b44916"
WARP = "#324fa2"
NOTE = "#ac315b"
PAPER = "#fffefa"


def _count(n):
    return f"{n} run" if n == 1 else f"{n} runs"


def _groups(family):
    """Share a drawing only where the reference and transform recipe agree."""
    groups = {}
    for run in family["runs"]:
        key = (
            run["session"],
            run["fieldmap"],
            run["inherited"],
            run["sbref"],
            run["xrun_base"],
            len(run["echo_chains"]),
            tuple(run["transforms"]),
        )
        groups.setdefault(key, []).append(run)
    return list(groups.values())


class _Board:
    def __init__(self):
        self.parts = []

    def text(self, x, y, value, color=INK, size=16, limit=0, center=False, hand=False):
        value = str(value)
        label = value if not limit or len(value) <= limit else value[: limit - 1] + "…"
        style = (
            'font-family="Chalkboard SE,Comic Sans MS,cursive" font-weight="bold"' if hand else ""
        )
        anchor = "middle" if center else "start"
        self.parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" {style}><title>{escape(value)}</title>{escape(label)}</text>'
        )

    def line(self, d, color=INK, arrow=False, dash=False):
        marker = f' marker-end="url(#a{color[1:]})"' if arrow else ""
        broken = ' stroke-dasharray="6 6"' if dash else ""
        self.parts.append(
            f'<path d="{d}" stroke="{color}" stroke-width="2.2" fill="none"{marker}{broken}/>'
        )

    def box(self, x, y, w, title, note, color=DATA, op=False):
        # A tapered outline distinguishes an operation from an image or file.
        shape = (
            f"M{x - 1} {y + 55}l24 -55 q{w // 2} -3 {w - 48} 1l24 53q{-w // 2} 4 {-w} 1"
            if op
            else f"M{x} {y + 50}q-3 -18 1 -49q{w // 2} -3 {w - 1} 0l-1 52q{-w // 2} 4 {-w + 1} 0"
        )
        self.line(shape, color)
        self.text(x + w // 2, y + 23, title, color, 17, (w - 30) // 10, True, True)
        self.text(x + w // 2, y + 44, note, INK, 14, (w - 14) // 8, True)

    def finish(self, h):
        tips = "".join(
            f'<marker id="a{c[1:]}" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M1 1L6 3L1 5" stroke="{c}" fill="none"/></marker>'
            for c in (INK, DATA, FIT, WARP, NOTE)
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="{h}" viewBox="0 0 1360 {h}" font-family="Helvetica,Arial,sans-serif" stroke-linecap="round" stroke-linejoin="round"><defs>{tips}</defs><rect width="100%" height="100%" fill="{PAPER}"/>'
            + "".join(self.parts)
            + "</svg>"
        )


def _estimate(b, family, group, y, index):
    r = group[0]
    t = r["transforms"]
    fm = r["fieldmap"]
    lane = family["lane"].replace("sbref", "SBRef")
    names = {}
    for run in group:
        names.setdefault(run["task"], []).append(run["run"] or "–")
    rows = [line for task, ids in names.items() for line in wrap(task + "  " + ", ".join(ids), 22)]
    h = max(122, 64 + 22 * len(rows))
    mid = y + h // 2
    session = f"   /   ses {r['session']}" if r["session"] else ""
    b.text(65, y + 21, f"Row {index}{session}", NOTE, 15, 24, hand=True)
    for i, row in enumerate(rows):
        b.text(66, y + 46 + 22 * i, row, DATA, 16)
    n = len(r["echo_chains"])
    if n:
        b.text(66, y + 47 + 22 * len(rows), f"× {n} echoes", NOTE, 14)
    b.line(f"M61 {mid}Q32 {mid} 32 {mid + 14}", DATA)
    b.line(f"M254 {mid - 26}q9 0 9 14t12 12q-12 0 -12 13t-9 13")
    b.line(f"M276 {mid}h20", INK, True)
    b.box(
        300,
        mid - 27,
        208,
        "Rigid + locomoco" if "locomoco" in t else "Rigid motion",
        "per frame · " + ("SBRef base" if r["sbref"] else "BOLD base"),
        FIT,
        True,
    )
    if lane == "SBRef":
        b.text(536, mid - 38, "SBRef", NOTE, 15, center=True, hand=True)
        b.line(f"M512 {mid - 40}q-30 -2 -47 11", NOTE, True)
        b.line(f"M560 {mid - 40}q30 -2 48 11", NOTE, True)
    else:
        b.line(f"M510 {mid}h53", INK, True)
        b.text(536, mid - 9, lane, INK, 13, 9, True)
    has_run = "wxrun_lin" in t
    b.box(
        567,
        mid - 27,
        173,
        "xrun" if has_run else "Anchor",
        "rigid + warp" if "wxrun_nl" in t else "rigid" if has_run else "reference run",
        FIT if has_run else DATA,
        has_run,
    )
    if fm:
        b.text(753, mid - 43, "forward image", NOTE, 14, center=True)
        b.line(f"M747 {mid - 37}q-23 0 -41 10", NOTE, True)
        b.line(f"M751 {mid - 37}q62 -1 82 10", NOTE, True)
        kind = "GRE" if r["field_kind"] == "GRE" else "Blip"
        b.box(
            784,
            mid - 27,
            166,
            f"{kind} {fm}",
            ("inherited" if r["inherited"] else "B₀ map" if kind == "GRE" else "opposite PE"),
            FIT,
            True,
        )
        b.line(f"M743 {mid}h36", INK, True)
        b.line(f"M953 {mid}h33", INK, True)
    else:
        b.text(864, mid - 12, "MEDIC" if "medic" in t else "no fieldmap", NOTE, 15, center=True)
        b.line(f"M743 {mid}H987", INK, True)
    cross = "xfmap_lin" in t
    target = r["ref_fmap"] or "EPI"
    b.box(
        991,
        mid - 27,
        171,
        "xfmap" if cross else "Ref. grid",
        ("rigid + warp" if "xfmap_nl" in t else "rigid") if cross else str(target),
        FIT if cross else DATA,
        cross,
    )
    if cross:
        b.text(1078, mid - 37, f"{fm} → {target}", NOTE, 15, 20, True)
    b.line(f"M1164 {mid}h37", INK, True)
    b.text(
        1251, mid - 5, "xses" if "xses_lin" in t else "ref. ses", FIT, 16, center=True, hand=True
    )
    b.text(
        1251,
        mid + 16,
        "rigid + warp" if "xses_nl" in t else "rigid" if "xses_lin" in t else "aligned",
        INK,
        14,
        center=True,
    )
    b.line(f"M1300 {mid}h15", INK)
    for x, active in [
        (404, True),
        (653, has_run),
        (868, fm),
        (1075, cross),
        (1251, "xses_lin" in t),
    ]:
        if active:
            b.line(f"M{x} {mid + 29}v14", WARP)
    b.line(f"M404 {mid + 43}H1340", WARP, False, True)
    return y + h, mid


def _compose(b, report, family, groups, y):
    # The anatomy fit consumes a representative image. Its output, like the
    # per-run estimates, is a transform dependency of the final read.
    top = y
    source = family["anat_source"]
    name = {
        "sbmean": "SBRef mean",
        "grandmean": "BOLD mean",
        "ref_fmap": "Ref. fieldmap",
        "mean_fmap": "Fieldmap mean",
    }.get(source, "EPI grid")
    b.line(f"M1315 {y}v47H1185", INK, True)
    b.box(978, y + 20, 202, name, "reference space")
    if source:
        b.line(f"M978 {y + 47}H910", INK, True)
        b.box(
            698,
            y + 20,
            210,
            "EPI ↔ reference" if family["borrowed"] else "EPI ↔ T1w",
            {"register": "rigid + warp", "segment": "rigid + segment"}.get(
                report["anat_method"], report["anat_method"]
            ),
            FIT,
            True,
        )
        b.box(
            414,
            y + 20,
            206,
            "Reference" if family["borrowed"] else "Anatomy",
            "borrowed"
            if family["borrowed"]
            else "strip skull"
            if report["skull_strip"]
            else "brain / reference",
        )
        b.line(f"M620 {y + 47}h73", INK, True)
        b.line(f"M803 {y + 76}v22H1340", WARP, False, True)
        if report["space"] == "MNI":
            b.line(f"M414 {y + 47}H350", INK, True)
            b.box(124, y + 20, 220, "T1w ↔ MNI", "affine + warp", FIT, True)
            b.line(f"M234 {y + 76}v22H802", WARP, False, True)
    b.line(f"M1340 {y + 98}v46h-64", WARP, True, True)
    b.text(78, y + 152, "Where do we sample?", WARP, 23, hand=True)
    b.text(
        400,
        y + 150,
        "Output → source frame     /     ffs_nwarp reads these links left to right",
        INK,
        17,
    )
    y += 188
    routes = {}
    for i, group in enumerate(groups, 1):
        r = group[0]
        routes.setdefault(tuple(reversed(r["transforms"])), []).append(str(i))
    for tokens, ids in routes.items():
        for label in wrap(("Row " if len(ids) == 1 else "Rows ") + ", ".join(ids), 16):
            b.text(76, y, label, NOTE, 15)
            y += 20
        y -= 20
        chain = " → ".join(tokens)
        for label in wrap(chain, 116, break_long_words=False):
            b.text(244, y, label, WARP, 16)
            y += 24
        y += 8
    if report["surfaces"]:
        b.text(
            244,
            y,
            "Cortical samples start in T1w space. "
            + (
                "Drop mni_nl and mni_lin."
                if report["space"] == "MNI"
                else "Use the same spatial links."
            ),
            NOTE,
            16,
            hand=True,
        )
        y += 30
    b.line(f"M703 {y - 20}v29", WARP, True, True)
    b.line(f"M32 {top}V{y - 30}q0 70 40 70H580", DATA, True)
    b.text(100, y + 29, "4D signal  ·  read directly at each target", DATA, 18, hand=True)
    b.box(585, y + 12, 232, "ffs_nwarp", "sample each frame", WARP, True)
    b.line(f"M818 {y + 40}Q880 {y + 40} 900 {y + 40}", DATA, True)
    b.box(905, y + 12, 246, report["space"] + " volume", report["formats"][1] + " time series")
    signal_y = y + 67
    if report["surfaces"]:
        b.line(f"M853 {y + 40}q0 81 48 81", DATA, True)
        b.box(
            905, y + 93, 246, "Cortical ribbon", ", ".join(Path(t).name for t in report["surfaces"])
        )
        b.text(1184, y + 115, "FreeSurfer", DATA, 16, hand=True)
        b.line(f"M1259 {y + 127}q-22 8 -104 0", DATA, True)
        y += 81
    if any(r["multiecho"] for r in family["runs"]):
        b.text(
            76,
            y + 99,
            "Multi-echo → optimal combination"
            + (" → MICARE " + report["micare"] if report["micare"] != "off" else ""),
            NOTE,
            17,
            hand=True,
        )
        y += 33
    if any((m["events"] and report["run_glm"]) or m["rest"] for m in family["models"]):
        b.line(f"M1151 {signal_y - 27}H1300q26 0 26 20V{y + 79}q0 20 -26 20H750", DATA)
        if report["surface_glm"]:
            b.line(f"M1100 {signal_y + 81}V{y + 99}", DATA)
    return y + 119


def _models(b, report, family, y):
    b.text(64, y, "What gets fitted?", FIT, 23, hand=True)
    signal_y = y - 20
    if report["run_glm"] and any(m["events"] for m in family["models"]):
        b.text(298, y, "Task events + per-run nuisance → design", INK, 16)
        b.text(770, y, "sampled signal", DATA, 15, hand=True)
    y += 35
    for m in family["models"]:
        task = m["task"]
        b.text(65, y + 21, task, INK, 20, 20, hand=True)
        b.text(65, y + 45, _count(m["runs"]), INK, 15)
        if m["rest"]:
            b.line(f"M750 {signal_y}V{y - 6}H337v12", DATA, True)
            signal_y = y - 6
            b.text(298, y + 23, " + ".join(m["rest"]).upper(), FIT, 17, hand=True)
            if "fc" in m["rest"]:
                b.text(
                    430,
                    y + 23,
                    "FC nuisance  ·  " + (", ".join(m["fc_nuisance"]) or "none"),
                    INK,
                    15,
                    35,
                )
            if "ica" in m["rest"]:
                b.text(1010, y + 23, f"ICA blur (mm)  {report['ica_blur_mm'] or 'off'}")
            y += 52
        if not m["events"] or not report["run_glm"]:
            b.text(298, y + 22, "Task GLM " + m["state"], NOTE, 16)
            y += 68
            continue
        b.text(297, y + 17, "events.tsv", FIT, 17, hand=True)
        b.line(f"M403 {y + 14}h12v-11h14v11h26v-11h14v11h14", FIT)
        b.text(491, y + 16, "+", INK, 16)
        b.text(511, y + 16, "nuisance", FIT, 16, hand=True)
        b.text(297, y + 42, ", ".join(m["nuisance"]) or "no additional nuisance", INK, 14, 34)
        b.line(f"M266 {y + 5}q10 0 10 11t9 11q-9 0 -9 11t-10 11", FIT)
        b.line(f"M589 {y + 26}h56", FIT, True)
        # Schematic design, deliberately independent of measured timing.
        b.line(f"M666 {y + 5}h-9v43h9m44 0h9v-43h-9", INK)
        b.line(f"M669 {y + 9}v10m0 7v4m0 6v7m9 -29v11m0 6v8", FIT)
        b.line(f"M692 {y + 9}l-3 5 5 4 -4 5m14 5l3 5 -6 5 3 6", DATA)
        b.line(f"M750 {signal_y}V{y - 11}H850v9", DATA, True)
        signal_y = y - 11
        b.line(f"M722 {y + 26}h16m23 0h9", INK, True)
        b.box(769, y, 160, "REML", "per target", FIT, True)
        b.line(f"M932 {y + 26}q28 0 51 -13", INK, True)
        b.text(
            995,
            y + 17,
            "Volume   ·   " + (f"{m['blur_mm']:g} mm" if m["blur_mm"] else "no fixed blur"),
            DATA,
            17,
        )
        if report["surface_glm"]:
            b.line(f"M939 {y + 26}q28 0 44 14", INK, True)
            b.text(
                995,
                y + 47,
                "LH + RH   ·   "
                + (
                    f"{report['surface_blur_mm']:g} mm"
                    if report["surface_blur_mm"]
                    else "no fixed blur"
                ),
                DATA,
                17,
            )
        y += 80
        if m["selection"]:
            b.text(68, y, " → ".join(m["selection"]), NOTE)
            y += 30
    return y


def svg(report: dict) -> str:
    b = _Board()
    b.text(
        46,
        45,
        f"sub-{report['subject']}   /   {report['recipe'] or 'custom'}",
        INK,
        27,
        42,
        hand=True,
    )
    b.line("M44 56q135 -5 272 -1", FIT)
    for x, c, s in [
        (706, DATA, "signal"),
        (852, FIT, "estimate"),
        (1020, WARP, "matrix / warp"),
        (1222, INK, "image"),
    ]:
        b.line(f"M{x} 38h34", c, True, c == WARP)
        b.text(x + 45, 44, s, c, 16)
    b.text(
        46,
        88,
        f"Slice timing · {report['slice_timing']}     /     NORDIC · {'on' if report['nordic'] else 'off'}     /     Physio · {report['physio'] or 'off'}",
        INK,
        16,
    )
    if report["motsim"]:
        b.text(
            755,
            88,
            "Motion → MotSim    /    "
            + (
                "in design"
                if any("motsim" in m["nuisance"] for f in report["families"] for m in f["models"])
                else "saved for inspection"
            ),
            NOTE,
            16,
            hand=True,
        )
    y = 136
    for family in report["families"]:
        groups = _groups(family)
        b.text(
            64,
            y,
            "BOLD   /   "
            + (family["folder"] if family["folder"] != "." else _count(len(family["runs"]))),
            DATA,
            21,
            32,
            hand=True,
        )
        b.text(
            355,
            y,
            family["geometry"].removeprefix("? mm, ?, "),
            INK,
            15,
            69,
        )
        if any(r["fieldmap"] for r in family["runs"]):
            b.text(948, y, "xrun per run   /   field shared by group", NOTE, 16, hand=True)
        y += 24
        start = y
        for i, group in enumerate(groups, 1):
            b.parts.append(
                f'<g class="row" data-count="{len(group)}"><title>{escape(", ".join(r["id"] for r in group))}</title>'
            )
            y, mid = _estimate(b, family, group, y, i)
            if i == 1:
                start = mid
            b.parts.append("</g>")
        b.line(f"M32 {start}V{y}", DATA)
        b.line(f"M1340 {start + 43}V{y + 98}", WARP, False, True)
        b.line(f"M1315 {start}V{y}", INK)
        y = _compose(b, report, family, groups, y)
        y = _models(b, report, family, y) + 38
    return b.finish(y)


def _files(run):
    out = [f"<h3>{escape(run['id'])}</h3>"]
    for title, key in [
        ("Source (echo 1)" if run["echo_chains"] else "Source", "input"),
        ("xrun base", "xrun_base"),
        ("Model input", "model_input"),
    ]:
        if run[key]:
            out.append(f"<div>{title} &nbsp; <code>{escape(run[key])}</code></div>")
    for i, chains in enumerate(
        run["echo_chains"] or [dict(volume=run["application_files"], surface=run["surface_files"])],
        1,
    ):
        if run["echo_chains"]:
            out.append(f"<h4>Echo {i}</h4><code>{escape(run['echo_inputs'][i - 1])}</code>")
        for label, files in chains.items():
            if files:
                out.append(
                    f"<strong>{label.capitalize()} · output to source</strong><ol>"
                    + "".join(f"<li><code>{escape(v)}</code></li>" for v in files)
                    + "</ol>"
                )
    return "".join(out)


def page(report: dict) -> str:
    from .report import summary

    options = []
    tables = []
    for f in report["families"]:
        for row, group in enumerate(_groups(f), 1):
            for r in group:
                options.append(
                    f"<option>{escape(f['folder']) if f['folder'] != '.' else 'Subject'} / row {row} / {escape(r['id'])}</option>"
                )
                tables.append("<article>" + _files(r) + "</article>")
    sections = "".join(
        f"<details><summary>{title}</summary><pre>{escape(summary(report, view))}</pre></details>"
        for title, view in [("Registration files", "registration"), ("Task designs", "analysis")]
    )
    return (
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        """<title>Autoproc plan</title><style>
        body{max-width:1360px;margin:auto;font:16px/1.5 system-ui;color:#263139;background:#fffefa}
        .row{cursor:pointer}
        .row:hover,.row.active{filter:drop-shadow(0 1px 3px #efa74088)}
        svg{display:block;width:100%;min-width:1050px}
        .board{overflow:auto}
        details,section{margin:1em 3%;padding:1em;background:#edf5f2;border-radius:8px}
        summary{cursor:pointer;font-weight:600}
        pre{white-space:pre-wrap}
        pre,article{overflow-wrap:anywhere}
        select{font:inherit;max-width:100%}
        strong{display:block;margin-top:1em}
        </style>"""
        '<div class="board">'
        + svg(report)
        + "</div><section><label>Select a diagram row or trace a run &nbsp; <select>"
        + "".join(options)
        + "</select></label>"
        + "".join(tables)
        + "</section>"
        + sections
        + """<script>
        const picker = document.querySelector("select");
        let start=0;
        const rows=Array.from(document.querySelectorAll(".row"));
        for (const row of rows) {
            const first=start;
            start+=Number(row.dataset.count);
            row.onclick=()=>{picker.selectedIndex=first; trace(); picker.focus();};
            row.dataset.first=first;
        }
        function trace() {
            for(const row of rows) {
                const offset=picker.selectedIndex-Number(row.dataset.first);
                row.classList.toggle("active",offset>=0 && offset<Number(row.dataset.count));
            }
            document.querySelectorAll("article").forEach((a,i)=>a.hidden=i!==picker.selectedIndex);
        }
        picker.onchange=trace;
        trace();
        </script>"""
    )
