"""Portable plan figures. No plotting libraries or browser connections required."""

from html import escape
from pathlib import Path
from textwrap import shorten

INK = "#143244"
MUTED = "#496372"
TEAL = "#006c68"
WARP = "#6352a5"
GOLD = "#954d16"


def svg(report: dict) -> str:
    """One lane per run, with a separate direct path for the time series."""
    parts = []

    def label(x, y, value, size=14, color=INK, weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def box(x, y, w, h, fill, r=10):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')

    def path(d, color, arrow=False):
        marker = ' marker-end="url(#tip)"' if arrow else ""
        dash = ' stroke-dasharray="5 4"' if color == WARP else ""
        parts.append(
            f'<path d="{d}" stroke="{color}" stroke-width="1.8" fill="none"{marker}{dash}/>'
        )

    def node(x, w, title, note, bg, color):
        box(x, y, w, 56, bg)
        label(x + 12, y + 23, title, 15, color, 600)
        label(x + 12, y + 43, note, 13, MUTED)

    count = sum(len(f["runs"]) for f in report["families"])
    label(32, 34, "FASTFUNCSTUFF    /    PREPROCESSING PLAN", 13, TEAL, 700)
    label(32, 76, f"sub-{report['subject']}   ·   {report['recipe']}", 29, INK, 700)
    label(
        32,
        105,
        f"{count} runs   /   {len(report['families'])} acquisition families   /   Slice timing {report['slice_timing']}   /   {report['formats'][1]}",
        15,
        MUTED,
    )
    for x, c, t in [(695, TEAL, "Image data"), (845, WARP, "Transforms"), (1005, GOLD, "Model")]:
        path(f"M{x} 68h24", c)
        label(x + 31, 73, t, 14, c, 600)
    y = 133
    if report["anatomy"]:
        box(30, y, 1040, 54, "#e8eff4")
        label(47, y + 33, "T1w", 16, INK, 700)
        label(106, y + 33, Path(report["anatomy"]).name[:40])
        label(488, y + 33, "Strip skull" if report["skull_strip"] else "Brain input", 15)
        label(657, y + 33, "EPI → T1w   /   " + report["anat_method"], 15, WARP, 600)
        if report["space"] == "MNI":
            label(930, y + 33, "T1w → MNI", 15, WARP, 600)
        y += 76
    if report["micare"] != "off":
        method = (
            "Cleaned volumes"
            if report["micare"] == "clean"
            else "Optimal combination + rejected time courses"
        )
        label(32, y + 16, "MICARE   /   " + method, 15, GOLD, 600)
        y += 38
    for i, family in enumerate(report["families"], 1):
        label(
            32,
            y + 20,
            f"{i:02}    {family['folder'] if family['folder'] != '.' else 'Functional runs'}",
            19,
            INK,
            700,
        )
        label(340, y + 20, family["geometry"], 14, MUTED)
        y += 54
        for x, t in [
            (32, "BOLD INPUT"),
            (260, "MOTION & RUN"),
            (495, "DISTORTION"),
            (706, "ALIGNMENT"),
            (907, "RESAMPLE"),
        ]:
            label(x, y, t, 12, MUTED, 700)
        y += 14
        for run in family["runs"]:
            tokens = run["transforms"]
            parts.append(
                "<g><title>" + escape(run["input"] + " → " + " → ".join(tokens)) + "</title>"
            )
            node(
                32,
                195,
                run["task"][:20],
                run["id"].replace("task-" + run["task"], "").strip(".")[:24]
                or "Single acquisition",
                "#def3ee",
                TEAL,
            )
            node(
                260,
                202,
                "Rigid + locomoco" if "locomoco" in tokens else "Rigid motion",
                "Run · rigid + warp"
                if "wxrun_nl" in tokens
                else "Run · rigid"
                if "wxrun_lin" in tokens
                else "Reference run",
                "#efebfb",
                WARP,
            )
            fm = run["fieldmap"]
            note = "Inherited" if run["inherited"] else "Assigned"
            node(
                495,
                178,
                (run["field_kind"] + " " + fm)[:19]
                if fm
                else "MEDIC"
                if "medic" in tokens
                else "No fieldmap",
                note if fm else "Dynamic" if "medic" in tokens else "Skipped",
                "#efebfb" if fm else "#edf1f4",
                WARP if fm else MUTED,
            )
            links = [
                name + (" +" if k + "_nl" in tokens else "")
                for k, name in [
                    ("xfmap", "Fmap"),
                    ("xses", "Session"),
                    ("xfam", "Family"),
                    ("xref", "Ref"),
                ]
                if k + "_lin" in tokens
            ]
            node(
                706,
                168,
                ", ".join(links)[:19] or "Within grid",
                "Anatomy + warp"
                if "anat_nl" in tokens
                else "Rigid anatomy"
                if "anat_lin" in tokens
                else "EPI grid",
                "#efebfb",
                WARP,
            )
            node(
                907,
                163,
                report["space"].capitalize(),
                "Echo combination" if run["multiecho"] else "Time series",
                "#def3ee",
                TEAL,
            )
            for x in [227, 462, 673, 874]:
                path(f"M{x} {y + 28}h30", WARP, True)
            path(f"M130 {y + 56}v11H988v-9", TEAL, True)
            parts.append("</g>")
            y += 83
        for model in family["models"]:
            if model["rest"]:
                label(
                    35,
                    y + 16,
                    model["task"] + "  ·  " + " + ".join(model["rest"]).upper(),
                    15,
                    GOLD,
                    600,
                )
                if "fc" in model["rest"]:
                    label(
                        265,
                        y + 16,
                        "FC nuisance  /  "
                        + shorten(", ".join(model["fc_nuisance"]) or "none", width=45),
                        14,
                        GOLD,
                    )
                if "ica" in model["rest"]:
                    label(805, y + 16, f"ICA blur  /  {report['ica_blur_mm'] or 'off'}", 14, GOLD)
                y += 29
            if model["state"] == "disabled" or model["state"].startswith("skipped"):
                continue
            if model["selection"]:
                label(35, y + 16, model["task"] + "  ·  Selection", 15, GOLD, 600)
                label(265, y + 16, " → ".join(model["selection"]), 14, GOLD)
                y += 29
            label(35, y + 16, model["task"] + "  ·  REML", 15, GOLD, 600)
            label(
                265,
                y + 16,
                shorten(", ".join(model["nuisance"]) or "No additional nuisance", width=58),
                14,
                GOLD,
            )
            label(
                805,
                y + 16,
                "Blur " + str(model["blur_mm"]) + " mm" if model["blur_mm"] else "No fixed blur",
                14,
                GOLD,
            )
            y += 29
        if all(m["state"].startswith("skipped") for m in family["models"]):
            label(35, y + 15, "No events   /   Task GLM skipped", 14, GOLD, 600)
        elif not report["run_glm"]:
            label(35, y + 15, "Task GLM disabled", 14, GOLD, 600)
        if report["surface_glm"]:
            label(
                535,
                y + 15,
                "Surface targets   /   " + ", ".join(Path(t).name for t in report["surfaces"])[:45],
                14,
                GOLD,
            )
        y += 43
    path(f"M32 {y}h1036", "#cbd9df")
    label(
        32,
        y + 28,
        "+  Nonlinear refinement     /     Solid line carries the functional data to final sampling. Dashed links carry estimated transforms.",
        14,
        MUTED,
    )
    h = y + 53
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{h}" viewBox="0 0 1100 {h}" font-family="Helvetica,Arial,sans-serif">'
        '<defs><marker id="tip" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#435969"/></marker></defs>'
        '<rect width="100%" height="100%" fill="#ffffff"/>' + "".join(parts) + "</svg>"
    )


def page(report: dict) -> str:
    from .report import summary

    sections = []
    for title, view in [("Registration files", "registration"), ("Task designs", "analysis")]:
        sections.append(
            f"<details><summary>{title}</summary><pre>{escape(summary(report, view))}</pre></details>"
        )
    return (
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Autoproc plan</title><style>body{max-width:1100px;margin:auto;font:16px system-ui;color:#143244;background:white}svg{width:100%;height:auto}details{margin:1em 3%;padding:1em;background:#edf3f6;border-radius:12px}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55}</style>"
        + svg(report)
        + "".join(sections)
    )
