"""Write notebooks/bench_paper_figures.ipynb: the `work -paper` figures as editable cells.

The notebook reads the CSVs `work -paper DIR` writes to DIR/figdata and holds a copy of
each figure's drawing code with knobs (font, marker, canvas, spacing, label wrap). It is a
starting point to fiddle with, not a second source of truth: rerun this script to pick up
changes made in paper.py, which overwrites the notebook.

    python scripts/make_paper_notebook.py [-out notebooks/bench_paper_figures.ipynb]
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
from pathlib import Path

from fastfuncstuff.benchmark import paper

CONSTANTS = ("ARCH", "WIN", "TIE", "LOSS", "INK", "INK2", "FIELD", "WHERE", "FAMILIES",
             "TOOL_COLORS", "GRADE", "GRADE_LABEL", "UNSCORED", "XMIN_C", "ROLE", "SWEEP_CPU",
             "OTHER")  # fmt: skip
HELPERS = ("_bold", "_short", "_arch_mark", "_dist", "_spread_labels", "_sig")
FIGS = (  # (function, call, default knobs that reproduce `work -paper -font_scale 1.6`)
    ("fig_variety", 'fig_variety(acq, cnt, OUT, "fig1_variety")', {}),
    ("fig_agreement", 'fig_agreement(par, jud, OUT, "fig2_agreement")', {}),
    ("fig_accuracy", 'fig_accuracy(acc, OUT, "fig2s_accuracy")', {}),
    ("fig_speed", 'fig_speed(sp, OUT, "fig3_speed")', {}),
    ("fig_startup", 'fig_startup(sp, run_size, OUT, "fig3s_startup")', {}),
    ("fig_oracle", 'fig_oracle(orc, panels, OUT, "fig4_oracle", ncol=3)', {}),
    ("fig_per_tool", 'fig_per_tool(sp, OUT, "fig5_per_tool")', {}),
    ("fig_threads", 'fig_threads(tab, OUT, "fig6_threads")', {}),
)


def knobbed(src: str) -> str:
    """Route every literal size in a drawing function through the knobs."""
    src = src.replace("s=14 + 3.5 * np.sqrt(g.units)", "s=_area(14 + 3.5 * np.sqrt(g.units))")
    src = re.sub(r"\b(fontsize|title_fontsize|labelsize)=([0-9.]+)", r"\1=_fs(\2)", src)
    src = re.sub(r"\bs=([0-9.]+)", r"s=_area(\1)", src)
    src = re.sub(r"\bms=([0-9.]+)", r"ms=_ms(\1)", src)
    src = src.replace("figsize=(", "figsize=_size(")
    src = re.sub(r'"(wspace|hspace)": ([0-9.]+)', r'"\1": K.\1 * \2', src)
    src = re.sub(r"\b(wspace|hspace)=([0-9.]+)", r"\1=K.\1 * \2", src)
    src = re.sub(r"(R\._wrap\(.*?), (\d+)\)", r"\1, _wrapn(\2))", src)
    src = src.replace("pt=10.0", "pt=_area(10.0)")
    return src.replace("R._save(", "save(")


def constants_src() -> str:
    text = Path(inspect.getsourcefile(paper)).read_text()
    out = []
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(
            n.id in CONSTANTS for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)
        ):
            out.append(ast.get_source_segment(text, node))
    return "\n".join(out)


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c |= {"execution_count": None, "outputs": []}
    return c


SETUP = '''
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from fastfuncstuff.benchmark import report as R  # _grid, _wrap: one-line helpers

FIGDATA = Path("FIGDATA_DIR")  # `work -paper DIR` writes DIR/figdata
OUT = Path("OUT_DIR")
OUT.mkdir(parents=True, exist_ok=True)
%matplotlib inline


@dataclass
class Knobs:
    font: float = 1.6    # every font size (and seaborn's defaults) times this
    marker: float = 1.0  # marker diameter times this (scatter areas by its square)
    width: float = 1.39  # canvas width times this
    height: float = 1.39 # canvas height times this
    wspace: float = 1.0  # gaps between panels, times this
    hspace: float = 1.0
    wrap: float = 1.0    # characters per line of wrapped labels, times this


K = Knobs()  # each figure cell sets its own; replace(BASE, font=2) changes one knob


def _fs(x): return x * K.font
def _area(x): return x * K.marker**2
def _ms(x): return x * K.marker
def _size(w, h): return (w * K.width, h * K.height)
def _wrapn(n): return max(4, int(round(n * K.wrap)))


def style(k):
    """Set the knobs for the next figure and seaborn's base fonts to match."""
    global K
    K = k
    sns.set_theme(context="paper", style="ticks", font_scale=k.font)
    matplotlib.rcParams.update({
        "svg.fonttype": "none", "pdf.fonttype": 42,  # text stays text, for editing
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 100,
    })


def save(fig, out, stem, data=None):
    fig.savefig(Path(out) / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(Path(out) / f"{stem}.pdf", bbox_inches="tight")
    plt.show()
    return stem
'''

LOAD = """
def _csv(name):
    return pd.read_csv(FIGDATA / f"{name}.csv")


acq = _csv("acq")
cnt = _csv("units_per_check")
par, jud = _csv("parity"), _csv("judged")
acc = _csv("accuracy")
sp = _csv("speed")
run_size = _csv("run_sizes").set_index(["check", "unit_id"])["size"]
orc, panels = _csv("oracle"), _csv("oracle_panels")
tab = _csv("threads")
thresholds = _csv("thresholds")  # every pass line, for the text
thresholds
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-out", default="notebooks/bench_paper_figures.ipynb")
    p.add_argument("-figdata", default="/mnt/atlas01/data/.fastfuncstuff/bench/paper/figdata")
    p.add_argument("-figs", default="/mnt/atlas01/data/.fastfuncstuff/bench/paper/notebook_figs")
    a = p.parse_args()
    cells = [
        cell(
            "markdown",
            """# Benchmark paper figures

Reads the CSVs that `python -m fastfuncstuff.benchmark.work -root ROOT -paper DIR` writes to
`DIR/figdata`, and redraws each figure with knobs. Run top to bottom once; then edit a figure's
`style(...)` knobs, or its code, and rerun just that cell. Figures go to `OUT` as SVG (text stays
text) and PDF.

Generated by `scripts/make_paper_notebook.py` from `fastfuncstuff/benchmark/paper.py`:
rerunning the script overwrites this notebook, so save fiddled copies under another name.
`thresholds` (loaded below) lists every pass line, for the text.""",
        ),
        cell("code", SETUP.replace("FIGDATA_DIR", a.figdata).replace("OUT_DIR", a.figs)),
        cell("markdown", "## Colours, names and shared helpers"),
        cell(
            "code",
            constants_src()
            + "\n\n\n"
            + "\n\n".join(knobbed(inspect.getsource(getattr(paper, h))) for h in HELPERS),
        ),
        cell("markdown", "## Data"),
        cell("code", LOAD),
    ]
    for name, call, kn in FIGS:
        fn = getattr(paper, name)
        doc = (inspect.getdoc(fn) or "").split("\n\n")[0]
        args = ", ".join(f"{k}={v}" for k, v in kn.items())
        cells.append(cell("markdown", f"## {call.split('"')[1]}\n\n{doc}"))
        cells.append(
            cell("code", f"style(Knobs({args}))\n\n\n{knobbed(inspect.getsource(fn))}\n\n{call}")
        )
    for i, c in enumerate(cells):
        c["id"] = f"cell{i:02d}"
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                     "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}  # fmt: skip
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(a.out)


if __name__ == "__main__":
    main()
