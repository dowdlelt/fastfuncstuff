"""Score ffs's MELODIC count against MELODIC dumps.

    python scripts/melodic_reverse/score.py DUMP_ROOT [-out scores.csv]

Per dump: MELODIC's order, the sample size N its BIC column implies (and the residual,
~1e-9 when the spectrum rules hold), and ffs's ``select_model_order_pica`` order given
that N and the dumped pcaD. With MELODIC's own N this isolates the count formula from
ffs's smoothness estimate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from dumps import find_dumps, load, recover_n  # noqa: E402

from fastfuncstuff.decomposition.model_order import select_model_order_pica  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root")
    ap.add_argument("-out", default=None)
    a = ap.parse_args()
    rows = []
    for d in find_dumps(a.root):
        dump = load(d)
        if dump is None:
            continue
        n, err = recover_n(dump)
        k = (
            select_model_order_pica(dump.pcad, int(round(n)), dump.n_time).k
            if np.isfinite(n)
            else None
        )
        rows.append(dict(dump=str(d), T=dump.n_time, R=dump.R, N=n, bic_resid=err,
                         k_melodic=dump.k_melodic, k_ffs=k))  # fmt: skip
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    ok = df[df.bic_resid < 1e-6]
    r = ok.k_ffs / ok.k_melodic
    print(f"\n{len(df)} dumps, {len(ok)} with an exact BIC fit: ffs order within 5% on "
          f"{(abs(r - 1) <= 0.05).mean():.0%}, within 10% on {(abs(r - 1) <= 0.1).mean():.0%}")  # fmt: skip
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
