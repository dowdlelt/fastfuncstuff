# MELODIC reverse engineering (clean room)

How `ffs_ica -recipe melodic` was matched to FSL MELODIC 3.15 from its outputs alone. These
scripts run MELODIC and read what it writes; no FSL source was consulted
(`../fmri_wiki/notes/FSL clean-room policy.md`). Findings and the full story:
`../fmri_wiki/concepts/MELODIC recipe from outputs.md`.

| script | what it does |
|---|---|
| `syn.py` | tiny synthetic run -> MELODIC `-v --debug` dumps in ~1 s. The fast probe loop. |
| `harvest.py` | dumps for many bench units: prep as the melodic check does, kill MELODIC once `tmpPPCA` is written |
| `dumps.py` | load dumps; the spectrum MELODIC's criteria see; recover its sample size N from the BIC column |
| `score.py` | ffs's `select_model_order_pica` order vs MELODIC's, given MELODIC's N |
| `fit_laplace.py` | re-derive the Laplace-evidence weights by a shared fit across dumps, with a held-out split |

## What the dumps established

- Divisor (voxel variance normalisation): exact to 1e-7 (`varnorm.noise_std_map`, keep_z).
- Search limit R = rows of `tmpPPCA` = components before 98% cumulative share of pcaD;
  T/2 - 1 when that is under two. Exact on 81 runs.
- The criteria see the adjusted spectrum `sort(pcaD / MP quantile(N))` **before** the
  [0, 1] rescale that gives AdjEV, cut to R, with dimension d = R. When N <= p MELODIC does
  not adjust at all. The BIC column is Minka's BIC on that spectrum to 1e-9 and gives N.
- The Laplace column is fitted, not exact (~1e-3): N*L + pair term (+1) + Stiefel term +
  1.363*m. Order within 10% of MELODIC on all 80 scored runs given MELODIC's N.

## Quick start

```bash
export PYTHONPATH=$PWD
python scripts/melodic_reverse/syn.py /tmp/syn s40 -T 40 -signals 3,2,1.5,1,0.7
python scripts/melodic_reverse/score.py /tmp/syn
python scripts/melodic_reverse/harvest.py /tmp/dumps 2 4     # bench units, slow-ish
python scripts/melodic_reverse/fit_laplace.py /tmp/dumps
```

Open: ds003357 at T = 1900 (no spectrum fits its BIC column; the column saturates), and how
close ffs's own N (resel-based) is to MELODIC's.
