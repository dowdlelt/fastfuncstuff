"""How much variance do the 3D physio regressors explain, beyond drift + motion (+ task)?

Per run: moco'd middle echo; base = Legendre drift + 6 motion + their derivatives (+ task
blocks convolved with a canonical HRF, E02Da runs). Groups from ffs_physio's nuisance.1D:
cardiac (4), respiration (4), RVT (5), all physio (13). Per voxel: partial R^2 of each group
given everything else, F-test p. Null: the same columns from ANOTHER run (length matched):
same structure and spectrum, wrong timing. Saves maps + summary json.
"""

import json
import sys

import nibabel as nib
import numpy as np
import torch
from scipy import stats

from fastfuncstuff.glm.core import construct_polynomial_matrix

S = "/tmp/claude-1000/-home-logan-Dropbox-Resources-code-fastfuncstuff/b8cc6fdc-46d2-4c19-a7ae-bf2b2093a20b/scratchpad/p3d"
EVENTS = {
    6: "/mnt/belegost/Data/dicom_data/OHBMPILOT/20260609_OHBMPilot04_ses-01/sub-OHBMPilot04_ses-01_task-dynafloc_acq-wb1p25me_run-01_events.tsv",
    7: "/mnt/belegost/Data/dicom_data/OHBMPILOT/20260609_OHBMPilot04_ses-01/sub-OHBMPilot04_ses-01_task-dynafloc_acq-wb1p25me_run-02_events.tsv",
}
NULL_OF = {0: 4, 1: 6, 2: 5, 3: 7, 4: 0, 5: 2, 6: 3, 7: 1}  # a run from another session
dev = torch.device("cuda")


def read_nuis(i):
    path = f"{S}/cli/r{i}.nuisance.1D"
    labels = None
    with open(path) as fh:
        for line in fh:
            if "ColumnLabels" in line:
                labels = [x.strip() for x in line.split('"')[1].split(";")]
    return np.loadtxt(path, comments="#"), labels


def hrf(t):
    """SPM-style double gamma (peak ~5 s, undershoot ~15 s)."""
    return stats.gamma.pdf(t, 6) - stats.gamma.pdf(t, 16) / 6


def task_regs(path, nt, tr, t0):
    import csv

    rows = list(csv.DictReader(open(path), delimiter="\t"))
    dt = 0.1
    grid = np.arange(0, nt * tr + 32, dt)
    h = hrf(np.arange(0, 32, dt))
    cols = []
    for cond in sorted({r["trial_type"] for r in rows}):
        box = np.zeros_like(grid)
        for r in rows:
            if r["trial_type"] == cond:
                on, du = float(r["onset"]), float(r["duration"])
                box[(grid >= on) & (grid < on + du)] = 1
        conv = np.convolve(box, h)[: grid.size] * dt
        cols.append(np.interp(np.arange(nt) * tr + t0, grid, conv))
    return np.stack(cols, 1)


def qr_q(X):
    q, _ = np.linalg.qr(X - 0 * X.mean(0))
    return torch.from_numpy(q).to(dev)


def main(i, j=None):
    j = NULL_OF[i] if j is None else j
    s = json.load(open(f"{S}/cli/r{i}.json"))
    tr, nt = s["tr"], s["n_volumes"]
    t0 = s["partition"]["kspace_centre_offset_s"]
    img = nib.load(f"{S}/var/mc_r{i}.nii")
    Y = np.asarray(img.dataobj, dtype=np.float32)[..., :nt]
    mean = Y.mean(-1)
    mask = mean > 0.25 * np.percentile(mean[mean > 0], 98)
    Yv = torch.from_numpy(Y[mask]).to(dev, torch.float64)  # (V, nt)
    del Y
    mot = np.loadtxt(f"{S}/var/mc_r{i}.1D", comments="#")[:nt]
    mot = mot - mot.mean(0)
    dmot = np.vstack([np.zeros((1, mot.shape[1])), np.diff(mot, axis=0)])
    deg = 1 + int(nt * tr / 150)
    drift = construct_polynomial_matrix(nt, deg, device=torch.device("cpu"), dtype=torch.float64).numpy()
    base = [drift, mot, dmot]
    if i in EVENTS:
        base.append(task_regs(EVENTS[i], nt, tr, t0))
    B = np.hstack(base)
    P, labels = read_nuis(i)
    Pn, _ = read_nuis(j)
    Pn = np.resize(Pn.T, (Pn.shape[1], nt)).T if Pn.shape[0] < nt else Pn[:nt]  # length-matched null
    groups = {
        "cardiac": [k for k, l in enumerate(labels) if l.startswith("card")],
        "respiration": [k for k, l in enumerate(labels) if l.startswith("resp")],
        "rvt": [k for k, l in enumerate(labels) if l.startswith("rvt")],
    }
    groups["all_physio"] = sorted(sum(groups.values(), []))
    ss = (Yv**2).sum(1)
    out = {"run": s.get("partition") and f"r{i}", "tr": tr, "nt": nt, "n_vox": int(mask.sum()),
           "null_from": f"r{j}", "task": i in EVENTS}
    maps = {}
    for tag, PP in (("real", P), ("null", Pn)):
        PP = PP - PP.mean(0)
        full = np.hstack([B, PP])
        q_full = qr_q(full)
        rss_full = ss - ((q_full.T @ Yv.T) ** 2).sum(0)
        dof = nt - full.shape[1]
        rss_base = ss - ((qr_q(B).T @ Yv.T) ** 2).sum(0)
        res = {}
        for g, cols in groups.items():
            keep = [k for k in range(PP.shape[1]) if k not in cols]
            red = np.hstack([B, PP[:, keep]])
            rss_red = ss - ((qr_q(red).T @ Yv.T) ** 2).sum(0)
            pr2 = ((rss_red - rss_full) / rss_red).clamp_min(0)
            F = ((rss_red - rss_full) / len(cols)) / (rss_full / dof)
            p = stats.f.sf(F.cpu().numpy(), len(cols), dof)
            pr2n = pr2.cpu().numpy()
            res[g] = dict(frac_p001=float(np.mean(p < 1e-3)), median_partial_r2=float(np.median(pr2n)),
                          p90_partial_r2=float(np.percentile(pr2n, 90)),
                          expected_frac_p001=1e-3)
            if tag == "real":
                maps[g] = pr2n
        # tSNR gain from adding all physio: residual SD base vs base+physio
        gain = torch.sqrt(rss_base / (nt - B.shape[1])) / torch.sqrt(rss_full / dof)
        res["tsnr_gain_median_pct"] = float(100 * (gain.median().item() - 1))
        res["tsnr_gain_p90_pct"] = float(100 * (torch.quantile(gain.float(), 0.9).item() - 1))
        out[tag] = res
    for g, m in maps.items():
        vol = np.zeros(mask.shape, np.float32)
        vol[mask] = m
        nib.save(nib.Nifti1Image(vol, img.affine), f"{S}/var/r{i}_pr2_{g}.nii.gz")
    nib.save(nib.Nifti1Image(mean.astype(np.float32), img.affine), f"{S}/var/r{i}_mean.nii.gz")
    json.dump(out, open(f"{S}/var/r{i}_variance.json", "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {g: (round(x["frac_p001"], 3) if isinstance(x, dict) else round(x, 1)) for g, x in v.items()}) for k, v in out.items()}))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(int(a))
