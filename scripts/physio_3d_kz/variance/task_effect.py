"""Does adding the 3D physio regressors improve the task results? E02Da run1 + run2 (aligned).

Per run, OLS with base = drift + motion + motion derivatives + 5 task blocks, with and without
the 13 physio columns. Contrasts: each intact category vs the mean of the other three; intact
vs scrambled; overall task F. Reports voxel counts, run1-vs-run2 t-map agreement, and beta
shrinkage (would mean physio is taking task-locked breathing).
"""

import json
import sys

import nibabel as nib
import numpy as np
import torch
from scipy import stats

sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
from variance import EVENTS, S, read_nuis, task_regs  # noqa: E402

from fastfuncstuff.glm.core import construct_polynomial_matrix  # noqa: E402

dev = torch.device("cuda")
RUNS = {6: f"{S}/var/mc_r6.nii", 7: f"{S}/var/mc_r7to6.nii"}
MOT = {6: f"{S}/var/mc_r6.1D", 7: f"{S}/var/mc_r7to6.1D"}
CONDS = ["bodies", "faces", "objects", "scenes", "scram"]


def contrasts():
    c = {}
    intact = [0, 1, 2, 3]
    for k in intact:
        v = np.zeros(5)
        v[k] = 1
        for o in intact:
            if o != k:
                v[o] = -1 / 3
        c[f"{CONDS[k]}>others"] = v
    v = np.zeros(5)
    v[intact] = 0.25
    v[4] = -1
    c["intact>scram"] = v
    return c


def fit(i, mask, with_physio):
    s = json.load(open(f"{S}/cli/r{i}.json"))
    tr, nt = s["tr"], s["n_volumes"]
    t0 = s["partition"]["kspace_centre_offset_s"]
    Y = np.asarray(nib.load(RUNS[i]).dataobj, dtype=np.float32)[..., :nt][mask]
    Yv = torch.from_numpy(Y).to(dev, torch.float64)
    mot = np.loadtxt(MOT[i], comments="#")[:nt]
    mot -= mot.mean(0)
    dmot = np.vstack([np.zeros((1, 6)), np.diff(mot, axis=0)])
    drift = construct_polynomial_matrix(nt, 1 + int(nt * tr / 150), device=torch.device("cpu"),
                                        dtype=torch.float64).numpy()  # fmt: skip
    T = task_regs(EVENTS[i], nt, tr, t0)
    parts = [T, drift, mot, dmot]
    if with_physio:
        P, _ = read_nuis(i)
        parts.append(P - P.mean(0))
    X = np.hstack(parts)
    Xt = torch.from_numpy(X).to(dev)
    XtX_inv = torch.linalg.inv(Xt.T @ Xt)
    B = XtX_inv @ Xt.T @ Yv.T  # (p, V)
    R = Yv.T - Xt @ B
    dof = nt - X.shape[1]
    s2 = (R**2).sum(0) / dof
    out = {"beta": B[:5].cpu().numpy(), "dof": dof}
    for name, v in contrasts().items():
        cv = torch.zeros(X.shape[1], dtype=torch.float64, device=dev)
        cv[:5] = torch.from_numpy(v)
        var = cv @ XtX_inv @ cv
        out[name] = ((cv @ B) / torch.sqrt(s2 * var)).cpu().numpy()
    # overall task F (5 columns vs 0)
    C = torch.zeros((5, X.shape[1]), dtype=torch.float64, device=dev)
    C[:, :5] = torch.eye(5, dtype=torch.float64, device=dev)
    CB = C @ B
    M = torch.linalg.inv(C @ XtX_inv @ C.T)
    F = (CB * (M @ CB)).sum(0) / 5 / s2
    out["task_F_p"] = stats.f.sf(F.cpu().numpy(), 5, dof)
    return out


def main():
    m6 = nib.load(f"{S}/var/r6_mean.nii.gz").get_fdata()
    m7 = np.asarray(nib.load(RUNS[7]).dataobj, dtype=np.float32).mean(-1)
    mask = (m6 > 0.25 * np.percentile(m6[m6 > 0], 98)) & (m7 > 0.25 * np.percentile(m7[m7 > 0], 98))
    res = {k: {i: fit(i, mask, k == "physio") for i in (6, 7)} for k in ("base", "physio")}
    summary = {"n_vox": int(mask.sum())}
    for name in contrasts():
        row = {}
        for k in ("base", "physio"):
            a, b = res[k][6][name], res[k][7][name]
            top = lambda x: x >= np.percentile(x, 98)  # noqa: E731
            dice = 2 * (top(a) & top(b)).sum() / (top(a).sum() + top(b).sum())
            row[k] = dict(n_t4_run1=int((np.abs(a) > 4).sum()), n_t4_run2=int((np.abs(b) > 4).sum()),
                          run_r=float(np.corrcoef(a, b)[0, 1]), dice_top2pct=float(dice))  # fmt: skip
        summary[name] = row
    for k in ("base", "physio"):
        summary[f"task_F_p001_{k}"] = [float(np.mean(res[k][i]["task_F_p"] < 1e-3)) for i in (6, 7)]
    # beta shrinkage in task-active voxels (base F p < 1e-3 in that run)
    shrink = []
    for i in (6, 7):
        act = res["base"][i]["task_F_p"] < 1e-3
        bb, bp = res["base"][i]["beta"][:, act], res["physio"][i]["beta"][:, act]
        shrink.append(float(np.median(np.linalg.norm(bp, axis=0) / np.linalg.norm(bb, axis=0))))
    summary["beta_norm_ratio_physio_over_base_active"] = shrink
    json.dump(summary, open(f"{S}/var/task_effect.json", "w"), indent=1)
    for k in ("base", "physio"):
        for name in ("faces>others", "intact>scram"):
            for i in (6, 7):
                vol = np.zeros(mask.shape, np.float32)
                vol[mask] = res[k][i][name]
                nib.save(nib.Nifti1Image(vol, nib.load(f"{S}/var/r6_mean.nii.gz").affine),
                         f"{S}/var/r{i}_t_{name.replace('>', '_gt_')}_{k}.nii.gz")  # fmt: skip
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
