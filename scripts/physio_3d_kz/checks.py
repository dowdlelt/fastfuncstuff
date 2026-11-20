import numpy as np, nibabel as nib
D = "/mnt/belegost/Data/dicom_data/OHBMPILOT/20260609_OHBMPilot04_ses-01"
z = np.load("predict_run1.npz"); dB, F, col = z["dB"], z["F"], z["col"]
tes = np.array([7.61, 21.71, 35.81]) / 1e3
nt = F.shape[0]
mask = nib.load(f"{D}/automask_E02Da_run1_e1.nii.gz").get_fdata() > 0
m3 = mask & col[:, :, None]
# (1) ceiling: share of locomoco's shared-field variance (temporal mean removed per voxel) captured by column means
flows = [nib.load(f"{D}/linecho_nordic_flow_e{e}_flow.nii.gz") for e in (1, 2, 3)]
idx = np.argwhere(m3); sub = idx[np.random.default_rng(0).choice(len(idx), 40000, replace=False)]
vox = np.zeros((nt, len(sub)), np.float32)
for v in range(nt):
    acc = 0
    for e, im in enumerate(flows):
        acc = acc + np.asarray(im.dataobj[..., v])[sub[:, 0], sub[:, 1], sub[:, 2]] / tes[e]
    vox[:, v * 0 + np.arange(len(sub))] = acc / 3 if False else vox[:, np.arange(len(sub))]
    vox[v] = acc / 3
vox -= vox.mean(0)
colmean = F[:, sub[:, 0], sub[:, 1]] - F[:, sub[:, 0], sub[:, 1]].mean(0)
print("ceiling: column mean captures %.1f %% of voxel flow variance" % (100 * (1 - ((vox - colmean) ** 2).sum() / (vox ** 2).sum())))
# also with the global (per-volume brain mean) removed from both
g = vox.mean(1, keepdims=True)
vl, cl = vox - g, colmean - colmean.mean(1, keepdims=True)
print("ceiling, global removed: %.1f %%" % (100 * (1 - ((vl - cl) ** 2).sum() / (vl ** 2).sum())))
# (2) TR-by-TR: volume-to-volume differences
def prep(x):
    x = x - x.mean(0); gg = np.array([x[v][col].mean() for v in range(nt)]); return x - gg[:, None, None], gg
Fl, Fg = prep(F); Dl, Dg = prep(dB)
dF, dD = np.diff(Fl, axis=0)[:, col], np.diff(Dl, axis=0)[:, col]
r = ((dF - dF.mean(0)) * (dD - dD.mean(0))).sum(0) / np.sqrt(((dF - dF.mean(0)) ** 2).sum(0) * ((dD - dD.mean(0)) ** 2).sum(0))
print("TR-by-TR (differences): global r %.3f | local per-column r median %.3f, |r|>0.3 in %.0f %%" % (
    np.corrcoef(np.diff(Fg), np.diff(Dg))[0, 1], np.median(r), 100 * np.mean(np.abs(r) > 0.3)))
# share of locomoco local flow variance explained by the phase prediction (best scale), levels and differences
for name, a, p in (("levels", Fl[:, col], Dl[:, col]), ("differences", dF, dD)):
    k = (a * p).sum() / (p * p).sum()
    print(f"{name}: phase prediction explains {100 * (1 - ((a - k * p) ** 2).sum() / (a ** 2).sum()):.1f} % of locomoco local (global-removed, column-mean) flow variance")
for name, a, p in (("global levels", Fg, Dg), ("global differences", np.diff(Fg), np.diff(Dg))):
    k = (a * p).sum() / (p * p).sum()
    print(f"{name}: explains {100 * (1 - ((a - k * p) ** 2).sum() / (a ** 2).sum()):.1f} %, scale {k:.2f}")
