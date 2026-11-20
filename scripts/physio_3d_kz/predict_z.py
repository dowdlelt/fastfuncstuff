import numpy as np, nibabel as nib, json
D = "/mnt/belegost/Data/dicom_data/OHBMPILOT/20260609_OHBMPilot04_ses-01"
AL = np.load("run1_z_alpha.npy", mmap_mode="r"); DL = np.load("run1_z_delta.npy", mmap_mode="r")
tes = np.array([7.61, 21.71, 35.81]) / 1e3; TR = 3.5
nt, ne, ncell, nx, ny = AL.shape; N = 114
col = np.load("predict_run1.npz")["col"]
X = np.stack([np.ones(ne), tes], 1); pinv = np.linalg.pinv(X)  # (2, ne)
tc = (ncell - 1 - np.arange(ncell)) / ncell * TR
A = np.stack([np.ones(ncell), tc - tc.mean()], 1); pA = np.linalg.pinv(A)
dB0 = np.zeros((nt, nx, ny), np.float32); dG = np.zeros((nt, nx, ny), np.float32)
te_check = []
for v in range(nt):
    al = np.array(AL[v]); de = np.array(DL[v])                  # (ne, ncell, nx, ny)
    ph = np.angle(al)
    b0 = np.tensordot(pinv[1], ph, axes=(0, 0)) / (2 * np.pi)   # Hz (mid-slab field)
    gs = np.tensordot(pinv[1], de, axes=(0, 0)) / N             # Hz per voxel along z
    dB0[v] = (np.tensordot(pA[1], b0, axes=(0, 0)) * TR)
    dG[v] = (np.tensordot(pA[1], gs, axes=(0, 0)) * TR)
    if v % 25 == 0:
        dd = de[:, :, col]  # (ne, ncell, ncol)
        te_check.append([np.corrcoef(dd[i].ravel(), dd[2].ravel())[0, 1] for i in range(ne)] + [float(np.median(np.abs(dd[i]))) for i in range(ne)])
tc_ = np.array(te_check).mean(0)
print("delta: corr with echo3 (e1,e2,e3):", np.round(tc_[:3], 3), " median |delta| per echo (kz idx):", np.round(tc_[3:], 4), " TE ratio:", np.round(tes / tes[-1], 2))
mask = nib.load(f"{D}/automask_E02Da_run1_e1.nii.gz").get_fdata() > 0
m3 = mask & col[:, :, None]
idx = np.argwhere(m3); sub = idx[np.random.default_rng(0).choice(len(idx), 60000, replace=False)]
flows = [nib.load(f"{D}/linecho_nordic_flow_e{e}_flow.nii.gz") for e in (1, 2, 3)]
F = np.zeros((nt, len(sub)), np.float32)
for v in range(nt):
    acc = 0
    for e, im in enumerate(flows):
        acc = acc + np.asarray(im.dataobj[..., v])[sub[:, 0], sub[:, 1], sub[:, 2]] / tes[e]
    F[v] = acc / 3
zc = (sub[:, 2] - N / 2).astype(np.float32)
P0 = dB0[:, sub[:, 0], sub[:, 1]]; PZ = dG[:, sub[:, 0], sub[:, 1]] * zc[None]
def center(x): return x - x.mean(0)
F, P0, PZ = center(F), center(P0), center(PZ)
def loc(x): return x - x.mean(1, keepdims=True)  # remove per-volume brain mean (global)
out = {}
for tag, f in (("levels", lambda x: x), ("TR-by-TR", lambda x: np.diff(x, axis=0))):
    y, a0, az = f(F), f(P0), f(PZ)
    for scope, g_ in (("all", lambda x: x), ("local", loc)):
        yy, aa0, aaz = g_(y), g_(a0), g_(az)
        def ev(cols):
            M = np.stack([c.ravel() for c in cols], 1)
            k = np.linalg.lstsq(M, yy.ravel(), rcond=None)[0]
            return 100 * (1 - ((yy.ravel() - M @ k) ** 2).sum() / (yy.ravel() ** 2).sum()), k
        e0, k0 = ev([aa0]); ez, kz = ev([aa0, aaz])
        out[f"{tag} {scope}"] = dict(xy_only_pct=round(float(e0), 1), with_z_pct=round(float(ez), 1), scales_xy_z=[round(float(x), 2) for x in kz])
print(json.dumps(out, indent=1))
# what share of locomoco's local voxel variance lies along z (within column) and does the z term explain it?
np.savez("predict_z_run1.npz", dB0=dB0, dG=dG)
