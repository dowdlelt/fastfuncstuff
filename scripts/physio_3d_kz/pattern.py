"""Timing from the kz cells x 3D pattern from image-space field maps -> per-voxel z-shift prediction."""
import numpy as np, nibabel as nib, torch, json
from scipy import signal
D = "/mnt/belegost/Data/dicom_data/OHBMPILOT/20260609_OHBMPilot04_ses-01"
runs = json.load(open("runs.json")); r = runs[6]
tes = np.array(r["tes"]) / 1e3; TR = 3.5; dev = torch.device("cuda")
# --- global field trace a(v, cell) from the cell maps (TE slope of the column-summed product)
P = np.load("run1_cells.npy", mmap_mode="r"); nt, ne, ncell, nx, ny = P.shape
c = np.array([np.asarray(P[v]).sum((2, 3)) for v in range(nt)])        # (nt, ne, ncell)
ph = np.unwrap(np.angle(c), axis=0); ph -= ph.mean(0)
X = np.stack([np.ones(ne), tes], 1); a = np.tensordot(np.linalg.pinv(X)[1], ph.transpose(1, 0, 2), axes=(0, 0)) / (2 * np.pi)  # (nt, ncell) Hz
order = np.arange(ncell)[::-1]                                           # acquisition order (descending index)
trace = a[:, order]                                                      # (nt, cell in time order)
tc = np.arange(ncell) / ncell * TR
A = np.stack([np.ones(ncell), tc - tc.mean()], 1); pA = np.linalg.pinv(A)
level = trace[:, ncell // 2]                 # field near kz-centre time (what the image phase sees)
dA = (trace @ pA[1]) * TR                    # change across the sweep
flat = trace.ravel(); quad = np.imag(signal.hilbert(flat - flat.mean())).reshape(nt, ncell)
level_q = quad[:, ncell // 2]; dA_q = (quad @ pA[1]) * TR
# --- image-space field maps per volume: TE slope of angle(z_v conj(z_mean)), lightly smoothed
def phase_rad(path):
    im = nib.load(path); u = np.asarray(im.dataobj.get_unscaled()); s, b = float(im.dataobj.slope), float(im.dataobj.inter)
    return u, s * np.pi / 4096, b * np.pi / 4096
mags = [np.asarray(nib.load(m).dataobj.get_unscaled()) for m in r["mags"]]
phs = [phase_rad(p) for p in r["phases"]]
nz = mags[0].shape[2]
sig = 1.5; rr = 4; k1 = torch.exp(-0.5 * (torch.arange(-rr, rr + 1, device=dev) / sig) ** 2); k1 /= k1.sum()
def sm3(x):
    x = x[None, None]
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]; shape[2 + dim] = -1
        pad = [0, 0, 0, 0, 0, 0]; pad[2 * (2 - dim)] = rr; pad[2 * (2 - dim) + 1] = rr
        x = torch.nn.functional.conv3d(torch.nn.functional.pad(x, pad, mode="replicate"), k1.view(shape))
    return x[0, 0]
def zvol(e, v):
    m = torch.from_numpy(mags[e][..., v].astype(np.float32)).to(dev)
    u, s, o = phs[e]; p = torch.from_numpy(u[..., v].astype(np.float32)).to(dev) * s + o
    return torch.polar(m, p)
zmean = []
for e in range(ne):
    acc = torch.zeros((nx, ny, nz), dtype=torch.complex64, device=dev)
    for v in range(nt): acc += zvol(e, v)
    zmean.append(acc / nt)
T = torch.tensor(tes, device=dev, dtype=torch.float32); w = torch.ones(ne, device=dev)
pinvT = torch.tensor(np.linalg.pinv(X)[1], device=dev, dtype=torch.float32)
mask = nib.load(f"{D}/automask_E02Da_run1_e1.nii.gz").get_fdata() > 0
mt = torch.from_numpy(mask).to(dev)
# regress field maps on [level, level_q] voxelwise, accumulating normal equations
G = np.stack([level - level.mean(), level_q - level_q.mean()], 1)        # (nt, 2)
Gi = np.linalg.inv(G.T @ G); Gt = torch.tensor(G, device=dev, dtype=torch.float32)
acc = torch.zeros((2, nx, ny, nz), device=dev)
fm_sd = torch.zeros((nx, ny, nz), device=dev)
for v in range(nt):
    phv = torch.stack([torch.angle(torch.complex(sm3((zvol(e, v) * zmean[e].conj()).real), sm3((zvol(e, v) * zmean[e].conj()).imag))) for e in range(ne)])
    b = torch.tensordot(pinvT, phv, dims=([0], [0])) / (2 * np.pi)       # Hz
    acc += Gt[v][:, None, None, None] * b[None]
    fm_sd += b ** 2
Smap = torch.tensordot(torch.tensor(Gi, device=dev, dtype=torch.float32), acc, dims=([1], [0])).cpu().numpy()  # (2, x, y, z)
print("pattern S1 (per Hz of global trace) median |S| in brain:", float(np.median(np.abs(Smap[0][mask]))), " S2:", float(np.median(np.abs(Smap[1][mask]))))
np.save("pattern_S.npy", Smap.astype(np.float32))
# --- predict and compare with locomoco per voxel
col = np.load("predict_run1.npz")["col"]
m3 = mask & col[:, :, None]
idx = np.argwhere(m3); sub = idx[np.random.default_rng(0).choice(len(idx), 60000, replace=False)]
flows = [nib.load(f"{D}/linecho_nordic_flow_e{e}_flow.nii.gz") for e in (1, 2, 3)]
F = np.zeros((nt, len(sub)), np.float32)
for v in range(nt):
    acc2 = 0
    for e, im in enumerate(flows):
        acc2 = acc2 + np.asarray(im.dataobj[..., v])[sub[:, 0], sub[:, 1], sub[:, 2]] / tes[e]
    F[v] = acc2 / 3
S1 = Smap[0][sub[:, 0], sub[:, 1], sub[:, 2]]; S2 = Smap[1][sub[:, 0], sub[:, 1], sub[:, 2]]
P1 = dA[:, None] * S1[None]; P2 = dA_q[:, None] * S2[None]; Pg = np.repeat(dA[:, None], len(sub), 1)
def center(x): return x - x.mean(0)
F, P1, P2, Pg = map(center, (F, P1, P2, Pg))
def loc(x): return x - x.mean(1, keepdims=True)
out = {}
for tag, f in (("levels", lambda x: x), ("TR-by-TR", lambda x: np.diff(x, axis=0))):
    for scope, g_ in (("all", lambda x: x), ("local", loc)):
        y = g_(f(F))
        def ev(cols):
            M = np.stack([g_(f(cc)).ravel() for cc in cols], 1)
            k = np.linalg.lstsq(M, y.ravel(), rcond=None)[0]
            return round(float(100 * (1 - ((y.ravel() - M @ k) ** 2).sum() / (y.ravel() ** 2).sum())), 1), [round(float(x), 2) for x in k]
        out[f"{tag} {scope}"] = dict(global_trace_only=ev([Pg]), pattern_rank1=ev([P1]), pattern_rank2=ev([P1, P2]))
print(json.dumps(out, indent=1))
