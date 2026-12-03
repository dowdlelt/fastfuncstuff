"""Hybrid-space (x, y image; kz k-space) phase of each partition line vs the run mean.
Usage: kz_probe2.py runs.json INDEX OUT.npz   (phase from the header-scaled values)"""
import sys, json
import numpy as np, nibabel as nib, torch

runs = json.load(open(sys.argv[1])); r = runs[int(sys.argv[2])]; out = sys.argv[3]
dev = torch.device("cuda")

def phase_rad(path):
    im = nib.load(path)
    u = np.asarray(im.dataobj.get_unscaled())
    s, b = float(im.dataobj.slope or 1), float(im.dataobj.inter or 0)
    lo, hi = u.min() * s + b, u.max() * s + b
    if lo >= -4097 and hi <= 4097:  # Siemens +-4096
        return u, s * np.pi / 4096, b * np.pi / 4096
    return u, s * 2 * np.pi / (hi - lo), (b - lo) * 2 * np.pi / (hi - lo) - np.pi

mags = [np.asarray(nib.load(m).dataobj.get_unscaled()) for m in r["mags"]]
phs = [phase_rad(p) for p in r["phases"]]
ne = len(mags); nx, ny, nz, nt = mags[0].shape
CH = max(1, int(4e8 // (nx * ny * nz * 8)))

def kspace(e, a, b):
    m = torch.from_numpy(np.ascontiguousarray(mags[e][..., a:b])).to(dev).float()
    u, s, o = phs[e]
    p = torch.from_numpy(np.ascontiguousarray(u[..., a:b])).to(dev).float() * s + o
    return torch.fft.fftshift(torch.fft.fft(torch.polar(m, p), dim=2), dim=2)

c = np.zeros((nt, nz, ne), np.complex128); energy = np.zeros((nz, ne))
for e in range(ne):
    ref = torch.zeros((nx, ny, nz), dtype=torch.complex64, device=dev)
    for a in range(0, nt, CH):
        ref += kspace(e, a, min(nt, a + CH)).sum(-1)
    ref /= nt
    energy[:, e] = (ref.abs() ** 2).sum((0, 1)).cpu().numpy()
    for a in range(0, nt, CH):
        b = min(nt, a + CH)
        c[a:b, :, e] = (kspace(e, a, b) * ref.conj()[..., None]).sum((0, 1)).T.cpu().numpy()
np.savez(out, c=c, energy=energy, tes=np.array(r["tes"]) / 1e3, tr=r["tr"], name=r["session"] + "/" + r["protocol"])
print("saved", out, c.shape)
