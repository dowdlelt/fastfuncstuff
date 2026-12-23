"""Wang et al. 2022's blur meter: white noise in, how much variance comes out? argv: out.tsv.

Random small rigid motion per volume. ``kept`` is the variance left, averaged; ``swing`` is
its spread over volumes (sd / mean), i.e. how much the noise level itself follows the head."""

import sys

import numpy as np
import pandas as pd
import torch
from common import ARMS, grid, pull
from scipy.spatial.transform import Rotation

shape, nt = (40, 56, 56), 40
pts, c = grid(shape), np.array([27.5, 27.5, 19.5])
inside = np.zeros(shape, bool)
inside[8:-8, 8:-8, 8:-8] = True
keep = torch.as_tensor(np.flatnonzero(inside))
rng = np.random.default_rng(5)
rows = []
for t in range(nt):
    vol = torch.as_tensor(rng.standard_normal(shape), dtype=torch.float32)
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", rng.normal(0, 0.8, 3), degrees=True).as_matrix()
    m[:3, 3] = c - m[:3, :3] @ c + rng.uniform(-1, 1, 3)
    for arm in ARMS:
        v = pull(vol, m, arm, pts[:, keep.numpy()], keep)
        rows.append((t, arm, float(v.var())))
d = pd.DataFrame(rows, columns=["volume", "arm", "variance"])
d.to_csv(sys.argv[1], sep="\t", index=False)
g = d.groupby("arm", sort=False).variance
print(pd.DataFrame({"kept": g.mean(), "swing": g.std() / g.mean()}).round(4).to_string())
