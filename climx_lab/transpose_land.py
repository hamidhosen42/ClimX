"""One-time: write cell-major copies (<tag>.T.npy, shape (n_land, n_days)) of downloaded stores."""
import sys, numpy as np
from climx_lab.full_pipeline import LAND
for f in sorted(LAND.glob("*.npy")):
    if f.name.endswith((".days.npy", ".done.npy", ".T.npy")) or f.name == "land_index.npy":
        continue
    done = LAND / f.name.replace(".npy", ".done.npy")
    t = LAND / f.name.replace(".npy", ".T.npy")
    if t.exists() or (done.exists() and not np.load(done).all()):
        continue
    a = np.load(f, mmap_mode="r")
    out = np.lib.format.open_memmap(t, mode="w+", dtype=a.dtype, shape=a.shape[::-1])
    step = 2000
    for i in range(0, a.shape[1], step):
        out[i:i + step] = np.asarray(a[:, i:i + step]).T
    out.flush(); print("transposed", f.name, a.shape, flush=True)
