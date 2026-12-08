"""Diagnose a saved experiment prediction: how much is lost to mean bias vs trend amplitude.
    python -m climx_lab.exp_diag HOLDOUT TAG"""
import sys, numpy as np
from climx_lab.core import INDEX_COLS, REPO
from climx_lab.landscore import score
from climx_lab import full_pipeline as F
h, tag = sys.argv[1], sys.argv[2]
z = np.load(REPO/"cache"/f"exp_pred_{h}_{tag}.npz"); cells = z["cells"]
land = np.load(F.LAND/"land_index.npy")
starts = [cells[0]] + [cells[i] for i in range(1, len(cells)) if cells[i] != cells[i-1] + 1]
T = {n: [] for n in INDEX_COLS}
for s in starts:
    t = np.load(REPO/"cache"/"exp_truth"/f"{h}_{s}_200.npz")
    for n in INDEX_COLS: T[n].append(t[n])
T = {n: np.concatenate(T[n], 1) for n in INDEX_COLS}
P = {n: z[n] for n in INDEX_COLS}
def show(name, D):
    tot, per = score(D, T, land[cells]); print(f"{name:22s} {tot:.4f} |", " ".join(f"{k}:{v:+.3f}" for k, v in per.items()))
show("pred", P)
show("pred, truth mean", {n: P[n] - P[n].mean(0) + T[n].mean(0) for n in INDEX_COLS})
# best single per-index global scale of anomalies (diagnostic of trend amplitude)
D = {}
for n in INDEX_COLS:
    pa = P[n] - P[n].mean(0); ta = T[n] - T[n].mean(0)
    a = (pa * ta).sum() / max((pa * pa).sum(), 1e-12)
    D[n] = T[n].mean(0) + a * pa
    print(f"  {n}: best anomaly scale {a:.2f}, mean bias / truth sd = {np.nanmedian((P[n].mean(0)-T[n].mean(0))/np.maximum(T[n].std(0),1e-6)):+.2f}")
show("truth mean + scaled", D)
