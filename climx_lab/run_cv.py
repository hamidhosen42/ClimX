"""Holdout CV: python -m climx_lab.run_cv HOLDOUT [key=val ...]"""
import sys, time, json
import numpy as np, xarray as xr
from climx_lab.core import *
from climx_lab.analog import AnalogEmulator, gmt

hold = sys.argv[1]
kw = dict(a.split("=") for a in sys.argv[2:])
kw = {k: (eval(v) if v not in ("lite", "full") else v) for k, v in kw.items()}
train = [s for s in ("ssp126", "ssp370", "ssp585") if s != hold]
t0 = time.time()
em = AnalogEmulator(train=train, **kw).fit()
tf, yrs = em.predict_tf(hold)
b, _, lat, lon = load_daily(hold, "lite", ["tas"])
true_g = gmt(b["tas"], lat)
sm = np.convolve(true_g, np.ones(11) / 11, mode="same")
print(f"GMT fit rmse {em.fit_rmse:.3f} | holdout rmse vs annual {np.sqrt(np.mean((tf-true_g)**2)):.3f}"
      f" vs 11y-smooth(interior) {np.sqrt(np.mean((tf-sm)[5:-5]**2)):.3f} | bias {np.mean(tf-true_g):+.3f}")
acc = None; n = 0
for blocks, years in em.realizations(hold):
    ds = blocks_to_dataset(blocks, years, em.lat, em.lon, drop_last_day=True)
    idx = compute_indices(ds)
    acc = idx if acc is None else acc + idx; n += 1
pred = acc / n
truth = xr.open_dataset(REPO / f"cache/truth_idx_{hold}_lite.nc")
tot, per = score(pred, truth, per_index=True)
print(f"[{hold}] {kw} K={n} SCORE {tot:.4f}  ({time.time()-t0:.0f}s)")
print("  " + " ".join(f"{k}:{v:+.2f}" for k, v in per.items()))
