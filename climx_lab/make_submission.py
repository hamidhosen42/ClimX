"""Build an ssp245 submission: python -m climx_lab.make_submission NAME [key=val ...]
Daily fields per realization -> official indices -> unweighted mean over realizations."""
import sys, time
import numpy as np, pandas as pd, xarray as xr
from climx_lab.core import *
from climx_lab.analog import AnalogEmulator

name = sys.argv[1]
kw = {k: eval(v) for k, v in (a.split("=") for a in sys.argv[2:])}
t0 = time.time()
em = AnalogEmulator(train=("ssp126", "ssp370", "ssp585"), **kw).fit()
acc, n = None, 0
for blocks, years in em.realizations("ssp245"):
    ds = blocks_to_dataset(blocks, years, em.lat, em.lon, drop_last_day=True)  # test period ends 2100-12-30
    idx = compute_indices(ds)
    acc = idx if acc is None else acc + idx; n += 1
pred = acc / n
out = REPO / "submissions"; out.mkdir(exist_ok=True)
pred.to_netcdf(out / f"{name}_indices.nc")
df = to_frame(pred)
assert len(df) == 86 * 192 * 288 and np.isfinite(df.drop(columns="row_id").to_numpy()).all()
df["row_id"] = df["row_id"].astype("int32")
for c in INDEX_COLS:
    df[c] = df[c].astype("float32")
df.to_parquet(out / f"{name}.parquet", compression="zstd", compression_level=19, index=False)
print(f"wrote {out / (name + '.parquet')}  K={n}  {time.time()-t0:.0f}s")
