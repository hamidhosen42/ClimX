"""Assemble land-cell indices into a full-grid submission / score a holdout.

python -m climx_lab.assemble submit NAME   -> submissions/NAME.parquet (ocean from lite analog)
python -m climx_lab.assemble cv NAME TARGET -> score vs full-res truth on land
"""
import sys, numpy as np, xarray as xr
from climx_lab.core import INDEX_COLS, REPO, to_frame, score
from src.utils.original_data_values import LAT, LON

def grid(z, fill):
    out = {}
    for n in INDEX_COLS:
        g = fill[n].copy().reshape(86, -1)
        g[:, z["land"]] = z[n]
        out[n] = (("time", "lat", "lon"), g.reshape(86, 192, 288))
    return xr.Dataset(out, coords={"time": np.arange(2015, 2101), "lat": np.asarray(LAT, float), "lon": np.asarray(LON, float)})

def lite_fill():
    f = REPO / "submissions/ocean_fill.npz"            # ocean values (unscored) saved from an earlier full submission
    if f.exists():
        z = np.load(f); return {n: z[n] for n in INDEX_COLS}
    lite = xr.open_dataset(REPO / "submissions/analog_lite_k50_indices.nc").sortby("lat").sortby("lon")
    up = lite.interp(lat=np.asarray(LAT, float), lon=np.asarray(LON, float), method="nearest", kwargs={"fill_value": "extrapolate"})
    return {n: up[n].transpose("time", "lat", "lon").values.astype(np.float32) for n in INDEX_COLS}

mode, name = sys.argv[1], sys.argv[2]
z = np.load(REPO / f"submissions/{name}_land.npz")
if mode == "submit":
    ds = grid(z, lite_fill())
    df = to_frame(ds)
    assert len(df) == 86 * 192 * 288 and np.isfinite(df.drop(columns="row_id").to_numpy()).all()
    df["row_id"] = df["row_id"].astype("int32")
    for c in INDEX_COLS: df[c] = df[c].astype("float32")
    df.to_parquet(REPO / f"submissions/{name}.parquet", compression="zstd", compression_level=19, index=False)
    print("wrote", REPO / f"submissions/{name}.parquet")
else:
    t = np.load(REPO / f"cache/truth_full_{sys.argv[3]}_land.npz")
    zero = {n: np.zeros((86, 192 * 288), np.float32) for n in INDEX_COLS}
    tot, per = score(grid(z, zero), grid(t, zero), per_index=True)
    print(f"FULL-RES CV {sys.argv[3]}: {tot:.4f}"); print(" ".join(f"{k}:{v:+.2f}" for k, v in per.items()))
