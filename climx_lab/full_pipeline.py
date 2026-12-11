"""Full-resolution analog emulator over the scored land cells.

    python -m climx_lab.full_pipeline TARGET OUTNAME [K=50] [Kp=150] [workers=6] [block=800]

K = analogs for temperature indices, Kp (multiple of K) = analogs for precipitation indices.

TARGET = ssp245 (submission) or a training SSP (holdout CV: it is removed from
the pool and its full-res truth indices are computed for scoring).

Per realization k and target year y, the daily weather of every cell is taken
from pool year p_k(y) (the k-th closest pool year in global forced warming Tf),
shifted by the per-cell pattern-scaled difference in forced state. Daily fields
(2015-01-01 .. 2100-12-30, as in the test period) go through the official index
code; indices are averaged across the K realizations.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

from climx_lab.core import INDEX_COLS, REPO

LAND = Path(os.environ.get("CLIMX_LAND", REPO / "data" / "full_land"))
SSPS = ("ssp126", "ssp370", "ssp585")
HIST_FROM, HIST_TO = 1961, 2014
TVARS = ("tasmax", "tasmin", "pr")
PR_IDX = ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")


# ----------------------------------------------------------------------------- storage
def _tag(scn, var):
    return f"hist_{var}_{HIST_FROM}_{HIST_TO}" if scn == "hist" else f"{scn}_{var}"


def _decode(var, a):
    return a.astype(np.float32) if var == "pr" else a.astype(np.float32) / 100.0 + 250.0


def load_years(scn, var, cells) -> tuple[np.ndarray, np.ndarray]:
    """(n_years, 365, n_cells) float32 for the selected land-cell columns."""
    days = np.load(LAND / f"{_tag(scn, var)}.days.npy")
    first = HIST_FROM if scn == "hist" else 2015
    tpath = LAND / f"{_tag(scn, var)}.T.npy"            # cell-major copy (fast block reads)
    if tpath.exists():
        x = _decode(var, np.asarray(np.load(tpath, mmap_mode="r")[cells[0]:cells[-1] + 1]).T)
    else:
        x = _decode(var, np.asarray(np.load(LAND / f"{_tag(scn, var)}.npy", mmap_mode="r")[:, cells]))
    first_file_year = 1932 if scn == "hist" else 2015
    yr = first_file_year + days // 365
    ny = yr.max() - yr.min() + 1
    out = np.empty((ny, 365, len(cells)), np.float32)
    flat = out.reshape(ny * 365, -1)
    pos = (yr - first) * 365 + days % 365
    flat[pos] = x
    for missing in np.setdiff1d(np.arange(ny * 365), pos):   # e.g. final Dec-31
        flat[missing] = flat[missing - 1]
    return out, np.arange(first, first + ny)


def tas_offset(cells) -> np.ndarray:
    """(12, n_cells) monthly mean of tas - (tasmax+tasmin)/2 from ssp370 2015-2024."""
    def rows(tag, n=None):                               # (n_days, cells); prefers the cell-major .T copy
        tp = LAND / f"{tag}.T.npy"
        if tp.exists():
            a = np.load(tp, mmap_mode="r")
            return np.asarray(a[cells[0]:cells[-1] + 1][cells - cells[0], :n]).T
        return np.asarray(np.load(LAND / f"{tag}.npy", mmap_mode="r")[:n, cells])
    tas = rows("ssp370_tas_2015_2024"); n = tas.shape[0]
    tx = _decode("tasmax", rows("ssp370_tasmax", n))
    tn = _decode("tasmin", rows("ssp370_tasmin", n))
    d = _decode("tas", tas) - (tx + tn) / 2
    doy_month = _doy_month()
    m = doy_month[np.arange(n) % 365]
    return np.stack([d[m == i].mean(0) for i in range(12)])


def _doy_month():
    lens = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return np.repeat(np.arange(12), lens)


# ----------------------------------------------------------------------------- analog plan
TF_MODELS = {"v1": dict(), "ghgso2": dict(tf_cols=("ghg", "SO2"), taus=(8.0, 400.0))}


def analog_plan(target, K, tf="v1", aw=0.0, tw=0.0):
    """Global analog assignment from the lite-fitted forced-warming model.
    tf="v1": GHG + 3 aerosols, 4/250 yr (submitted); "ghgso2": GHG + SO2, 8/400 yr (robust in LOSO)."""
    from climx_lab.analog import AnalogEmulator
    train = [s for s in SSPS if s != target]
    em = AnalogEmulator(train=train, variant="lite", per_cell=False, hist_from=HIST_FROM, **TF_MODELS[tf]).fit()
    pool = []  # (scenario, year, Tf)
    feats, fy = em._scenario_features(train[0])
    tf0 = np.column_stack([np.ones(len(feats)), feats]) @ em.coef
    pool += [("hist", int(y), t) for y, t in zip(fy, tf0) if HIST_FROM <= y <= HIST_TO]
    for s in train:
        tf, yrs = em.predict_tf(s)
        pool += [(s, int(y), t) for y, t in zip(yrs, tf)]
    tgt_tf, tgt_years = em.predict_tf(target)
    ptf = np.array([p[2] for p in pool])
    dist = np.abs(tgt_tf[:, None] - ptf[None])
    if aw:
        # also prefer pool years with a similar global SO2 level (aerosol-driven regional patterns)
        import pandas as pd
        from climx_lab.analog import erf_table
        from climx_lab.core import annual_forcings
        so2 = {s: erf_table(pd.concat([em.f_hist, annual_forcings(s, "lite")]), em.f_ref)["SO2"] for s in (*train, target)}
        p_s = np.array([so2[train[0] if sc == "hist" else sc].loc[y] for sc, y, _ in pool])
        t_s = so2[target].loc[tgt_years].values
        dist = dist / np.std(ptf) + aw * np.abs(t_s[:, None] - p_s[None]) / np.std(p_s)
    if tw:
        # also prefer pool years close in calendar time (similar slow-ocean state, land use, ...)
        py = np.array([y for _, y, _ in pool], float)
        base = dist if aw else dist / np.std(ptf)
        dist = base + tw * np.abs(np.asarray(tgt_years, float)[:, None] - py[None]) / np.std(py)
    order = np.argsort(dist, axis=1)[:, :K]                                   # (Y, K)
    # Tf split into forcing components (GHG part, aerosol part), same order as pool / target
    global LAST_COMPONENTS
    nt = len(em.taus)
    def comps(name, years):
        X, fy = em._scenario_features(name)
        pos = {int(y): i for i, y in enumerate(fy)}
        ix = [pos[int(y)] for y in years]
        parts = [X[ix, i * nt:(i + 1) * nt] @ em.coef[1 + i * nt:1 + (i + 1) * nt] for i in range(len(em.tf_cols))]
        return np.column_stack([parts[0], sum(parts[1:]) if len(parts) > 1 else 0 * parts[0]])
    def comps_tau(name, years):                       # fast (first tau) and slow (second tau) parts
        X, fy = em._scenario_features(name)
        pos = {int(y): i for i, y in enumerate(fy)}
        ix = [pos[int(y)] for y in years]
        nf = len(em.tf_cols)
        return np.column_stack([sum(X[ix, i * nt + j] * em.coef[1 + i * nt + j] for i in range(nf)) for j in range(nt)])
    pc = np.vstack([comps(train[0] if sc == "hist" else sc, [y])[0] for sc, y, _ in pool])
    LAST_COMPONENTS = (pc, comps(target, tgt_years))
    global LAST_COMPONENTS_TAU
    LAST_COMPONENTS_TAU = (np.vstack([comps_tau(train[0] if sc == "hist" else sc, [y])[0] for sc, y, _ in pool]),
                           comps_tau(target, tgt_years))
    return pool, ptf, tgt_tf, tgt_years, order


# ----------------------------------------------------------------------------- per block
def _mk(a, t, v, nc):
    return xr.DataArray(a[:, :, None], dims=("time", "lat", "lon"),
                        coords={"time": t, "lat": np.arange(nc), "lon": [0.0]},
                        attrs={"units": "kg m-2 s-1" if v == "pr" else "K"})


def make_baseline(base: dict) -> xr.Dataset:
    """Build the 1961-1990 baseline ONCE per block and keep it alive: indices_xclim caches
    percentile thresholds keyed by id(baseline), and a re-created object can reuse a freed
    id -> silently wrong thresholds from another block. Also clear that cache here."""
    from src import indices_xclim as I
    I._PERCENTILE_CACHE.clear()
    nc = base["tasmax"].shape[1]
    tb = xr.date_range(f"{HIST_FROM}-01-01 12:00", periods=base["tasmax"].shape[0], freq="D", calendar="noleap", use_cftime=True)
    return xr.Dataset({v: _mk(base[v], tb, v, nc) for v in base}).sel(time=slice("1961", "1990")).load()


def _indices_for(daily: dict, hb: xr.Dataset, years0: int, only=None):
    """Official indices for a (time, cell) block; returns dict name -> (86, n_cells)."""
    from src import indices_xclim as I
    from src.utils.indices_utils import unify_calendar
    import inspect
    n_days, nc = daily["pr"].shape
    time_ = xr.date_range(f"{years0}-01-01 12:00", periods=n_days, freq="D", calendar="noleap", use_cftime=True)
    ds = xr.Dataset({v: _mk(daily[v], time_, v, nc) for v in daily})
    out = {}
    for name, func in I.SELECTED_INDICES.items():
        if only is not None and name not in only:
            continue
        kw = {"historical_data_path": hb} if "historical_data_path" in inspect.signature(func).parameters else {}
        da = unify_calendar(func(ds, **kw))
        if name in ("TXx", "Rx5day"):
            da = da.resample(time="YS").max()
        elif name == "TNn":
            da = da.resample(time="YS").min()
        out[name] = da.transpose("time", "lat", "lon").values[:, :, 0].astype(np.float64)
    return out


def run_block(args):
    cells, pool, ptf, tgt_tf, order, K, Kp, target, shift = args
    t0 = time.time()
    data = {}
    for v in TVARS:
        parts = {}
        for scn in ["hist", *sorted({p[0] for p in pool if p[0] != "hist"})]:
            parts[scn] = load_years(scn, v, cells)
        data[v] = parts
    off = tas_offset(cells)                                         # (12, nc)
    # stack pool: (P, 365, nc)
    def pool_arr(v):
        rows = []
        for scn, y, _ in pool:
            arr, yrs = data[v][scn]
            rows.append(arr[y - yrs[0]])
        return np.stack(rows)
    P = {v: pool_arr(v) for v in TVARS}
    hist_keep = {v: data[v]["hist"][0] for v in TVARS}
    del data
    # per-cell pattern scaling on pool annual means: local = a + b * Tf
    A = np.column_stack([np.ones(len(ptf)), ptf])
    tmid = (P["tasmax"].mean(1) + P["tasmin"].mean(1)) / 2          # (P, nc)
    bt = np.linalg.lstsq(A, tmid, rcond=None)[0][1]                 # (nc,)
    bp = np.linalg.lstsq(A, np.log(P["pr"].mean(1) + 1e-9), rcond=None)[0][1]
    base = {v: hist_keep[v].reshape(-1, len(cells)) for v in TVARS}
    base["tas"] = (base["tasmax"] + base["tasmin"]) / 2 + off[_doy_month()][None].repeat(
        base["tasmax"].shape[0] // 365, 0).reshape(-1, len(cells))
    hb = make_baseline(base)
    Y = len(tgt_tf)
    acc = None
    m365 = _doy_month()
    # Realization r (r < Kp) = temperature from analog r % K, precipitation from analog r.
    # No index uses temperature and pr together, so with Kp a multiple of K the mean over
    # the Kp realizations equals: temperature indices averaged over K analogs, precip
    # indices averaged over Kp analogs. Duplicated temperature realizations are not recomputed.
    for r in range(Kp):
        pidx = order[:, r]
        dT = (tgt_tf - ptf[pidx])[:, None]                          # (Y, 1)
        d = {}
        for v in (TVARS if r < K else ("pr",)):
            x = P[v][pidx]                                          # (Y, 365, nc)
            if shift:
                x = x * np.clip(np.exp(bp[None] * dT), 0.5, 2.0)[:, None] if v == "pr" else x + (bt[None] * dT)[:, None]
            d[v] = x.reshape(Y * 365, -1)[:-1]                      # test period ends 2100-12-30
        if r < K:
            d["tas"] = (d["tasmax"] + d["tasmin"]) / 2 + np.tile(off[m365], (Y, 1))[:-1]
            idx = _indices_for(d, hb, 2015)
        else:
            idx = _indices_for(d, hb, 2015, only=PR_IDX)
        if acc is None:
            acc = {n: np.zeros_like(a) for n, a in idx.items()}
        for n in idx:
            acc[n] += idx[n]
    res = {n: (acc[n] / (Kp if n in PR_IDX else K)).astype(np.float32) for n in acc}
    truth = None
    if target != "ssp245":
        tr = {v: load_years(target, v, cells)[0].reshape(-1, len(cells))[:-1] for v in TVARS}
        tr["tas"] = (tr["tasmax"] + tr["tasmin"]) / 2 + np.tile(off[m365], (Y, 1))[:-1]
        truth = {n: a.astype(np.float32) for n, a in _indices_for(tr, hb, 2015).items()}
    return cells, res, truth, time.time() - t0


def main():
    target, outname = sys.argv[1], sys.argv[2]
    kw = {k: eval(v) for k, v in (a.split("=") for a in sys.argv[3:])}
    K, workers, block, shift = kw.get("K", 50), kw.get("workers", 6), kw.get("block", 800), kw.get("shift", True)
    Kp = kw.get("Kp", K)
    assert Kp >= K and Kp % K == 0, "Kp must be a multiple of K"
    land = np.load(LAND / "land_index.npy")
    pool, ptf, tgt_tf, tgt_years, order = analog_plan(target, Kp)
    print(f"pool {len(pool)} years, target {target} {tgt_years[0]}-{tgt_years[-1]}, K={K}, Kp={Kp}, {len(land)} land cells", flush=True)
    blocks = [np.arange(i, min(i + block, len(land))) for i in range(0, len(land), block)]
    pred = {n: np.zeros((86, len(land)), np.float32) for n in INDEX_COLS}
    truth = {n: np.zeros((86, len(land)), np.float32) for n in INDEX_COLS} if target != "ssp245" else None
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(run_block, (b, pool, ptf, tgt_tf, order, K, Kp, target, shift)) for b in blocks]
        for i, f in enumerate(futs):
            cells, res, tr, dt = f.result()
            for n in INDEX_COLS:
                pred[n][:, cells] = res[n]
                if tr is not None:
                    truth[n][:, cells] = tr[n]
            print(f"  block {i+1}/{len(blocks)} ({dt:.0f}s), elapsed {(time.time()-t0)/60:.1f} min", flush=True)
    out = REPO / "submissions"; out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{outname}_land.npz", land=land, **pred)
    if truth is not None:
        np.savez_compressed(REPO / "cache" / f"truth_full_{target}_land.npz", land=land, **truth)
    print("saved", out / f"{outname}_land.npz", flush=True)


if __name__ == "__main__":
    main()
