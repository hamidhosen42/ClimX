"""Shared toolkit: data loading (as dense per-year numpy blocks), official index
computation, and local scoring with the official rnNSE metric.

Conventions
-----------
Daily data are held as numpy arrays shaped (n_years, 365, nlat, nlon) on a noleap
calendar. Missing trailing days in the source files (e.g. 2014-12-31, 2100-12-31)
are filled by repeating the previous day.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import xarray as xr

INDEX_VARS = ["tas", "tasmax", "tasmin", "pr"]
ALL_VARS = ["tas", "tasmax", "tasmin", "pr", "huss", "psl", "sfcWind"]
GHG = ["CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AER = ["BC_AX", "BC_N", "SO2", "SO4_PR", "OM_NI"]
INDEX_COLS = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
              "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
SCENARIOS = ["ssp126", "ssp245", "ssp370", "ssp585"]


def _files(variant: str) -> dict[str, list[Path]]:
    d = REPO / "data" / variant
    pref = "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_" if variant == "lite" else ""
    g = lambda pat: sorted(d.glob(f"{pref}*{pat}*.nc"))
    return {
        "hist": g("hist_train"),
        "ssp126": g("train_ssp126"),
        "ssp370": g("train_ssp370"),
        "ssp585": g("train_ssp585"),
        "ssp245": g("test_forcings_ssp245"),
    }


def open_scenario(name: str, variant: str = "lite") -> xr.Dataset:
    fs = _files(variant)[name]
    if not fs:
        raise FileNotFoundError(f"no files for {name} ({variant})")
    ds = xr.open_mfdataset([str(f) for f in fs], combine="by_coords") if len(fs) > 1 else xr.open_dataset(fs[0])
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    return ds


def daily_to_blocks(da: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    """(time,lat,lon) noleap daily -> (years, 365, lat, lon) float32 + year vector."""
    years = da["time"].dt.year.values
    doy = da["time"].dt.dayofyear.values - 1
    uy = np.unique(years)
    out = np.full((len(uy), 365) + da.shape[1:], np.nan, dtype=np.float32)
    vals = da.values.astype(np.float32)
    out[np.searchsorted(uy, years), doy] = vals
    # forward-fill any missing day (source files drop the final day of some spans)
    for yi in range(len(uy)):
        for d in range(365):
            if np.isnan(out[yi, d, 0, 0]):
                src = out[yi, d - 1] if d > 0 else out[yi - 1, 364]
                out[yi, d] = src
    return out, uy


def load_daily(name: str, variant: str = "lite", variables=INDEX_VARS):
    ds = open_scenario(name, variant)
    blocks, years = {}, None
    for v in variables:
        blocks[v], years = daily_to_blocks(ds[v].transpose("time", "lat", "lon").load())
    return blocks, years, ds.lat.values, ds.lon.values


def open_forcings(name: str, variant: str = "lite") -> xr.Dataset:
    """Forcings only. Each hist file carries the full 1850-2014 forcing record, so use one file."""
    ds = xr.open_dataset(_files(variant)[name][0])
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    return ds


def annual_forcings(name: str, variant: str = "lite") -> pd.DataFrame:
    """Annual global-mean forcing table for a scenario (GHG yearly, aerosols cos-lat mean)."""
    ds = open_forcings(name, variant)
    df = pd.DataFrame({g: ds[g].values for g in GHG}, index=ds["time_year"].dt.year.values)
    w = np.cos(np.deg2rad(ds.lat))
    for a in AER:
        m = ds[a].weighted(w).mean(("lat", "lon"))
        df[a] = m.groupby(ds["time_month"].dt.year).mean().values
    return df


def annual_aerosol_maps(name: str, variant: str = "lite", var: str = "SO2") -> np.ndarray:
    ds = open_forcings(name, variant)
    return ds[var].groupby(ds["time_month"].dt.year).mean().transpose("year", "lat", "lon").values


# ----------------------------------------------------------------------------- indices
def blocks_to_dataset(blocks: dict, years, lat, lon, drop_last_day=False) -> xr.Dataset:
    ny = len(years)
    time = xr.date_range(f"{years[0]}-01-01 12:00", periods=ny * 365, freq="D",
                         calendar="noleap", use_cftime=True)
    data = {}
    for v, arr in blocks.items():
        a = arr.reshape((ny * 365,) + arr.shape[2:])
        da = xr.DataArray(a, dims=("time", "lat", "lon"),
                          coords={"time": time, "lat": lat, "lon": lon}, name=v)
        da.attrs["units"] = "kg m-2 s-1" if v == "pr" else ("K" if v.startswith("tas") else "")
        data[v] = da
    ds = xr.Dataset(data)
    if drop_last_day:
        ds = ds.isel(time=slice(0, -1))
    return ds


_HIST_BASELINE = {}


def hist_baseline(variant="lite") -> xr.Dataset:
    """Historical daily data used by percentile-based indices (WSDI, CSDI, R95p)."""
    if variant not in _HIST_BASELINE:
        ds = open_scenario("hist", variant)[INDEX_VARS].sel(time=slice("1961", "1990")).load()
        _HIST_BASELINE[variant] = ds
    return _HIST_BASELINE[variant]


def compute_indices(ds_daily: xr.Dataset, variant="lite") -> xr.Dataset:
    """Official 15 indices -> annual Dataset (time=year, lat, lon), as format_indices does."""
    import inspect
    from src import indices_xclim as I
    from src.utils.indices_utils import unify_calendar
    hb = hist_baseline(variant)
    out = {}
    for name, func in I.SELECTED_INDICES.items():
        kw = {"historical_data_path": hb} if "historical_data_path" in inspect.signature(func).parameters else {}
        da = func(ds_daily, **kw)
        if "forcing_scenario" in da.dims:
            da = da.isel(forcing_scenario=0, drop=True)
        da = unify_calendar(da)
        if name in ("TXx", "Rx5day"):
            da = da.resample(time="YS").max()
        elif name == "TNn":
            da = da.resample(time="YS").min()
        out[name] = da.load()
    return xr.Dataset(out).transpose("time", "lat", "lon")


# ----------------------------------------------------------------------------- scoring
def to_competition_grid(idx: xr.Dataset) -> xr.Dataset:
    from src.utils.original_data_values import LAT, LON
    idx = idx.sortby("lat").sortby("lon")
    if idx.sizes["lat"] == len(LAT):
        return idx
    return idx.interp(lat=np.asarray(LAT, float), lon=np.asarray(LON, float),
                      method="nearest", kwargs={"fill_value": "extrapolate"})


def to_frame(idx: xr.Dataset) -> pd.DataFrame:
    g = to_competition_grid(idx)
    cols = {c: g[c].transpose("time", "lat", "lon").values.reshape(-1).astype(np.float64) for c in INDEX_COLS}
    df = pd.DataFrame(cols)
    df.insert(0, "row_id", np.arange(len(df)))
    return df


def score(pred: xr.Dataset, truth: xr.Dataset, per_index=False):
    import rnNSE
    sol, sub = to_frame(truth), to_frame(pred)
    total = rnNSE.score(sol.copy(), sub.copy(), "row_id")
    if not per_index:
        return total
    per = {c: rnNSE.score(sol[["row_id", c]].copy(), sub[["row_id", c]].copy(), "row_id") for c in INDEX_COLS}
    return total, per
