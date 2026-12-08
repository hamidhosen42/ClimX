"""Vectorised torch re-implementation of the 15 official indices (for fast experiments only).

Matches src/indices_xclim.py + xclim 0.59 semantics:
  FD tasmin<273.15 | SU tasmax>298.15 | ID tasmax<273.15 | TR tasmin>293.15   (counts per year)
  GSL  xclim growing_season_length: tas>=278.15, window 6, mid_date 07-01
  TXx yearly max tasmax | TNn yearly min tasmin
  WSDI / CSDI  days in runs >=6 of tasmax>p90 / tasmin<p10 (doy thresholds), runs cut at year ends
  Rx5day  max 5-day rolling sum (rolling over the whole series, mm)
  CDD longest run pr<1 mm/d | CWD longest run pr>1 mm/d (per year)
  R95p  sum of pr where pr>p95(doy) (mm) | R10mm count pr>=10 | SDII mean pr on days pr>=1 (0 if none)
Input daily series cover Y years x 365 days, the last day of the last year missing (padded with NaN).
Final submissions are always computed with the official xclim code.
"""
from __future__ import annotations

import numpy as np
import torch

MID = 181          # index of 07-01 in a 365-day year
W = 6


def _windows_all(b: torch.Tensor, w: int) -> torch.Tensor:
    """b (Y, D, C) bool -> (Y, D-w+1, C): window starting at d is all True."""
    x = b.to(torch.float32)
    cs = torch.nn.functional.pad(x.cumsum(1), (0, 0, 1, 0))
    return (cs[:, w:] - cs[:, :-w]) >= (w - 0.5)


def _first_true(m: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """m (Y, L, C) bool -> (Y, C) index of first True, or -1."""
    if valid is not None:
        m = m & valid
    L = m.shape[1]
    idx = torch.arange(L, device=m.device, dtype=torch.int32).view(1, L, 1)
    big = torch.where(m, idx, torch.full_like(idx, L))
    f = big.min(1).values
    return torch.where(f == L, torch.full_like(f, -1), f)


def _longest_run(b: torch.Tensor) -> torch.Tensor:
    Y, D, C = b.shape
    idx = torch.arange(D, device=b.device, dtype=torch.float32).view(1, D, 1)
    lastf = torch.where(~b, idx, torch.tensor(-1.0, device=b.device)).cummax(1).values
    return (idx - lastf).max(1).values


def _run_days(b: torch.Tensor, w: int) -> torch.Tensor:
    """Number of days per year that belong to runs of length >= w."""
    st = _windows_all(b, w).to(torch.float32)          # (Y, D-w+1, C)
    cov = torch.nn.functional.pad(st, (0, 0, w - 1, w - 1))
    cs = torch.nn.functional.pad(cov.cumsum(1), (0, 0, 1, 0))
    covered = (cs[:, w:] - cs[:, :-w]) > 0.5            # (Y, D, C)
    return covered.sum(1).to(torch.float32)


def gsl(tas: torch.Tensor, nday: torch.Tensor) -> torch.Tensor:
    """tas (Y, 365, C) with NaN on missing days; nday (Y,) number of real days in each year."""
    Y, D, C = tas.shape
    cond = tas >= 278.15
    warm = _windows_all(cond, W)                         # start candidates (Y, 360, C)
    pos = torch.arange(warm.shape[1], device=tas.device).view(1, -1, 1)
    beg = _first_true(warm, pos <= MID + W - 1 - W)      # run must lie in [0, MID+W-2] -> start <= MID-1
    cold = _windows_all(~cond & ~torch.isnan(tas), W)
    okpos = (pos >= MID) & (pos >= beg.unsqueeze(1))
    end = _first_true(cold, okpos)
    n = nday.view(Y, 1).to(beg.dtype)
    length = torch.where(end >= 0, end - beg, n - beg)
    return torch.where(beg >= 0, length, torch.zeros_like(length)).to(torch.float32)


@torch.no_grad()
def compute(tx, tn, pr, thr, only=None):
    """tx, tn, pr: (Y*365, C) float32 tensors (last day NaN); thr: dict of (365, C) tensors
    'tx90', 'tn10', 'pr95' (pr95 in kg m-2 s-1). Returns dict name -> (Y, C) float tensors."""
    T, C = pr.shape
    Y = T // 365
    nday = torch.full((Y,), 365, device=pr.device, dtype=torch.int32); nday[-1] = 364   # last day always missing
    out = {}
    want = lambda n: only is None or n in only
    if tx is not None:
        X = tx.view(Y, 365, C); N = tn.view(Y, 365, C)
        if want("FD"): out["FD"] = (N < 273.15).sum(1).float()
        if want("SU"): out["SU"] = (X > 298.15).sum(1).float()
        if want("ID"): out["ID"] = (X < 273.15).sum(1).float()
        if want("TR"): out["TR"] = (N > 293.15).sum(1).float()
        if want("TXx"): out["TXx"] = torch.nan_to_num(X, nan=-1e9).max(1).values
        if want("TNn"): out["TNn"] = torch.nan_to_num(N, nan=1e9).min(1).values
        if want("WSDI"): out["WSDI"] = _run_days(X > thr["tx90"].unsqueeze(0), 6)
        if want("CSDI"): out["CSDI"] = _run_days(N < thr["tn10"].unsqueeze(0), 6)
    mm = pr * 86400.0
    P = mm.view(Y, 365, C)
    if want("Rx5day"):
        z = torch.nan_to_num(mm, nan=0.0)
        r5 = z[:-4] + z[1:-3] + z[2:-2] + z[3:-1] + z[4:]       # sums ending at day 4..T-1
        full = torch.full((T, C), float("-inf"), device=pr.device)
        full[4:] = r5
        full[torch.isnan(mm)] = float("-inf")
        out["Rx5day"] = full.view(Y, 365, C).max(1).values
    if want("CDD"): out["CDD"] = _longest_run(P < 1.0)
    if want("CWD"): out["CWD"] = _longest_run(P > 1.0)
    if want("R10mm"): out["R10mm"] = (P >= 10.0).sum(1).float()
    if want("SDII"):
        wet = P >= 1.0
        s = torch.where(wet, P, torch.zeros_like(P)).sum(1); c = wet.sum(1)
        out["SDII"] = torch.where(c == 0, torch.zeros_like(s), s / c.clamp(min=1))
    if want("R95p"):
        m = P > thr["pr95mm"].unsqueeze(0)
        out["R95p"] = torch.where(m, P, torch.zeros_like(P)).sum(1)
    return out, nday


@torch.no_grad()
def compute_all(tx, tn, pr, tas, thr, only=None):
    out, nday = compute(tx, tn, pr, thr, only)
    if tas is not None and (only is None or "GSL" in only):
        C = tas.shape[1]
        out["GSL"] = gsl(tas.view(-1, 365, C), nday)
    return out


def thresholds(hb, cells_slice=None):
    """Official percentile thresholds from the 1961-1990 baseline dataset (as made by full_pipeline.make_baseline)."""
    from src import indices_xclim as I
    base = I.DEFAULT_BASE_PERIOD
    out = {}
    # float32 data are compared with float64 thresholds in xclim; pick the float32 neighbour that
    # gives identical results: x > t  <=>  x > floor32(t);  x < t  <=>  x < ceil32(t)
    def floor32(t):
        f = t.astype(np.float32); return np.where(f.astype(np.float64) > t, np.nextafter(f, np.float32(-np.inf)), f)
    def ceil32(t):
        f = t.astype(np.float32); return np.where(f.astype(np.float64) < t, np.nextafter(f, np.float32(np.inf)), f)
    for key, var, q, fn in (("tx90", "tasmax", 90.0, floor32), ("tn10", "tasmin", 10.0, ceil32), ("pr95", "pr", 95.0, None)):
        p = I._percentile_threshold(var, q, hb, base)           # (dayofyear, lat=cells, lon=1)
        t = np.asarray(p.transpose("dayofyear", "lat", "lon").values[:, :, 0], np.float64)
        if fn is None:
            out["pr95mm"] = floor32(t * 86400.0).astype(np.float32)
        else:
            out[key] = fn(t).astype(np.float32)
    return out
