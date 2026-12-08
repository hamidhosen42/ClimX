"""Warming-level analog emulator.

1. Global forced temperature Tf(t): radiative-forcing proxies from the forcings
   (GHG with standard simplified ERF formulas, aerosols from global-mean SO2/BC/OM)
   passed through a two-timescale impulse response, fitted by least squares
   to annual global-mean tas of the training scenarios.
2. Per-cell local forced state: per-cell linear model of annual local tas on
   [Tf, local aerosol] fitted over training years.
3. For each target year (and, optionally, each cell) pick the K training years
   whose forced state is closest; their daily weather (shifted by the
   pattern-scaled difference in forced state) forms K realizations of daily
   fields. Indices are computed per realization and averaged (allowed
   aggregation across realizations of the same emulator).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from climx_lab.core import (AER, GHG, INDEX_VARS, annual_aerosol_maps,
                            annual_forcings, load_daily)

TAUS = (4.0, 250.0)


def erf_table(f: pd.DataFrame, ref: pd.Series) -> pd.DataFrame:
    ppb = 1e9
    out = pd.DataFrame(index=f.index)
    out["ghg"] = (5.35 * np.log(f.CO2_LBC / ref.CO2_LBC)
                  + 0.036 * (np.sqrt(f.CH4_LBC * ppb) - np.sqrt(ref.CH4_LBC * ppb))
                  + 0.12 * (np.sqrt(f.N2O_LBC * ppb) - np.sqrt(ref.N2O_LBC * ppb))
                  + 0.26 * (f.CFC11eq_LBC - ref.CFC11eq_LBC) * ppb
                  + 0.32 * (f.CF2CL2_LBC - ref.CF2CL2_LBC) * ppb)
    for a in ("SO2", "BC_AX", "OM_NI"):
        out[a] = f[a] / ref[a] - 1.0 if ref[a] != 0 else f[a]
    return out


def impulse_features(erf: pd.DataFrame, taus=TAUS) -> np.ndarray:
    n = len(erf)
    cols = []
    for c in erf.columns:
        x = erf[c].values
        for tau in taus:
            k = np.exp(-np.arange(n) / tau) / tau
            cols.append(np.convolve(x, k)[:n])
    return np.column_stack(cols)


def gmt(blocks_tas: np.ndarray, lat) -> np.ndarray:
    w = np.cos(np.deg2rad(lat))[:, None]
    ann = blocks_tas.mean(axis=1)                           # (years, lat, lon)
    return (ann * w).sum((1, 2)) / (w.sum() * ann.shape[2])


class AnalogEmulator:
    def __init__(self, train=("ssp126", "ssp370", "ssp585"), variant="lite", K=15,
                 per_cell=True, shift=True, use_hist=True, local_aer=True, ridge=1e-3, hist_from=1850,
                 tf_cols=("ghg", "SO2", "BC_AX", "OM_NI"), taus=TAUS):
        self.train, self.variant, self.K = list(train), variant, K
        self.per_cell, self.shift, self.use_hist = per_cell, shift, use_hist
        self.local_aer, self.ridge, self.hist_from = local_aer, ridge, hist_from
        self.tf_cols, self.taus = list(tf_cols), tuple(taus)

    # ------------------------------------------------------------------ forcing model
    def _scenario_features(self, name):
        f = pd.concat([self.f_hist, annual_forcings(name, self.variant)])
        return impulse_features(erf_table(f, self.f_ref)[self.tf_cols], self.taus), f.index.values

    def fit(self):
        v = self.variant
        self.f_hist = annual_forcings("hist", v)
        self.f_ref = self.f_hist.iloc[0]
        hist_b, hist_y, self.lat, self.lon = load_daily("hist", v, INDEX_VARS)
        aer_hist = annual_aerosol_maps("hist", v)

        pool_blocks = {k: [] for k in INDEX_VARS}
        X, T, pool_tf_idx, aer_loc, local_tas, local_lpr = [], [], [], [], [], []
        segs = []
        for name in self.train:
            b, yrs, _, _ = load_daily(name, v, INDEX_VARS)
            feats, fy = self._scenario_features(name)
            full_tas = np.concatenate([hist_b["tas"], b["tas"]])
            full_pr = np.concatenate([hist_b["pr"], b["pr"]])
            X.append(feats); T.append(gmt(full_tas, self.lat))
            segs.append((name, fy))
            aer = np.concatenate([aer_hist, annual_aerosol_maps(name, v)])
            # pool membership: scenario years, plus hist years once
            sel = np.arange(len(fy)) >= len(hist_y)
            if self.use_hist and name == self.train[0]:
                sel |= fy >= self.hist_from
            for k in INDEX_VARS:
                full = np.concatenate([hist_b[k], b[k]])
                pool_blocks[k].append(full[sel])
            local_tas.append(full_tas.mean(1)[sel]); local_lpr.append(np.log(full_pr.mean(1)[sel] + 1e-9))
            aer_loc.append(aer[sel]); pool_tf_idx.append((len(X) - 1, np.where(sel)[0]))

        Xa, Ta = np.concatenate(X), np.concatenate(T)
        A = np.column_stack([np.ones(len(Xa)), Xa])
        self.coef = np.linalg.solve(A.T @ A + self.ridge * np.eye(A.shape[1]), A.T @ Ta)
        tf_all = [np.column_stack([np.ones(len(x)), x]) @ self.coef for x in X]
        self.fit_rmse = float(np.sqrt(np.mean((A @ self.coef - Ta) ** 2)))

        self.pool = {k: np.concatenate(pool_blocks[k]) for k in INDEX_VARS}
        self.pool_tf = np.concatenate([tf_all[i][ix] for i, ix in pool_tf_idx])
        self.pool_aer = np.concatenate(aer_loc)                 # (P, lat, lon)
        lt, lp = np.concatenate(local_tas), np.concatenate(local_lpr)

        # per-cell pattern models: local = a + b*Tf (+ c*log aerosol)
        self.beta_t, self.beta_p = self._cell_regress(lt), self._cell_regress(lp)
        self.pool_local_t = self._cell_predict(self.beta_t, self.pool_tf, self.pool_aer)
        return self

    def _design(self, tf, aer):
        P = len(tf)
        cols = [np.ones((P,) + aer.shape[1:]), np.broadcast_to(tf[:, None, None], (P,) + aer.shape[1:])]
        if self.local_aer:
            cols.append(np.log10(np.abs(aer) + 1.0))
        return np.stack(cols, -1)                                # (P, lat, lon, F)

    def _cell_regress(self, y):
        D = self._design(self.pool_tf, self.pool_aer)
        DtD = np.einsum("plof,plog->lofg", D, D) + 1e-6 * np.eye(D.shape[-1])
        Dty = np.einsum("plof,plo->lof", D, y)
        return np.linalg.solve(DtD, Dty[..., None])[..., 0]       # (lat, lon, F)

    def _cell_predict(self, beta, tf, aer):
        return np.einsum("plof,lof->plo", self._design(tf, aer), beta)

    # ------------------------------------------------------------------ prediction
    def predict_tf(self, name):
        feats, fy = self._scenario_features(name)
        tf = np.column_stack([np.ones(len(feats)), feats]) @ self.coef
        keep = fy >= 2015
        return tf[keep], fy[keep]

    def realizations(self, name, K=None):
        """Yield K dicts of daily blocks (years, 365, lat, lon) for the target scenario."""
        K = K or self.K
        tf, years = self.predict_tf(name)
        aer = annual_aerosol_maps(name, self.variant)
        tgt_local_t = self._cell_predict(self.beta_t, tf, aer)    # (Y, lat, lon)
        tgt_local_p = self._cell_predict(self.beta_p, tf, aer)
        pool_local_p = self._cell_predict(self.beta_p, self.pool_tf, self.pool_aer)
        Y, (nl, no) = len(years), tgt_local_t.shape[1:]

        if self.per_cell:
            d = np.abs(tgt_local_t[:, None] - self.pool_local_t[None])    # (Y, P, lat, lon)
        else:
            d = np.abs(tf[:, None] - self.pool_tf[None])[..., None, None] * np.ones((1, 1, nl, no))
        order = np.argsort(d, axis=1)[:, :K]                               # (Y, K, lat, lon)
        li, lo = np.meshgrid(np.arange(nl), np.arange(no), indexing="ij")
        for k in range(K):
            pidx = order[:, k]                                             # (Y, lat, lon)
            out = {}
            for v in INDEX_VARS:
                arr = self.pool[v][pidx[:, None, :, :], np.arange(365)[None, :, None, None], li, lo]
                if self.shift:
                    if v == "pr":
                        fac = np.exp(tgt_local_p - pool_local_p[pidx, li, lo])
                        arr = arr * np.clip(fac, 0.5, 2.0)[:, None]
                    else:
                        arr = arr + (tgt_local_t - self.pool_local_t[pidx, li, lo])[:, None]
                out[v] = arr.astype(np.float32)
            yield out, years
