"""Fast experiments on a spread subset of land cells, all 15 indices, scenario holdouts.

    python -m climx_lab.exp HOLDOUT key=val ...      (HOLDOUT = ssp126 | ssp370 | ssp585)

Options (defaults = the submitted full-res model):
  K=50 Kp=50          analogs for temperature / precipitation indices
  tmode='annual'      'annual' : one slope of (tasmax+tasmin)/2 annual mean on Tf, applied to both
                      'monthly': per-month slope per variable (tasmax, tasmin separately),
                                 interpolated smoothly to days
  vscale=False        scale daily temperature anomalies (about the analog year's monthly mean)
                      by exp(g_m * dT), g fitted as slope of log monthly std on Tf
  pmode='scale'       'scale': pr * exp(bp*dT) (annual); 'mscale': per-month factor;
                      'qdm': per-month wet-day quantile scaling (heavy days change more)
  nblocks=12 bsize=200 workers=6
Truth indices are cached per block in cache/exp_truth/.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from climx_lab import full_pipeline as F
from climx_lab.core import INDEX_COLS, REPO
from climx_lab.landscore import score

MLEN = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
M365 = np.repeat(np.arange(12), MLEN)
MID = np.cumsum([0] + MLEN[:-1]) + np.array(MLEN) / 2.0      # month centres (day of year)
TRUTH_DIR = REPO / "cache" / "exp_truth"


def month_interp_weights():
    """(365, 12) weights for circular linear interpolation between month centres."""
    W = np.zeros((365, 12))
    d = np.arange(365) + 0.5
    for i in range(365):
        x = d[i]
        j = np.searchsorted(MID, x) - 1                         # month centre at or before x
        j0, j1 = j % 12, (j + 1) % 12
        c0 = MID[j0] if j >= 0 else MID[11] - 365
        c1 = MID[j1] if j + 1 < 12 else MID[0] + 365
        t = (x - c0) / (c1 - c0)
        W[i, j0] += 1 - t
        W[i, j1] += t
    return W


W365 = month_interp_weights()


def monthly(x):
    """(P, 365, nc) -> (P, 12, nc) monthly means."""
    return np.stack([x[:, M365 == m].mean(1) for m in range(12)], 1)


def slope(A, y):
    """Least-squares slope on Tf for y (P, ...) using design A (P, 2)."""
    sh = y.shape
    return np.linalg.lstsq(A, y.reshape(sh[0], -1), rcond=None)[0][1].reshape(sh[1:])


def run_block(args):
    cells, pool, ptf, tgt_tf, order, holdout, cfg, bid = args
    t0 = time.time()
    K, Kp = cfg["K"], cfg["Kp"]
    data = {v: {s: F.load_years(s, v, cells) for s in ["hist", *sorted({p[0] for p in pool if p[0] != "hist"})]}
            for v in F.TVARS}
    P = {v: np.stack([data[v][s][0][y - data[v][s][1][0]] for s, y, _ in pool]) for v in F.TVARS}
    base = {v: data[v]["hist"][0].reshape(-1, len(cells)) for v in F.TVARS}
    del data
    off = F.tas_offset(cells)
    base["tas"] = (base["tasmax"] + base["tasmin"]) / 2 + off[M365][None].repeat(
        base["tasmax"].shape[0] // 365, 0).reshape(-1, len(cells))
    hb = F.make_baseline(base)
    A = np.column_stack([np.ones(len(ptf)), ptf])
    nc = len(cells)

    # ---- fitted forced responses
    if cfg["tmode"] == "annual":
        tmid = (P["tasmax"].mean(1) + P["tasmin"].mean(1)) / 2
        bt = slope(A, tmid)                                       # (nc,)
        tshift = {v: np.broadcast_to(bt, (365, nc)) for v in ("tasmax", "tasmin")}
    elif cfg["tmode"] == "monthly":
        tshift = {v: W365 @ slope(A, monthly(P[v])) for v in ("tasmax", "tasmin")}   # (365, nc)
    if cfg["tmode"] == "feat" or cfg["pmode"] == "feat":
        # per cell & month: local = a + b1*T_ghg + b2*T_aer  (two forcing patterns)
        pc, tc = cfg["pc"], cfg["tc"]
        D = np.column_stack([np.ones(len(pc)), pc])
        DtD_inv_Dt = np.linalg.solve(D.T @ D + 1e-6 * np.eye(3), D.T)        # (3, P)
        def coefs(y):                                                         # y (P, 12, nc) -> (2, 365, nc)
            b = np.einsum("fp,pmc->fmc", DtD_inv_Dt, y)[1:]
            return np.einsum("dm,fmc->fdc", W365, b)
    if cfg["tmode"] == "feat":
        tB = {v: coefs(monthly(P[v])) for v in ("tasmax", "tasmin")}
    Pm = {v: monthly(P[v]) for v in ("tasmax", "tasmin")}           # (P, 12, nc)
    if cfg["vscale"]:
        g = {}
        for v in ("tasmax", "tasmin"):
            anom = P[v] - Pm[v][:, M365]
            sd = np.sqrt(np.stack([(anom[:, M365 == m] ** 2).mean(1) for m in range(12)], 1))
            g[v] = slope(A, np.log(sd + 1e-3))                       # (12, nc)
    L = int(cfg.get("tq", 0)); DQ = None
    if L:
        # quantile-dependent extra shift: slope on Tf of within-month order statistics, minus mean slope
        DQ = {}
        for v in ("tasmax", "tasmin"):
            out = []
            for m in range(12):
                S = np.sort(P[v][:, M365 == m], axis=1)
                pos = np.round(np.linspace(0, S.shape[1] - 1, L)).astype(int)
                bq = slope(A, S[:, pos])                              # (L, nc)
                out.append(bq - bq.mean(0, keepdims=True))
            DQ[v] = out
    if cfg["pmode"] == "scale":
        bp = slope(A, np.log(P["pr"].mean(1) + 1e-9))               # (nc,)
        pfac = np.broadcast_to(bp, (365, nc))
    elif cfg["pmode"] == "feat":
        pB = coefs(np.log(monthly(P["pr"]) + 1e-9))
    elif cfg["pmode"] in ("mscale", "qdm"):
        pfac = W365 @ slope(A, np.log(monthly(P["pr"]) + 1e-9))     # (365, nc)
    if cfg["pmode"] == "qdm":
        # extra change of the heavy-day share: slope of log(mean of top-5% days / mean) on Tf, annual
        top = np.quantile(P["pr"], 0.95, axis=1)                    # (P, nc)
        hv = np.where(P["pr"] >= top[:, None], P["pr"], np.nan)
        ratio = np.log(np.nanmean(hv, 1) + 1e-9) - np.log(P["pr"].mean(1) + 1e-9)
        bq = slope(A, ratio)                                        # (nc,)

    Y = len(tgt_tf)
    # re-centering: remove the analog-set mean of pool-year residuals about the fitted Tf line
    def resid(y):
        sh = y.shape; yy = y.reshape(sh[0], -1)
        return (yy - A @ np.linalg.lstsq(A, yy, rcond=None)[0]).reshape(sh)
    rct, rcp = float(cfg.get("rct", 0)), float(cfg.get("rcp", 0))
    RB = {}
    if rct:
        for v in ("tasmax", "tasmin"):
            res = resid(Pm[v])                                           # (P, 12, nc)
            RB[v] = rct * np.einsum("dm,ymc->ydc", W365, res[order[:, :K]].mean(1))
    RP = None
    if rcp:
        lres = resid(np.log(P["pr"].mean(1) + 1e-9))                     # (P, nc)
        RP = np.exp(-rcp * lres[order[:, :Kp]].mean(1))[:, None, :]       # (Y, 1, nc)
    acc = None
    for r in range(Kp):
        pidx = order[:, r]
        dT = (tgt_tf - ptf[pidx])                                   # (Y,)
        d = {}
        if r < K:
            for v in ("tasmax", "tasmin"):
                x = P[v][pidx]                                      # (Y, 365, nc)
                if cfg["vscale"]:
                    mu = Pm[v][pidx][:, M365]                       # (Y, 365, nc)
                    fac = np.exp((W365 @ g[v])[None] * dT[:, None, None])
                    x = mu + (x - mu) * np.clip(fac, 0.5, 2.0)
                if DQ is not None:
                    add = np.zeros_like(x)
                    for m in range(12):
                        dm = np.where(M365 == m)[0]; nd = len(dm)
                        u = np.argsort(np.argsort(x[:, dm], axis=1), axis=1) / (nd - 1) * (L - 1)
                        lo = np.minimum(np.floor(u).astype(int), L - 2); w = u - lo
                        tab = DQ[v][m]                                  # (L, nc)
                        ci = np.arange(x.shape[2])[None, None]
                        q = tab[lo, ci] * (1 - w) + tab[lo + 1, ci] * w
                        add[:, dm] = q * dT[:, None, None]
                    x = x + add
                if cfg["tmode"] == "feat":
                    dC = cfg["tc"] - cfg["pc"][pidx]                    # (Y, 2)
                    x = x + np.einsum("yf,fdc->ydc", dC, tB[v])
                else:
                    x = x + tshift[v][None] * dT[:, None, None]
                if v in RB:
                    x = x - RB[v]
                d[v] = x.reshape(Y * 365, -1)[:-1]
        x = P["pr"][pidx]
        if cfg["pmode"] == "feat":
            f = np.exp(np.einsum("yf,fdc->ydc", cfg["tc"] - cfg["pc"][pidx], pB))
        else:
            f = np.exp(pfac[None] * dT[:, None, None])
        if cfg["pmode"] == "qdm":
            # wet-day rank-dependent tilt: heavier days get exp(bq*dT * z), z in [-.5, 1] by rank
            q = np.argsort(np.argsort(x, axis=1), axis=1) / 364.0
            z = np.clip((q - 0.8) / 0.15, -0.5, 1.0)
            f = f * np.exp(bq[None, None] * dT[:, None, None] * z)
        if RP is not None:
            f = np.clip(f, 0.5, 2.0) * RP
        d["pr"] = (x * np.clip(f, 0.5, 2.0) if RP is None else x * f).reshape(Y * 365, -1)[:-1]
        if r < K:
            d["tas"] = (d["tasmax"] + d["tasmin"]) / 2 + np.tile(off[M365], (Y, 1))[:-1]
            idx = F._indices_for(d, hb, 2015)
        else:
            idx = F._indices_for(d, hb, 2015, only=F.PR_IDX)
        if acc is None:
            acc = {n: np.zeros_like(a) for n, a in idx.items()}
        for n in idx:
            acc[n] += idx[n]
    res = {n: acc[n] / (Kp if n in F.PR_IDX else K) for n in acc}

    if holdout == "ssp245":
        return bid, cells, {n: a.astype(np.float32) for n, a in res.items()}, None, time.time() - t0
    tpath = TRUTH_DIR / f"{holdout}_{cells[0]}_{nc}.npz"
    if tpath.exists():
        truth = dict(np.load(tpath))
    else:
        tr = {v: F.load_years(holdout, v, cells)[0].reshape(-1, nc)[:-1] for v in F.TVARS}
        tr["tas"] = (tr["tasmax"] + tr["tasmin"]) / 2 + np.tile(off[M365], (Y, 1))[:-1]
        truth = F._indices_for(tr, hb, 2015)
        TRUTH_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(tpath, **truth)
    return bid, cells, res, truth, time.time() - t0


def main():
    holdout = sys.argv[1]
    cfg = dict(tf="v1", K=50, Kp=50, tmode="annual", vscale=False, pmode="scale", nblocks=12, bsize=200, workers=6, tag="")
    for a in sys.argv[2:]:
        k, v = a.split("=", 1)
        cfg[k] = eval(v) if k not in ("tmode", "pmode", "tag", "tf", "comp") else v
    land = np.load(F.LAND / "land_index.npy")
    Kmax = max(cfg["K"], cfg["Kp"])
    pool, ptf, tgt_tf, _, order = F.analog_plan(holdout, Kmax, cfg["tf"], cfg.get("aw", 0.0))
    cfg["pc"], cfg["tc"] = F.LAST_COMPONENTS_TAU if cfg.get("comp") == "tau" else F.LAST_COMPONENTS
    if cfg.get("oracle"):
        # diagnostic only: target Tf = smoothed true global-mean tas of the holdout (lite)
        from climx_lab.analog import gmt
        from climx_lab.core import load_daily
        b, _, lat, _ = load_daily(holdout, "lite", ["tas"])
        g = gmt(b["tas"], lat); V = np.vander(np.linspace(-1, 1, len(g)), 4)
        tgt_tf = V @ np.linalg.lstsq(V, g, rcond=None)[0]
        order = np.argsort(np.abs(tgt_tf[:, None] - ptf[None]), axis=1)[:, :Kmax]
    starts = np.linspace(0, len(land) - cfg["bsize"], cfg["nblocks"]).astype(int)
    blocks = [np.arange(s, s + cfg["bsize"]) for s in starts]
    t0 = time.time()
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        out = list(ex.map(run_block, [(b, pool, ptf, tgt_tf, order, holdout, cfg, i) for i, b in enumerate(blocks)]))
    cells = np.concatenate([o[1] for o in out])
    pred = {n: np.concatenate([o[2][n] for o in out], 1) for n in INDEX_COLS}
    truth = {n: np.concatenate([o[3][n] for o in out], 1) for n in INDEX_COLS}
    tot, per = score(pred, truth, land[cells])
    desc = " ".join(f"{k}={cfg[k]}" for k in ("tf", "K", "Kp", "tmode", "vscale", "pmode")) + f" aw={cfg.get('aw', 0.0)} comp={cfg.get('comp', 'ghgaer')}" + (" ORACLE" if cfg.get("oracle") else "")
    line = (f"{holdout} {desc} {cfg['tag']} | score {tot:.4f} | " + " ".join(f"{k}:{v:+.3f}" for k, v in per.items())
            + f" | {(time.time()-t0)/60:.1f} min")
    print(line, flush=True)
    with open(REPO / "logs" / "exp_results.txt", "a") as fh:
        fh.write(line + "\n")
    np.savez_compressed(REPO / "cache" / f"exp_pred_{holdout}_{cfg['tag'] or 'x'}.npz", cells=cells, **pred)


if __name__ == "__main__":
    main()
