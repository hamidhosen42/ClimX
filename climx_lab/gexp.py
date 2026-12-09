"""GPU (MPS) experiment engine: analog emulator + torch indices over ALL land cells.

    python -m climx_lab.gexp HOLDOUT[,HOLDOUT...] key=val ...

Same model options as climx_lab.exp (tf, K, Kp, tmode, vscale, pmode, aw) plus chunk=2000.
Thresholds and truth indices are cached per chunk under cache/gexp/.
Prints the official-metric score on all scored land cells and appends to logs/gexp_results.txt.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

from climx_lab import full_pipeline as F
from climx_lab import tindex as TI
from climx_lab.core import INDEX_COLS, REPO
from climx_lab.exp import M365, W365, monthly, slope
from climx_lab.landscore import score

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
CACHE = REPO / "cache" / "gexp"


def chunk_inputs(cells, scns):
    """Load daily data for the chunk: {var: {scn: (ny, 365, C) float32}}, plus thresholds and tas offset."""
    data = {v: {s: F.load_years(s, v, cells)[0] for s in scns} for v in F.TVARS}
    off = F.tas_offset(cells)
    tp = CACHE / f"thr_{cells[0]}_{len(cells)}.npz"
    if tp.exists():
        thr = dict(np.load(tp))
    else:
        base = {v: data[v]["hist"].reshape(-1, len(cells)) for v in F.TVARS}
        base["tas"] = (base["tasmax"] + base["tasmin"]) / 2 + off[M365][None].repeat(
            base["tasmax"].shape[0] // 365, 0).reshape(-1, len(cells))
        hb = F.make_baseline(base)
        thr = TI.thresholds(hb)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(tp, **thr)
    return data, thr, off


def tt(a):
    return torch.as_tensor(np.ascontiguousarray(a), device=DEV)


def truth_chunk(h, cells, data, thr, off):
    p = CACHE / f"truth_{h}_{cells[0]}_{len(cells)}.npz"
    if p.exists():
        return dict(np.load(p))
    C = len(cells)
    d = {v: data[v][h].reshape(-1, C).copy() for v in F.TVARS}
    for v in d:
        d[v][-1] = np.nan
    tas = (d["tasmax"] + d["tasmin"]) / 2 + np.tile(off[M365], (86, 1))
    th = {k: tt(v) for k, v in thr.items()}
    out = TI.compute_all(tt(d["tasmax"]), tt(d["tasmin"]), tt(d["pr"]), tt(tas), th)
    res = {n: out[n].cpu().numpy() for n in INDEX_COLS}
    np.savez(p, **res)
    return res


SCN_ORDER = ("hist", "ssp126", "ssp370", "ssp585")
MAVG = np.zeros((365, 12), np.float32)
for _m in range(12):
    MAVG[M365 == _m, _m] = 1.0 / (M365 == _m).sum()


def to_gpu_all(data):
    """Stack all scenario years on the GPU once per chunk: {var: (R, 365, C)} and row offsets."""
    rows, off, start = {}, {}, 0
    for s in SCN_ORDER:
        off[s] = start; start += data["pr"][s].shape[0]
    ALL = {v: torch.cat([tt(data[v][s]) for s in SCN_ORDER], 0) for v in F.TVARS}
    return ALL, off


def _slope_t(tc, y):
    """tc (P,) centred predictor (torch), y (P, ...) -> slope (...)."""
    return torch.tensordot(tc, y, dims=([0], [0])) / (tc * tc).sum()


def predict_chunk(cfg, plan, cells, gall, thr, off):
    ALL, roff = gall
    pool, ptf, tgt_tf, order = plan
    K, Kp = cfg["K"], cfg["Kp"]
    C = len(cells)
    rows = torch.as_tensor([roff[s] + y - (F.HIST_FROM if s == "hist" else 2015) for s, y, _ in pool], device=DEV)
    G = {v: ALL[v][rows] for v in F.TVARS}                                    # (P, 365, C)
    Mv = tt(MAVG); W = tt(W365.astype(np.float32))
    tc = tt((ptf - ptf.mean()).astype(np.float32))
    mon = lambda x: torch.einsum("pdc,dm->pmc", x, Mv)
    tsh, tsh2, g = {}, None, None
    if cfg["tmode"] == "annual":
        bt = _slope_t(tc, (G["tasmax"].mean(1) + G["tasmin"].mean(1)) / 2)
        tsh = {v: bt.unsqueeze(0).expand(365, C) for v in ("tasmax", "tasmin")}
    elif cfg["tmode"] == "mquad":
        A2 = np.column_stack([np.ones(len(ptf)), ptf - ptf.mean(), (ptf - ptf.mean()) ** 2])
        Bm = tt(np.linalg.solve(A2.T @ A2, A2.T).astype(np.float32))         # (3, P)
        tsh2 = {}
        for v in ("tasmax", "tasmin"):
            b = torch.einsum("fp,pmc->fmc", Bm, mon(G[v]))
            tsh[v] = W @ b[1]; tsh2[v] = W @ b[2]
    else:
        for v in ("tasmax", "tasmin"):
            tsh[v] = W @ _slope_t(tc, mon(G[v]))
    if cfg["vscale"]:
        g = {}
        for v in ("tasmax", "tasmin"):
            anom = G[v] - mon(G[v])[:, tt(M365).long()]
            sd = torch.sqrt(mon(anom * anom))
            g[v] = W @ _slope_t(tc, torch.log(sd + 1e-3))
    if cfg["pmode"] == "scale":
        pf = _slope_t(tc, torch.log(G["pr"].mean(1).clamp(min=0) + 1e-9)).unsqueeze(0).expand(365, C)
    else:
        pf = W @ _slope_t(tc, torch.log(mon(G["pr"]).clamp(min=0) + 1e-9))
    # quantile-dependent forced change (QDM-like): per month m and quantile level k, slope of the
    # within-month k-th order statistic on Tf, minus the mean slope (mean change is in tsh)
    L = cfg.get("tq", 0)
    DQ = None
    if L:
        DQ = {}
        for v in ("tasmax", "tasmin"):
            out = []
            for m in range(12):
                dm = torch.as_tensor(np.where(M365 == m)[0], device=DEV)
                S = torch.sort(G[v][:, dm, :], dim=1).values                   # (P, nd, C)
                pos = torch.as_tensor(np.round(np.linspace(0, len(dm) - 1, L)).astype(int), device=DEV)
                bq = _slope_t(tc, S[:, pos, :])                                # (L, C)
                out.append(bq - bq.mean(0, keepdim=True))
            DQ[v] = out
        MDAYS = [torch.as_tensor(np.where(M365 == m)[0], device=DEV) for m in range(12)]
    # re-centering: remove the analog-set mean of pool-year residuals about the fitted Tf line
    rct, rcp = float(cfg.get("rct", 0)), float(cfg.get("rcp", 0))
    RB = {}
    if rct:
        oK = torch.as_tensor(order[:, :K], device=DEV)
        for v in ("tasmax", "tasmin"):
            mm = mon(G[v])
            res = mm - mm.mean(0, keepdim=True) - _slope_t(tc, mm).unsqueeze(0) * tc.view(-1, 1, 1)
            RB[v] = rct * torch.einsum("dm,ymc->ydc", W, res[oK].mean(1))      # (Y, 365, C)
    RP = None
    if rcp:
        oP = torch.as_tensor(order[:, :Kp], device=DEV)
        lm = torch.log(G["pr"].mean(1).clamp(min=0) + 1e-9)
        lres = lm - lm.mean(0, keepdim=True) - _slope_t(tc, lm).unsqueeze(0) * tc.view(-1, 1)
        RP = torch.exp(-rcp * lres[oP].mean(1)).unsqueeze(1)                   # (Y, 1, C)
    th = {k: tt(v) for k, v in thr.items()}
    offd = tt(np.tile(off[M365], (86, 1)).astype(np.float32))
    midx = tt(M365).long()
    Y = len(tgt_tf)
    c0 = ptf.mean()
    acc = None
    for r in range(Kp):
        pidx = torch.as_tensor(order[:, r], device=DEV)
        dT = tt((tgt_tf - ptf[order[:, r]]).astype(np.float32)).view(Y, 1, 1)
        d = {}
        if r < K:
            if tsh2 is not None:
                dT2 = tt(((tgt_tf - c0) ** 2 - (ptf[order[:, r]] - c0) ** 2).astype(np.float32)).view(Y, 1, 1)
            for v in ("tasmax", "tasmin"):
                x = G[v][pidx]                                               # (Y, 365, C)
                if g is not None:
                    mu = torch.einsum("ydc,dm->ymc", x, Mv)[:, midx]
                    x = mu + (x - mu) * torch.clamp(torch.exp(g[v].unsqueeze(0) * dT), 0.5, 2.0)
                if DQ is not None:
                    add = torch.zeros_like(x)
                    for m in range(12):
                        dm = MDAYS[m]; nd = len(dm)
                        Xm = x[:, dm, :]
                        u = torch.argsort(torch.argsort(Xm, dim=1), dim=1).float() / (nd - 1) * (L - 1)
                        lo = u.floor().long().clamp(max=L - 2); w = u - lo
                        tab = DQ[v][m].unsqueeze(0).expand(Y, L, C)
                        q = torch.gather(tab, 1, lo) * (1 - w) + torch.gather(tab, 1, lo + 1) * w
                        add[:, dm, :] = q * dT
                    x = x + add
                x = x + tsh[v].unsqueeze(0) * dT
                if v in RB:
                    x = x - RB[v]
                if tsh2 is not None:
                    x = x + tsh2[v].unsqueeze(0) * dT2
                d[v] = x.reshape(Y * 365, C)
        x = G["pr"][pidx] * torch.clamp(torch.exp(pf.unsqueeze(0) * dT), 0.5, 2.0)
        if RP is not None:
            x = x * RP
        d["pr"] = x.reshape(Y * 365, C)
        for v in d:
            d[v][-1] = float("nan")
        if r < K:
            tas = (d["tasmax"] + d["tasmin"]) / 2 + offd
            idx = TI.compute_all(d["tasmax"], d["tasmin"], d["pr"], tas, th)
        else:
            idx = TI.compute_all(None, None, d["pr"], None, th, only=F.PR_IDX)
        if acc is None:
            acc = {n: torch.zeros_like(a, dtype=torch.float32) for n, a in idx.items()}
        for n in idx:
            acc[n] += idx[n]
    return {n: (acc[n] / (Kp if n in F.PR_IDX else K)).cpu().numpy() for n in acc}


def fixed_order(cfg, pool, ptf, tgt_tf, order):
    """mode='analog' (default): per-target-year nearest analogs.
    mode='fixed': the same Kmax pool years for every target year (no year-to-year sampling noise);
                  chosen nearest to the target's mean Tf (fcentre='mean') or 'mid' of its range.
    mode='fixedhist': the same, restricted to historical pool years."""
    mode = cfg.get("mode", "analog")
    if mode == "analog":
        return order
    Kmax = order.shape[1]
    cand = np.arange(len(pool))
    if mode == "fixedhist":
        cand = np.array([i for i, p in enumerate(pool) if p[0] == "hist"])
    centre = tgt_tf.mean() if cfg.get("fcentre", "mean") == "mean" else (tgt_tf.min() + tgt_tf.max()) / 2
    sel = cand[np.argsort(np.abs(ptf[cand] - centre))][:Kmax]
    if len(sel) < Kmax:                                     # cycle if fewer candidates than realizations
        sel = np.resize(sel, Kmax)
    return np.broadcast_to(sel, (len(tgt_tf), Kmax)).copy()


def parse(argv):
    cfg = dict(tf="ghgso2", K=50, Kp=150, tmode="monthly", vscale=False, pmode="scale", aw=0.0, chunk=1000, sub=1, tag="")
    for a in argv:
        k, v = a.split("=", 1)
        cfg[k] = v if k in ("tf", "tmode", "pmode", "tag", "mode", "fcentre") else eval(v)
    return cfg


def run(holdouts, cfg, save=False):
    land = np.load(F.LAND / "land_index.npy")
    plans = {}
    for h in holdouts:
        pool, ptf, tgt_tf, _, order = F.analog_plan(h, max(cfg["K"], cfg["Kp"]), cfg["tf"], cfg["aw"], cfg.get("tw", 0.0))
        order = fixed_order(cfg, pool, ptf, tgt_tf, order)
        plans[h] = (pool, ptf, tgt_tf, order)
    pred = {h: {n: np.zeros((86, len(land)), np.float32) for n in INDEX_COLS} for h in holdouts}
    truth = {h: {n: np.zeros((86, len(land)), np.float32) for n in INDEX_COLS} for h in holdouts}
    t0 = time.time()
    starts = list(range(0, len(land), cfg["chunk"]))[::cfg["sub"]]
    used = []
    for j, i in enumerate(starts):
        cells = np.arange(i, min(i + cfg["chunk"], len(land)))
        used.append(cells)
        data, thr, off = chunk_inputs(cells, SCN_ORDER)
        trs = {h: truth_chunk(h, cells, data, thr, off) for h in holdouts}
        gall = to_gpu_all(data)
        del data
        for h in holdouts:
            pr = predict_chunk(cfg, plans[h], cells, gall, thr, off)
            for n in INDEX_COLS:
                pred[h][n][:, cells] = pr[n]; truth[h][n][:, cells] = trs[h][n]
        del gall
        torch.mps.empty_cache()
        print(f"  chunk {j + 1}/{len(starts)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    res = {}
    cs = np.concatenate(used)
    for h in holdouts:
        tot, per = score({n: a[:, cs] for n, a in pred[h].items()}, {n: a[:, cs] for n, a in truth[h].items()}, land[cs])
        desc = " ".join(f"{k}={cfg[k]}" for k in ("tf", "K", "Kp", "tmode", "vscale", "pmode", "aw")) + f" mode={cfg.get('mode', 'analog')} tw={cfg.get('tw', 0.0)} tq={cfg.get('tq', 0)} rct={cfg.get('rct', 0)} rcp={cfg.get('rcp', 0)}"
        line = f"{h} {desc} {cfg['tag']} | {'FULL' if cfg['sub'] == 1 else 'SUB' + str(cfg['sub'])} {tot:.4f} | " + " ".join(f"{k}:{v:+.3f}" for k, v in per.items())
        print(line, flush=True)
        with open(REPO / "logs" / "gexp_results.txt", "a") as fh:
            fh.write(line + "\n")
        res[h] = (tot, per)
        if save:
            np.savez_compressed(CACHE / f"pred_{h}_{cfg['tag'] or 'x'}.npz", **pred[h])
    return res


if __name__ == "__main__":
    run(sys.argv[1].split(","), parse(sys.argv[2:]), save=True)
