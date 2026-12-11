"""v5 analog emulator, CPU torch, multi-process (no GPU).

Daily fields -> 15 indices per realization -> unweighted mean over realizations.
Adds to v3: (a) energy-balance Tf with taus/hist weighting options, (b) an extra forced pattern for the part of
the (2-yr smoothed) global SO2 forcing orthogonal to Tf, (c) trend shrink, (d) partial re-centring of the analog
set, (e) same-year templates from training SSPs for the first years after the 2015 branch (fixed fraction).
Ideas (b)-(e) follow the public MIT-licensed notebook arsen123/climx-native-gmst-analog-emulator; code is our own.

    python -m climx_lab.v5 cv  ssp126,ssp370 TAG key=val ...
    python -m climx_lab.v5 run NAME key=val ...            (ssp245, all land cells, resumable)
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
from climx_lab import full_pipeline as F, tindex as TI
from climx_lab.core import INDEX_COLS, REPO, annual_forcings, load_daily, annual_aerosol_maps, open_forcings
from climx_lab.analog import erf_table, gmt
from climx_lab.exp import M365, W365
from climx_lab.landscore import score
G1 = REPO / "cache" / "gexp"
SSPS = ("ssp126", "ssp370", "ssp585")
DEF = dict(taus=(8., 400.), tw=0.5, K=100, Kp=200, vscale=1, so2=0.0, tshrink=1.0, rct=0.0, rcp=0.0,
           same=0.0, sdec=1.5, resid=0.0, rdec=3.0, pso2=0.0, psmooth=0, qdm=0, qs=0.8, qc=0.5, qeps=0.1, wd=0.0, pw=1, rso2=0.0, rL=1500., mrc=0.0, minf=1.0, tqm=0.0)
QLV = (.3, .5, .7, .8, .9, .95, .98, .995)
TLV = (.02, .05, .1, .25, .5, .75, .9, .95, .98)
MIDD = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) - np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) / 2

def conv(x, tau):
    a = np.exp(-1 / tau); y = np.zeros_like(x); s = 0.0
    for i in range(len(x)):
        s = a * s + (1 - a) * x[i]; y[i] = s
    return y

_c = {}
def gstate():
    if not _c:
        fh = annual_forcings("hist", "lite"); ref = fh.iloc[0]
        hb, _, lat, _ = load_daily("hist", "lite", ["tas"]); _c["gh"] = gmt(hb["tas"], lat)
        for s in SSPS:
            b, _, _, _ = load_daily(s, "lite", ["tas"]); _c["g_" + s] = gmt(b["tas"], lat)
        for s in SSPS + ("ssp245",):
            _c["f_" + s] = erf_table(pd.concat([fh, annual_forcings(s, "lite")]), ref)
        _c["n"] = len(fh); _c["y0"] = int(fh.index[0])
    return _c

def plan(target, cfg):
    c = gstate(); n = c["n"]; train = [s for s in SSPS if s != target]
    des = lambda s: np.column_stack([np.ones(n + 86)] + [conv(c["f_" + s][k].values, t) for t in cfg["taus"] for k in ("ghg", "SO2")])
    D = {s: des(s) for s in train + [target]}
    X = np.concatenate([D[train[0]][:n]] + [D[s][n:] for s in train])
    y = np.concatenate([c["gh"]] + [c["g_" + s] for s in train]); ym = y.mean()
    b = np.linalg.solve(X.T @ X + 1e-3 * np.diag([0] + [1] * (X.shape[1] - 1)), X.T @ (y - ym))
    T = {s: D[s] @ b + ym for s in D}
    h0 = F.HIST_FROM - c["y0"]
    pool = [("hist", F.HIST_FROM + i) for i in range(n - h0)] + [(s, 2015 + i) for s in train for i in range(86)]
    ptf = np.concatenate([T[train[0]][h0:n]] + [T[s][n:] for s in train])
    ttf = T[target][n:].copy()
    if cfg.get("oracle") and target != "ssp245":                       # CV diagnostic only: true smoothed GMST
        g = c["g_" + target]; ttf = np.convolve(np.pad(g, 5, mode="edge"), np.ones(11) / 11, "valid")
    r = np.mean([c["g_" + s] - T[s][n:] for s in train], 0)
    r = np.convolve(np.pad(r, 2, mode="edge"), [.05, .25, .4, .25, .05], "valid")
    ttf = ttf + cfg["resid"] * r * np.exp(-np.arange(86) / cfg["rdec"])
    e = {s: conv(c["f_" + s]["SO2"].values, 2.0) for s in D}
    pe = np.concatenate([e[train[0]][h0:n]] + [e[s][n:] for s in train])
    A = np.column_stack([np.ones(len(ptf)), ptf]); q = np.linalg.lstsq(A, pe, rcond=None)[0]
    pe = pe - A @ q; te = e[target][n:] - q[0] - q[1] * ttf
    py = np.array([p[1] for p in pool]); ty = 2015 + np.arange(86)
    dist = np.abs(ttf[:, None] - ptf[None]) / ptf.std() + cfg["tw"] * np.abs(ty[:, None] - py[None]) / py.std()
    M = max(cfg["K"], cfg["Kp"]); near = np.argsort(dist, 1)[:, :M]
    order = near.copy()
    for i in range(86):                                     # same-year templates: fixed, evenly spaced fraction
        fr = cfg["same"] * np.exp(-i / cfg["sdec"])
        S = [j for j, p in enumerate(pool) if p[0] != "hist" and p[1] == ty[i]]
        slots = [k for k in range(M) if int((k + 1) * fr + 1e-9) > int(k * fr + 1e-9)]
        oth = [j for j in near[i] if j not in S]
        oth = (oth + [j for j in np.argsort(dist[i]) if j not in S and j not in set(oth)])[:M] if slots else list(near[i])
        si = set(slots); o = []; a = 0
        for k in range(M):
            if k in si: o.append(S[len([z for z in slots if z < k]) % len(S)])
            else: o.append(oth[a]); a += 1
        order[i] = o
    # optional kernel weights per slot: exp(-dist/wd); same-year slots get the mean weight of the others
    wts = np.ones(order.shape)
    if cfg["wd"] > 0:
        for i in range(86):
            S = set(j for j, p in enumerate(pool) if p[0] != "hist" and p[1] == ty[i])
            ns = np.array([j not in S for j in order[i]])
            w = np.exp(-(dist[i, order[i]] - dist[i, order[i]].min()) / cfg["wd"])
            w[~ns] = w[:cfg["K"]][ns[:cfg["K"]]].mean(); wts[i] = np.round(4 * w)   # integer repeat counts
    # (a repeat count n means that realization appears n times; the index maps are then an unweighted mean)
    aer = None
    if cfg["rso2"]:
        hm = annual_aerosol_maps("hist")
        cv2 = lambda a: np.apply_along_axis(lambda v: conv(v, 2.0), 0, a)
        sm = {s: cv2(np.concatenate([hm, annual_aerosol_maps(s)]))[n:] for s in train + [target]}
        pm_ = np.concatenate([cv2(hm)[h0:n]] + [sm[s] for s in train]); aer = (pm_, sm[target])
    return pool, ptf, pe, ttf, te, order, near, wts, aer

@torch.no_grad()
def predict(cells, sel, cfg, pl, target):
    pool, ptf, pe, ttf, te, order, near, wts, aer = pl
    if cfg.get("half") is not None:                                   # diagnostic: keep only odd/even slots
        wts = wts.copy(); wts[:, (np.arange(wts.shape[1]) % 2) != cfg["half"]] = 0
    wT = wts[:, :cfg['K']] / wts[:, :cfg['K']].sum(1, keepdims=True); wP = (wts if cfg['pw'] else (wts > 0).astype(float) if cfg.get('half') is not None else np.ones_like(wts))[:, :cfg['Kp']]; wP = wP / wP.sum(1, keepdims=True)
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a, np.float32))
    scns = ["hist"] + [s for s in SSPS if s != target]
    data = {v: {s: F.load_years(s, v, cells)[0][:, :, sel] for s in scns} for v in F.TVARS}
    G = {v: t(np.concatenate([data[v][s] for s in scns])) for v in F.TVARS}   # same order as pool
    off = F.tas_offset(cells)[:, sel]
    z = np.load(G1 / f"thr_{cells[0]}_{len(cells)}.npz") if (G1 / f"thr_{cells[0]}_{len(cells)}.npz").exists() else None
    if z is None:
        base = {v: data[v]["hist"].reshape(-1, len(sel)) for v in F.TVARS}
        base["tas"] = (base["tasmax"] + base["tasmin"]) / 2 + np.tile(off[M365], (base["pr"].shape[0] // 365, 1))
        thr = TI.thresholds(F.make_baseline(base)); th = {k: t(a) for k, a in thr.items()}
    else:
        th = {k: t(z[k][:, sel]) for k in z.files}
    del data
    C = len(sel); Y = 86; K, Kp = cfg["K"], cfg["Kp"]; W = t(W365); midx = torch.as_tensor(M365)
    Mv = torch.zeros(365, 12); Mv[torch.arange(365), midx] = 1; Mv = Mv / Mv.sum(0)
    mon = lambda x: torch.einsum("pdc,dm->pmc", x, Mv)
    tc = t(ptf - ptf.mean()); ze = t(pe); st = (tc * tc).sum(); se = (ze * ze).sum()
    sl = lambda y, p, s: torch.tensordot(p, y - y.mean(0), dims=([0], [0])) / s
    B, E, V, R, MR, INF = {}, {}, {}, {}, {}, {}
    if aer is not None:
        ds_ = open_forcings("ssp245"); la, lo = np.deg2rad(ds_.lat.values), np.deg2rad(ds_.lon.values)
        from climx_lab.landscore import _lats
        gi = np.load(F.LAND / "land_index.npy")[cells[sel]]
        cla, clo = np.deg2rad(_lats[gi // 288]), np.deg2rad((gi % 288) * 1.25)
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        cosd = np.sin(cla)[:, None] * np.sin(LA.ravel())[None] + np.cos(cla)[:, None] * np.cos(LA.ravel())[None] * np.cos(clo[:, None] - LO.ravel()[None])
        dkm = 6371 * np.arccos(np.clip(cosd, -1, 1))
        kw = np.exp(-0.5 * (dkm / cfg["rL"]) ** 2) * np.cos(LA.ravel())[None]; kw /= kw.sum(1, keepdims=True)
        lp_ = aer[0].reshape(len(aer[0]), -1) @ kw.T; lt_ = aer[1].reshape(86, -1) @ kw.T     # (P,C), (Y,C)
        g_ = lp_.std() + 1e-30; lp_, lt_ = lp_ / g_, lt_ / g_
        A_ = np.column_stack([np.ones(len(ptf)), ptf]); q_ = np.linalg.lstsq(A_, lp_, rcond=None)[0]
        zl = lp_ - A_ @ q_; tl = lt_ - np.column_stack([np.ones(86), ttf]) @ q_
        sc_ = zl.std(0) + 1e-30; zl, tl = t(zl / sc_), t(tl / sc_); sl2 = (zl * zl).sum(0)
    for v in ("tasmax", "tasmin"):
        m = mon(G[v]); B[v] = sl(m, tc, st); E[v] = cfg["so2"] * sl(m, ze, se)
        if aer is not None:
            mm = m - m.mean(0); E[v + "_l"] = cfg["rso2"] * torch.einsum("pc,pmc->mc", zl, mm) / sl2
        anom = G[v] - m[:, midx]; wv = mon(anom * anom); ls = torch.log(torch.sqrt(wv) + 1e-3); V[v] = W @ sl(ls, tc, st); del anom
        res = m - m.mean(0) - B[v] * tc.view(-1, 1, 1) - E[v] * ze.view(-1, 1, 1)
        if cfg["rct"]: R[v] = cfg["rct"] * torch.einsum("dm,ymc->ydc", W, res[torch.as_tensor(near[:, :K].copy())].mean(1))
        if cfg["mrc"]:      # per-realization removal of a fraction of the analog year's own monthly-mean residual
            a_ = cfg["mrc"]; sm_ = res[torch.as_tensor(near[:, :K].copy())].mean(1)          # (Y,12,C) analog-set mean
            MR[v] = (res, sm_)
            VI = ((res - res.mean(0)) ** 2).mean(0); WV = wv.mean(0)
            INF[v] = W @ torch.sqrt(1 + cfg["minf"] * (1 - (1 - a_) ** 2) * VI / WV.clamp(min=1e-6))         # (365,C) variance-preserving inflation
    TQ = {}
    QDT = [(torch.as_tensor(np.where(W365[:, m] > 0)[0]), t(W365[W365[:, m] > 0, m]).view(1, -1, 1)) for m in range(12)]
    if cfg["tqm"]:
        lvt = torch.tensor(TLV); pmt = float(ptf.mean())
        for v in ("tasmax", "tasmin"):
            Q = torch.empty(G[v].shape[0], 12, len(TLV), C)
            for m in range(12):
                dd = torch.as_tensor((np.arange(int(MIDD[m]) - 30, int(MIDD[m]) + 31)) % 365)
                Q[:, m] = torch.quantile(G[v][:, dd], lvt, dim=1).permute(1, 0, 2)
            Bq = sl(Q, tc, st); TQ[v] = (Q.mean(0), Bq, Bq - B[v][:, None]); del Q
    lp = torch.log(G["pr"].mean(1).clamp(min=0) + 1e-9); bp = sl(lp, tc, st); ep = cfg["pso2"] * sl(lp, ze, se); RP = None
    if cfg["rcp"]:
        res = lp - lp.mean(0) - bp * tc.view(-1, 1) - ep * ze.view(-1, 1)
        RP = torch.exp(-cfg["rcp"] * res[torch.as_tensor(near[:, :Kp].copy())].mean(1)).unsqueeze(1)
    if cfg["qdm"]:
        # monthly (+/-30 day) daily-pr quantiles per pool year, regressed on Tf (quantile-delta mapping)
        lv = torch.tensor(QLV); Pn = G["pr"].shape[0]
        Q = torch.empty(Pn, 12, len(QLV), C)
        for m in range(12):
            dd = torch.as_tensor((np.arange(int(MIDD[m]) - 30, int(MIDD[m]) + 31)) % 365)
            Q[:, m] = torch.quantile(G["pr"][:, dd] * 86400.0, lv, dim=1).permute(1, 0, 2)
        Qm = Q.mean(0); Bq = sl(Q, tc, st)                                   # (12, L, C)
        pm = float(ptf.mean())
        Wn = torch.zeros(Y, Pn)
        for i in range(Y): Wn[i, torch.as_tensor(near[i, :Kp].copy())] = 1.0 / Kp
        gn = torch.as_tensor((Wn.numpy() @ ptf).astype(np.float32))           # mean Tf of the analog set
        QC = cfg["qc"] * (torch.einsum("yp,pmlc->ymlc", Wn, Q) - Qm[None] - Bq[None] * (gn - pm).view(Y, 1, 1, 1))
        del Q
        QD = [(torch.as_tensor(np.where(W365[:, m] > 0)[0]), t(W365[W365[:, m] > 0, m]).view(1, -1, 1)) for m in range(12)]
    offd = t(np.tile(off[M365], (Y, 1))); acc = None
    for r in range(Kp):
        if cfg.get("half") is not None and r % 2 != cfg["half"]: continue
        ix = order[:, r]; p = torch.as_tensor(ix.copy())
        dT = t(ttf - ptf[ix]).view(Y, 1, 1); dE = t(te - pe[ix]).view(Y, 1, 1); d = {}
        if r < K:
            for v in ("tasmax", "tasmin"):
                x = G[v][p]
                if cfg["vscale"] or v in MR:
                    mu = mon(x)[:, midx]; f_ = torch.exp(V[v] * dT).clamp(.5, 2) if cfg["vscale"] else 1.0
                    if v in MR: f_ = f_ * INF[v]
                    x = mu + (x - mu) * f_
                if v in MR:
                    x = x - cfg["mrc"] * torch.einsum("dm,ymc->ydc", W, MR[v][0][p] - MR[v][1])
                x = x + cfg["tshrink"] * ((W @ B[v]) * dT + (W @ E[v]) * dE)
                if v in TQ:         # quantile-dependent extra shift: (q-slope - mean slope) * dT, interpolated in x
                    Qm_, Bq_, Dq_ = TQ[v]; gs = t(ptf[ix] - pmt).view(Y, 1, 1); xo = G[v][p]; xa = torch.zeros_like(x)
                    for m in range(12):
                        dm, wm = QDT[m]
                        ks = torch.cummax(Qm_[m][None] + Bq_[m][None] * gs, 1).values              # (Y, L, C)
                        dl = cfg["tqm"] * cfg["tshrink"] * Dq_[m][None] * dT                       # (Y, L, C)
                        xx = xo[:, dm]; f = dl[:, :1].expand_as(xx).clone()
                        for j in range(len(TLV) - 1):
                            k0 = ks[:, j:j + 1]; dk = (ks[:, j + 1:j + 2] - k0).clamp(min=1e-4)
                            f += (dl[:, j + 1:j + 2] - dl[:, j:j + 1]) * ((xx - k0) / dk).clamp(0, 1)
                        xa[:, dm] += wm * f
                    x = x + xa
                if aer is not None: x = x + (W @ E[v + "_l"]) * (tl - zl[p]).view(Y, 1, C)
                if v in R: x = x - R[v]
                d[v] = x.reshape(Y * 365, C)
        if cfg["qdm"]:
            gs = t(ptf[ix] - pm).view(Y, 1, 1); gt = gs + cfg["qs"] * dT
            xr = G["pr"][p] * 86400.0; x = torch.zeros_like(xr); e = cfg["qeps"]
            for m in range(12):
                dm, wm = QD[m]
                ks = torch.cummax((Qm[m][None] + Bq[m][None] * gs + QC[:, m]).clamp(min=0), 1).values   # (Y, L, C)
                kt = (Qm[m][None] + Bq[m][None] * gt).clamp(min=0)
                rr = ((kt + e) / (ks + e)).clamp(0.2, 5.0)
                xx = xr[:, dm]; f = rr[:, :1].expand_as(xx).clone()
                for j in range(len(QLV) - 1):
                    k0 = ks[:, j:j + 1]; dk = (ks[:, j + 1:j + 2] - k0).clamp(min=1e-6)
                    f += (rr[:, j + 1:j + 2] - rr[:, j:j + 1]) * ((xx - k0) / dk).clamp(0, 1)
                x[:, dm] += wm * xx * f
            x = x / 86400.0
        else:
            x = G["pr"][p] * torch.exp(bp * dT + ep * dE).clamp(.5, 2)
            if RP is not None: x = x * RP
        d["pr"] = x.reshape(Y * 365, C)
        for v in d: d[v][-1] = float("nan")
        if r < K: o = TI.compute_all(d["tasmax"], d["tasmin"], d["pr"], (d["tasmax"] + d["tasmin"]) / 2 + offd, th)
        else: o = TI.compute_all(None, None, d["pr"], None, th, only=F.PR_IDX)
        if acc is None: acc = {n: torch.zeros(Y, C) for n in o}
        for n in o: acc[n] += o[n] * t((wP if n in F.PR_IDX else wT)[:, r]).view(Y, 1)
    return {n: acc[n].numpy() for n in acc}

def job(a):
    torch.set_num_threads(2); start, ncell, stride, off, cfg, pl, target = a
    cells = np.arange(start, start + ncell); sel = np.arange(off, ncell, stride)
    return start, cells[sel], predict(cells, sel, cfg, pl, target)

def parse(av):
    c = dict(DEF)
    for a in av:
        k, v = a.split("=", 1); c[k] = eval(v)
    return c

def main():
    land = np.load(F.LAND / "land_index.npy"); mode = sys.argv[1]
    if mode == "cv":
        hs, tag = sys.argv[2].split(","), sys.argv[3]; cfg = parse(sys.argv[4:])
        st = int(cfg.get("stride", 8)); starts = [i for i in range(0, len(land), 3000)]
        only = cfg.get("only")
        pls = {h: plan(h, cfg) for h in hs}; t0 = time.time()
        with ProcessPoolExecutor(int(cfg.get("workers", 5))) as ex:
            for h in hs:
                fs = [ex.submit(job, (i, min(1000, len(land) - i), st, 3, cfg, pls[h], h)) for i in starts]
                P, T, cs = [], [], []
                for f in fs:
                    s0, c, p = f.result(); z = np.load(G1 / f"truth_{h}_{s0}_{min(1000, len(land) - s0)}.npz")
                    P.append(p); T.append({n: z[n][:, c - s0] for n in INDEX_COLS}); cs.append(c)
                cs = np.concatenate(cs); cat = lambda L: {n: np.concatenate([q[n] for q in L], 1) for n in INDEX_COLS}
                tot, per = score(cat(P), cat(T), land[cs])
                (REPO / "cache" / "v5cv").mkdir(exist_ok=True)
                np.savez(REPO / "cache" / "v5cv" / f"{tag}_{h}.npz", cells=land[cs], **{"P_" + n: a for n, a in cat(P).items()}, **{"T_" + n: a for n, a in cat(T).items()})
                line = f"{h} {tag} | {tot:.4f} n={len(cs)} {time.time()-t0:.0f}s | " + " ".join(f"{k}:{v:+.3f}" for k, v in per.items())
                print(line, flush=True); open(REPO / "logs" / "v5_results.txt", "a").write(line + f" || {sys.argv[4:]}\n")
    else:
        name = sys.argv[2]; cfg = parse(sys.argv[3:]); bd = REPO / "cache" / "v5" / name; bd.mkdir(parents=True, exist_ok=True)
        pl = plan("ssp245", cfg); bs = int(cfg.get("block", 500)); t0 = time.time()
        blocks = [(i, min(bs, len(land) - i)) for i in range(0, len(land), bs)]
        todo = [b for b in blocks if not (bd / f"{b[0]}.npz").exists()]; print(cfg, "todo", len(todo), "of", len(blocks), flush=True)
        with ProcessPoolExecutor(int(cfg.get("workers", 5))) as ex:
            fs = [ex.submit(job, (i, n, 1, 0, cfg, pl, "ssp245")) for i, n in todo]
            for j, f in enumerate(as_completed(fs)):
                s0, _, p = f.result(); np.savez(bd / f"tmp_{s0}.npz", **p); os.replace(bd / f"tmp_{s0}.npz", bd / f"{s0}.npz")
                print(f"  block {j+1}/{len(todo)} elapsed {(time.time()-t0)/60:.1f} min", flush=True)
        out = {n: np.zeros((86, len(land)), np.float32) for n in INDEX_COLS}
        for s0, n in blocks:
            z = np.load(bd / f"{s0}.npz")
            for k in INDEX_COLS: out[k][:, s0:s0 + n] = z[k]
        np.savez_compressed(REPO / "submissions" / f"{name}_land.npz", land=land, **out); print("saved", name, flush=True)

if __name__ == "__main__":
    main()
