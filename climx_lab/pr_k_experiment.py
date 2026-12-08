"""Precip indices vs number of analog realizations K, on a few land-cell blocks (CV target ssp370)."""
import sys, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from climx_lab import full_pipeline as F
from src import indices_xclim as I

PR_IDX = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
CHECK = [25, 50, 100, 150, 200, 10**9]

def pr_indices(pr, hb):
    keep = {n: f for n, f in I.SELECTED_INDICES.items() if n in PR_IDX}
    old = I.SELECTED_INDICES
    I.SELECTED_INDICES = keep
    try:
        tx = np.full_like(pr, 280.0)
        return F._indices_for({"tasmax": tx, "tasmin": tx - 10, "pr": pr, "tas": tx - 5}, hb, 2015)
    finally:
        I.SELECTED_INDICES = old

def run(args):
    cells, pool, ptf, tgt_tf, order, shift = args
    t0 = time.time()
    data = {v: {s: F.load_years(s, v, cells) for s in ["hist", *sorted({p[0] for p in pool if p[0] != "hist"})]} for v in F.TVARS}
    P = np.stack([data["pr"][s][0][y - data["pr"][s][1][0]] for s, y, _ in pool])
    A = np.column_stack([np.ones(len(ptf)), ptf])
    bp = np.linalg.lstsq(A, np.log(P.mean(1) + 1e-9), rcond=None)[0][1]
    base = {v: data[v]["hist"][0].reshape(-1, len(cells)) for v in F.TVARS}
    base["tas"] = (base["tasmax"] + base["tasmin"]) / 2
    hb = F.make_baseline(base)
    Y = len(tgt_tf); acc = None; outs = {}
    for k in range(order.shape[1]):
        pidx = order[:, k]
        x = P[pidx]
        if shift:
            x = x * np.clip(np.exp(bp[None] * (tgt_tf - ptf[pidx])[:, None]), 0.5, 2.0)[:, None]
        idx = pr_indices(x.reshape(Y * 365, -1)[:-1], hb)
        acc = idx if acc is None else {n: acc[n] + idx[n] for n in acc}
        if k + 1 in CHECK or k + 1 == order.shape[1]:
            outs[k + 1] = {n: acc[n] / (k + 1) for n in acc}
    tr = F.load_years("ssp370", "pr", cells)[0].reshape(-1, len(cells))[:-1]
    truth = pr_indices(tr, hb)
    return cells, outs, truth, time.time() - t0

if __name__ == "__main__":
    shift = len(sys.argv) < 2 or sys.argv[1] != "noshift"
    land = np.load(F.LAND / "land_index.npy")
    pool, ptf, tgt_tf, _, _ = F.analog_plan("ssp370", 50)
    order = np.argsort(np.abs(tgt_tf[:, None] - ptf[None]), axis=1)          # all pool years
    starts = np.linspace(0, len(land) - 400, 6).astype(int)
    blocks = [np.arange(s, s + 400) for s in starts]
    res = []
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(run, [(b, pool, ptf, tgt_tf, order, shift) for b in blocks]):
            res.append(r); print(f"block done {r[3]:.0f}s", flush=True)
    from climx_lab.landscore import score
    cells = np.concatenate([r[0] for r in res])
    truth = {n: np.concatenate([r[2][n] for r in res], 1) for n in PR_IDX}
    for K in sorted(res[0][1]):
        pred = {n: np.concatenate([r[1][K][n] for r in res], 1) for n in PR_IDX}
        tot, per = score(pred, truth, land[cells], PR_IDX)
        print(f"K={K:4d} shift={shift} prmean={tot:+.4f}", " ".join(f"{k}:{v:+.3f}" for k, v in per.items()), flush=True)
