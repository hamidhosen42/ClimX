"""Fast official-metric scorer on land-cell arrays (86, n_land), matching rnNSE.score."""
import numpy as np
import rnNSE
from climx_lab.core import INDEX_COLS

_rm, _lats = rnNSE._decode_mask()

def prep(land):
    reg = _rm.reshape(-1)[land]
    w = np.cos(np.deg2rad(_lats))[land // 288]
    return reg, w

def score_one(p, t, land):
    reg, w = prep(land)
    var = t.var(0)
    valid = (var > 1e-6) & (reg >= 0)
    r2 = 1 - ((p - t) ** 2).mean(0) / np.maximum(var, 1e-6)
    nn = r2 / (2 - r2)
    out = []
    for rc in np.unique(reg[valid]):
        m = valid & (reg == rc)
        out.append((nn[m] * w[m]).sum() / w[m].sum())
    return float(np.mean(out)) if out else float('nan')

def score(pred, truth, land, cols=INDEX_COLS):
    per = {c: score_one(pred[c], truth[c], land) for c in cols}
    return float(np.nanmean(list(per.values()))), per
