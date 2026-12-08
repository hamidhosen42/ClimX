"""Compare forced-warming (Tf) models by leave-one-scenario-out on lite global-mean tas."""
import numpy as np, pandas as pd
from climx_lab.analog import erf_table, impulse_features, gmt
from climx_lab.core import annual_forcings, load_daily

SC = ("ssp126", "ssp370", "ssp585")
f_hist = annual_forcings("hist", "lite"); ref = f_hist.iloc[0]
hb, hy, lat, lon = load_daily("hist", "lite", ["tas"])
G_hist = gmt(hb["tas"], lat)
F = {s: pd.concat([f_hist, annual_forcings(s, "lite")]) for s in SC + ("ssp245",)}
G = {}
for s in SC:
    b, _, _, _ = load_daily(s, "lite", ["tas"]); G[s] = np.concatenate([G_hist, gmt(b["tas"], lat)])

def feats(s, cols, taus):
    e = erf_table(F[s], ref)[list(cols)]
    return impulse_features(e, taus)

def fit_predict(train, test, cols, taus, ridge=1e-3, hist_w=1.0):
    X = np.concatenate([feats(s, cols, taus) for s in train]); y = np.concatenate([G[s] for s in train])
    n = len(G_hist)
    w = np.concatenate([np.r_[np.full(n, hist_w / len(train)), np.ones(86)] for s in train])
    A = np.column_stack([np.ones(len(X)), X]) * np.sqrt(w)[:, None]
    coef = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ (y * np.sqrt(w)))
    return {t: (np.column_stack([np.ones(len(F[t])), feats(t, cols, taus)]) @ coef)[-86:] for t in test}

def smooth(g):
    t = np.linspace(-1, 1, 86); V = np.vander(t, 4); return V @ np.linalg.lstsq(V, g, rcond=None)[0]

models = {
    "current ghg+3aer 4/250": (("ghg", "SO2", "BC_AX", "OM_NI"), (4, 250)),
    "ghg+SO2 4/250": (("ghg", "SO2"), (4, 250)),
    "ghg+SO2 5/200": (("ghg", "SO2"), (5, 200)),
    "ghg+SO2 3/100": (("ghg", "SO2"), (3, 100)),
    "ghg+SO2 8/400": (("ghg", "SO2"), (8, 400)),
    "ghg only 4/250": (("ghg",), (4, 250)),
    "ghg+SO2 4": (("ghg", "SO2"), (4,)),
}
rows = []
for name, (cols, taus) in models.items():
    r = {"model": name}
    for h in SC:
        p = fit_predict([s for s in SC if s != h], [h], cols, taus)[h]
        gs = smooth(G[h][-86:])
        r[f"{h} rmse"] = np.sqrt(np.mean((p - gs) ** 2)); r[f"{h} 2100err"] = p[-1] - gs[-1]
    allp = fit_predict(SC, SC + ("ssp245",), cols, taus)
    r["insample rmse"] = np.mean([np.sqrt(np.mean((allp[s] - smooth(G[s][-86:])) ** 2)) for s in SC])
    r["245 2015"] = allp["ssp245"][0]; r["245 2100"] = allp["ssp245"][-1]
    rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("truth smooth 2100:", {s: round(smooth(G[s][-86:])[-1], 2) for s in SC})
