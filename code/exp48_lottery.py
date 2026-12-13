"""'with prob q resolve the item (curtailed), else ask nobody and output c'. Claim: with c = mean(g) the product
cost x variance equals that of resolving every sampled item, for every q. Also check V_K, V_{K+1} bound on our policies."""
import numpy as np, pandas as pd
from acq import optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); rows, vb = [], []
for qn in ("majority", "agree75", "contested"):
    g = queries(M)[qn]; o = optimize(SP, g, tr, kappas=np.geomspace(.9, 20, 12))[0]; base = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(SP.m, SP.x)], float); base[SP.m == M] = 1; fin = np.array([g[x] if np.ptp(g[x:M - m + x + 1]) < 1e-12 else 0. for m, x in zip(SP.m, SP.x)])
    for emo in ("anger", "disgust", "fear"):
        pi = hist(load(emo)[0], 0); J = lambda t, a: (lambda e: e["var"] * e["cost"])(SP.evaluate(t, a, g, pi)); r = {"query": qn, "emo": emo, "J_curtailed": J(SP.rho_tau(base)[1], fin), "J_ours": J(o[2], o[3])}
        for q in (.05, .2, .5):
            for nm, c in (("c=0", 0.), ("c=mean", g @ pi), ("c=.5", .5)):
                st = base.copy(); st[0] = 1 - q; a = (fin - (1 - q) * c) / q; a[0] = c; t = SP.rho_tau(st)[1]; assert np.abs(SP.H.T @ (t * a) - g).max() < 1e-8; r[f"lottery q={q} {c if nm=='c=.5' else nm}"] = J(t, a) / r["J_curtailed"]
        rows.append(r)
    t, a = o[2], o[3]; V = SP.H.T @ (t * a ** 2) - g ** 2
    for K in np.where(np.abs(np.diff(g)) > 0)[0]:
        p = (SP.H[:, K] * t) @ (SP.m - SP.x) / (M - K); vb.append({"query": qn, "K": K, "p_ask": p, "sumsd": np.sqrt(max(V[K], 0)) + np.sqrt(max(V[K + 1], 0)), "bound": np.sqrt((1 - p) / p)})
pd.set_option("display.width", 230); print(pd.DataFrame(rows).round(3).to_string(index=False)); print(pd.DataFrame(vb).round(3).to_string(index=False)); pd.DataFrame(rows).to_csv(RES / "exp48_lottery.csv", index=False); pd.DataFrame(vb).to_csv(RES / "exp48_varbound.csv", index=False)
