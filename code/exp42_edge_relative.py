"""(A) Recheck the PoR map with a wide cost grid (.3..36) so that no optimum sits on the edge.
(B) Labels for a 95% interval whose half-width is eps x TRUE value (10/20/30%), large database. Deterministic
calculation: the fixed-lambda mixture interval ends where log of the mean of the (expected-log) wealths reaches
log(1/alpha), from the exact output distribution (no simulation noise; coverage itself was tested in exp39).
Policy and lambda are chosen on the source emotions only; curtailed panel uses Clopper-Pearson."""
import numpy as np, pandas as pd
from scipy.special import logsumexp
from scipy.stats import betabinom
from exp41_lib import design
from acq import Space, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
from exp25_guarantee_reuse import ranged
from exp28_lib import cp_stats
rows = []; KA = np.geomspace(.3, 35, 20)
for m in (12, 36):
    s = Space(m)
    for (a, b) in ((.3, 1.5), (.5, .5), (1, 4), (1, 1), (4, 4), (12, 12), (3, 9)):
        pi = .98 * betabinom.pmf(np.arange(m + 1), m, a, b) + .02 / (m + 1)
        for q in ("majority", "agree75", "contested"):
            g = queries(m)[q]; x, y = design(s, g, pi, 0, KA), design(s, g, pi, m, KA); e = lambda d: s.evaluate(d[1], d[2], g, pi)["cost"]; mu = g @ pi
            st = np.array([np.ptp(g[u:m - v + u + 1]) < 1e-12 for v, u in zip(s.m, s.x)], float); st[s.m == m] = 1; cur = mu * (1 - mu) * ((s.rho_tau(st)[1] * (s.H @ pi)) @ s.m)
            rows.append({"M": m, "beta": f"({a},{b})", "query": q, "PoR": y[0] / x[0], "cost_lv": e(x), "cost_rob": e(y), "gain_vs_curtailed": cur / y[0]})
P = pd.DataFrame(rows); P.to_csv(RES / "exp42_map.csv", index=False)
for c in ("PoR", "cost_lv", "cost_rob", "gain_vs_curtailed"): print(c); print(P.pivot_table(index=["M", "beta"], columns="query", values=c).round(2))
print(P[["PoR", "gain_vs_curtailed"]].describe().round(2), flush=True)

AL = .05
def half(t, a, g, w, v0, n):
    """Half-width for item count n under count distribution w; lambda from planned variance v0."""
    on = t > 0; p = (t * (SP.H @ w))[on]; lo, hi = a[on].min(), a[on].max(); R = hi - lo; y = (a[on] - lo) / R; mu = p @ y; lam = np.array([.5, 1, 2]) * np.sqrt(2 * np.log(2 / AL) * R ** 2 / (n * v0))
    def W(mm):
        T = [n * (p @ np.log1p(min(l, .75 / max(mm, 1e-12)) * (y - mm))) for l in lam] + [n * (p @ np.log1p(-min(l, .75 / max(1 - mm, 1e-12)) * (y - mm))) for l in lam]; return logsumexp(T) - np.log(6)
    def edge(u, v):  # u inside, v outside
        if W(v) < np.log(1 / AL): return v
        for _ in range(40):
            z = (u + v) / 2; u, v = (z, v) if W(z) < np.log(1 / AL) else (u, z)
        return u
    return (edge(mu, 1.) - edge(mu, 0.)) * R / 2

Ls = np.geomspace(300, 3e6, 45); tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); out = []
def need(h, tgt):
    i = np.where(h <= tgt)[0]; return np.nan if not len(i) else Ls[0] if i[0] == 0 else np.exp(np.interp(np.log(tgt), np.log(h[[i[0], i[0] - 1]]), np.log(Ls[[i[0], i[0] - 1]])))
for q in ("majority", "agree75", "contested"):
    g = queries(M)[q]; C = [(t, a[0], SP.evaluate(t, a[0], g, tr)) for A in (1.5, 2.5, 4, 8, 16) for s, t, a in ranged(g, tr, A)]
    ch = [min(C, key=lambda c: half(c[0], c[1], g, tr, c[2]["var"], L / c[2]["cost"])) for L in Ls]
    st = np.array([np.ptp(g[u:M - v + u + 1]) < 1e-12 for v, u in zip(SP.m, SP.x)], float); st[SP.m == M] = 1; tc = SP.rho_tau(st)[1]
    for emo in ("anger", "disgust", "fear"):
        pi = hist(load(emo)[0], 0); mu = g @ pi; h = np.array([half(c[0], c[1], g, pi, c[2]["var"], L / SP.evaluate(c[0], c[1], g, pi)["cost"]) for c, L in zip(ch, Ls)]); cc = (tc * (SP.H @ pi)) @ SP.m; hc = np.array([cp_stats(mu, int(max(L / cc, 2)), mu)[0] for L in Ls])
        for eps in (.1, .2, .3):
            x, y = need(h, eps * mu), need(hc, eps * mu); out.append({"query": q, "emo": emo, "share_%": 100 * mu, "rel_eps": eps, "policy": x, "curtailed_CP": y, "gain": y / x})
O = pd.DataFrame(out); O.to_csv(RES / "exp42_relative.csv", index=False); print(O.round(2).to_string(index=False))
