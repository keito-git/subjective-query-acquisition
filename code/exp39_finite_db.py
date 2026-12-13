"""Finite database, items drawn WITHOUT replacement (each item asked at most once, so every label is new).
Validity (Maclaurin): for fixed lam with 1 + lam (Y - mu) >= 0 and E[Y_i | item i] = g_i, mean_i g_i = mu,
E prod(1 + lam (Y_i - mu)) = normalised elementary symmetric mean of x_i = 1 + lam (g_i - mu) <= (mean x_i)^n = 1.
So an average over FIXED lam is an e-value -> valid interval for the count in this very database. lam is set from the
variance planned on other emotions. Baseline: curtailed panel with the EXACT hypergeometric interval (has the finite
population correction). Policies are restricted to n <= N."""
import numpy as np, pandas as pd
from scipy.special import logsumexp
from scipy.stats import hypergeom
from acq import queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
from exp25_guarantee_reuse import ranged, width_proxy
RNG = np.random.default_rng(1239); AL = .05; N = 3110; LS = (600, 1200, 2400, 4800, 9600)

def fixed_ci(z, v0, C=(.5, 1, 2), cap=.75):
    n = len(z); lam = np.array(C) * np.sqrt(2 * np.log(2 / AL) / (n * max(v0, 1e-6))); lo, hi = 0., 1.
    for _ in range(3):
        G = np.linspace(lo, hi, 201); T = []
        for l in lam:
            T.append(np.log1p(np.minimum(l, cap / np.maximum(G, 1e-12))[:, None] * (z - G[:, None])).sum(1)); T.append(np.log1p(-np.minimum(l, cap / np.maximum(1 - G, 1e-12))[:, None] * (z - G[:, None])).sum(1))
        W = logsumexp(T, axis=0) - np.log(len(T)); kp = np.where(W < np.log(1 / AL))[0]; kp = kp if len(kp) else np.array([W.argmin()]); h = G[1] - G[0]; lo, hi = max(0, G[kp[0]] - h), min(1, G[kp[-1]] + h)
    return lo, hi

def walk(K, stop, a):
    n = len(K); x = np.zeros(n, int); m = np.zeros(n, int); live = np.ones(n, bool)
    while True:
        s = m * (m + 1) // 2 + x; live &= ~(RNG.random(n) < stop[s])
        if not live.any(): return a[s], m
        y = RNG.random(n) < (K - x) / np.maximum(M - m, 1); x += live & y; m += live

def hyper_ci(k, n):
    T = np.arange(N + 1); ok = (hypergeom.sf(k - 1, N, T, n) > AL / 2) & (hypergeom.cdf(k, N, T, n) > AL / 2); return T[ok].min(), T[ok].max()

if __name__ == "__main__":
    tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); rows = []
    for q in ("majority", "agree75", "contested"):
        g = queries(M)[q]; cand = [(s, t, a[0]) for A in (1.5, 2.5, 4, 8) for s, t, a in ranged(g, tr, A)]
        st = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(SP.m, SP.x)], float); st[SP.m == M] = 1; fin = np.array([g[x] if np.ptp(g[x:M - m + x + 1]) < 1e-12 else 0 for m, x in zip(SP.m, SP.x)])
        for emo in ("anger", "disgust", "fear"):
            k = load(emo)[0]; assert len(k) == N; T = g[k].sum(); ct = (SP.rho_tau(st)[1] * (SP.H @ hist(k, 0))) @ SP.m
            for L in LS:
                f = [v for v in cand if L / SP.evaluate(v[1], v[2], g, tr)["cost"] <= N * .85]
                if not f: rows.append({"query": q, "emo": emo, "L": L}); continue
                s, t, a = min(f, key=lambda v: width_proxy(SP.evaluate(v[1], v[2], g, tr), np.ptp(v[2][v[1] > 0]), L)); on = t > 0; lo, hi = a[on].min(), a[on].max(); r = hi - lo; ep = SP.evaluate(t, a, g, tr); e = SP.evaluate(t, a, g, hist(k, 0)); n = min(N, int(L / e["cost"])); A = []
                for _ in range(400):
                    i = RNG.permutation(N)[:n]; y, m = walk(k[i], s, a); l, h = fixed_ci((y - lo) / r, ep["var"] / r ** 2); l, h = N * (lo + r * l), N * (lo + r * h); A.append((l - 1e-9 <= T <= h + 1e-9, (h - l) / 2, m.sum(), N * y.mean() - T))
                A = np.array(A); nc = min(N, int(L / ct)); c = [hyper_ci(int(g[k[RNG.permutation(N)[:nc]]].sum()), nc) for _ in range(60)]
                rows.append({"query": q, "emo": emo, "L": L, "truth": T, "n_items": n, "labels": A[:, 2].mean(), "coverage": A[:, 0].mean(), "half_width": A[:, 1].mean(), "bias": A[:, 3].mean(), "rmse": np.sqrt((A[:, 3] ** 2).mean()), "curt_items": nc, "curt_half_width": np.mean([(v - u) / 2 for u, v in c]), "curt_cov": np.mean([u <= T <= v for u, v in c])})
                rows[-1]["width_ratio"] = rows[-1]["half_width"] / rows[-1]["curt_half_width"]
        print("done", q, flush=True)
    D = pd.DataFrame(rows); D.to_csv(RES / "exp39_finite_db.csv", index=False); pd.set_option("display.width", 240); print(D.round(3).to_string(index=False))
