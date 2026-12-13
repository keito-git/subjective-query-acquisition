"""Adaptive multilevel Monte Carlo (Haji-Ali, Spence & Teckentrup, Alg. 1) adapted to a finite panel; majority query.
Level l starts with N0*2^l raters (nested, without replacement); while |g|/sigma < c*2^((l(1-r)-eta)/r) and eta < l (theta=1,
gamma=1) the panel sample doubles; sample size is capped at M, where the answer is exact -> telescoping sum is unbiased.
sigma = sample sd of the judgements used (their Sec. 4.1); c = 3/sqrt(N0), r = 1.95 as published; also (c, r, N0, start level)
tuned on the PLAN emotions. Majority is K > M/2, so g_l = x/m - 1/2, H(g) = g > 0. Allocation across levels ~ sqrt(V/C) on
the plan. With a capped panel 'coarse' and 'fine' share raters; cost = raters of the longer path. Our re-implementation."""
import numpy as np, pandas as pd
from acq import optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
RNG = np.random.default_rng(1251); g = queries(M)["majority"]; Ks = np.arange(M + 1); n = 8000
CS = [np.c_[np.zeros(n, int), (np.argsort(RNG.random((n, M)), 1) < K).cumsum(1)] for K in Ks]
def path(C, l, N0, r, c, ad):
    """final sample size for every replicate"""
    m = np.full(n, min(M, N0 * 2 ** l)); live = np.full(n, ad and l > 0); eta = 0
    while live.any() and eta < l:
        x = C[np.arange(n), m]; p = x / m; sd = np.sqrt(p * (1 - p)); d = np.where(sd > 0, np.abs(p - .5) / np.maximum(sd, 1e-12), np.inf)
        live &= (d < c * 2 ** ((l * (1 - r) - eta) / r)) & (m < M); m = np.where(live, np.minimum(M, 2 * m), m); eta += 1
    return m
def table(N0, r, c, ad):
    LV = 0
    while N0 * 2 ** LV < M: LV += 1
    H = np.zeros((LV + 1, 2, M + 1, 3))   # level, (0 = start level, 1 = correction), K, (mean, second moment, cost)
    for K in Ks:
        C = CS[K]; pr = None
        for l in range(LV + 1):
            m = path(C, l, N0, r, c, ad); h = (2 * C[np.arange(n), m] > m).astype(float); H[l, 0, K] = h.mean(), (h ** 2).mean(), m.mean()
            if l: d = h - pr[0]; H[l, 1, K] = d.mean(), (d ** 2).mean(), np.maximum(m, pr[1]).mean()
            pr = (h, m)
    return H
def J(H, s, plan, pi):
    sel = np.concatenate([H[s:s + 1, 0], H[s + 1:, 1]]); f = lambda w: (np.maximum(sel[:, :, 1] @ w - (sel[:, :, 0] @ w) ** 2, 1e-8), sel[:, :, 2] @ w)
    vp, cp = f(plan); v, c = f(pi); a = np.sqrt(vp / cp); return (v / a).sum() * (a @ c)
tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); o = optimize(SP, g, tr, kappas=np.geomspace(.9, 20, 12))[0]; T = {}
for N0 in (1, 2, 3, 5):
    T[f"plain N0={N0}"] = table(N0, 1, 1, False)
    for r in (1.2, 1.5, 1.95):
        for cm in (.5, 1, 3): T[f"adaptive N0={N0} r={r} c={cm}/sqrt(N0)"] = table(N0, r, cm / np.sqrt(N0), True)
best = {k: min((J(T[q], s, tr, tr), q, s) for q in T if q.startswith(k) for s in range(len(T[q]))) for k in ("plain", "adaptive")}
pub = min((J(T[q], s, tr, tr), q, s) for q in T if "r=1.95 c=3/" in q for s in range(len(T[q]))); rows = []; print(best, pub)
for emo in ("anger", "disgust", "fear"):
    pi = hist(load(emo)[0], 0); e = SP.evaluate(o[2], o[3], g, pi); j0 = e["var"] * e["cost"]; r = {"emo": emo, "ours": j0}
    for nm, (_, q, s) in {**best, "adaptive published r,c": pub}.items(): r[nm + " / ours"] = J(T[q], s, tr, pi) / j0
    r["adaptive best on target / ours"] = min(J(T[q], s, tr, pi) for q in T if q.startswith("adaptive") for s in range(len(T[q]))) / j0; rows.append(r)
D = pd.DataFrame(rows); D.to_csv(RES / "exp51_adaptive_mlmc.csv", index=False); print(D.round(2).to_string(index=False))
