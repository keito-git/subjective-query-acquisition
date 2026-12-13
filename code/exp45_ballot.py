"""The strongest simple rival for majority: ballot estimator. Stop with 0 once 2x <= m; if never, ask all M and output
M/(2K-M). Ballot theorem: P(never tied | K) = (2K-M)/M for K > M/2, so it is EXACTLY unbiased for every K in a finite
panel, with no planning at all. Mirror version (stop with 1 when no-votes lead) for yes-heavy data.
J = cost x variance; also the exact-style 95% half-width (fixed-lambda interval, deterministic as in exp42)."""
import numpy as np, pandas as pd
from scipy.special import logsumexp
from scipy.stats import betabinom
from acq import Space, optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
from exp25_guarantee_reuse import ranged
AL = .05
def ballot(sp):
    st = ((sp.m >= 1) & (2 * sp.x <= sp.m)) | (sp.m == sp.M); t = sp.rho_tau(st.astype(float))[1]; return t, np.where((sp.m == sp.M) & (2 * sp.x > sp.M), sp.M / np.maximum(2 * sp.x - sp.M, 1), 0.)
def twalk(sp, n, cap=4):
    st = ((sp.m >= 1) & (2 * sp.x <= sp.m)) | (sp.m >= n); t = sp.rho_tau(st.astype(float))[1]; return t, np.where((sp.m == n) & (2 * sp.x > n), np.minimum(cap, n / np.maximum(2 * sp.x - n, 1)), 0.)
def half(sp, t, a, w, v0, n):
    on = t > 0; p = (t * (sp.H @ w))[on]; lo, hi = a[on].min(), a[on].max(); R = hi - lo; y = (a[on] - lo) / R; mu = p @ y; lam = np.array([.5, 1, 2]) * np.sqrt(2 * np.log(2 / AL) * R ** 2 / (n * v0))
    W = lambda mm: logsumexp([n * (p @ np.log1p(min(l, .75 / max(mm, 1e-12)) * (y - mm))) for l in lam] + [n * (p @ np.log1p(-min(l, .75 / max(1 - mm, 1e-12)) * (y - mm))) for l in lam]) - np.log(6)
    def edge(u, v):
        if W(v) < np.log(1 / AL): return v
        for _ in range(40):
            z = (u + v) / 2; u, v = (z, v) if W(z) < np.log(1 / AL) else (u, z)
        return u
    return (edge(mu, 1.) - edge(mu, 0.)) * R / 2
g = queries(M)["majority"]; tB = ballot(SP); print("ballot max |bias| over K:", np.abs(SP.H.T @ (tB[0] * tB[1]) - g).max(), "range", tB[1].max())
tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); ours = optimize(SP, g, tr, kappas=np.geomspace(.9, 20, 16))[0]; J = lambda t, a, p: (lambda e: (3110 * (e["mean"] - g @ p), e["var"] * e["cost"], e["cost"]))(SP.evaluate(t, a, g, p))
ns = min(range(3, 37, 2), key=lambda n: (J(*twalk(SP, n), tr)[0] / 3110) ** 2 + J(*twalk(SP, n), tr)[1] / 2400); print("T-WALK n_max chosen on source emotions:", ns)
C = [(t, a[0], SP.evaluate(t, a[0], g, tr)) for A in (1.5, 2.5, 4, 8, 16) for s, t, a in ranged(g, tr, A)]; eB = SP.evaluate(*tB, g, tr); rows, iv = [], []
for e in ("anger", "disgust", "fear"):
    p = hist(load(e)[0], 0); o, b, t = J(ours[2], ours[3], p), J(*tB, p), J(*twalk(SP, ns), p); rows.append({"emo": e, "J_ours": o[1], "J_ballot": b[1], "ballot/ours labels": b[1] / o[1], "ballot_raters": b[2], "twalk_bias": t[0], "J_twalk": t[1], "twalk/ours labels": t[1] / o[1]})
    for L in (600, 2400, 9600, 38400):
        c = min(C, key=lambda c: half(SP, c[0], c[1], tr, c[2]["var"], L / c[2]["cost"])); wo = half(SP, c[0], c[1], p, c[2]["var"], L / SP.evaluate(c[0], c[1], g, p)["cost"]); wb = half(SP, *tB, p, eB["var"], L / b[2]); iv.append({"emo": e, "L": L, "ours_halfwidth_items": 3110 * wo, "ballot_halfwidth_items": 3110 * wb, "ballot/ours": wb / wo})
print(pd.DataFrame(rows).round(3).to_string(index=False)); I = pd.DataFrame(iv); print(I.round(2).to_string(index=False)); I.to_csv(RES / "exp45_intervals.csv", index=False)
mp = []
for m in (12, 36):
    s = Space(m); gg = queries(m)["majority"]; t, a = ballot(s)
    for ab in ((.3, 1.5), (.5, .5), (1, 4), (1, 1), (4, 4), (12, 12), (3, 9), (4, 1)):
        w = .98 * betabinom.pmf(np.arange(m + 1), m, *ab) + .02 / (m + 1); x = optimize(s, gg, w, kappas=np.geomspace(.5, 30, 14))[0]; e = s.evaluate(t, a, gg, w)
        # mirror: estimate the 'no' side via 1 - ballot on no-votes (ties count as no): strict no-majority + tie
        mp.append({"M": m, "beta": str(ab), "share_yes_majority": gg @ w, "ballot/optimal labels": e["var"] * e["cost"] / x[0]})
P = pd.DataFrame(mp); P.to_csv(RES / "exp45_map.csv", index=False); print(P.round(3).to_string(index=False)); pd.DataFrame(rows).to_csv(RES / "exp45_ballot.csv", index=False)
