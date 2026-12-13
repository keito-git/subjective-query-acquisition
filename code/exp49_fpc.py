"""Finite-population-corrected guarantee vs (i) Maclaurin version, (ii) curtailed + exact hypergeometric interval,
(iii) resolving the whole database. Policy chosen on the PLAN only; n set so that the actual expected labels = L for all."""
import sys, numpy as np, pandas as pd
from scipy.stats import hypergeom
from acq import queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
from exp49_lib import *
q = sys.argv[1]; RNG = np.random.default_rng(1249); N = 3110; g = queries(M)[q]; Z = np.load(RES / f"exp47_designs_{q}.npz"); tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02)
C = [(s, t, a) for s, t, a in zip(Z["stop"], Z["tau"], Z["a"])]; curt = C[-1]; LS = (600, 1200, 2400, 4800, 9600, 19200, 38400)
def walk(K, stop, a):
    n = len(K); x = np.zeros(n, int); m = np.zeros(n, int); live = np.ones(n, bool)
    while True:
        s = m * (m + 1) // 2 + x; live &= ~(RNG.random(n) < stop[s])
        if not live.any(): return a[s], m
        y = RNG.random(n) < (K - x) / np.maximum(M - m, 1); x += live & y; m += live
TT = np.arange(N + 1)
def hyp_ci(k, n): ok = (hypergeom.sf(k - 1, N, TT, n) > AL / 2) & (hypergeom.cdf(k, N, TT, n) > AL / 2); return TT[ok].min(), TT[ok].max()
def setup(c, n, pi_plan, fpc):
    t, a = c[1], c[2]; on = t > 0; lo, R = a[on].min(), np.ptp(a[on]); e = SP.evaluate(t, a, g, pi_plan); gv = (g @ pi_plan) * (1 - g @ pi_plan); return FPC(N, n, lo, R, veff(e["var"], gv, n, N) if fpc else e["var"], fpc), on, lo, R
def dw(c, n, plan, pi, fpc=True):
    """Typical half-width (items) when the data follow pi, interval tuned on plan."""
    F, on, lo, R = setup(c, n, plan, fpc); p = (c[1] * (SP.H @ pi))[on]; l, h = F.ci(det(p / p.sum(), (c[2][on] - lo) / R, n), N * (g @ pi)); return (h - l) / 2
def cw(n, T): l, h = hyp_ci(int(round(n * T / N)), n); return (h - l) / 2
ck = SP.evaluate(curt[1], curt[2], g, tr)["cost"]; rows = []; Tp = int(round(N * (g @ tr))); pick = {}
for L in LS:
    W = [dw(c, n, tr, tr) if (n := int(L / SP.evaluate(c[1], c[2], g, tr)["cost"])) <= N else np.inf for c in C[:-1]]; pick[L] = (int(np.argmin(W)) if np.isfinite(min(W)) else None, min(W), cw(min(N, int(L / ck)), Tp))
print(q, "plan picks", pick, flush=True)
for emo in ("anger", "disgust", "fear"):
    k = load(emo)[0]; pi = hist(k, 0); T = int(g[k].sum()); ct = SP.evaluate(curt[1], curt[2], g, pi)["cost"]
    for L in LS:
        j = pick[L][0]; nc = min(N, int(L / ct)); r = {"query": q, "emo": emo, "truth": T, "L": L, "exact_db_labels": N * ct, "curt_n": nc, "curt_hw": np.mean([np.ptp(hyp_ci(hypergeom.rvs(N, T, nc, random_state=RNG), nc)) / 2 for _ in range(40)])}
        if j is not None:
            c = C[j]; n = min(N, int(L / SP.evaluate(c[1], c[2], g, pi)["cost"])); F, on, lo, R = setup(c, n, tr, True); F0 = setup(c, n, tr, False)[0]; cov, cov0, w, w0, lab, est = [], [], [], [], [], []
            for b in range(2000):
                y, m = walk(k[RNG.permutation(N)[:n]], c[0], c[2]); f = emp((y - lo) / R); cov.append(F.logW(T, f) < np.log(1 / AL)); cov0.append(F0.logW(T, f) < np.log(1 / AL)); lab.append(m.sum()); est.append(N * y.mean())
                if b < 60: w.append(np.ptp(F.ci(f, est[-1])) / 2); w0.append(np.ptp(F0.ci(f, est[-1])) / 2)
            r |= {"n": n, "R": R, "labels": np.mean(lab), "rmse": np.sqrt(np.mean((np.array(est) - T) ** 2)), "cov_fpc": np.mean(cov), "hw_fpc": np.mean(w), "cov_mac": np.mean(cov0), "hw_mac": np.mean(w0)}
        rows.append(r)
    print("done", q, emo, flush=True)
D = pd.DataFrame(rows); D.to_csv(RES / f"exp49_fpc_{q}.csv", index=False); pd.set_option("display.width", 260); print(D.round(3).to_string(index=False))
