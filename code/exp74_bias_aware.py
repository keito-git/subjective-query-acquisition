"""exp74: as exp63, but every interval is widened by the known worst-case bias beta = max_K |E[a|K]-g(K)| of the design, and the design is chosen by that widened planned width. Both methods are then valid for the truth under any distribution.
Controlled comparison asked for in identical interval, identical range/cost grid and identical plan-based choice; the ONLY
difference is the constraint set: 'ours' = unbiased for every K, 'plan' = the two L&V Sec.7 type constraints (unbiased under pi0 on g=1 / g=0).
Interval: fixed-n mixture betting for the mean of bounded outputs, t-form, valid for the finite-database mean of E[a|K] (Theorem 6).
Coverage is reported for (i) that mean (what the interval is valid for) and (ii) the true query answer."""
import sys, time, cvxpy as cp, numpy as np, pandas as pd
from scipy.special import logsumexp
from acq import queries
from exp2_analyze import RES
from exp41_lib import theta_basis
from exp62_lib import setup, walk
ds, q = sys.argv[1], sys.argv[2]; RNG = np.random.default_rng(1263); sp, JOBS, AK, FR, LABS = setup(ds); M = sp.M; S = len(sp.m); g = queries(M)[q]
if AK is None: AK = [(a, b) for a in (1.5, 2.5, 4, 8) for b in (1., 2., 4., 8., 12.)]
st = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(sp.m, sp.x)], float); st[sp.m == M] = 1; tc = sp.rho_tau(st)[1]
def solve(pr, A, kap, full):
    P = sp.H @ pr; t, c, u = (cp.Variable(S, nonneg=True) for _ in range(3)); B = cp.Variable(S); r0 = np.zeros(S); r0[0] = 1; W = theta_basis(g, pr, 0)
    con = sp.H.T @ B == g if full else W.T @ (sp.H.T @ B) == W.T @ g
    try: cp.Problem(cp.Minimize(P @ u), [t + c == r0 + sp.F @ c, c[sp.m == M] == 0, (P * sp.m) @ t <= kap, con, cp.SOC(t + u, cp.vstack([2 * B, t - u])), cp.abs(B) <= A * t]).solve(solver="CLARABEL")
    except cp.SolverError: return None
    if t.value is None: return None
    ta, ca = np.maximum(t.value, 0), np.maximum(c.value, 0); r = ta + ca; s = np.where(r > 1e-9, ta / np.maximum(r, 1e-300), 1.); s = np.where(s < 1e-5, 0, np.where(s > 1 - 1e-5, 1, s)); s[sp.m == M] = 1
    tt = sp.rho_tau(s)[1]; a = np.where(ta > 1e-8, B.value / np.maximum(ta, 1e-300), 0.); a = np.clip(a, -A, A); e = sp.H.T @ (tt * a) - g
    if full: a, res = sp.best_a(tt, g, pr); return (s, tt, a) if res < 1e-6 else None
    return (s, tt, a) if abs(e @ pr) < 1e-4 else None
class B6:
    def __init__(s, n, lo, R, v0, mu0, C=(.5, 1, 2), cap=.75):
        s.n = n; nu = (mu0 - lo) / R; l = np.array(C) * np.sqrt(2 * np.log(40) / (n * max(v0 / R ** 2, 1e-9))); lp, lm = np.minimum(l, cap / nu), np.minimum(l, cap / (1 - nu)); s.t = np.r_[lp / (1 - lp * nu), -lm / (1 + lm * nu)]; s.k = len(C); s.lo, s.R = lo, R
        s.G = np.linspace(0, 1, 20001); s.D = n * np.log1p(np.outer(s.t, s.G))
    def ci(s, num):
        w = logsumexp(num[:, None] - s.D, axis=0) - np.log(2 * s.k); ok = np.flatnonzero(w < np.log(20)); h = 1 / 20000   # widen by one grid step: outer hull
        return (s.lo + s.R * max(0, s.G[ok[0]] - h), s.lo + s.R * min(1, s.G[ok[-1]] + h)) if len(ok) else (np.nan, np.nan)
rows = []; t0 = time.time()
for jb, (pr, TG) in enumerate(JOBS):
    DD = {nm: [v for v in (solve(pr, *z, f) for z in AK) if v] for nm, f in (("ours", True), ("plan", False))}; bt = lambda t, a: np.abs(sp.H.T @ (t * a) - g).max(); print(ds, q, jb, {k: len(v) for k, v in DD.items()}, round(time.time() - t0), flush=True)
    for nm, k in TG.items():
        N = len(k); T = g[k].mean(); pi = np.bincount(k, minlength=M + 1) / N; cc = (tc * (sp.H @ pi)) @ sp.m
        for L in (LABS or [f * N * cc for f in FR]):
            for me, D in DD.items():
                best = None
                for s, t, a in D:
                    e = sp.evaluate(t, a, g, pr); n = int(L / e["cost"]); on = t > 1e-12; lo, R = a[on].min(), np.ptp(a[on])
                    if not 5 <= n <= N: continue
                    b = B6(n, lo, R, max(e["var"], 1e-7), np.clip(e["mean"], lo + .01 * R, lo + .99 * R)); p = (t * (sp.H @ pr))[on]; c = b.ci(n * np.log1p(np.outer(b.t, (a[on] - lo) / R)) @ (p / p.sum())); w = c[1] - c[0] + 2 * bt(t, a)
                    if best is None or w < best[0]: best = (w, s, t, a, e, lo, R)
                if best is None: continue
                _, s, t, a, e0, lo, R = best; e = sp.evaluate(t, a, g, pi); n = min(N, int(L / e["cost"])); b = B6(n, lo, R, max(e0["var"], 1e-7), np.clip(e0["mean"], lo + .01 * R, lo + .99 * R)); X = []; be = bt(t, a)
                for _ in range(1000):
                    y, m = walk(k[RNG.permutation(N)[:n]], M, s, a, RNG); u, cn = np.unique(np.clip((y - lo) / R, 0, 1), return_counts=True); c = b.ci(np.log1p(np.outer(b.t, u)) @ cn); c = (max(0, c[0] - be), min(1, c[1] + be)); X.append((c[0] <= e["mean"] <= c[1], c[0] <= T <= c[1], (c[1] - c[0]) / 2, y.mean() - T))
                X = np.array(X, float); rows.append(dict(data=ds, query=q, target=nm, L=L, method=me, n=n, N=N, truth=T, bias=e["mean"] - T, beta=be, cov_own_mean=X[:, 0].mean(), cov_truth=X[:, 1].mean(), hw=X[:, 2].mean(), rmse=np.sqrt((X[:, 3] ** 2).mean())))
        pd.DataFrame(rows).to_csv(RES / f"exp74_{ds}_{q}.csv", index=False); print("done", nm, round(time.time() - t0), flush=True)
