"""exp79: strongest interval we can give to the plan-dependent acquisition. Design and choice use pi0 only.
 asym  : Theorem 6 interval for the output mean, mapped to [L-e_max, U-e_min], e(K)=E[a|K]-g(K) (never wider than +-beta)
 gbet  : Theorem 7 normaliser with group-wise enclosures  min/max_{g(K)=j} E[Y|K]  (conservative finite-population correction)
 gtest : rounded outputs with the same group-wise enclosures
 resolve: same curtailed resolution option as the proposed planner.  The shortest PLANNED one is used. All valid for every distribution.
Output: ../results/exp79_{ds}_{q}.csv ; compare with ours_hw of exp76 (same L, same realised expected cost)."""
import sys, re, time, numpy as np, pandas as pd
argv = sys.argv[:]; ds, q = argv[1], argv[2]
src = open("exp74_bias_aware.py").read(); exec(src[:src.index("rows = []; t0")].replace('"""exp74', '"""x', 1))      # solve(), B6, setup
from scipy.stats import hypergeom
s76 = open("exp76_certified_final.py").read(); i0 = s76.index("def rng_("); i1 = s76.index("rows = []; t0")
from scipy.stats import binom
from scipy.special import logsumexp
from exp61_lib import lc, AL
from exp73_lib import CertE, enclose
SL = 1e-9; F = np.array([.5, 1, 2]); exec(s76[i0:i1])
if ds == "persona": AK = [(a, b) for a in (1.5, 2.5, 4, 8) for b in (1., 1.5, 2., 3., 4., 6., 8., 12., 16., 24.)]
TH = np.log(2 / AL) + SL
def logDe(N, n, E, T, t):
    out = np.empty(len(t)); up = t > 0; b1 = np.log(1 + t * np.where(up, E[1][1], E[1][0])); b0 = np.log(1 + t * np.where(up, E[0][1], E[0][0]))
    for T0 in np.unique(T): i = T == T0; H = np.arange(max(0, n - (N - T0)), min(n, T0) + 1); w = lc(T0, H) + lc(N - T0, n - H) - lc(N, n); k = w > w.max() - 700; out[i] = logsumexp(w[k][None] + np.outer(b1[i], H[k]) + np.outer(b0[i], n - H[k]), axis=1)
    return out
def tune_e(N, n, E, v, nu, yv, yp, C=np.geomspace(.35, 6, 9)):
    l = C * np.sqrt(2 * np.log(2 / AL) / (n * max(v, 1e-9))); x = np.minimum(l * nu, .98); tp = np.unique(np.round(x / nu / (1 - x), 12)); y = np.minimum(l * (1 - nu), .98) / (1 - nu); tm = np.unique(np.round(-y / (1 + y * nu), 12)); R_ = []
    for t, sg in ((tp, 1), (tm, -1)):
        num = n * (np.log1p(np.outer(t, yv)) @ yp); a, b = np.zeros(len(t), int), np.full(len(t), N)
        while (b - a > 1).any(): z = (a + b) // 2; rej = num - logDe(N, n, E, z, t) >= TH; up = rej if sg > 0 else ~rej; a, b = np.where(up, z, a), np.where(up, b, z)
        R_.append(t[np.argmin(a) if sg < 0 else np.argmax(b)])
    return R_
rows = []; t0 = time.time(); ref = pd.read_csv(RES / f"exp76_{ds}_{q}.csv")
for jb, (pr, TG) in enumerate(JOBS):
    D = [v for v in (solve(pr, *z, False) for z in AK) if v]; Q = []; bad = 0; p0 = g @ pr; gv = p0 * (1 - p0)
    for s, t, a in D:
        on = t > 1e-12; lo, R = a[on].min(), np.ptp(a[on]); y = np.where(on, np.clip((a - lo) / R, 0, 1), 0); e = sp.H.T @ (t * a) - g; E = enclose(M, s, y, g); good = E[1][1] > E[0][1] and E[1][0] > E[0][0]; bad += not good; w = (t * (sp.H @ pr))[on]; Q.append((s, t, a, lo, R, y, e.min(), e.max(), E, good, sp.evaluate(t, a, g, pr), y[on], w / w.sum()))
    print(ds, q, jb, "designs", len(D), "order violated", bad, round(time.time() - t0), flush=True)
    for nm, k in TG.items():
        N = len(k); T = int(g[k].sum()); pi = np.bincount(k, minlength=M + 1) / N; cc = (tc * (sp.H @ pi)) @ sp.m
        for L in (LABS or [f * N * cc for f in FR]):
            rr = ref[(ref.target == nm) & (abs(ref.L / L - 1) < 1e-9)].iloc[0]; P = {"asym": [], "gbet": [], "gtest": []}; pre = []
            for i, (s, t, a, lo, R, y, e0, e1, E, good, ev, yv, p) in enumerate(Q):
                n = int(L / ev["cost"])
                if not 5 <= n <= N: continue
                mu = float(p @ yv); b = B6(n, lo, R, max(ev["var"], 1e-7), np.clip(ev["mean"], lo + .01 * R, lo + .99 * R)); c = b.ci(n * np.log1p(np.outer(b.t, yv)) @ p); c = (max(0, c[0] - e1), min(1, c[1] - e0)); P["asym"].append((N * (c[1] - c[0]) / 2, i, b.t))
                if good:
                    v = max((1 - n / N) * gv + ev["var"] - gv, 1e-7) / R ** 2; tp, tm = tune_e(N, n, E, v, np.clip(mu, .01, .99), yv, p); u = -tm / (1 + tm); tt = (tp * F, -(u * F) / (1 + u * F)); C = CertE(N, n, lo, R, *tt, E, SL); c = C.ci(n * np.log1p(np.outer(C.t, yv)) @ p); P["gbet"].append((np.ptp(c) / 2 if c else np.inf, i, tt))
                    g1, g0 = np.mean(E[1]), np.mean(E[0]); sd = np.sqrt(max(mu * (1 - mu) - gv * (g1 - g0) ** 2, 0) / n + gv * (g1 - g0) ** 2 * (1 / n - 1 / N)) / (g1 - g0); pre.append((2 * sd + (np.ptp(E[1]) * p0 + np.ptp(E[0]) * (1 - p0)) / 2 / (g1 - g0), i, n, mu))
            for _, i, n, mu in sorted(pre)[:3]: P["gtest"].append((np.ptp(ci_test2(int(round(n * mu)), N, n, Q[i][8])) / 2, i, None))
            r = dict(data=ds, query=q, target=nm, N=N, truth=T, L=L, proposed=rr.ours_hw, resolve_hw=rr.resolve_hw); pl = {"resolve": rr.plan_resolve}
            for me, V in P.items():
                if not V: continue
                w, i, tt = min(V, key=lambda z: z[0]); pl[me] = w; s, t, a, lo, R, y, e0, e1, E, *_ = Q[i]; n = min(N, int(L / sp.evaluate(t, a, g, pi)["cost"])); W, cv, ca = [], [], {}
                if me == "asym": ev = Q[i][10]; b = B6(n, lo, R, max(ev["var"], 1e-7), np.clip(ev["mean"], lo + .01 * R, lo + .99 * R))
                if me == "gbet": C = CertE(N, n, lo, R, *tt, E, SL)
                for _ in range(1000):
                    z, _m = walk(k[RNG.permutation(N)[:n]], M, s, y, RNG)
                    if me == "asym": uq, cn = np.unique(z, return_counts=True); c = b.ci(np.log1p(np.outer(b.t, uq)) @ cn); c = (N * max(0, c[0] - e1), N * min(1, c[1] - e0))
                    elif me == "gbet": c = C.ci(C.num(z))
                    else:
                        S1 = int((RNG.random(n) < z).sum())
                        if S1 not in ca: ca[S1] = ci_test2(S1, N, n, E)
                        c = ca[S1]
                    W.append((c[1] - c[0]) / 2 if c else 0); cv.append(c is not None and c[0] - 1e-9 <= T <= c[1] + 1e-9)
                r |= {f"{me}_hw": np.mean(W), f"{me}_cov": np.mean(cv), f"{me}_plan": w, f"{me}_emin": e0, f"{me}_emax": e1, f"{me}_n": n}
            r["resolve_plan"] = rr.plan_resolve; r["choice"] = min(pl, key=pl.get); r["base_hw"] = r[r["choice"] + "_hw"]; r["ratio"] = r["proposed"] / r["base_hw"]; rows.append(r)
        pd.DataFrame(rows).to_csv(RES / f"exp79_{ds}_{q}.csv", index=False); print("done", nm, round(time.time() - t0), flush=True)
