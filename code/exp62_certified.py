"""All 188 interval conditions with ONE certified implementation (exp61_lib): residual-aware, monotone t-form, exact hull.
Planning rule, splits, budgets and the plan-only switch are unchanged from exp49/53/56b; only the interval differs. 2,000 runs
(CIFAR-10H: 1,000). Designs are cached. 'labels' = realised mean labels; the comparator uses the same realised budget L."""
import sys, time, cvxpy as cp, numpy as np, pandas as pd
from scipy.stats import hypergeom
from acq import queries
from exp2_analyze import RES
from exp61_lib import Cert, residual, AL
from exp62_lib import setup, walk
ds, q = sys.argv[1], sys.argv[2]; RNG = np.random.default_rng(1262); sp, JOBS, AK, FR, LABS = setup(ds); M = sp.M; S = len(sp.m); g = queries(M)[q]
st = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(sp.m, sp.x)], float); st[sp.m == M] = 1; tc = sp.rho_tau(st)[1]
def solve(pr, A, kap):
    P = sp.H @ pr; t, c, u = (cp.Variable(S, nonneg=True) for _ in range(3)); B = cp.Variable(S); r0 = np.zeros(S); r0[0] = 1
    try: cp.Problem(cp.Minimize(P @ u), [t + c == r0 + sp.F @ c, c[sp.m == M] == 0, (P * sp.m) @ t <= kap, sp.H.T @ B == g, cp.SOC(t + u, cp.vstack([2 * B, t - u])), cp.abs(B) <= A * t]).solve(solver="CLARABEL")
    except cp.SolverError: return None
    if t.value is None: return None
    ta, ca = np.maximum(t.value, 0), np.maximum(c.value, 0); r = ta + ca; s = np.where(r > 1e-9, ta / np.maximum(r, 1e-300), 1.); s = np.where(s < 1e-5, 0, np.where(s > 1 - 1e-5, 1, s)); s[sp.m == M] = 1
    a, res = sp.best_a(sp.rho_tau(s)[1], g, pr); return (s, a) if res < 1e-6 else None
rows = []; t0 = time.time()
for jb, (pr, TG) in enumerate(JOBS):
    f = RES / f"exp62_designs_{ds}_{q}_{jb}.npz"
    if ds == "persona": Z = np.load(RES / f"exp47_designs_{q}.npz"); D = list(zip(Z["stop"], Z["a"]))[:-1]
    elif f.exists(): Z = np.load(f); D = list(zip(Z["stop"], Z["a"]))
    else: D = [v for v in (solve(pr, *z) for z in AK) if v]; np.savez(f, stop=[d[0] for d in D], a=[d[1] for d in D])
    T_ = [sp.rho_tau(s)[1] for s, _ in D]; ETA = [residual(sp.m, sp.x, s, a, g) for s, a in D]; EV = [sp.evaluate(t, a, g, pr) for t, (_, a) in zip(T_, D)]; print(ds, q, jb, "designs", len(D), "max residual %.1e" % max(ETA), round(time.time() - t0), "s", flush=True)
    p0 = g @ pr; gv = p0 * (1 - p0); cp0 = (tc * (sp.H @ pr)) @ sp.m
    for nm, k in TG.items():
        N = len(k); T = int(g[k].sum()); pi = np.bincount(k, minlength=M + 1) / N; cc = (tc * (sp.H @ pi)) @ sp.m; TT = np.arange(N + 1)
        def hy(x, n): ok = (hypergeom.sf(x - 1, N, TT, n) > AL / 2) & (hypergeom.cdf(x, N, TT, n) > AL / 2); return np.ptp(TT[ok]) / 2
        def mk(i, n): on = T_[i] > 0; a = D[i][1]; lo, R = a[on].min(), np.ptp(a[on]); return Cert(N, n, lo, R, max((1 - n / N) * gv + EV[i]["var"] - gv, 1e-7), p0, ETA[i]), on, lo, R
        def planned(i, n): C, on, lo, R = mk(i, n); p = (T_[i] * (sp.H @ pr))[on]; c = C.ci(n * np.log1p(np.outer(C.t, np.clip((D[i][1][on] - lo) / R, 0, 1))) @ (p / p.sum())); return np.ptp(c) / 2 if c else np.inf
        for L in (LABS or [f_ * N * cc for f_ in FR]):
            PW = [planned(i, n) if 5 <= (n := int(L / EV[i]["cost"])) <= N else np.inf for i in range(len(D))]; ncp = min(N, int(L / cp0)); pc = hy(int(round(ncp * p0)), ncp); nc = min(N, int(L / cc)); hw = {}
            cw = np.mean([hw.setdefault(x, hy(x, nc)) if x not in hw else hw[x] for x in hypergeom.rvs(N, T, nc, size=2000, random_state=RNG)]); r = {"data": ds, "query": q, "target": nm, "N": N, "truth": T, "L": L, "budget%": 100 * L / (N * cc), "curt_hw": cw, "switch": bool(pc < min(PW))}
            if np.isfinite(min(PW)):
                i = int(np.argmin(PW)); n = min(N, int(L / sp.evaluate(T_[i], D[i][1], g, pi)["cost"])); C, on, lo, R = mk(i, n); cov, w, lab, emp = [], [], [], 0
                for _ in range(1000 if ds == "cifar" else 2000):
                    y, m = walk(k[RNG.permutation(N)[:n]], M, *D[i], RNG); c = C.ci(C.num(np.clip((y - lo) / R, 0, 1))); lab.append(m.sum()); emp += c is None; cov.append(c is not None and c[0] <= T <= c[1]); w.append(np.ptp(c) / 2 if c else 0)
                r |= {"n": n, "R": R, "eta": ETA[i], "labels": np.mean(lab), "coverage": np.mean(cov), "hw": np.mean(w), "empty": emp, "D_calls_per_run": C.calls / len(w)}
            r["ratio"] = 1. if r["switch"] or "hw" not in r else r["hw"] / max(cw, 1e-9); r["raw_ratio"] = r.get("hw", np.nan) / max(cw, 1e-9); rows.append(r)
        pd.DataFrame(rows).to_csv(RES / f"exp62_{ds}_{q}.csv", index=False); print("done", nm, round(time.time() - t0), "s", flush=True)
