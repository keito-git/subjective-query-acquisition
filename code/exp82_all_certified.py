"""Final interval step. Three valid intervals, each with its best design, and the shortest PLANNED one is used (pi0 only):
 bet  : t-form betting with Theorem 7 normaliser, residual-aware, t tuned on pi0, mixture x(.5,1,2)  (rule chosen on joy/sadness/surprise, exp68)
 test : outputs rounded to 0/1 -> test with known sensitivity u1 / false-positive rate u0; exact hypergeometric-binomial inversion
 resolve: curtailed full resolution + exact hypergeometric interval.
Usage: exp69_final_intervals.py dev|persona|chaosnli|dices|cifar query [reps]. All three are reported for every condition."""
import sys, time, numpy as np, pandas as pd
from scipy.stats import binom, hypergeom
from acq import queries
from exp2_analyze import RES
from exp61_lib import residual, AL
from exp62_lib import setup, walk
from exp68_lib import CertT, tune
from exp73_lib import CertE, enclose
from cert_lib import CertBet, ci_test_cert
SL = 1e-9      # covers 9 gammaln errors (2.6e-11 each, checked at every integer) plus the summation error
ds, q = sys.argv[1], sys.argv[2]; REP = int(sys.argv[3]) if len(sys.argv) > 3 else 500; RNG = np.random.default_rng(1269); sp, JOBS, AK, FR, LABS = setup("persona" if ds == "dev" else ds); M = sp.M; g = queries(M)[q]
if ds == "dev":
    from exp24_lib import load, SRC
    JOBS = [(JOBS[0][0], {e: load(e)[0] for e in SRC})]
st = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(sp.m, sp.x)], float); st[sp.m == M] = 1; tc = sp.rho_tau(st)[1]; F = np.array([.5, 1, 2])
def rng_(n, p, lo, hi): m, s = n * p, np.sqrt(n * p * (1 - p)); return np.arange(max(lo, int(m - 8.5 * s - 12)), min(hi, int(m + 8.5 * s + 12)) + 1)
def tail(s, T, N, n, u1, u0, upper, ex=1e-11):
    H = np.arange(max(0, n - N + T), min(n, T) + 1); w = hypergeom.pmf(H, N, T, n); k = w > 1e-14; out = ex
    for h, p in zip(H[k], w[k]): j = rng_(h, u1, 0, h); pj = binom.pmf(j, h, u1); out += p * (pj @ (binom.sf(s - 1 - j, n - h, u0) if upper else binom.cdf(s - j, n - h, u0)))
    return out
def ci_test(s, N, n, u1, u0, e):
    lo, hi = 0, N; up = lambda T: tail(s, T, N, n, min(u1 + e, 1), u0 + e, True) <= AL / 2; dn = lambda T: tail(s, T, N, n, u1 - e, max(u0 - e, 0), False) <= AL / 2
    if up(0):
        a, b = 0, N
        while b - a > 1: z = (a + b) // 2; a, b = (z, b) if up(z) else (a, z)
        lo = b
    if dn(N):
        a, b = 0, N
        while b - a > 1: z = (a + b) // 2; a, b = (a, z) if dn(z) else (z, b)
        hi = a
    return lo, hi
def ci_test2(s, N, n, E):
    lo, hi = 0, N; up = lambda T: tail(s, T, N, n, E[1][1], E[0][1], True, SL) <= AL / 2; dn = lambda T: tail(s, T, N, n, E[1][0], E[0][0], False, SL) <= AL / 2
    if up(0):
        a, b = 0, N
        while b - a > 1: z = (a + b) // 2; a, b = (z, b) if up(z) else (a, z)
        lo = b
    if dn(N):
        a, b = 0, N
        while b - a > 1: z = (a + b) // 2; a, b = (a, z) if dn(z) else (z, b)
        hi = a
    return lo, hi
rows = []; t0 = time.time()
for jb, (pr, TG) in enumerate(JOBS):
    Z = np.load(RES / (f"exp47_designs_{q}.npz" if ds in ("dev", "persona") else f"exp62_designs_{ds}_{q}_{jb}.npz")); D = list(zip(Z["stop"], Z["a"])); D = D[:-1] if ds in ("dev", "persona") else D
    T_ = [sp.rho_tau(s)[1] for s, _ in D]; ETA = [residual(sp.m, sp.x, s, a, g) for s, a in D]; EV = [sp.evaluate(t, a, g, pr) for t, (_, a) in zip(T_, D)]; p0 = g @ pr; gv = p0 * (1 - p0); cp0 = (tc * (sp.H @ pr)) @ sp.m; Q = []
    for i, (s, a) in enumerate(D): on = T_[i] > 0; lo, R = a[on].min(), np.ptp(a[on]); p = (T_[i] * (sp.H @ pr))[on]; Q.append((lo, R, np.clip((a[on] - lo) / R, 0, 1), p / p.sum(), -lo / R, (1 - lo) / R))
    def plan(N, L):
        B, S = [], []
        for i, (lo, R, yv, p, u0, u1) in enumerate(Q):
            n = int(L / EV[i]["cost"])
            if not 5 <= n <= N: continue
            v0 = max((1 - n / N) * gv + EV[i]["var"] - gv, 1e-7); tp, tm, _, _ = tune(N, n, lo, R, v0, p0, yv, p, ETA[i]); u = -tm / (1 + tm); tt = (tp * F, -(u * F) / (1 + u * F)); C = CertT(N, n, lo, R, *tt, ETA[i]); c = C.ci(n * np.log1p(np.outer(C.t, yv)) @ p); B.append((np.ptp(c) / 2 if c else np.inf, i, tt))
            th = u0 + p0 / R; S.append((np.sqrt(max(R ** 2 * th * (1 - th) - gv, 0) / n + gv * (1 / n - 1 / N)), i, n, th))
        if not B: return None, None
        b = min(B, key=lambda z: z[0]); S.sort(); s = min(((np.ptp(ci_test(int(round(n * th)), N, n, Q[i][5], Q[i][4], ETA[i] / Q[i][1])) / 2, i) for _, i, n, th in S[:3]), key=lambda z: z[0]); return b, s
    for nm, k in TG.items():
        N = len(k); T = int(g[k].sum()); pi = np.bincount(k, minlength=M + 1) / N; cc = (tc * (sp.H @ pi)) @ sp.m; TT = np.arange(N + 1)
        def hy(x, n): ok = (hypergeom.sf(x - 1, N, TT, n) > AL / 2) & (hypergeom.cdf(x, N, TT, n) > AL / 2); return np.ptp(TT[ok]) / 2
        for L in (LABS or [f * N * cc for f in FR]):
            ncp = min(N, int(L / cp0)); pc = hy(int(round(ncp * p0)), ncp); nc = min(N, int(L / cc)); hw = {}; cw = np.mean([hw.setdefault(x, hy(x, nc)) if x not in hw else hw[x] for x in hypergeom.rvs(N, T, nc, size=2000, random_state=RNG)]); b, s = plan(N, L); r = dict(data=ds, query=q, target=nm, N=N, truth=T, L=L, resolve_hw=cw, plan_resolve=pc)
            if b:
                for me, (pw, i, *tt) in (("bet", b), ("test", s)):
                    lo, R, _, _, u0, u1 = Q[i]; n = min(N, int(L / sp.evaluate(T_[i], D[i][1], g, pi)["cost"])); EN = enclose(M, D[i][0], np.where(T_[i] > 0, (D[i][1] - lo) / R, 0), g); C = CertE(N, n, lo, R, *tt[0], EN, SL) if me == "bet" else None; CB = CertBet(N, n, np.r_[tt[0][0], tt[0][1]], EN) if me == "bet" else None; ordr = EN[1][1] > EN[0][1] and EN[1][0] > EN[0][0]; dif = cnt = 0; wd = 0.; W, cv, lab, ca = [], [], [], {}
                    for _ in range(REP if me == "bet" else min(REP, 1000)):
                        y, m = walk(k[RNG.permutation(N)[:n]], M, *D[i], RNG); y = np.clip((y - lo) / R, 0, 1); lab.append(m.sum())
                        if me == "bet": c = CB.ci(CB.num(y)); c2 = C.ci(C.num(y)) if _ < 40 else c
                        else:
                            S = int((RNG.random(n) < y).sum())
                            c2 = None
                            if S not in ca: ca[S] = ci_test_cert(S, N, n, EN); c2 = ci_test2(S, N, n, EN) if len(ca) < 40 else ca[S]
                            c = ca[S]; c2 = c2 or c
                        dif += tuple(map(int, c or ())) != tuple(map(int, c2 or ())); W.append(np.ptp(c) / 2 if c else 0); cv.append(c is not None and c[0] <= T <= c[1])
                    r |= {f"{me}_differs": dif, f"{me}_order": ordr, f"{me}_hw": np.mean(W), f"{me}_cov": np.mean(cv), f"plan_{me}": pw, f"{me}_labels": np.mean(lab), f"{me}_n": n, f"{me}_R": R, f"{me}_planned_n": int(L / EV[i]["cost"]), f"{me}_planned_cost": EV[i]["cost"], f"{me}_real_cost": sp.evaluate(T_[i], D[i][1], g, pi)["cost"]}
            c = {"resolve": pc, **({"bet": b[0], "test": s[0]} if b else {})}; r["choice"] = min(c, key=c.get); r["ours_hw"] = r[r["choice"] + "_hw"]; r["ratio"] = r["ours_hw"] / max(cw, 1e-9); rows.append(r)
        pd.DataFrame(rows).to_csv(RES / f"exp82_{ds}_{q}.csv", index=False); print("done", ds, q, nm, round(time.time() - t0), "s", flush=True)
