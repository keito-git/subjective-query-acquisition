"""With the frozen rule of exp69 (bet | test | resolve, chosen by planned width):
(A) Persona-E2: typical number of judgments at which the half-width is <= 20% of the TRUE count (deterministic typical widths: the statistic is
    replaced by its expectation on the target). Not a relative-error guarantee.  (B) Theorem 7 vs Theorem 6 normaliser for the same bets.
(C) ChaosNLI: plan made with the TRUE target distribution (oracle) versus the SNLI plan, same candidates (A,kappa) re-solved."""
import sys, numpy as np, pandas as pd, types
src = open("exp69_final_intervals.py").read(); mode, q0 = sys.argv[1], sys.argv[2]; sys.argv = ["x", "persona" if mode != "oracle" else "chaosnli", q0]
ns = {}; exec(src[:src.index("rows = []; t0")], ns); globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
body = src[src.index("    Z = np.load("):src.index("    for nm, k in TG.items():")]; import textwrap; body = textwrap.dedent(body)
def typ_bet(D, T_, Q, ETA, b, N, n, pi, macl=False):
    _, i, tt = b; lo, R, *_ = Q[i]; on = T_[i] > 0; p = (T_[i] * (sp.H @ pi))[on]; C = CertT(N, n, lo, R, *tt, ETA[i])
    if macl: C.logD = lambda T: n * np.log1p(C.t * (C.u0 + (C.u1 - C.u0) * T / N))
    c = C.ci(n * np.log1p(np.outer(C.t, np.clip((D[i][1][on] - lo) / R, 0, 1))) @ (p / p.sum())); return np.ptp(c) / 2
def typ_test(Q, ETA, s, N, n, T): _, i = s; lo, R, _, _, u0, u1 = Q[i]; return np.ptp(ci_test(int(round(T / N * n * u1 + (1 - T / N) * n * u0)), N, n, u1, u0, ETA[i] / R)) / 2
def hyw(x, n, N): TT = np.arange(N + 1); ok = (hypergeom.sf(x - 1, N, TT, n) > AL / 2) & (hypergeom.cdf(x, N, TT, n) > AL / 2); return np.ptp(TT[ok]) / 2
rows = []
if mode == "labels":
    ds = "persona"; q = q0; jb = 0; pr, TG = JOBS[0]; exec(body); N = 3110; LG = np.unique(np.geomspace(600, 80000, 45).round().astype(int)); PL = [plan(N, L) for L in LG]; print("plans", flush=True)
    for nm, k in TG.items():
        T = int(g[k].sum()); pi = np.bincount(k, minlength=M + 1) / N; cc = (tc * (sp.H @ pi)) @ sp.m; W = {"ours": [], "resolve": []}; ch = []
        for L, (b, s) in zip(LG, PL):
            nc = min(N, int(L / cc)); wr = hyw(int(round(nc * T / N)), nc, N); W["resolve"].append((nc * cc, wr)); ncp = min(N, int(L / cp0)); c = {"resolve": hyw(int(round(ncp * p0)), ncp, N), **({"bet": b[0], "test": s[0]} if b else {})}; me = min(c, key=c.get); ch.append(me)
            if me == "resolve": W["ours"].append((nc * cc, wr)); continue
            i = b[1] if me == "bet" else s[1]; co = sp.evaluate(T_[i], D[i][1], g, pi)["cost"]; n = min(N, int(L / co)); w = typ_bet(D, T_, Q, ETA, b, N, n, pi) if me == "bet" else typ_test(Q, ETA, s, N, n, T); W["ours"].append((n * co, w))
            if me == "bet" and L in LG[np.searchsorted(LG, (2400, 9600, 19200))]: rows.append(dict(kind="fpc", query=q, target=nm, L=L, n=n, w7=w, w6=typ_bet(D, T_, Q, ETA, b, N, n, pi, True)))
        r = dict(kind="rel20", query=q, target=nm, truth=T, all_items=N * cc, choices="".join(c[0] for c in ch))
        for m_, v in W.items(): z = [l for l, w in v if w <= .2 * T]; r[m_] = min(z) if z else np.nan
        rows.append(r); print(r, flush=True)
else:
    ds = "chaosnli"; q = q0; s2 = open("exp62_certified.py").read(); cp_src = s2[s2.index("def solve("):s2.index("rows = []; t0")]; import cvxpy as cp; S = len(sp.m); exec(cp_src)
    for jb, (pr0, TG) in enumerate(JOBS):
        for nm, k in TG.items():
            N = len(k); T = int(g[k].sum()); pi = np.bincount(k, minlength=M + 1) / N; cc = (tc * (sp.H @ pi)) @ sp.m; pr = .999 * pi + .001 / (M + 1); D = [v for v in (solve(pr, *z) for z in AK) if v]; b2 = body[body.index("T_ ="):]; exec(b2)
            for f in FR:
                L = f * N * cc; b, s = plan(N, L); nc = min(N, int(L / cc)); wr = hyw(int(round(nc * T / N)), nc, N); c = {"resolve": wr, "bet": b[0] if b else np.inf, "test": s[0] if s else np.inf}; rows.append(dict(kind="oracle", query=q, target=nm, L=L, **{"oracle_" + x: y for x, y in c.items()}, oracle_ratio=min(c.values()) / wr)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / f"exp70_{mode}_{q0}.csv", index=False); print(pd.DataFrame(rows).round(2).to_string(index=False))
