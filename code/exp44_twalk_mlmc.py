"""Distribution-free competitors for the majority count (our re-implementations).
T-WALK (Lee & Valiant, Alg. 1): stop with 0 as soon as 2x <= m; at n_max output a fixed coefficient.
  published: n_max = 15 and the coefficients printed in their Sec. 6 (tuned by them for gap Delta >= 0.3);
  min4: coefficient min(4, n/(2x-n)), n_max in {7,11,15,21,25}; best n_max for the TARGET reported (favours them).
  block: their Alg. 2, virtual flips = majority of b raters (b=3: 11 virtual, b=5: 7 virtual), Monte Carlo.
MLMC: levels m = 1,2,4,9,18,36 (nested raters, coarse = average over the disjoint sub-groups), top level is exact, so it is
  unbiased; starting level and allocation from the planning prior. Standard, not the adaptive variant.
Two targets: the real emotion, and the same items restricted to |p - 1/2| >= 0.3 (their gap assumption holds).
Raters are drawn without replacement for everybody. RMSE per database of N items, L labels."""
import numpy as np, pandas as pd
from itertools import combinations
from acq import optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
RNG = np.random.default_rng(1244); g = queries(M)["majority"]; Ls = (600, 2400, 9600, 38400); Ks = np.arange(M + 1); GAP = np.abs(Ks / M - .5) >= .3 - 1e-9
PUB = {8: 0, 9: 6.913, 10: 5.032, 11: 2.101, 12: .636, 13: 1.965, 14: 1.016, 15: 1.009}

def twalk(nm, coef):
    st = ((SP.m >= 1) & (2 * SP.x <= SP.m)) | (SP.m >= nm); t = SP.rho_tau(st.astype(float))[1]
    return t, np.array([coef(x) if (m == nm and 2 * x > m) else 0. for m, x in zip(SP.m, SP.x)])

def ev(mu_c, pi): return mu_c["mean"] - g @ pi, mu_c["var"] * mu_c["cost"]

def block(k, b, nv, n=400000):
    K = k[RNG.integers(0, len(k), n)]; R = np.argsort(RNG.random((n, M)), 1) < K[:, None]; V = (R[:, :b * nv].reshape(n, nv, b).sum(2) * 2 > b); c = V.cumsum(1); j = np.arange(1, nv + 1); s = 2 * c <= j; stop = np.where(s.any(1), s.argmax(1) + 1, nv); out = np.where(s.any(1), 0., np.minimum(4, nv / np.maximum(2 * c[:, -1] - nv, 1e-9)))
    return {"mean": out.mean(), "var": out.var(), "cost": b * stop.mean()}

def mlmc_tables(n=60000):
    """E[D_l^2 | K], E[D_l | K] for level l by Monte Carlo over raters (common to all distributions)."""
    LV = [1, 2, 4, 9, 18, 36]; T = {}
    for K in Ks:
        R = np.argsort(RNG.random((n, M)), 1) < K; C = np.c_[np.zeros(n, int), R.cumsum(1)]; f = lambda a, b: ((C[:, b] - C[:, a]) * 2 > (b - a)).astype(float)
        for l, m in enumerate(LV):
            fine = f(0, m); T[l, K, 0] = (fine.mean(), (fine ** 2).mean())
            if l:
                mc = LV[l - 1]; d = fine - np.mean([f(i * mc, (i + 1) * mc) for i in range(m // mc)], 0); T[l, K, 1] = (d.mean(), (d ** 2).mean())
    return LV, T

LV, T = mlmc_tables()
def mlmc(pi_plan, pi):
    best = None
    for s in range(len(LV)):
        def V(p):
            o = []
            for l in range(s, len(LV)):
                z = 0 if l == s else 1; e = np.array([T[l, K, z] for K in Ks]); o.append(max(p @ e[:, 1] - (p @ e[:, 0]) ** 2, 1e-9))
            return np.array(o)
        c = np.array(LV[s:], float); vp = V(pi_plan); a = np.sqrt(vp / c); J = lambda v: (v / a).sum() * (a @ c)
        if best is None or J(vp) < best[0]: best = (J(vp), J(V(pi)), s)
    return best[1], LV[best[2]]

sk = np.concatenate([load(e)[0] for e in SRC]); tr = hist(sk, .02); trg = np.where(GAP, np.bincount(sk, minlength=M + 1), 0) + 1e-9; trg = .98 * trg / trg.sum() + .02 / (M + 1)
OUR = {"real": optimize(SP, g, tr, kappas=np.geomspace(.9, 20, 16))[0], "gap": optimize(SP, g, trg, kappas=np.geomspace(.9, 20, 16))[0]}; rows = []
for emo in ("anger", "disgust", "fear"):
    k0 = load(emo)[0]
    for tgt, k in (("real", k0), ("gap holds", k0[GAP[k0]])):
        N = len(k); pi = hist(k, 0); A = {}
        A["ours (plan: 3 emotions)"] = ev(SP.evaluate(OUR["real"][2], OUR["real"][3], g, pi), pi)
        if tgt != "real": A["ours (plan: 3 emotions, gap known)"] = ev(SP.evaluate(OUR["gap"][2], OUR["gap"][3], g, pi), pi)
        A["T-WALK published 15"] = ev(SP.evaluate(*twalk(15, PUB.get), g, pi), pi)
        C = {n: ev(SP.evaluate(*twalk(n, lambda x, n=n: min(4, n / (2 * x - n))), g, pi), pi) for n in (7, 11, 15, 21, 25)}; n = min(C, key=lambda n: C[n][0] ** 2 + C[n][1] / 2400); A[f"T-WALK min4 best"] = C[n]
        for b, nv in ((3, 11), (5, 7)): A[f"T-WALK block b={b}"] = ev(block(k, b, nv), pi)
        J, s = mlmc(tr, pi); A["MLMC (unbiased)"] = (0., J)
        for nm, (b, J) in A.items(): rows.append({"target": tgt, "emo": emo, "N": N, "truth": int(g[k].sum()), "share_outside_gap%": 100 * GAP[k0].mean(), "method": nm, "bias": N * b, **{f"L{L}": N * np.sqrt(b ** 2 + J / L) for L in Ls}})
D = pd.DataFrame(rows); D.to_csv(RES / "exp44_twalk_mlmc.csv", index=False); pd.set_option("display.width", 220); print(D.round(1).to_string(index=False))
