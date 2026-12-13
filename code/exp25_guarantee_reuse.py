"""(A) Finite-sample intervals and labels for a target half-width; (B) one shared policy for five queries.

(A) Items are iid from the panel-count distribution of the target emotion (large database). Policy outputs lie in the
known range [min a, max a], so a hedged-capital betting interval (Waudby-Smith & Ramdas) on (Y - lo)/(hi - lo) is valid.
Policies are planned from OTHER emotions with the range penalised through |B| <= Amax tau (convex); Amax is chosen under
the planning prior by the empirical-Bernstein-type proxy width, never on the target. Baselines: curtailed full panel
(0/1 output) and full panel, both with the same betting interval.
(B) Policies reaching depth M estimate every query without bias from the SAME labels. Shared policy minimises the sum of
variances relative to each query's own optimum.
"""
from __future__ import annotations
import cvxpy as cp, numpy as np, pandas as pd
from acq import Space, optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, simulate, SP, M, SRC

RNG = np.random.default_rng(1231); KAP = np.geomspace(0.9, 20, 12); ALPHA = 0.05


def bet_ci(z, grid=4001):
    """Two-sided hedged capital CI for the mean of z in [0,1]; predictable plug-in bets, truncation 1/2."""
    n = len(z); t = np.arange(1, n + 1); mu = (0.5 + np.cumsum(z)) / (t + 1); s2 = (0.25 + np.cumsum((z - mu) ** 2)) / (t + 1)
    s2p = np.r_[0.25, s2[:-1]]; lam = np.sqrt(2 * np.log(2 / ALPHA) / (n * s2p))
    lo, hi = 0.0, 1.0
    for _ in range(3):  # refine grid around the retained set
        G = np.linspace(lo, hi, 401); lp = np.empty(401); lm = np.empty(401)
        for j, m in enumerate(G):
            a = np.minimum(lam, .5 / max(m, 1e-12)); b = np.minimum(lam, .5 / max(1 - m, 1e-12)); d = z - m
            lp[j] = np.log1p(a * d).sum(); lm[j] = np.log1p(-b * d).sum()
        keep = np.where(np.maximum(lp, lm) + np.log(.5) < np.log(1 / ALPHA))[0]; h = G[1] - G[0]
        if len(keep) == 0: i = np.argmin(np.maximum(lp, lm)); keep = np.array([i])
        lo, hi = max(0, G[keep[0]] - h), min(1, G[keep[-1]] + h)
    return lo, hi


def ranged(g, pi, Amax, shared=None):
    """Optimise with |a| <= Amax. shared: list of (g, weight) -> joint policy for several queries."""
    P = SP.H @ pi; S = len(SP.m); gs = shared or [(g, 1.0)]; tau, c = cp.Variable(S, nonneg=True), cp.Variable(S, nonneg=True); kap = cp.Parameter(nonneg=True)
    rho0 = np.zeros(S); rho0[0] = 1; con = [tau + c == rho0 + SP.F @ c, c[SP.m == M] == 0, (P * SP.m) @ tau <= kap]; obj = 0; Bs = []
    for gg, w in gs:
        B, t = cp.Variable(S), cp.Variable(S, nonneg=True); con += [SP.H.T @ B == gg, cp.SOC(tau + t, cp.vstack([2 * B, tau - t]))]; obj = obj + w * (P @ t); Bs.append(B)
        if Amax: con += [cp.abs(B) <= Amax * tau]
    pr = cp.Problem(cp.Minimize(obj), con); out = []
    for k in KAP:
        kap.value = k
        try: pr.solve(solver="CLARABEL")
        except cp.SolverError: continue
        if tau.value is None: continue
        ta, ca = np.maximum(tau.value, 0), np.maximum(c.value, 0); r = ta + ca
        stop = np.where(r > 1e-9, ta / np.maximum(r, 1e-300), 1.); stop = np.where(stop < 1e-5, 0, np.where(stop > 1 - 1e-5, 1, stop)); stop[SP.m == M] = 1
        _, tt = SP.rho_tau(stop); As = [SP.best_a(tt, gg, pi) for gg, _ in gs]
        if max(v[1] for v in As) > 1e-6: continue
        out.append((stop, tt, [v[0] for v in As]))
    return out


def width_proxy(e, rng, L):
    n = L / e["cost"]; return np.sqrt(2 * np.log(4 / ALPHA) * e["var"] / n) + rng * np.log(4 / ALPHA) / n


def run_ci(k, stop, a, e, L, reps):
    on = np.unique(np.r_[0, np.where(SP.rho_tau(stop)[1] > 0)[0]]); lo, hi = a[on].min(), a[on].max(); n = int(L / e["cost"]); cv, w = [], []
    for _ in range(reps):
        y, _ = simulate(k, n, stop, a); l, h = bet_ci((y - lo) / (hi - lo)); l, h = lo + (hi - lo) * np.array([l, h]); cv.append(l <= e["mean"] <= h); w.append((h - l) / 2)
    return np.mean(cv), np.mean(w)


def main(reps=200):
    ks = np.concatenate([load(e)[0] for e in SRC]); tr = hist(ks, .02); Q = queries(M); rows = []; pd.set_option("display.width", 220)
    val = {q: np.array([g[x] for x in SP.x]) for q, g in Q.items()}
    for q in ("majority", "agree75", "contested"):
        g = Q[q]; cand = [(A, s, t, a[0]) for A in (1.5, 2.5, 4, 8) for s, t, a in ranged(g, tr, A)]
        cs = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(SP.m, SP.x)], float); cs[SP.m == M] = 1; ct = SP.rho_tau(cs)[1]
        fs = (SP.m == M).astype(float); ft = SP.rho_tau(fs)[1]
        for L in (600, 2400, 9600):
            A, s, t, a = min(cand, key=lambda v: width_proxy(SP.evaluate(v[2], v[3], g, tr), np.ptp(v[3][v[2] > 0]), L))
            for emo in ("anger", "disgust", "fear"):
                k = load(emo)[0]; pi = hist(k, 0)
                for nm, ss, tt, aa in (("policy", s, t, a), ("curtailed", cs, ct, val[q]), ("full", fs, ft, val[q])):
                    e = SP.evaluate(tt, aa, g, pi); cv, w = run_ci(k, ss, aa, e, L, reps)
                    rows.append({"query": q, "L": L, "emo": emo, "method": nm, "Amax": A if nm == "policy" else np.nan, "coverage": cv, "half_width": w, "rmse_share": np.sqrt(e["var"] * e["cost"] / L), "raters": e["cost"]})
        print("done", q, flush=True)
    D = pd.DataFrame(rows); D.to_csv(RES / "exp25_guarantee.csv", index=False)
    print(D.pivot_table(index=["query", "L", "emo"], columns="method", values=["half_width", "coverage"]).round(4).to_string())
    # (B) reuse
    own = {q: optimize(SP, g, tr, kappas=KAP)[0][0] for q, g in Q.items()}; best = None
    for s, t, As in ranged(None, tr, None, shared=[(g, 1 / own[q]) for q, g in Q.items()]):
        ev = {q: SP.evaluate(t, a, Q[q], tr) for q, a in zip(Q, As)}; sc = sum(v["var"] * v["cost"] / own[q] for q, v in ev.items())
        if best is None or sc < best[0]: best = (sc, s, t, dict(zip(Q, As)))
    R = []
    for emo in ("anger", "disgust", "fear"):
        pi = hist(load(emo)[0], 0); N = 3110
        for q, g in Q.items():
            o = optimize(SP, g, tr, kappas=KAP)[0]; e = SP.evaluate(o[2], o[3], g, pi); u = SP.evaluate(best[2], best[3][q], g, pi)
            R.append({"emo": emo, "query": q, "separate_600each": N * np.sqrt(e["var"] * e["cost"] / 600), "separate_120each": N * np.sqrt(e["var"] * e["cost"] / 120),
                      "shared_600total": N * np.sqrt(u["var"] * u["cost"] / 600), "labels_shared_to_match_separate600": 600 * u["var"] * u["cost"] / (e["var"] * e["cost"])})
    R = pd.DataFrame(R); R.to_csv(RES / "exp25_reuse.csv", index=False); print(R.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
