"""Price of robustness and limits of early stopping.
Family Theta (subspace of functions of K): require E_pi0[theta(K)(E[a|K]-g(K))] = 0 for theta in Theta, i.e. unbiased for
every pi = pi0*theta. Theta_d = {1[g=1] q1(K) + 1[g=0] q0(K), deg q <= d}: d=0 is Lee & Valiant Sec 7, d=M is ours.
(1) PoR_d = J(Theta_M)/J(Theta_0) etc, J = min cost x variance under pi0.   (2) bias/RMSE under shifted targets.
(3) semi-synthetic map of PoR over M, beta shape, query.   (4) contamination alpha and the predicted crossover
L* = (J_rob - J_res)/b^2.   (5) range bound: R * E_K[#no asked]/(M-K) >= |g(K+1)-g(K)| and its tightness (LP)."""
import sys, cvxpy as cp, numpy as np, pandas as pd
from scipy.stats import betabinom
from acq import Space, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SRC

def theta_basis(g, pi, d):
    M = len(g) - 1; x = 2 * np.arange(M + 1) / M - 1; C = []
    for v in (g > .5, g <= .5):
        if v.sum() == 0: continue
        V = np.polynomial.legendre.legvander(x, min(d, v.sum() - 1)) * v[:, None]; q, r = np.linalg.qr(np.sqrt(pi)[:, None] * V); C.append(q * np.sqrt(pi)[:, None])
    return np.hstack(C)  # columns = pi0*theta, scaled

def design(sp, g, pi, d, kaps):
    S = len(sp.m); P = sp.H @ pi; t, c, u = (cp.Variable(S, nonneg=True) for _ in range(3)); B = cp.Variable(S); ka = cp.Parameter(nonneg=True); full = d >= sp.M
    W = theta_basis(g, pi, d); con = [sp.H.T @ B == g] if full else [W.T @ (sp.H.T @ B) == W.T @ g]
    pr = cp.Problem(cp.Minimize(P @ u), [t + c == np.eye(S)[0] + sp.F @ c, c[sp.m == sp.M] == 0, (P * sp.m) @ t <= ka, cp.SOC(t + u, cp.vstack([2 * B, t - u]))] + con); best = None
    for k in kaps:
        ka.value = k
        try: pr.solve(solver="CLARABEL")
        except cp.SolverError: continue
        if t.value is None: continue
        ta = np.maximum(t.value, 0); a = np.where(ta > 1e-8, B.value / np.maximum(ta, 1e-300), 0); ta = np.where(ta > 1e-8, ta, 0); e = sp.evaluate(ta, a, g, pi); J = e["var"] * e["cost"]
        if abs(e["mean"] - g @ pi) > 1e-3: continue
        if best is None or J < best[0]: best = (J, ta, a, sp.H.T @ (ta * a) - g)
    return best

def main():
    M = 36; sp = Space(M); tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); KA = np.geomspace(.5, 12, 14); N = 3110; rows, al, rg = [], [], []
    for q in ("majority", "agree75", "contested"):
        g = queries(M)[q]; D = {d: design(sp, g, tr, d, KA) for d in (0, 1, 2, 3, 5, M)}
        for d, b in D.items():
            r = {"query": q, "degree": "all K" if d == M else d, "J": b[0], "labels_vs_LV": b[0] / D[0][0], "worst_bias_items": N * np.abs(b[3]).max()}
            for emo in ("anger", "disgust", "fear"): r["bias_" + emo] = N * hist(load(emo)[0], 0) @ b[3]
            rows.append(r)
        for emo in ("anger", "fear"):
            T = hist(load(emo)[0], .001)
            for a in (0, .05, .1, .2, .4, .7, 1):
                pl = (1 - a) * T + a * tr; R0, R1 = design(sp, g, pl, 0, KA), design(sp, g, pl, M, KA); e0, e1 = sp.evaluate(R0[1], R0[2], g, T), sp.evaluate(R1[1], R1[2], g, T); b = e0["mean"] - g @ T; J0, J1 = e0["var"] * e0["cost"], e1["var"] * e1["cost"]
                al.append({"query": q, "emo": emo, "alpha": a, "TV": .5 * np.abs(pl - T).sum(), "lv_bias_items": N * b, "J_rob/J_lv": J1 / J0, "crossover_labels": (J1 - J0) / b ** 2 if b ** 2 > 1e-12 else np.inf})
        print("done", q, flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "exp41_families.csv", index=False); A = pd.DataFrame(al); A.to_csv(RES / "exp41_alpha.csv", index=False); pd.set_option("display.width", 220); print(R.round(4).to_string(index=False)); print(A.round(4).to_string(index=False))
    mp = []
    for m in (12, 36):
        s = Space(m)
        for (a, b) in ((.3, 1.5), (.5, .5), (1, 4), (1, 1), (4, 4), (12, 12), (3, 9)):
            pi = .98 * betabinom.pmf(np.arange(m + 1), m, a, b) + .02 / (m + 1)
            for q in ("majority", "agree75", "contested"):
                g = queries(m)[q]; x, y = design(s, g, pi, 0, KA), design(s, g, pi, m, KA)
                if x is None or y is None: continue
                bd = [K for K in range(m) if g[K] != g[K + 1]]; mp.append({"M": m, "beta": f"({a},{b})", "query": q, "truth": g @ pi, "boundary_mass": sum(pi[K] + pi[K + 1] for K in bd), "PoR": y[0] / x[0]})
    P = pd.DataFrame(mp); P.to_csv(RES / "exp41_map.csv", index=False); print(P.pivot_table(index=["M", "beta"], columns="query", values="PoR").round(3)); print(P.PoR.describe().round(3)); print("corr with log boundary mass", np.corrcoef(np.log(P.boundary_mass), P.PoR)[0, 1])
    # (5) minimal expected raters at the boundary panel for output width R
    g = queries(M)["majority"]; S = len(sp.m); K0 = 18; h = sp.H[:, K0]
    for Rw in (1, 1.5, 2, 3, 5, 8, 16, 36):
        t, c = cp.Variable(S, nonneg=True), cp.Variable(S, nonneg=True); B = cp.Variable(S); lo = cp.Variable(); Z = cp.Variable(S, nonneg=True)  # Z = B - lo*t is bilinear, so scan lo
        bst = np.inf
        for l in np.unique(np.r_[np.linspace(-(Rw - 1), 0, 7)]):
            pr = cp.Problem(cp.Minimize((h * sp.m) @ t), [t + c == np.eye(S)[0] + sp.F @ c, c[sp.m == M] == 0, sp.H.T @ B == g, B >= l * t, B <= (l + Rw) * t]); pr.solve(solver="CLARABEL")
            if pr.status in ("optimal", "optimal_inaccurate") and pr.value < bst: bst = pr.value; v = t.value; hit = (h * (sp.m - sp.x)) @ v / (M - K0)
        rg.append({"width_R": Rw, "min_raters_at_boundary": bst, "bound_on_no_votes (M-K)/R": (M - K0) / Rw, "achieved_no_votes": hit * (M - K0), "R*hit (>=1)": Rw * hit})
    G = pd.DataFrame(rg); G.to_csv(RES / "exp41_range.csv", index=False); print(G.round(3).to_string(index=False))
if __name__ == "__main__":
    main()
