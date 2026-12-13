"""Stopping policies planned WITHOUT any target-query information (c0 = 0, labels L = 600).

Planning priors: oracle (true pi; upper bound) | transfer (pooled pi of joy, sadness, surprise) | flat (uniform on 0..M).
llm_strata: items stratified by the gpt-4.1 estimate f (edges fixed a priori); each stratum uses the transferred
pi(K | f bin) from the same three other emotions; items per stratum n_j ~ W_j sqrt(var_j / cost_j) under the prior.
multi_depth: mixture of depths whose stopping does not depend on the answers (ablation; unbiased, same optimiser).
All policies are unbiased for any target distribution; RMSE is exact under the target's true distribution.
Monte Carlo (2000 runs) checks RMSE, CLT coverage and realised labels. Items are drawn with replacement.
"""
from __future__ import annotations
import cvxpy as cp, numpy as np, pandas as pd
from acq import Space, optimize, queries
from exp2_analyze import RES
from exp9_semantics_cost import persona_arrays

RNG = np.random.default_rng(1230); M, L = 36, 600; SP = Space(M); KAP = np.geomspace(0.9, 36, 18)
EDGES = np.array([0.05, 0.20, 0.40]); SRC = ("joy", "sadness", "surprise")


def load(emo):
    """number of yes answers per item, items with all M raters; second value kept for compatibility"""
    A = persona_arrays(emo); k = np.array([int(A[i].sum()) for i in A if len(A[i]) == M]); return k, None


def hist(k, eps):
    return (1 - eps) * np.bincount(k, minlength=M + 1) / max(len(k), 1) + eps / (M + 1)


def multi_depth(g, pi):
    """Depth mixture: tau_s = T_m for every x."""
    P = SP.H @ pi; best = None; T = cp.Variable(M + 1, nonneg=True); S = len(SP.m); E = np.eye(M + 1)[SP.m]
    B, t, kap = cp.Variable(S), cp.Variable(S, nonneg=True), cp.Parameter(nonneg=True); tau = E @ T
    pr = cp.Problem(cp.Minimize(P @ t), [cp.sum(T) == 1, SP.H.T @ B == g, T @ np.arange(M + 1) <= kap, cp.SOC(tau + t, cp.vstack([2 * B, tau - t]))])
    for k in KAP:
        kap.value = k
        try: pr.solve(solver="CLARABEL")
        except cp.SolverError: continue
        if T.value is None: continue
        Tm = np.where(T.value < 1e-6, 0, T.value); Tm /= Tm.sum(); ta = E @ Tm; a, r = SP.best_a(ta, g, pi)
        if r > 1e-6: continue
        e = SP.evaluate(ta, a, g, pi)
        if best is None or e["cost"] * e["var"] < best[0]: best = (e["cost"] * e["var"], None, ta, a, e)
    return best


def simulate(k, n, stop, a):
    """Run the policy on n items drawn with replacement; returns estimates and labels used."""
    K = k[RNG.integers(0, len(k), n)]; x = np.zeros(n, int); m = np.zeros(n, int); live = np.ones(n, bool); base = SP.m * (SP.m + 1) // 2
    while True:
        s = m * (m + 1) // 2 + x; live &= ~(RNG.random(n) < stop[s])
        if not live.any(): return a[s], m
        yes = RNG.random(n) < (K - x) / np.maximum(M - m, 1); x = x + (live & yes); m = m + live


def main(reps=2000):
    src = [load(e) for e in SRC]; ks, bs = np.concatenate([s[0] for s in src]), np.concatenate([s[1] for s in src]); rows = []
    for q, g in queries(M).items():
        tr = hist(ks, .02); plans = {"transfer": optimize(SP, g, tr, kappas=KAP)[0], "flat": optimize(SP, g, np.full(M + 1, 1 / (M + 1)), kappas=KAP)[0],
                                     "multi_depth_transfer": multi_depth(g, tr)}
        strat = [optimize(SP, g, hist(ks[bs == j], .02), kappas=KAP)[0] for j in range(4)]
        for emo in ("anger", "disgust", "fear"):
            k, b = load(emo); N = len(k); pi = hist(k, 0); Q = N * pi @ g; P = {"oracle": optimize(SP, g, hist(k, .001), kappas=KAP)[0], **plans}
            for nm, (_, stop, ta, a, _) in P.items():
                e = SP.evaluate(ta, a, g, pi); r = {"query": q, "emo": emo, "truth": Q, "plan": nm, "rmse": N * np.sqrt(e["var"] * e["cost"] / L), "bias": N * e["mean"] - Q, "raters": e["cost"]}
                if stop is not None and nm != "flat":
                    n = int(L / e["cost"]); est = []; cv = []; lab = []
                    for _ in range(reps):
                        y, m = simulate(k, n, stop, a); se = N * y.std(ddof=1) / n ** .5; est.append(N * y.mean() - Q); cv.append(abs(est[-1]) <= 1.96 * se); lab.append(m.sum())
                    r |= {"mc_rmse": np.sqrt(np.mean(np.square(est))), "coverage": np.mean(cv), "labels": np.mean(lab), "labels_sd": np.std(lab)}
                rows.append(r)
            W = np.bincount(b, minlength=4) / N; ev = [SP.evaluate(s[2], s[3], g, hist(k[b == j], 0)) for j, s in enumerate(strat)]
            al = W * np.sqrt([s[4]["var"] / s[4]["cost"] for s in strat]) + 1e-3 * W; al = np.maximum(al / al.sum(), .05 * W)
            cst = np.array([e["cost"] for e in ev]); n = np.maximum(al / (al @ cst) * L, 5).round().astype(int)
            r = {"query": q, "emo": emo, "truth": Q, "plan": "llm_strata", "rmse": N * np.sqrt(sum(W[j] ** 2 * ev[j]["var"] / n[j] for j in range(4))),
                 "bias": N * sum(W[j] * ev[j]["mean"] for j in range(4)) - Q, "raters": n @ cst / n.sum()}; est, cv, lab = [], [], []
            for _ in range(reps):
                z = [simulate(k[b == j], n[j], strat[j][1], strat[j][3]) for j in range(4)]; d = N * sum(W[j] * z[j][0].mean() for j in range(4)) - Q
                se = N * np.sqrt(sum(W[j] ** 2 * z[j][0].var(ddof=1) / n[j] for j in range(4))); est.append(d); cv.append(abs(d) <= 1.96 * se); lab.append(sum(v[1].sum() for v in z))
            r |= {"mc_rmse": np.sqrt(np.mean(np.square(est))), "coverage": np.mean(cv), "labels": np.mean(lab), "labels_sd": np.std(lab)}; rows.append(r)
        print("done", q, flush=True)
    D = pd.DataFrame(rows); D.to_csv(RES / "exp24_policy_realistic.csv", index=False)
    F = pd.read_csv(RES / "exp23_policy_potential.csv"); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    T = D.pivot_table(index=["query", "emo"], columns="plan", values="rmse").reset_index().merge(F[["query", "emo", "full", "curtailed", "fixed_odd_best", "fixed_any_best"]], on=["query", "emo"])
    print(T.round(1).to_string(index=False)); print(D.drop(columns=["truth"]).round(3).to_string(index=False))

if __name__ == "__main__":
    main()
