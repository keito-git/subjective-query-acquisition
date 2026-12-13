"""CrowdScreen-type baseline (Parameswaran et al.): probabilistic per-item strategies from a linear program.

Adaptation to a finite panel: the hidden item value is g(K) in {0,1}; the planning prior pi(K) (transferred, as for our
policy) replaces their selectivity and error rates. For a cost bound kappa the LP minimises the expected probability of
a wrong item decision. COUNT = (N/n) * number of accepted items. kappa is chosen under the PRIOR to minimise the MSE of
the count for the given label budget L. RMSE is then computed exactly under the target's true distribution.
cs_corrected subtracts the bias predicted by the prior. This is our re-implementation, not the authors' code.
"""
from __future__ import annotations
import cvxpy as cp, numpy as np, pandas as pd
from acq import optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC


def strategies(g, pi):
    S = len(SP.m); G1 = SP.H @ (pi * g); G0 = SP.H @ (pi * (1 - g)); P = G1 + G0
    t1, t0, c = (cp.Variable(S, nonneg=True) for _ in range(3)); k = cp.Parameter(nonneg=True); r0 = np.zeros(S); r0[0] = 1
    pr = cp.Problem(cp.Minimize(G0 @ t1 + G1 @ t0), [t1 + t0 + c == r0 + SP.F @ c, c[SP.m == M] == 0, (P * SP.m) @ (t1 + t0) <= k])
    for v in np.r_[np.geomspace(1, 22, 24)]:
        k.value = v; pr.solve(solver="CLARABEL"); yield np.maximum(t1.value, 0), np.maximum(t0.value, 0)


def stats(t1, t0, g, pi):
    P = SP.H @ pi; mu = t1 @ P; return mu, mu - g @ pi, (t1 + t0) @ (P * SP.m)


def main():
    tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); rows = []; Q = queries(M)
    for q in ("majority", "agree75", "contested"):
        g = Q[q]; cand = list(strategies(g, tr)); ours = optimize(SP, g, tr, kappas=np.geomspace(.9, 20, 18))[0]
        pr = [stats(*c, g, tr) for c in cand]
        for L in (600, 2400, 9600, 38400):
            mse = lambda s, b: b ** 2 + s[0] * (1 - s[0]) * s[2] / L
            i = int(np.argmin([mse(s, s[1]) for s in pr])); j = int(np.argmin([mse(s, 0) for s in pr]))
            for emo in ("anger", "disgust", "fear"):
                pi = hist(load(emo)[0], 0); s = stats(*cand[i], g, pi); u = stats(*cand[j], g, pi); o = SP.evaluate(ours[2], ours[3], g, pi)
                orc = min(np.sqrt(mse(stats(*c, g, pi), stats(*c, g, pi)[1])) for c in cand); N = 3110
                rows.append({"query": q, "L": L, "emo": emo, "truth": N * g @ pi, "ours": N * np.sqrt(o["var"] * o["cost"] / L), "crowdscreen": N * np.sqrt(mse(s, s[1])),
                             "cs_bias": N * s[1], "cs_raters": s[2], "cs_corrected": N * np.sqrt(mse(u, u[1] - pr[j][1])), "cs_oracle_kappa": N * orc})
    D = pd.DataFrame(rows); D.to_csv(RES / "exp26_crowdscreen.csv", index=False); pd.set_option("display.width", 200); print(D.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
