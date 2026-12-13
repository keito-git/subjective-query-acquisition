"""exp64 after normalisation. If the restricted optimum stops unasked with prob 1-q and output c=E g, replace it by
A2 = q*A1 + (1-q)*c, always asking (A1 = A given asked). Same e(K), cost C/q, variance q*V: same product, smaller bound."""
import numpy as np, pandas as pd
from scipy.stats import betabinom, spearmanr
from acq import Space, queries
from exp2_analyze import RES
from exp41_lib import design
P = pd.read_csv(RES / "exp42_map.csv"); SPS = {m: Space(m) for m in (12, 36)}; rows = []
f = lambda U, k: (np.sqrt(1 - 2 * U) + np.sqrt(k * U)) ** 2 if U < .5 and U <= k * (1 - 2 * U) else (1 + k) * (1 - U)
for _, r in P.iterrows():
    m = int(r.M); s = SPS[m]; a, b = eval(r.beta); pi = .98 * betabinom.pmf(np.arange(m + 1), m, a, b) + .02 / (m + 1); g = queries(m)[r["query"]]
    J, t, av, e = design(s, g, pi, 0, np.array([r.cost_lv])); v = s.evaluate(t, av, g, pi); c = g @ pi; q = 1 - t[0]; t2 = t / q; t2[0] = 0; a2 = q * av + (1 - q) * av[0]; w = s.evaluate(t2, a2, g, pi); e2 = s.H.T @ (t2 * a2) - g
    U0, U = pi @ e ** 2 / v["var"], pi @ e2 ** 2 / w["var"]; rows.append(dict(M=m, beta=r.beta, query=r["query"], PoR=r.PoR, U0=U0, U=U, q=q, c_gap=av[0] - c if t[0] > 1e-6 else 0., prod_ratio=w["var"] * w["cost"] / (v["var"] * v["cost"]), C=w["cost"], bound0=f(U0, m / v["cost"] - 1), bound=f(U, m / w["cost"] - 1)))
D = pd.DataFrame(rows); D["slack"] = D.bound / D.PoR; D.to_csv(RES / "exp64b_price_bound_norm.csv", index=False); print(D.round(4).to_string(index=False))
for c in ("U0", "U", "bound0", "bound"): print(c, "violations", (D[c] < D.PoR * .999).sum() if "b" in c else "", "Spearman", round(spearmanr(D[c], D.PoR)[0], 3), {q: round(spearmanr(x[c], x.PoR)[0], 2) for q, x in D.groupby("query")}, "Pearson", round(np.corrcoef(D[c], D.PoR)[0, 1], 3))
print("slack quartiles", D.slack.quantile([0, .25, .5, .75, 1]).round(2).tolist())
