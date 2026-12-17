"""Sensitivity of the price of robustness (exp42/exp64b) to the density of the cost-bound grid.
Same 42 settings, same range 0.3..35, grids of 20, 50 and 100 points. Reports PoR, the normalised bound, and changes vs 20."""
import sys, numpy as np, pandas as pd
from scipy.stats import betabinom
from exp41_lib import design
from acq import Space, queries
from exp2_analyze import RES
f = lambda U, k: (np.sqrt(1 - 2 * U) + np.sqrt(k * U)) ** 2 if U < .5 and U <= k * (1 - 2 * U) else (1 + k) * (1 - U)
G = [int(a) for a in sys.argv[1:]] or [20, 50, 100]; rows = []
for m in (12, 36):
    s = Space(m)
    for (a, b) in ((.3, 1.5), (.5, .5), (1, 4), (1, 1), (4, 4), (12, 12), (3, 9)):
        pi = .98 * betabinom.pmf(np.arange(m + 1), m, a, b) + .02 / (m + 1)
        for q in ("majority", "agree75", "contested"):
            g = queries(m)[q]
            for n in G:
                KA = np.geomspace(.3, 35, n); x, y = design(s, g, pi, 0, KA), design(s, g, pi, m, KA)
                t, av = x[1], x[2]; v = s.evaluate(t, av, g, pi); qq = 1 - t[0]; t2 = t / qq; t2[0] = 0; a2 = qq * av + (1 - qq) * av[0]
                w = s.evaluate(t2, a2, g, pi); e2 = s.H.T @ (t2 * a2) - g; U = pi @ e2 ** 2 / w["var"]
                rows.append(dict(M=m, beta=f"({a},{b})", query=q, grid=n, J_lv=x[0], J_rob=y[0], PoR=y[0] / x[0], U=U, bound=f(U, m / w["cost"] - 1)))
            print(m, a, b, q, flush=True)
D = pd.DataFrame(rows); D.to_csv(RES / "exp65_price_grid.csv", index=False)
P = D.pivot_table(index=["M", "beta", "query"], columns="grid", values=["PoR", "bound"])
for c in ("PoR", "bound"):
    for n in G[1:]:
        r = P[(c, n)] / P[(c, G[0])]; print(c, n, "vs", G[0], "ratio min/median/max", round(r.min(), 4), round(r.median(), 4), round(r.max(), 4))
print("bound >= PoR in all settings:", {n: bool((D[D.grid == n].bound >= D[D.grid == n].PoR * .999).all()) for n in G})
print("PoR range", {n: (round(D[D.grid == n].PoR.min(), 3), round(D[D.grid == n].PoR.max(), 3)) for n in G})
print("slack median", {n: round((D[D.grid == n].bound / D[D.grid == n].PoR).median(), 3) for n in G})
