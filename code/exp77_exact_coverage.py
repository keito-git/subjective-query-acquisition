"""Exact coverage (no simulation) of the rounded-output interval: S depends on the data only through T, so P(cover) = sum_s P(S=s|T) 1[T in CI(s)].
T in CI(s) iff P(S>=s|T) > alpha/2 and P(S<=s|T) > alpha/2 (ends come from monotone tails). All conditions of exp69 with a 'test' design."""
import glob, sys, numpy as np, pandas as pd
from scipy.stats import binom, hypergeom
R = []
for f in sorted(glob.glob("../results/exp76_*.csv")):
    if "dev" in f: continue
    for _, r in pd.read_csv(f).iterrows():
        if not r.get("test_n", np.nan) > 0: continue
        N, T, n, Rg = int(r.N), int(r.truth), int(r.test_n), r.test_R
        # recover u0 from the stored design
        R.append((r.data, r["query"], r.target, r.L, N, T, n, Rg, r.test_cov, r.choice))
D = pd.DataFrame(R, columns="data query target L N T n R mc choice".split()); D["u0"] = np.nan
from acq import queries; from exp2_analyze import RES; from exp62_lib import setup
for (ds, q), d in D.groupby(["data", "query"]):
    sp, JOBS, *_ = setup(ds)
    for jb, (pr, TG) in enumerate(JOBS):
        Z = np.load(RES / (f"exp47_designs_{q}.npz" if ds == "persona" else f"exp62_designs_{ds}_{q}_{jb}.npz")); X = []
        for s, a in zip(Z["stop"], Z["a"]): t = sp.rho_tau(s)[1]; on = t > 0; X.append((np.ptp(a[on]), -a[on].min() / np.ptp(a[on])))
        X = np.array(X)
        for i, r in d[d.target.isin(TG)].iterrows(): j = np.argmin(abs(X[:, 0] - r.R)); assert abs(X[j, 0] - r.R) < 1e-9; D.loc[i, "u0"] = X[j, 1]
out = []
for _, r in D.iterrows():
    u0, u1 = r.u0, r.u0 + 1 / r.R; H = np.arange(max(0, r.n - r.N + r["T"]), min(r.n, r["T"]) + 1); w = hypergeom.pmf(H, r.N, r["T"], r.n); p = np.zeros(r.n + 1)
    for h, v in zip(H, w):
        if v > 1e-15: a, b = binom.pmf(np.arange(h + 1), h, u1), binom.pmf(np.arange(r.n - h + 1), r.n - h, u0); p += v * np.convolve(a, b)
    c = np.cumsum(p); up = 1 - c + p; out.append(p[(up + 1e-9 > .025) & (c + 1e-9 > .025)].sum())
D["exact"] = out; D.to_csv("../results/exp77_exact_coverage.csv", index=False); print(D.sort_values("mc").head(8).round(4).to_string(index=False)); print("exact coverage min/median/max", D.exact.min(), D.exact.median(), D.exact.max(), "n", len(D), "mean(mc-exact)", (D.mc - D.exact).mean())

