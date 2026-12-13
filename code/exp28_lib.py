"""Labels needed for a 95% guarantee with half-width eps (share of items), strongest valid interval per method.
curtailed / full output 0/1 -> exact Clopper-Pearson (mean half-width over the binomial); policy -> betting interval.
crowdscreen: naive Clopper-Pearson around its own (biased) count; its true coverage is reported, not assumed."""
import numpy as np, pandas as pd
from scipy.stats import beta, binom
from acq import queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
from exp25_guarantee_reuse import ranged, width_proxy, run_ci
from exp26_lib import strategies, stats

EPS = (0.05, 0.03, 0.02, 0.01)

def cp_stats(mu, n, target):
    k = np.arange(binom.ppf(1e-7, n, mu), binom.ppf(1 - 1e-7, n, mu) + 1); w = binom.pmf(k, n, mu); w /= w.sum()
    lo = np.where(k > 0, beta.ppf(.025, np.maximum(k, 1e-9), n - k + 1), 0); hi = np.where(k < n, beta.ppf(.975, k + 1, np.maximum(n - k, 1e-9)), 1)
    return w @ (hi - lo) / 2, w @ ((lo <= target) & (target <= hi))

def first_L(f, eps, Ls):
    w = np.array([f(L) for L in Ls]); out = []
    for e in eps:
        i = np.where(w <= e)[0]; out.append(np.nan if len(i) == 0 else Ls[0] if i[0] == 0 else np.exp(np.interp(np.log(e), np.log(w[[i[0], i[0] - 1]]), np.log(np.array(Ls, float)[[i[0], i[0] - 1]]))))
    return out

def main():
    tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); rows, cov = [], []; Ls = np.geomspace(300, 24000, 10).round().astype(int); Lb = np.geomspace(300, 400000, 60).round().astype(int)
    for q in ("majority", "agree75", "contested"):
        g = queries(M)[q]; cand = [(s, t, a[0]) for A in (1.5, 2.5, 4, 8) for s, t, a in ranged(g, tr, A)]; cs = list(strategies(g, tr)); pr = [stats(*c, g, tr) for c in cs]
        stop = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(SP.m, SP.x)], float); stop[SP.m == M] = 1; cost_c = lambda pi: SP.rho_tau(stop)[1] * (SP.H @ pi) @ SP.m
        for emo in ("anger", "disgust", "fear"):
            k = load(emo)[0]; pi = hist(k, 0); mu = g @ pi; cc = cost_c(pi); W = {}
            def pol(L):
                s, t, a = min(cand, key=lambda v: width_proxy(SP.evaluate(v[1], v[2], g, tr), np.ptp(v[2][v[1] > 0]), L)); c, w = run_ci(k, s, a, SP.evaluate(t, a, g, pi), L, 40); W[L] = c; return w
            r = {"policy": first_L(pol, EPS, Ls), "curtailed": first_L(lambda L: cp_stats(mu, int(L / cc), mu)[0], EPS, Lb), "full": first_L(lambda L: cp_stats(mu, int(L / M), mu)[0], EPS, Lb)}
            for i, e in enumerate(EPS): rows.append({"query": q, "emo": emo, "eps": e, **{m: v[i] for m, v in r.items()}})
            for L in (600, 2400, 9600, 38400):
                i = int(np.argmin([s[1] ** 2 + s[0] * (1 - s[0]) * s[2] / L for s in pr])); s = stats(*cs[i], g, pi); w, c = cp_stats(s[0], int(L / s[2]), mu); cov.append({"query": q, "emo": emo, "L": L, "cs_half_width": w, "cs_coverage": c})
        print("done", q, flush=True)
    D = pd.DataFrame(rows); D["saving_vs_curtailed"] = D.curtailed / D.policy; C = pd.DataFrame(cov); D.to_csv(RES / "exp28_labels.csv", index=False); C.to_csv(RES / "exp28_cs_coverage.csv", index=False)
    pd.set_option("display.width", 200); print(D.round(2).to_string(index=False)); print(C.round(4).to_string(index=False))
if __name__ == "__main__":
    main()
