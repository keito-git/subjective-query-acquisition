"""Table 5.2 from ONE program. RMSE (items) of COUNT at L realised labels, every method planned on joy+sadness+surprise and
evaluated exactly on anger/disgust/fear. Same conventions for all: items drawn with replacement from the N items, raters without
replacement, L = realised mean labels on the target. Nothing is tuned on the targets.
Subsets: 'all' items; for majority also 'gap' (|K/M-1/2| >= .3, Lee & Valiant's gap assumption holds) with the SAME plans.
MLMC variants and T-WALK/ballot exist for majority only. Functions are taken verbatim from exp26/37/44/45/51 sources."""
import numpy as np, pandas as pd, pathlib
from acq import optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC
from exp26_lib import strategies, stats
from exp37_lib import lv
here = pathlib.Path(__file__).parent
def part(f, end): ns = {"__name__": "x"}; s = (here / f).read_text(); exec(s[:s.index(end)], ns); return ns
E44 = part("exp44_twalk_mlmc.py", "\nsk = np"); E51 = part("exp51_adaptive_mlmc.py", "\ntr = hist("); E45 = part("exp45_ballot.py", "\ng = queries")
Ls = (600, 2400, 9600, 38400); tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); GAP = np.abs(np.arange(M + 1) / M - .5) >= .3 - 1e-9; rows = []
st = lambda g: np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(SP.m, SP.x)], float)
for q in ("majority", "agree75", "contested"):
    g = queries(M)[q]; s = st(g); s[SP.m == M] = 1; tc = SP.rho_tau(s)[1]
    ac = np.array([g[x:M - m + x + 1].mean() for m, x in zip(SP.m, SP.x)])
    def fx(t, a): return lambda p, L: (lambda e: (e["mean"] - g @ p, e["var"] * e["cost"] / L))(SP.evaluate(t, a, g, p))
    o = optimize(SP, g, tr, kappas=np.geomspace(.9, 20, 18))[0]; cand = list(strategies(g, tr)); ps = [stats(*c, g, tr) for c in cand]
    def cs(corr):
        def f(p, L):
            i = int(np.argmin([(0 if corr else z[1]) ** 2 + z[0] * (1 - z[0]) * z[2] / L for z in ps])); u = stats(*cand[i], g, p); return u[1] - (ps[i][1] if corr else 0), u[0] * (1 - u[0]) * u[2] / L
        return f
    F = {"resolve every sampled item": fx(tc, np.where(tc > 0, ac, 0)), "CrowdScreen type": cs(False), "CrowdScreen type, plan-corrected": cs(True), "Lee-Valiant Sec.7 type": fx(*lv(g, tr))}
    if q == "majority":
        tw = lambda n: E44["twalk"](n, lambda x, n=n: min(4, n / (2 * x - n))); bw = lambda n: (lambda b, v: b ** 2 + v)(*fx(*tw(n))(tr, 2400)); n0 = min((7, 11, 15, 21, 25), key=bw); print("T-WALK cutoff chosen on plan data:", n0)
        F["Lee-Valiant Alg.1 published"] = fx(*E44["twalk"](15, E44["PUB"].get)); F["Lee-Valiant Alg.1 plan-tuned"] = fx(*tw(n0)); F["ballot"] = fx(*E45["ballot"](SP))
        F["MLMC"] = lambda p, L: (0., E44["mlmc"](tr, p)[0] / L)
        T = {(N0, r, c): E51["table"](N0, r, c / np.sqrt(N0), True) for N0 in (1, 2, 3, 5) for r in (1.2, 1.5, 1.95) for c in (.5, 1, 3)}; _, k, l0 = min((E51["J"](T[k], l0, tr, tr), k, l0) for k in T for l0 in range(len(T[k]))); print("adaptive MLMC", k, l0)
        F["adaptive MLMC"] = lambda p, L: (0., E51["J"](T[k], l0, tr, p) / L)
    F["ours"] = fx(o[2], o[3])
    for emo in ("anger", "disgust", "fear"):
        k0 = load(emo)[0]
        for sub, kk in (("all", k0),) + ((("gap", k0[GAP[k0]]),) if q == "majority" else ()):
            N = len(kk); p = hist(kk, 0)
            for nm, f in F.items():
                r = {"query": q, "subset": sub, "emo": emo, "N": N, "truth": int(g[kk].sum()), "method": nm}
                for L in Ls: b, v = f(p, L); r[f"rmse{L}"] = N * np.sqrt(b ** 2 + v); r[f"bias{L}"] = N * b
                rows.append(r)
D = pd.DataFrame(rows); D.to_csv(RES / "exp57_error_table.csv", index=False); pd.set_option("display.width", 220)
for (q, sub), d in D.groupby(["query", "subset"], sort=False): print("\n", q, sub, d.groupby("emo").truth.first().to_dict()); print(d.pivot(index="method", columns="emo", values=["rmse600", "rmse9600", "bias9600"]).loc[d.method.unique()].round(1).to_string())
