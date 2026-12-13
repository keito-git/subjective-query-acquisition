"""ChaosNLI: RMSE (items) with the split of exp56b (plan SNLI, evaluate MNLI-m, all labels, all three 0/1 queries). Separates
estimation error from interval width. Same conventions as exp57 (items with replacement, L = realised mean labels on target)."""
import json, sys, numpy as np, pandas as pd, cvxpy as cp, load_data
from acq import Space, optimize, queries
from exp2_analyze import RES
M = 100; SP = Space(M); H = SP.H; S = len(SP.m); q = sys.argv[1]; g = queries(M)[q]
ker = np.exp(-.5 * ((np.arange(M + 1)[:, None] - np.arange(M + 1)) / 5) ** 2); ker /= ker.sum(0)
rd = lambda f: np.array([json.loads(l)["label_count"] for l in open(load_data.EXT / f"chaosnli/raw_v1.0/chaosNLI_{f}.jsonl")]); SN, MN = rd("snli"), rd("mnli_m"); N = len(MN)
src = open("exp37_lib.py").read(); ns = dict(cp=cp, np=np, H=H, S=S, SP=SP, M=M); exec(src[src.index("def lv("):src.index("def score")], ns); lv = ns["lv"]
st = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(SP.m, SP.x)], float); st[SP.m == M] = 1; tc = SP.rho_tau(st)[1]; ac = np.array([g[x:M - m + x + 1].mean() for m, x in zip(SP.m, SP.x)])
F0 = {"resolve": (tc, np.where(tc > 0, ac, 0))}
if q == "majority":
    b = ((SP.m >= 1) & (2 * SP.x <= SP.m)) | (SP.m == M); F0["ballot"] = (SP.rho_tau(b.astype(float))[1], np.where((SP.m == M) & (2 * SP.x > M), M / np.maximum(2 * SP.x - M, 1), 0.))
    PUB = {8: 0, 9: 6.913, 10: 5.032, 11: 2.101, 12: .636, 13: 1.965, 14: 1.016, 15: 1.009}; b = ((SP.m >= 1) & (2 * SP.x <= SP.m)) | (SP.m >= 15); F0["LV Alg.1 published"] = (SP.rho_tau(b.astype(float))[1], np.array([PUB.get(x, 0) if m == 15 and 2 * x > 15 else 0. for m, x in zip(SP.m, SP.x)]))
rows = []
for c, nm in enumerate(("entailment", "neutral", "contradiction")):
    pr = .95 * ker @ (np.bincount(SN[:, c], minlength=M + 1) / len(SN)) + .05 / (M + 1); pi = np.bincount(MN[:, c], minlength=M + 1) / N
    o = optimize(SP, g, pr, kappas=np.geomspace(1.5, 60, 14))[0]; F = {**F0, "LV Sec.7": lv(g, pr), "ours": (o[2], o[3])}
    full = N * SP.evaluate(*F["resolve"], g, pi)["cost"]
    for k, (t, a) in F.items():
        e = SP.evaluate(t, a, g, pi); bi = e["mean"] - g @ pi; r = {"query": q, "label": nm, "truth": N * g @ pi, "plan_truth_share": g @ pr, "share": g @ pi, "method": k, "bias": N * bi, "J": e["var"] * e["cost"], "range": np.ptp(a[t > 1e-12])}
        for f in (.02, .05, .1, .2, .4): r[f"rmse{int(f*100)}%"] = N * np.sqrt(bi ** 2 + e["var"] * e["cost"] / (f * full))
        rows.append(r)
D = pd.DataFrame(rows); D.to_csv(RES / f"exp59_chaosnli_rmse_{q}.csv", index=False); pd.set_option("display.width", 250); print(D.round(3).to_string(index=False))
