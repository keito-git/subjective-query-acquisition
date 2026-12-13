"""(1) All five query functions incl. mean agreement K/M and pair disagreement 2K(M-K)/(M(M-1)); (2) how much answer-dependent stopping adds
over answer-independent random depth under the SAME unbiased-for-every-K constraint. Plan = joy/sadness/surprise, target = anger/disgust/fear.
Reported: variance x cost on the target relative to ours (= labels needed for the same RMSE)."""
import numpy as np, pandas as pd
from acq import optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC, KAP, multi_depth
tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); K = np.arange(M + 1); Q = {"mean": K / M, "pair": 2 * K * (M - K) / (M * (M - 1)), **{q: queries(M)[q] for q in ("majority", "agree75", "contested")}}; deg = {"mean": 1, "pair": 2}; rows = []
for q, g in Q.items():
    st = np.array([np.ptp(g[x:M - m + x + 1]) < 1e-12 for m, x in zip(SP.m, SP.x)], float); st[SP.m == M] = 1; F = {}
    o = optimize(SP, g, tr, kappas=np.geomspace(.9, 20, 18))[0]; F["ours"] = (o[2], o[3]); o = multi_depth(g, tr); F["random depth"] = (o[2], o[3])
    tf = (SP.m == M) * 1.; F["ask all"] = (tf, np.where(SP.m == M, g[SP.x], 0)); tc = SP.rho_tau(st)[1]; F["resolve"] = (tc, np.where(tc > 0, g[np.minimum(SP.x, M)], 0)) if q not in deg else F["ask all"]
    if q not in deg: F["resolve"] = (tc, np.array([g[x:M - m + x + 1].mean() for m, x in zip(SP.m, SP.x)]) * (tc > 0))
    for d in range(1, 5):
        if q in deg and d >= deg[q]: t = (SP.m == d) * 1.; a, r = SP.best_a(t, g, tr); assert r < 1e-9; F[f"fixed depth {d}"] = (t, a)
    for emo in ("anger", "disgust", "fear"):
        k = load(emo)[0]; pi = hist(k, 0); ev = {n: SP.evaluate(t, a, g, pi) for n, (t, a) in F.items()}; J0 = ev["ours"]["var"] * ev["ours"]["cost"]
        for n, e in ev.items(): rows.append(dict(query=q, emo=emo, truth=g @ pi, method=n, cost=e["cost"], rel_labels=e["var"] * e["cost"] / J0, bias=e["mean"] - g @ pi, rmse600_items=len(k) * np.sqrt(e["var"] * e["cost"] / 600)))
D = pd.DataFrame(rows); D.to_csv(RES / "exp66b_depth_queries.csv", index=False); print(D.pivot_table(index=["query", "method"], columns="emo", values=["rel_labels", "cost", "rmse600_items"]).round(3).to_string()); print("max |bias|", D.bias.abs().max())
