"""Is random depth worse than asking everyone only because the plan is wrong? Re-plan random depth with the true distribution of each target."""
import numpy as np, pandas as pd
from acq import queries
from exp2_analyze import RES
from exp24_lib import load, hist, SP, M, SRC, multi_depth
tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); rows = []
for q in ("majority", "agree75", "contested"):
    g = queries(M)[q]; full = (SP.m == M) * 1.; af = np.where(SP.m == M, g[SP.x], 0)
    for emo in ("anger", "disgust", "fear"):
        k = load(emo)[0]; pi = hist(k, 0); J = {}
        for n, p in (("plan", tr), ("oracle", hist(k, .0005))):
            o = multi_depth(g, p); e = SP.evaluate(o[2], o[3], g, pi); J[n] = e["var"] * e["cost"]
        e = SP.evaluate(full, af, g, pi); J["all"] = e["var"] * e["cost"]
        rows.append(dict(query=q, emo=emo, plan_vs_all=J["plan"] / J["all"], oracle_vs_all=J["oracle"] / J["all"]))
D = pd.DataFrame(rows); D.to_csv(RES / "exp72_random_depth_oracle.csv", index=False); print(D.round(3).to_string())
