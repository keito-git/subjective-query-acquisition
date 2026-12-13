"""(A) 2x2 ablation {fixed, adaptive} x {prior-dependent, robust}; fixed+robust is impossible below M for threshold
queries (Theorem A), so it is the full panel. Fixed+prior: best m with LV-type two constraints (Theta_0) at fixed depth.
(B) Realised label cost: n fixed so that EXPECTED labels under the PLAN = L; mean, 95th percentile, P(>1.1 L).
(C) Coverage with 4000 runs at L=2400 (with-replacement items, fixed-lambda interval)."""
import numpy as np, pandas as pd
from acq import optimize, queries
from exp2_analyze import RES
from exp24_lib import load, hist, simulate, SP, M, SRC
from exp25_guarantee_reuse import ranged, width_proxy
from exp37_lib import lv
from exp39_finite_db import fixed_ci
N = 3110; Ls = (600, 2400, 9600); tr = hist(np.concatenate([load(e)[0] for e in SRC]), .02); ab, co = [], []
def fixed_lv(g, pi):
    rho = g @ pi; best = None
    for m in range(1, M + 1):
        t = (SP.m == m).astype(float); hp, hm = SP.H @ (pi * g) / rho, SP.H @ (pi * (1 - g)) / (1 - rho); P = SP.H @ pi; r2 = (hp - hm) ** 2 / P; a = rho + (hp - hm) / P / (t @ r2); e = SP.evaluate(t, a, g, pi); J = e["var"] * m
        if best is None or J < best[0]: best = (J, t, a, m)
    return best
for q in ("majority", "agree75", "contested"):
    g = queries(M)[q]; o = optimize(SP, g, tr, kappas=np.geomspace(.9, 20, 16))[0]; t0, a0 = lv(g, tr); f = fixed_lv(g, tr); full = ((SP.m == M).astype(float), np.where(SP.m == M, g[SP.x], 0.))
    cand = [(s, t, a[0]) for A in (1.5, 2.5, 4, 8) for s, t, a in ranged(g, tr, A)]; s, t, a = min(cand, key=lambda v: width_proxy(SP.evaluate(v[1], v[2], g, tr), np.ptp(v[2][v[1] > 0]), 2400)); ep = SP.evaluate(t, a, g, tr); on = t > 0; lo, R = a[on].min(), np.ptp(a[on]); n = int(2400 / ep["cost"])
    for emo in ("anger", "disgust", "fear"):
        k = load(emo)[0]; pi = hist(k, 0); T = g @ pi; r = {"query": q, "emo": emo, "fixed_m": f[3]}
        for nm, (tt, aa) in {"fixed+prior": (f[1], f[2]), "fixed+robust(full)": full, "adaptive+prior": (t0, a0), "adaptive+robust": (o[2], o[3])}.items():
            e = SP.evaluate(tt, aa, g, pi); b = e["mean"] - T
            for L in Ls: r[f"{nm}|{L}"] = N * np.sqrt(b ** 2 + e["var"] * e["cost"] / L)
        ab.append(r); c, w, lab = [], [], []
        for _ in range(4000):
            y, m = simulate(k, n, s, a); l, h = fixed_ci((y - lo) / R, ep["var"] / R ** 2); c.append(lo + R * l <= T <= lo + R * h); w.append(R * (h - l) / 2 * N); lab.append(m.sum())
        co.append({"query": q, "emo": emo, "n_items": n, "coverage": np.mean(c), "half_width": np.mean(w), "mean_labels": np.mean(lab), "p95_labels": np.percentile(lab, 95), "P(>1.1L)": np.mean(np.array(lab) > 2640), "sd_labels": np.std(lab)})
    print("done", q, flush=True)
A, C = pd.DataFrame(ab), pd.DataFrame(co); A.to_csv(RES / "exp46_ablation.csv", index=False); C.to_csv(RES / "exp46_cost.csv", index=False); pd.set_option("display.width", 250); print(A.round(1).to_string(index=False)); print(C.round(3).to_string(index=False))
