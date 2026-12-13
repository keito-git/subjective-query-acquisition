"""Nominal 95% normal interval around the plan-dependent joint optimum (Lee & Valiant Sec. 7 type): actual coverage implied by its
exact bias and variance on the target, versus ours (bias 0). Persona-E2 from exp57, ChaosNLI from exp59. Normal approximation."""
import numpy as np, pandas as pd
from scipy.stats import norm
from exp2_analyze import RES
cov = lambda b, s: norm.cdf(1.96 - b / s) - norm.cdf(-1.96 - b / s); rows = []
A = pd.read_csv(RES / "exp57_error_table.csv"); A = A[A.subset == "all"]
for _, r in A[A.method.isin(["Lee-Valiant Sec.7 type"])].iterrows():
    o = A[(A["query"] == r["query"]) & (A.emo == r.emo) & (A.method == "ours")].iloc[0]
    for L in (600, 2400, 9600, 38400): b = r[f"bias{L}"]; rows.append(dict(data="persona", query=r["query"], target=r.emo, budget=L, lv_rmse=r[f"rmse{L}"], ours_rmse=o[f"rmse{L}"], lv_bias=b, lv_cov=cov(b, np.sqrt(max(r[f"rmse{L}"] ** 2 - b ** 2, 1e-12)))))
for q in ("majority", "agree75", "contested"):
    B = pd.read_csv(RES / f"exp59_chaosnli_rmse_{q}.csv")
    for _, r in B[B.method == "LV Sec.7"].iterrows():
        o = B[(B.label == r.label) & (B.method == "ours")].iloc[0]
        for f in ("2%", "5%", "10%", "20%", "40%"): b = r.bias; rows.append(dict(data="chaosnli", query=q, target=r.label, budget=f, lv_rmse=r["rmse" + f], ours_rmse=o["rmse" + f], lv_bias=b, lv_cov=cov(b, np.sqrt(max(r["rmse" + f] ** 2 - b ** 2, 1e-12)))))
D = pd.DataFrame(rows); D["lv_better"] = D.lv_rmse < D.ours_rmse; D.to_csv(RES / "exp60_lv_coverage.csv", index=False); print(D.round(3).to_string(index=False))
print(D.groupby("data").agg(n=("lv_cov", "size"), lv_better=("lv_better", "sum"), cov_below_90=("lv_cov", lambda x: (x < .9).sum()), cov_below_50=("lv_cov", lambda x: (x < .5).sum()), worst=("lv_cov", "min")))
w = D[D.lv_better]; print("where LV has lower RMSE: n", len(w), "coverage<.90:", (w.lv_cov < .9).sum())
