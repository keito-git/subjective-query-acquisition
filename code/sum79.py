"""Table 4 of v11. (A) same interval (Theorem for general queries): exp74 'ours' vs the plan-dependent interval with asymmetric correction (exp79 asym). (B) proposed final interval (exp76) vs the strongest correction, chosen by planned width (exp79)."""
import glob,numpy as np,pandas as pd
k=["data","query","target","L"]; S=pd.concat([pd.read_csv(f) for f in glob.glob("../results/exp79_*.csv")]); O=pd.concat([pd.read_csv(f) for f in glob.glob("../results/exp74_*.csv")]); O=O[O.method=="ours"]
for D in(S,O): D["L"]=D.L.round(4)
S["r"]=np.where((S.proposed==0)&(S.base_hw==0),1,S.proposed/S.base_hw.replace(0,np.nan)); S["r"]=S.r.fillna(np.inf)
A=O.merge(S,on=k,suffixes=("_o","")); A["r"]=A.hw*A.N/A.asym_hw; f=lambda d:pd.Series({"n":len(d),"narrower":(d.r<.9995).sum(),"equal":(abs(d.r-1)<=.0005).sum(),"wider":(d.r>1.0005).sum(),"median":d.r.median(),"min":d.r.min(),"max":d.r.max()})
for nm,D in(("A same interval, asymmetric",A),("B strongest",S)): print(nm); print(D.groupby(["data","query"]).apply(f).round(3)); print(f(D).round(3).to_dict())
print(S.choice.value_counts().to_dict()); print(S[["asym_cov","gbet_cov","gtest_cov"]].min().to_dict())
S["eb"]=np.maximum(S.gtest_emin.abs(),S.gtest_emax.abs()); print("chosen gtest max bias (per item) quantiles",S.eb.quantile([0,.25,.5,.75,1]).round(4).to_dict())
print(S[S.r>1.0005][k+["proposed","base_hw","r","choice"]].round(2).to_string())
