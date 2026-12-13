"""exp80: n fixed from the planned cost only. L = budget given by the user; realised labels may differ for every method."""
import glob,numpy as np,pandas as pd
A=pd.concat([pd.read_csv(f) for f in glob.glob("../results/exp80_*.csv")]).reset_index(drop=True)
A["r"]=np.where(A.choice=="resolve",1,A.ours_hw/A.resolve_hw.replace(0,np.nan)); lab=A.apply(lambda z:z.resolve_labels if z.choice=="resolve" else z[z.choice+"_labels"],axis=1); A["c"]=lab/A.L; A["cr"]=A.resolve_labels/A.L; A["cov"]=A.apply(lambda z:np.nan if z.choice=="resolve" else z[z.choice+"_cov"],axis=1)
A["eff"]=A.r*np.sqrt(lab/A.resolve_labels); new=(A["query"]=="agree75")&A.data.isin(["dices","cifar"])
for nm,D in(("188",A[~new]),("40",A[new]),("all",A)): print(nm,len(D),"narrower",(D.r<.9995).sum(),"eq",(abs(D.r-1)<=.0005).sum(),"wider",(D.r>1.0005).sum(),"median",round(D.r.median(),3),"| cost ours",D.c.quantile([0,.05,.5,.95,1]).round(2).tolist(),"| cost resolve",D.cr.quantile([0,.5,1]).round(2).tolist(),"| min cov",D["cov"].min(),"| eff<1",(D.eff<.9995).sum(),round(D.eff.median(),3))
print(A.groupby("data").c.describe().round(2)); print(A[A.r>1.0005][["data","query","target","L","r","c","cr","choice"]].round(3).to_string())
