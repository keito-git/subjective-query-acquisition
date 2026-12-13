"""Final summary of exp76: 188 earlier conditions vs the 40 conditions fixed before any result."""
import glob,pandas as pd,numpy as np
k=["data","query","target","L"]
E=pd.concat([pd.read_csv(f) for f in glob.glob("../results/exp69_*.csv") if "dev" not in f]); A=pd.concat([pd.read_csv(f) for f in glob.glob("../results/exp76_*.csv")]).reset_index(drop=True)
m=A.merge(E,on=k,suffixes=("","_o")); print(len(A),len(m),"same choice",(m.choice==m.choice_o).sum(),"max diff",(m.ours_hw-m.ours_hw_o).abs().max())
new=(A["query"]=="agree75")&A.data.isin(["dices","cifar"]); A["r"]=np.where(A.choice=="resolve",1,A.ratio); A["rb"]=A.bet_hw/A.resolve_hw; A["rt"]=A.test_hw/A.resolve_hw
for nm,D in(("old",A[~new]),("new",A[new]),("all",A)):
    q=D[D.choice!="resolve"]; pick=((q.choice=="bet")==(q.bet_hw<=q.test_hw)).sum(); rc=q.apply(lambda z:z[z.choice+"_planned_n"]*z[z.choice+"_real_cost"]/z.L,axis=1)
    print(nm,len(D),"narrower",(D.r<.9995).sum(),"equal",(abs(D.r-1)<=.0005).sum(),"wider",(D.r>1.0005).sum(),"med",D.r.median().round(3),"range",D.r.min().round(3),D.r.max().round(3),"| bet wider",(D.rb>1.0005).sum(),"| pick",pick,len(q),"| min bet cov",D.bet_cov.min(),"| cost",rc.min().round(2),rc.median().round(2),rc.max().round(2),"over 10%",(rc>1.1).sum(),"tests",(D.choice=="test").sum())
    print(D.groupby("data").r.agg(["size","median","min","max"]).round(3))
