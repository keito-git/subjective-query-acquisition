"""Certified residuals for the designs added in exp76 (agree75 on DICES and CIFAR-10H)."""
import numpy as np
from exp73_lib import enclose,residual_up; from acq import queries; from exp62_lib import setup
import inspect,re
print(inspect.signature(enclose),inspect.signature(residual_up))
for ds in("dices","cifar"):
    sp,JOBS,*_=setup(ds); M=sp.M; g=queries(M)["agree75"]; w=0; n=0
    for jb in range(len(JOBS)):
        Z=np.load(f"../results/exp62_designs_{ds}_agree75_{jb}.npz")
        for st,a in zip(Z["stop"],Z["a"]): on=sp.rho_tau(st)[1]>0; w=max(w,float(residual_up(M,st,np.where(on,a,0),g))); n+=1
    print(ds,n,"designs, certified residual <=",w,flush=True)
