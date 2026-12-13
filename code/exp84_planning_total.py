"""Total CPU time of planning for one query and one budget: solving all candidates, enclosures, planned widths, choice."""
import sys,time,resource,numpy as np
t0=time.process_time(); ds,q=sys.argv[1],sys.argv[2]
s=open("exp76_certified_final.py").read(); sys.argv=["x",ds,q,"1"]; i=s.index("    for nm, k in TG.items():"); body=s[:i].replace("for jb, (pr, TG) in enumerate(JOBS):","for jb, (pr, TG) in list(enumerate(JOBS))[:1]:"); t1=time.process_time(); exec(body)
from exp73_lib import enclose
E=[enclose(M,s_,np.where(t_>0,(a_-Q[j][0])/Q[j][1],0),g) for j,((s_,a_),t_) in enumerate(zip(D,T_))]; t2=time.process_time(); N=len(next(iter(TG.values()))); L={"persona":9600,"dices":1800,"chaosnli":12000,"cifar":15000}[ds]; b,s0=plan(N,L); t3=time.process_time(); print(ds,q,"candidates",len(D),"setup+enclosure",round(t2-t1,1),"planned widths",round(t3-t2,1),flush=True)
