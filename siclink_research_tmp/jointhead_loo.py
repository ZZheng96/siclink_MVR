"""Joint ridge head on concatenated 18 production hidden feature sets, LOO sessions."""
import numpy as np,time
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100
Z1=np.load(P+'/head100_prod_feats.npz'); Z2=np.load(P+'/head100_prod_feats_m2.npz'); F1=Z1['F'];F2=Z2['F']
A=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); AR=A['arr']; names=list(A['names'])
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-pc1(a)); return int((cc==np.arange(K)).sum())
def fit_ridge(X,y,lam):
 mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=(X-mu)/sd
 # dual
 alpha=np.linalg.solve(Xs@Xs.T+lam*np.eye(len(Xs)),np.eye(K)[y]);W=Xs.T@alpha
 return mu,sd,W
for use_m2 in [False,True]:
 for lam in [100,300,1000,3000,10000]:
  t=time.time(); H={h:None for h in range(4)}
  for h in range(4):
   Xtr=[];y=[]
   for s in range(4):
    for r in range(4):
     if s==h and r==3: continue
     # concatenate all configs/seeds
     Xtr.append(np.concatenate([F1[c,sd,s,r] for c in range(6) for sd in range(3)],1)); y.append(np.arange(K))
   if use_m2:
    for s in range(4):
     for r in range(4):
      Xtr.append(np.concatenate([F2[c,sd,s,r] for c in range(6) for sd in range(3)],1)); y.append(np.arange(K))
   Xtr=np.concatenate(Xtr);y=np.concatenate(y)
   mu,sd,W=fit_ridge(Xtr,y,lam)
   Xte=np.concatenate([F1[c,sd,h,3] for c in range(6) for sd in range(3)],1)
   H[h]=((Xte-mu)/sd)@W
  base={h:pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)}
  print('use_m2',use_m2,'lam',lam,'sec',round(time.time()-t,1),'head',[ev(H[h]) for h in range(4)])
  for w in [0.5,1,1.5,2,3]:
   vals=[ev(base[h]+w*pc1(H[h])) for h in range(4)]
   print(' w',w,'s1',vals[0],'s234',vals[1:],'mean',round(np.mean(vals[1:]),2))
