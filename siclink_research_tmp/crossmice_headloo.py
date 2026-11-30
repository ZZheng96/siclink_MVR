import numpy as np
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100
Z1=np.load(P+'/head100_prod_feats.npz'); Z2=np.load(P+'/head100_prod_feats_m2.npz'); F1=Z1['F'];F2=Z2['F']
A=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); AR=A['arr']; names=list(A['names'])
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-pc1(a)); return int((cc==np.arange(K)).sum())
def fit_ridge(X,y,lam):
 mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=(X-mu)/sd
 alpha=np.linalg.solve(Xs@Xs.T+lam*np.eye(len(Xs)),np.eye(K)[y]);W=Xs.T@alpha
 return mu,sd,W
def train_scores(data,ci,si,hold,include_m2,lam):
 Xtr=[];y=[]
 # include m1 all except held R4
 for s in range(4):
  for r in range(4):
   if s==hold and r==3: continue
   Xtr.append(data[ci,si,s,r]);y.append(np.arange(K))
 if include_m2:
  z2=np.load(P+'/head100_prod_feats_m2.npz'); Fm=z2['F']
  for s in range(4):
   for r in range(4):
    Xtr.append(Fm[ci,si,s,r]);y.append(np.arange(K))
 Xtr=np.concatenate(Xtr);y=np.concatenate(y)
 mu,sd,W=fit_ridge(Xtr,y,lam)
 return ((data[ci,si,hold,3]-mu)/sd)@W
for include_m2 in [False,True]:
 for lam in [1000,3000,10000,30000]:
  H={h:[] for h in range(4)}
  for ci in range(6):
   for si in range(3):
    for h in range(4): H[h].append(pc1(train_scores(F1,ci,si,h,include_m2,lam)))
  H={h:np.mean(H[h],0) for h in range(4)}
  base={h:pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)}
  print('include_m2',include_m2,'lam',lam)
  for w in [0,.5,1,1.5,2,3]:
   vals=[ev(base[h]+w*H[h]) for h in range(4)]
   print(' w',w,'s1',vals[0],'s234',vals[1:],'mean234',round(np.mean(vals[1:]),2))
