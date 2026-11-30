import numpy as np
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100
Z1=np.load(P+'/head100_prod_feats.npz'); Z2=np.load(P+'/head100_prod_feats_m2.npz'); F1=Z1['F'];F2=Z2['F']
A=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); AR=A['arr']; names=list(A['names'])
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-pc1(a)); return int((cc==np.arange(K)).sum())
def fit(X,y,lam):
 mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=(X-mu)/sd
 alpha=np.linalg.solve(Xs@Xs.T+lam*np.eye(len(Xs)),np.eye(K)[y]);W=Xs.T@alpha
 return mu,sd,W
for source in ['targetR13_othersR4','targetR13_m1othersR4','targetR13_othersR4_m2R13']:
 for lam in [300,1000,3000,10000,30000]:
  H={h:[] for h in range(4)}
  for ci in range(6):
   for si in range(3):
    for h in range(4):
     Xtr=[];y=[]
     for r in range(3): Xtr.append(F1[ci,si,h,r]);y.append(np.arange(K))
     if source=='targetR13_othersR4_m2R13':
      for s in range(4):
       for r in range(3): Xtr.append(F2[ci,si,s,r]);y.append(np.arange(K))
     for s in range(4):
      if s!=h: Xtr.append(F1[ci,si,s,3]);y.append(np.arange(K))
     if source in ('targetR13_othersR4','targetR13_othersR4_m2R13'):
      for s in range(4): Xtr.append(F2[ci,si,s,3]);y.append(np.arange(K))
     Xtr=np.concatenate(Xtr);y=np.concatenate(y)
     mu,sd,W=fit(Xtr,y,lam);H[h].append(pc1(((F1[ci,si,h,3]-mu)/sd)@W))
  H={h:np.mean(H[h],0) for h in range(4)}
  base={h:pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)}
  vals=[]
  for w in np.arange(0,2.01,.125):
   v=[ev(base[h]+w*H[h]) for h in range(4)]; vals.append((np.mean(v[1:]),min(v[1:]),w,v))
  best=max(vals,key=lambda x:(x[0],x[1]))
  print(source,'lam',lam,'head',[ev(H[h]) for h in range(4)],'bestdev',best)
