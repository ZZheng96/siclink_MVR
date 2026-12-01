"""Feature-level fusion of 18 production hidden banks, ridge dual, m1 dev selection."""
import numpy as np,time
from pathlib import Path
from scipy.optimize import linear_sum_assignment
P=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;D=512
F=np.load(P/'head100_prod_feats.npz')['F'] # 6,3,4s,4r,K,D
# normalize each bank/session by R1-R3 stats, then concatenate banks
parts=[]
for ci in range(6):
 for si in range(3):
  X=F[ci,si].copy().astype(np.float32)
  for s in range(4):
   ref=F[ci,si,s,:3].reshape(-1,D);mu=ref.mean(0);sd=ref.std(0)+1e-5;X[s]=(X[s]-mu)/sd
  parts.append(X)
X=np.concatenate(parts,axis=-1) # 4s,4r,K,9216
print('X',X.shape,flush=True)
def ev(S):
 rr,cc=linear_sum_assignment(-S);return int((cc==np.arange(K)).sum())
def ridge_fold(h,lam):
 tr=[];Y=[]
 for s in range(4):
  for r in range(3):tr.append(X[s,r]);Y.append(np.eye(K))
 for s in range(4):
  if s!=h:tr.append(X[s,3]);Y.append(np.eye(K))
 Xtr=np.concatenate(tr).astype(np.float64);Y=np.concatenate(Y)
 mu=Xtr.mean(0);sd=Xtr.std(0).clip(1e-5);Z=(Xtr-mu)/sd
 Kmat=Z@Z.T
 alpha=np.linalg.solve(Kmat+lam*np.eye(len(Kmat)),Y)
 te=(X[h,3].astype(np.float64)-mu)/sd
 return ev(te@(Z.T@alpha))
rows={}
for lam in [1,10,100,1000,10000]:
 vals=[];
 for h in [1,2,3]:vals.append(ridge_fold(h,lam))
 rows[lam]=vals;print('lam',lam,vals,flush=True)
print('BEST',max(rows.items(),key=lambda kv:(min(kv[1]),np.mean(kv[1]))),flush=True)
