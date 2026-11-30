"""LOO raw-feature linear/ridge classifiers using all repeats incl other sessions' R4, m1."""
import sys,numpy as np,time
from pathlib import Path
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
K=100; SESS=(1,2,3,4); widths_select=[(25,),(50,),(10,25,50)]
def load(widths):
 # per-session per-repeat features, zscore using R1-3 stats
 allfeat={}; 
 for s in SESS:
  blocks={}
  raw_by_r=[]
  for r in (1,2,3,4):
   parts=[]
   for w in widths:
    raw,y=B.count_features('mice1',s,r,w); rows=np.argsort(y)[:K]; parts.append(raw[rows].astype(np.float32))
   raw_by_r.append(parts)
  mus=[np.log1p(np.concatenate([raw_by_r[t][j] for t in (0,1,2)])).mean(0) for j in range(len(widths))]
  scs=[np.log1p(np.concatenate([raw_by_r[t][j] for t in (0,1,2)])).std(0).clip(1e-5) for j in range(len(widths))]
  for r in range(4):
   blocks[r]=np.concatenate([(np.log1p(raw_by_r[r][j])-mus[j])/scs[j] for j in range(len(widths))],1)
  allfeat[s]=blocks
 return allfeat
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-pc1(a)); return int((cc==np.arange(K)).sum())
def fit_ridge(X,y,lam):
 mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=(X-mu)/sd
 alpha=np.linalg.solve(Xs@Xs.T+lam*np.eye(len(Xs)),np.eye(K)[y]);W=Xs.T@alpha
 return mu,sd,W
for widths in widths_select:
 X=load(widths); print('WIDTH',widths)
 for lam in [10,100,1000,10000]:
  H={h:None for h in range(4)}
  for h in range(4):
   Xtr=[];y=[]
   for s in SESS:
    for r in range(4):
     if s==h+1 and r==3: continue
     Xtr.append(X[s][r]);y.append(np.arange(K))
   Xtr=np.concatenate(Xtr);y=np.concatenate(y)
   mu,sd,W=fit_ridge(Xtr,y,lam);H[h]=((X[h+1][3]-mu)/sd)@W
  print(' lam',lam,[ev(H[h]) for h in range(4)])

