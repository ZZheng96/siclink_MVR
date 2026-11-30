"""Leave-one-block-out linear listwise fusion over 21 readouts; m1s1 held out at end."""
import numpy as np,itertools
from scipy.optimize import minimize,linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100
def load(m):
 z=np.load(P+f'/fixed100_allreadouts_{m}.npz',allow_pickle=True); return z['arr'],list(z['names'])
A1,n1=load('m1'); A2,n2=load('m2'); names=n1; assert n1==n2
blocks=[]
for tag,A in [('m1',A1),('m2',A2)]:
 for s in range(4): blocks.append((tag,s,A[s,3]))
def pc(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def pz(a): return (a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-9)
def rk(a):
 r=np.empty((K,K),np.float32)
 for i in range(K):
  o=np.argsort(-a[i]); r[i,o]=np.arange(K)
 return 1-r/99.
# feature modes
def feats(mode):
 out=[]
 for tag,s,M in blocks:
  parts=[]
  for i,n in enumerate(names):
   a=M[i]
   if 'z' in mode: parts.append(pc(a))
   if 'r' in mode: parts.append(pz(a))
   if 'k' in mode: parts.append(rk(a))
  out.append(np.stack(parts,-1).astype(np.float64))
 return out
def fit(Xs,lam=1e-3):
 d=Xs[0].shape[-1]; Y=np.eye(K)
 def obj(w):
  loss=0.; g=np.zeros_like(w)
  for X in Xs:
   f=X@w; f-=f.max(1,keepdims=True); e=np.exp(f); p=e/e.sum(1,keepdims=True)
   loss+= -np.log(p[np.arange(K),np.arange(K)]+1e-15).sum()/K
   p[np.arange(K),np.arange(K)]-=1; g+=np.einsum('ijk,ij->k',X,p)/K
  n=len(Xs); loss=loss/n+lam*np.dot(w,w); g=g/n+2*lam*w
  return loss,g
 r=minimize(obj,np.zeros(d),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-12,'gtol':1e-8})
 return r.x,r
def ev(X,w):
 f=X@w; rr,cc=linear_sum_assignment(-f); return int((cc==np.arange(K)).sum())
def base_ev(M):
 z=pc(M[names.index('csls')])+pc(M[names.index('column')]); rr,cc=linear_sum_assignment(-z); return int((cc==np.arange(K)).sum())
dev=[b for b in blocks if not (b[0]=='m1' and b[1]==0)]
tgt=[b for b in blocks if (b[0]=='m1' and b[1]==0)][0]
for mode in ['z','zr','zk','zrk']:
 Xs=feats(mode)
 for lam in [0.001,0.01,0.1,1.,10.]:
  loo=[]
  for i,(tag,s,M) in enumerate(dev):
   tr=[Xs[j] for j,b in enumerate(blocks) if b in dev and b is not dev[i]]
   w,_=fit(tr,lam); loo.append(ev(Xs[blocks.index(dev[i])],w))
  # train all dev, eval target
  tr=[Xs[blocks.index(b)] for b in dev]; w,_=fit(tr,lam); test=ev(Xs[blocks.index(tgt)],w)
  print(mode,'lam',lam,'LOO',loo,'mean',np.mean(loo),'s1_target',test,'baseline_dev',[base_ev(b[2]) for b in dev],flush=True)
