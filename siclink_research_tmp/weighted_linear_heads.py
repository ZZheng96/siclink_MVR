"""Weighted linear heads for targeted session/R4 transfer."""
import numpy as np,torch,itertools,time
from torch import nn
from torch.nn import functional as Fn
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100; DEV='cuda'
Z1=np.load(P+'/head100_prod_feats.npz'); Z2=np.load(P+'/head100_prod_feats_m2.npz'); F1=Z1['F'];F2=Z2['F']
A=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); AR=A['arr']; names=list(A['names'])
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-a); return int((cc==np.arange(K)).sum())
class Lin(nn.Module):
 def __init__(self): super().__init__();self.net=nn.Linear(512,K)
 def forward(self,x):return self.net(x)
def train(X,y,sw,seed=42,epochs=30):
 torch.manual_seed(seed);np.random.seed(seed);mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV);wt=torch.from_numpy(sw).float().to(DEV)
 net=Lin().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(epochs):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=(Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05,reduction='none')*wt[idx]).sum()/wt[idx].sum()
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();return net,mu,sd
@torch.inference_mode()
def score(net,X,mu,sd):
 Xs=(X-mu)/sd;return np.concatenate([net(torch.from_numpy(Xs[i:i+512]).float().to(DEV)).cpu().numpy() for i in range(0,len(Xs),512)])
def make_dataset(h,ci,si,a,b,c,d):
 X=[];y=[];w=[]
 for r in range(3): X.append(F1[ci,si,h,r]);y.append(np.arange(K));w.append(np.full(K,a))
 for s in range(4):
  if s!=h: X.append(F1[ci,si,s,3]);y.append(np.arange(K));w.append(np.full(K,b))
 if c:
  for s in range(4): X.append(F2[ci,si,s,3]);y.append(np.arange(K));w.append(np.full(K,c))
 if d:
  for s in range(4):
   for r in range(3): X.append(F2[ci,si,s,r]);y.append(np.arange(K));w.append(np.full(K,d))
 return np.concatenate(X),np.concatenate(y),np.concatenate(w)
for a,b,c,d in itertools.product([1,3],[1,3],[0,1,3],[0,1]):
 if c==0 and d==1: continue
 t=time.time();H={h:[] for h in range(4)}
 for ci in range(6):
  for si in range(3):
   for h in range(4):
    X,y,w=make_dataset(h,ci,si,a,b,c,d);net,mu,sd=train(X,y,w);H[h].append(pc1(score(net,F1[ci,si,h,3],mu,sd)))
 H={h:np.mean(H[h],0) for h in range(4)}
 base={h:pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)}
 rows=[]
 for ww in np.arange(0,2.51,.25):
  v=[ev(base[h]+ww*H[h]) for h in range(4)];rows.append((np.mean(v[1:]),min(v[1:]),float(ww),v))
 best=max(rows,key=lambda x:(x[0],x[1]))
 print('weights',a,b,c,d,'head',[ev(H[h]) for h in range(4)],'best',best,'sec',round(time.time()-t,1),flush=True)
