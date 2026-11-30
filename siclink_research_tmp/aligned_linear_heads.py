"""Tailored linear heads with per-session hidden-feature alignment; LOO dev + m1s1 screen."""
import numpy as np,torch,time,json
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
 def __init__(self): super().__init__(); self.net=nn.Linear(512,K)
 def forward(self,x): return self.net(x)
def align(F,sess,mode):
 # F 4,4,K,512 for a mouse; align each repeat by session R1-R3 stats
 if mode=='none': return F
 X=F.copy()
 for s in range(4):
  ref=F[s,:3].reshape(-1,512)
  mu=ref.mean(0)
  if mode in ('center','z'):
   X[s]-=mu
  if mode=='z':
   sd=ref.std(0).clip(1e-5); X[s]/=sd
  if mode=='row':
   X[s]-=mu
   # row L2
   X[s]=X[s]/np.maximum(np.linalg.norm(X[s],axis=-1,keepdims=True),1e-9)
 return X
def train(X,y,seed,epochs=30,lr=1e-3,wd=.01):
 torch.manual_seed(seed);np.random.seed(seed);mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=Lin().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
 for ep in range(epochs):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();return net,mu,sd
@torch.inference_mode()
def score(net,X,mu,sd):
 Xs=(X-mu)/sd;return np.concatenate([net(torch.from_numpy(Xs[i:i+512]).float().to(DEV)).cpu().numpy() for i in range(0,len(Xs),512)])
for mode in ['none','center','z','row']:
 G1=align(F1,'m1',mode); G2=align(F2,'m2',mode)
 for use_m2r13 in [True,False]:
  H={h:[] for h in range(4)}
  for ci in range(6):
   for si in range(3):
    for h in range(4):
     Xtr=[];y=[]
     for r in range(3): Xtr.append(G1[ci,si,h,r]);y.append(np.arange(K))
     for s in range(4):
      if s!=h: Xtr.append(G1[ci,si,s,3]);y.append(np.arange(K))
     for s in range(4): Xtr.append(G2[ci,si,s,3]);y.append(np.arange(K))
     if use_m2r13:
      for s in range(4):
       for r in range(3): Xtr.append(G2[ci,si,s,r]);y.append(np.arange(K))
     Xtr=np.concatenate(Xtr);y=np.concatenate(y)
     outs=[]
     for seed in [42,202,777]:
      net,mu,sd=train(Xtr,y,seed);outs.append(pc1(score(net,G1[ci,si,h,3],mu,sd)))
     H[h].append(np.mean(outs,0))
  H={h:np.mean(H[h],0) for h in range(4)}
  base={h:pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)}
  rows=[]
  for w in np.arange(0,2.51,.25):
   v=[ev(base[h]+w*H[h]) for h in range(4)];rows.append((np.mean(v[1:]),min(v[1:]),w,v))
  best=max(rows,key=lambda x:(x[0],x[1]))
  print(mode,'m2r13',use_m2r13,'head',[ev(H[h]) for h in range(4)],'bestdev',best,'s1atbest',best[3][0],flush=True)
