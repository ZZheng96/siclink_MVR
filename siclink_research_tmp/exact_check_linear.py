"""Exact 4/4 check for the exploratory linear-head fusion candidate on m1s1."""
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100; DEV='cuda'; HOLD=0
Z1=np.load(P+'/head100_prod_feats.npz'); Z2=np.load(P+'/head100_prod_feats_m2.npz'); F1=Z1['F'];F2=Z2['F']
A=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); AR=A['arr']; names=list(A['names'])
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
class Lin(nn.Module):
 def __init__(self): super().__init__(); self.net=nn.Linear(512,K)
 def forward(self,x): return self.net(x)
def train(X,y,seed,epochs=30):
 torch.manual_seed(seed);np.random.seed(seed);mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=Lin().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(epochs):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();return net,mu,sd
@torch.inference_mode()
def score(net,X,mu,sd):
 Xs=(X-mu)/sd;return np.concatenate([net(torch.from_numpy(Xs[i:i+512]).float().to(DEV)).cpu().numpy() for i in range(0,len(Xs),512)])
# train each config/seed/head seed on target R1-3 + other m1 R4 + m2 R4 + m2 R1-3
Hr={r:[] for r in range(4)}
for ci in range(6):
 for si in range(3):
  Xtr=[];y=[]
  for r in range(3): Xtr.append(F1[ci,si,HOLD,r]);y.append(np.arange(K))
  for s in range(4):
   if s!=HOLD: Xtr.append(F1[ci,si,s,3]);y.append(np.arange(K))
  for s in range(4): Xtr.append(F2[ci,si,s,3]);y.append(np.arange(K))
  for s in range(4):
   for r in range(3): Xtr.append(F2[ci,si,s,r]);y.append(np.arange(K))
  Xtr=np.concatenate(Xtr);y=np.concatenate(y)
  outs=[[] for _ in range(4)]
  for seed in [42,202,777]:
   net,mu,sd=train(Xtr,y,seed)
   for r in range(4): outs[r].append(pc1(score(net,F1[ci,si,HOLD,r],mu,sd)))
  for r in range(4): Hr[r].append(np.mean(outs[r],0))
Hr={r:np.mean(Hr[r],0) for r in range(4)}
def tally(pred):
 agree=np.all(pred==pred[:1],axis=0); vals,cnt=np.unique(pred[0],return_counts=True); unique=np.isin(pred[0],vals[cnt==1])
 return int(agree.sum()),int((agree&unique).sum()),int(((pred[0]==np.arange(K))&agree&unique).sum())
for w in [0,1.5,1.75]:
 pred=np.zeros((4,K),int)
 for r in range(4):
  base=pc1(AR[HOLD,r,names.index('csls')])+pc1(AR[HOLD,r,names.index('column')])
  m=base+w*Hr[r]
  rr,cc=linear_sum_assignment(-pc1(m));pred[r,rr]=cc
 print('w',w,'4/4',tally(pred),'R4_correct',int((pred[3]==np.arange(K)).sum()),'R123_identity',[int((pred[r]==np.arange(K)).sum()) for r in range(3)])
 print(' pred R4',pred[3].tolist())
