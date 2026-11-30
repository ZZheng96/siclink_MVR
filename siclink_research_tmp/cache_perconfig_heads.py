"""Cache per-config 3-seed linear heads for target-transfer; select configs/weight on dev only."""
import numpy as np,torch,time
from torch import nn
from torch.nn import functional as Fn
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100; DEV='cuda'; HOLD=0
Z1=np.load(P+'/head100_prod_feats.npz'); Z2=np.load(P+'/head100_prod_feats_m2.npz'); F1=Z1['F'];F2=Z2['F']
A=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); AR=A['arr']; names=list(A['names'])
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-a); return int((cc==np.arange(K)).sum())
class Lin(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Linear(512,K)
 def forward(self,x):return self.net(x)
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
# per feature/config, seed; for each held fold (all 4)
H=np.zeros((6,3,4,4,K,K),np.float32) # config, seed, fold, evalrepeat, K,K
t=time.time()
for ci in range(6):
 for si in range(3):
  for h in range(4):
   Xtr=[];y=[]
   for r in range(3): Xtr.append(F1[ci,si,h,r]);y.append(np.arange(K))
   for s in range(4):
    if s!=h: Xtr.append(F1[ci,si,s,3]);y.append(np.arange(K))
   for s in range(4): Xtr.append(F2[ci,si,s,3]);y.append(np.arange(K))
   for s in range(4):
    for r in range(3): Xtr.append(F2[ci,si,s,r]);y.append(np.arange(K))
   Xtr=np.concatenate(Xtr);y=np.concatenate(y)
   for seed in [42,202,777]:
    net,mu,sd=train(Xtr,y,seed)
    for rr in range(4): H[ci,si,h,rr]=pc1(score(net,F1[ci,si,h,rr],mu,sd))
 print('done',ci,round(time.time()-t,1),flush=True)
np.savez(P+'/perconfig_lin_heads.npz',H=H)
