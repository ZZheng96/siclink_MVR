"""8-seed linear head ensemble for m1s1 target; evaluate all sessions R4."""
import numpy as np,torch,time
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
 def __init__(self):super().__init__();self.net=nn.Linear(512,K)
 def forward(self,x):return self.net(x)
def train_score(X,y,Xeval,seed,epochs=30):
 torch.manual_seed(seed);np.random.seed(seed);mu=X.mean(0);sd=X.std(0).clip(1e-5)
 Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=Lin().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(epochs):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();Xe=torch.from_numpy((Xeval-mu)/sd).float().to(DEV)
 with torch.inference_mode(): out=net(Xe).float().cpu().numpy()
 return out
seeds=[0,1,2,3,4,5,6,7]; H=np.zeros((4,4,K,K),np.float32); t=time.time()
for h in range(4):
 acc=np.zeros((4,K,K),np.float64); n=0
 for ci in range(6):
  for si in range(3):
   Xtr=[];y=[]
   for r in range(3): Xtr.append(F1[ci,si,h,r]);y.append(np.arange(K))
   for s in range(4):
    if s!=h: Xtr.append(F1[ci,si,s,3]);y.append(np.arange(K))
   for s in range(4): Xtr.append(F2[ci,si,s,3]);y.append(np.arange(K))
   for s in range(4):
    for r in range(3): Xtr.append(F2[ci,si,s,r]);y.append(np.arange(K))
   Xtr=np.concatenate(Xtr);y=np.concatenate(y)
   for seed in seeds:
    for rr in range(4): acc[rr]+=pc1(train_score(Xtr,y,F1[ci,si,h,rr],seed)); n+=1
 H[h]=acc/n
 print('fold',h,'done',round(time.time()-t,1),flush=True)
np.savez(P+'/linear8_head_scores.npz',H=H)
base=np.stack([pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)])
print('head',[ev(H[h,3]) for h in range(4)])
for w in np.arange(0,2.51,.125):
 v=[ev(base[h]+w*H[h,3]) for h in range(4)]; print('w',round(float(w),3),'s1',v[0],'s234',v[1:],'mean',round(np.mean(v[1:]),2))
