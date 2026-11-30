"""Tailored LOO neural/linear heads on hidden features; combine with csls."""
import numpy as np,torch,time,json,sys
from torch import nn
from torch.nn import functional as Fn
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100; DEV='cuda'; KEEP=[]
Z1=np.load(P+'/head100_prod_feats.npz'); Z2=np.load(P+'/head100_prod_feats_m2.npz'); F1=Z1['F'];F2=Z2['F']
A=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); AR=A['arr']; names=list(A['names'])
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-pc1(a)); return int((cc==np.arange(K)).sum())
class MLP(nn.Module):
 def __init__(self,w=512,d=256,drop=.3):
  super().__init__(); self.net=nn.Sequential(nn.Linear(512,w),nn.LayerNorm(w),nn.GELU(),nn.Dropout(drop),nn.Linear(w,d),nn.GELU(),nn.Dropout(drop),nn.Linear(d,K))
 def forward(self,x): return self.net(x)
class Lin(nn.Module):
 def __init__(self): super().__init__(); self.net=nn.Linear(512,K)
 def forward(self,x): return self.net(x)
def train(X,y,arch,seed,epochs,drop=0.3,lr=1e-3,wd=.01):
 torch.manual_seed(seed);np.random.seed(seed); torch.cuda.manual_seed_all(seed)
 mu=X.mean(0);sd=X.std(0).clip(1e-5); Xs=torch.from_numpy((X-mu)/sd).float().to(DEV); yt=torch.from_numpy(y).long().to(DEV)
 net=(MLP(drop=drop) if arch=='mlp' else Lin()).to(DEV)
 opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
 for ep in range(epochs):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05)
   opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
 net.eval();return net,mu,sd
@torch.inference_mode()
def score(net,X,mu,sd):
 Xs=(X-mu)/sd;return np.concatenate([net(torch.from_numpy(Xs[i:i+512]).float().to(DEV)).cpu().numpy() for i in range(0,len(Xs),512)])
def dataset(h,ci,si,use_m2r13,use_m2r4=True,use_m1otherR4=True):
 Xtr=[];y=[]
 for r in range(3): Xtr.append(F1[ci,si,h,r]);y.append(np.arange(K))
 if use_m1otherR4:
  for s in range(4):
   if s!=h: Xtr.append(F1[ci,si,s,3]);y.append(np.arange(K))
 if use_m2r4:
  for s in range(4): Xtr.append(F2[ci,si,s,3]);y.append(np.arange(K))
 if use_m2r13:
  for s in range(4):
   for r in range(3): Xtr.append(F2[ci,si,s,r]);y.append(np.arange(K))
 return np.concatenate(Xtr),np.concatenate(y)
def run(arch,epochs,drop,use_m2r13,seed,save):
 H={h:[] for h in range(4)}
 for ci in range(6):
  for si in range(3):
   for h in range(4):
    X,y=dataset(h,ci,si,use_m2r13); net,mu,sd=train(X,y,arch,seed,epochs,drop)
    H[h].append(pc1(score(net,F1[ci,si,h,3],mu,sd)))
 H={h:np.mean(H[h],0) for h in range(4)}
 base={h:pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)}
 vals=[]
 for w in np.arange(0,2.01,.125):
  v=[ev(base[h]+w*H[h]) for h in range(4)]; vals.append((float(np.mean(v[1:])),int(min(v[1:])),float(w),v))
 best=max(vals,key=lambda x:(x[0],x[1]))
 out={'arch':arch,'epochs':epochs,'drop':drop,'use_m2r13':use_m2r13,'seed':seed,'head':[ev(H[h]) for h in range(4)],'bestdev':best,'all':vals}
 print(json.dumps(out),flush=True)
 np.savez(save,H=H,base=base)
if __name__=='__main__':
 for use in [False,True]:
  for arch,ep,drop in [('lin',30,.0),('mlp',30,.3),('mlp',60,.3)]:
   t=time.time(); run(arch,ep,drop,use,42,P+f'/tailhead_{arch}_{ep}_{int(use)}.npz'); print('sec',round(time.time()-t,1),flush=True)
