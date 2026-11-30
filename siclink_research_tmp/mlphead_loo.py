"""LOO MLP heads on production hidden features, all repeats incl other R4 sessions."""
import numpy as np,torch,time
from torch import nn
from torch.nn import functional as Fn
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100; DEV='cuda'
z1=np.load(P+'/head100_prod_feats.npz'); z2=np.load(P+'/head100_prod_feats_m2.npz'); F1=z1['F'];F2=z2['F']
A=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); AR=A['arr']; names=list(A['names'])
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-pc1(a)); return int((cc==np.arange(K)).sum()),int((pc1(a).argmax(1)==np.arange(K)).sum())
class Net(nn.Module):
 def __init__(self,w=512,d=256,drop=.3):
  super().__init__(); self.net=nn.Sequential(nn.Linear(512,w),nn.LayerNorm(w),nn.GELU(),nn.Dropout(drop),nn.Linear(w,d),nn.GELU(),nn.Dropout(drop),nn.Linear(d,K))
 def forward(self,x): return self.net(x)
def train_head(X,y,seed,epochs,lr,wd,drop,w=512,d=256):
 torch.manual_seed(seed);np.random.seed(seed); mu=X.mean(0);sd=X.std(0).clip(1e-5); Xs=torch.from_numpy((X-mu)/sd).to(DEV); yt=torch.from_numpy(y).long().to(DEV)
 net=Net(w,d,drop).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
 rng=np.random.default_rng(seed)
 for ep in range(epochs):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();return net,mu,sd
@torch.inference_mode()
def score(net,X,mu,sd):
 return np.concatenate([net(torch.from_numpy((X[i:i+512]-mu)/sd).float().to(DEV)).cpu().numpy() for i in range(0,len(X),512)])
for use_m2 in [False,True]:
 for epochs in [30,60]:
  for drop in [.2,.4]:
   H={h:[] for h in range(4)}; t=time.time()
   for ci in range(6):
    for si in range(3):
     for h in range(4):
      Xtr=[];y=[]
      for s in range(4):
       for r in range(4):
        if s==h and r==3: continue
        Xtr.append(F1[ci,si,s,r]);y.append(np.arange(K))
      if use_m2:
       for s in range(4):
        for r in range(4): Xtr.append(F2[ci,si,s,r]);y.append(np.arange(K))
      Xtr=np.concatenate(Xtr);y=np.concatenate(y)
      outs=[]
      for seed in [42,202]:
       net,mu,sd=train_head(Xtr,y,seed,epochs,1e-3,.01,drop)
       outs.append(pc1(score(net,F1[ci,si,h,3],mu,sd)))
      H[h].append(np.mean(outs,0))
   Hh={h:np.mean(H[h],0) for h in range(4)}
   base={h:pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)}
   print('use_m2',use_m2,'ep',epochs,'drop',drop,'head',[ev(Hh[h]) for h in range(4)],'sec',round(time.time()-t,1),flush=True)
   for w in [1,2,3]:
    vals=[ev(base[h]+w*pc1(Hh[h]))[0] for h in range(4)]
    print(' w',w,'s1',vals[0],'s234',vals[1:],'mean',round(np.mean(vals[1:]),2),flush=True)
