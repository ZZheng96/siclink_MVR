"""Joint concatenated-feature PCA + logistic head, tailored LOO."""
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
def feat(F,s,r): return np.concatenate([F[c,sd,s,r] for c in range(6) for sd in range(3)],1)
class Lin(nn.Module):
 def __init__(self,d):super().__init__();self.net=nn.Linear(d,K)
 def forward(self,x):return self.net(x)
def train(X,y,d,seed,epochs=40):
 torch.manual_seed(seed);np.random.seed(seed)
 # PCA
 mu=X.mean(0); xs=X-mu; sd=xs.std(0).clip(1e-5); xs=xs/sd
 U,S,Vt=np.linalg.svd(xs,full_matrices=False)
 Pca=Vt[:d].T; Xp=xs@Pca
 Xt=torch.from_numpy(Xp.astype(np.float32)).to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=Lin(d).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(epochs):
  perm=torch.randperm(len(Xt),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xt[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();return net,mu,sd,Pca
@torch.inference_mode()
def score(net,X,mu,sd,Pca):
 Xp=((X-mu)/sd)@Pca;return net(torch.from_numpy(Xp.astype(np.float32)).to(DEV)).float().cpu().numpy()
for d in [64,128,256]:
 H={h:None for h in range(4)};t=time.time()
 for h in range(4):
  Xtr=[];y=[]
  for r in range(3): Xtr.append(feat(F1,h,r));y.append(np.arange(K))
  for s in range(4):
   if s!=h: Xtr.append(feat(F1,s,3));y.append(np.arange(K))
  for s in range(4): Xtr.append(feat(F2,s,3));y.append(np.arange(K))
  for s in range(4):
   for r in range(3): Xtr.append(feat(F2,s,r));y.append(np.arange(K))
  Xtr=np.concatenate(Xtr);y=np.concatenate(y)
  outs=[]
  for seed in [42,202]:
   net,mu,sd,Pca=train(Xtr,y,d,seed);outs.append(pc1(score(net,feat(F1,h,3),mu,sd,Pca)))
  H[h]=np.mean(outs,0)
 base={h:pc1(AR[h,3,names.index('csls')])+pc1(AR[h,3,names.index('column')]) for h in range(4)}
 rows=[]
 for w in np.arange(0,2.01,.25):
  v=[ev(base[h]+w*H[h]) for h in range(4)];rows.append((np.mean(v[1:]),min(v[1:]),w,v))
 best=max(rows,key=lambda x:(x[0],x[1]))
 print('d',d,'head',[ev(H[h]) for h in range(4)],'best',best,'sec',round(time.time()-t,1),flush=True)
