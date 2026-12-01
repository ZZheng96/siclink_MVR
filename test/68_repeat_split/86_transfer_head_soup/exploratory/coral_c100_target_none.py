"""Target-only CORAL-None branch, frozen from dev maximin selection."""
import os,time,numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
P=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;D=512;DEV='cuda';SEEDS=(42,202,777);EPOCHS=30
F1=np.load(P/'head100_prod_feats.npz')['F'];F2=np.load(P/'head100_prod_feats_m2.npz')['F']
def zref_bank(F):
 X=F.copy().astype(np.float64)
 for s in range(4):
  ref=F[s,:3].reshape(-1,D);mu=ref.mean(0);sd=ref.std(0)+1e-6;X[s]=(F[s]-mu)/sd
 return X.astype(np.float32)
class Lin(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Linear(D,K)
 def forward(self,x):return self.net(x)
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def train_score(X,y,Xe,seed):
 torch.manual_seed(seed);np.random.seed(seed)
 mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=Lin().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(EPOCHS):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();xe=torch.from_numpy((Xe-mu)/sd).float().to(DEV)
 with torch.inference_mode():return net(xe).cpu().numpy()
G1=np.stack([[zref_bank(F1[ci,si]) for si in range(3)] for ci in range(6)]);G2=np.stack([[zref_bank(F2[ci,si]) for si in range(3)] for ci in range(6)])
S=[];t0=time.time()
for ci in range(6):
 for si in range(3):
  X=[];y=[]
  for s in range(4):
   for r in range(3):X.append(G1[ci,si,s,r]);y.append(np.arange(K))
  for s in range(1,4):X.append(G1[ci,si,s,3]);y.append(np.arange(K))
  for s in range(4):X.append(G2[ci,si,s,3]);y.append(np.arange(K))
  X=np.concatenate(X);y=np.concatenate(y)
  out=np.mean([pc1(train_score(X,y,G1[ci,si,0,3],seed)) for seed in SEEDS],0);S.append(out)
  print(ci,si,round(time.time()-t0,1),flush=True)
S=pc1(np.mean(S,0));np.savez_compressed(P/'coral_none_c100_target.npz',S=S)
print('DONE')
