"""Deterministic 12-seed m2 holdout head scores under the same transfer recipe."""
import os,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
P=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;DEV='cuda';SEEDS=(42,202,777,0,1,2,3,6,11,19,23,29);EPOCHS=30
F1=np.load(P/'head100_prod_feats.npz')['F'];F2=np.load(P/'head100_prod_feats_m2.npz')['F']
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
class Lin(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Linear(512,K)
 def forward(self,x):return self.net(x)
def train_score(X,y,Xe,seed):
 torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
 mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=Lin().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(EPOCHS):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();xe=torch.from_numpy((Xe-mu)/sd).float().to(DEV)
 with torch.inference_mode():return net(xe).float().cpu().numpy()
def dataset(h,ci,si):
 X=[];y=[]
 for r in range(3):X.append(F2[ci,si,h,r]);y.append(np.arange(K))
 for s in range(4):
  if s!=h:X.append(F2[ci,si,s,3]);y.append(np.arange(K))
 for s in range(4):
  for r in range(4):X.append(F1[ci,si,s,r]);y.append(np.arange(K))
 return np.concatenate(X),np.concatenate(y)
out=np.zeros((4,4,K,K),np.float32);t0=time.time()
for h in range(4):
 acc=np.zeros((4,K,K),np.float64)
 for ci in range(6):
  for si in range(3):
   X,y=dataset(h,ci,si)
   for seed in SEEDS:acc[3]+=pc1(train_score(X,y,F2[ci,si,h,3],seed))
   print(f'fold{h} si{si} ci{ci} {time.time()-t0:.0f}s',flush=True)
 out[h]=acc/(18*len(SEEDS))
np.savez(P/'transfer_linear_m2holdout_det.npz',R4=out,seeds=np.array(SEEDS));print('DONE',time.time()-t0,flush=True)
