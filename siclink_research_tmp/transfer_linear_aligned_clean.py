"""Clean all-m1 linear heads on per-session z-aligned hidden features (3 seeds screening)."""
import os,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
CACHE=Path(r'D:/WORK/siclink/data/derived/transfer_head_v1');OUT=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;DEV='cuda';SEEDS=(42,202,777);TARGET=0;EPOCHS=30
F1=np.load(CACHE/'m1_hidden.npz')['F'];F2=np.load(CACHE/'m2_hidden.npz')['F']
def align(F):
 X=F.copy().astype(np.float32)
 for s in range(4):
  ref=F[s,:3].reshape(-1,F.shape[-1]);mu=ref.mean(0);sd=ref.std(0).clip(1e-5)
  X[s]=(F[s]-mu)/sd
 return X
F1=align(F1);F2=align(F2)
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
 for s in range(4):
  for r in range(3):X.append(F1[ci,si,s,r]);y.append(np.arange(K))
 for s in range(1,4):
  if s!=h:X.append(F1[ci,si,s,3]);y.append(np.arange(K))
 for s in range(4):
  for r in range(4):X.append(F2[ci,si,s,r]);y.append(np.arange(K))
 return np.concatenate(X),np.concatenate(y)
R4=np.zeros((4,4,K,K),np.float32);TGT=np.zeros((4,K,K),np.float32);t0=time.time()
for h in range(4):
 acc=np.zeros((4,K,K),np.float64)
 for ci in range(6):
  for si in range(3):
   X,y=dataset(h,ci,si)
   for seed in SEEDS:
    for r in range(4):
     if h==TARGET or r==3:acc[r]+=pc1(train_score(X,y,F1[ci,si,h,r],seed))
   print(f'fold{h} si{si} ci{ci} {time.time()-t0:.0f}s',flush=True)
 R4[h]=acc/(18*len(SEEDS))
 if h==TARGET:TGT[:]=R4[h]
np.savez(OUT/'transfer_linear_aligned_clean.npz',R4=R4,TGT=TGT,seeds=np.array(SEEDS));print('DONE',time.time()-t0,flush=True)
