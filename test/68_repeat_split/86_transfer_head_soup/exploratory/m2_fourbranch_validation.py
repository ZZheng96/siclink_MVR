"""Validate the four-branch weight vector on four clean m2 R4 dev folds.

Branches mirror the m1 experiment:
  D: all-m2 + all-m1 repeats (linear)
  M: m2-only (linear)
  N: all-m2 + all-m1 repeats (MLP)
  A: same data as D but per-session z-aligned hidden features (linear)
Target m1s1 R4 is excluded from all training data.
"""
import os,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
CACHE=Path(r'D:/WORK/siclink/data/derived/transfer_head_v1');OUT=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;DEV='cuda';SEEDS=(42,202,777);EPOCHS=30
F1=np.load(CACHE/'m1_hidden.npz')['F'];F2=np.load(CACHE/'m2_hidden.npz')['F']
def align(F):
 X=F.copy().astype(np.float32)
 for s in range(4):
  ref=F[s,:3].reshape(-1,F.shape[-1]);mu=ref.mean(0);sd=ref.std(0).clip(1e-5);X[s]=(F[s]-mu)/sd
 return X
A1=align(F1);A2=align(F2)
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
class Lin(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Linear(512,K)
 def forward(self,x):return self.net(x)
class MLP(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(512,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,K))
 def forward(self,x):return self.net(x)
def train_score(X,y,Xe,seed,mlp=False):
 torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
 mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=(MLP() if mlp else Lin()).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(EPOCHS):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();xe=torch.from_numpy((Xe-mu)/sd).float().to(DEV)
 with torch.inference_mode():return net(xe).float().cpu().numpy()
def blocks(h,ci,si,mm,mm1):
 # held m2 R1-3; other m2 R4; optionally m1 all except target m1s1R4
 X=[];y=[]
 for r in range(3):X.append(mm[ci,si,h,r]);y.append(np.arange(K))
 for s in range(4):
  if s!=h:X.append(mm[ci,si,s,3]);y.append(np.arange(K))
 if mm1 is not None:
  for s in range(4):
   for r in range(3):X.append(mm1[ci,si,s,r]);y.append(np.arange(K))
  for s in range(1,4):X.append(mm1[ci,si,s,3]);y.append(np.arange(K))
 return np.concatenate(X),np.concatenate(y)
def run(mm,mm1,aligned=False,mlp=False):
 scores=np.zeros((4,K,K),np.float64)
 for h in range(4):
  acc=np.zeros((K,K),np.float64)
  for ci in range(6):
   for si in range(3):
    X,y=blocks(h,ci,si,mm,mm1)
    if aligned:
     # replace each block by aligned versions via precomputed maps is awkward here;
     pass
    for seed in SEEDS:acc+=pc1(train_score(X,y,mm[ci,si,h,3],seed,mlp))
  scores[h]=acc/(18*len(SEEDS));print('branch',('A' if aligned else 'N' if mlp else 'D'),h,'done',time.time()-t0,flush=True)
 return scores
t0=time.time();out={}
# D-like and M-like from unaligned features
D=run(F2,F1,False,False);M=run(F2,None,False,False)
N=run(F2,F1,False,True)
# Aligned branch: recreate feature blocks by using aligned tensors in a separate pass
def run_aligned():
 scores=np.zeros((4,K,K),np.float64)
 for h in range(4):
  acc=np.zeros((K,K),np.float64)
  for ci in range(6):
   for si in range(3):
    X=[];y=[]
    for r in range(3):X.append(A2[ci,si,h,r]);y.append(np.arange(K))
    for s in range(4):
     if s!=h:X.append(A2[ci,si,s,3]);y.append(np.arange(K))
    for s in range(4):
     for r in range(3):X.append(A1[ci,si,s,r]);y.append(np.arange(K))
    for s in range(1,4):X.append(A1[ci,si,s,3]);y.append(np.arange(K))
    X=np.concatenate(X);y=np.concatenate(y)
    for seed in SEEDS:acc+=pc1(train_score(X,y,A2[ci,si,h,3],seed,False))
  scores[h]=acc/(18*len(SEEDS));print('branch A',h,'done',time.time()-t0,flush=True)
 return scores
A=run_aligned()
np.savez(OUT/'m2_fourbranch_validation.npz',D=D,M=M,N=N,A=A);print('DONE',time.time()-t0,flush=True)
