"""Deterministic multi-seed transfer-head run for fixed100 m1s1 4/4.

Trains a 100-class linear head on each of 18 production hidden-feature banks.
For each held session h, training data are:
  target-session R1-3 + other m1 sessions' R4 + all m2 R4 + all m2 R1-3.
The target session R4 is never used for fitting.  Scores are cached for all
m1 sessions' R4 (dev folds) and all repeats of the target session.
"""
import os,sys,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
P=Path(r'D:/WORK/siclink/siclink_research_tmp'); K=100; DEV='cuda'; SEEDS=(42,202,777,0,1,2,3,6,11,19,23,29); TARGET=0; EPOCHS=30
Z1=np.load(P/'head100_prod_feats.npz'); Z2=np.load(P/'head100_prod_feats_m2.npz'); F1=Z1['F']; F2=Z2['F']
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
class Lin(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Linear(512,K)
 def forward(self,x):return self.net(x)
def train_score(X,y,Xeval,seed):
 torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
 mu=X.mean(0);sd=X.std(0).clip(1e-5)
 Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=Lin().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(EPOCHS):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();Xe=torch.from_numpy((Xeval-mu)/sd).float().to(DEV)
 with torch.inference_mode(): return net(Xe).float().cpu().numpy()
def dataset(h,ci,si):
 X=[];y=[]
 for r in range(3): X.append(F1[ci,si,h,r]);y.append(np.arange(K))
 for s in range(4):
  if s!=h: X.append(F1[ci,si,s,3]);y.append(np.arange(K))
 for s in range(4): X.append(F2[ci,si,s,3]);y.append(np.arange(K))
 for s in range(4):
  for r in range(3): X.append(F2[ci,si,s,r]);y.append(np.arange(K))
 return np.concatenate(X),np.concatenate(y)
# caches: 12seeds and 3seed scores on each held session's R4
R4_12=np.zeros((4,4,K,K),np.float32); R4_3=np.zeros((4,4,K,K),np.float32)
# target session scores for all repeats: mean 12 and mean first 3
TGT_12=np.zeros((4,K,K),np.float32); TGT_3=np.zeros((4,K,K),np.float32)
t0=time.time()
for h in range(4):
 s12=np.zeros((4,K,K),np.float64);s3=np.zeros((4,K,K),np.float64)
 for ci in range(6):
  for si in range(3):
   X,y=dataset(h,ci,si)
   for seed in SEEDS:
    for r in range(4):
     # For non-target folds only R4 is needed; for target all repeats.
     if h==TARGET or r==3:
      sc=pc1(train_score(X,y,F1[ci,si,h,r],seed))
      s12[r]+=sc
      if seed in SEEDS[:3]: s3[r]+=sc
   print(f'fold{h} cfg{si} model{ci} {time.time()-t0:.0f}s',flush=True)
 R4_12[h]=s12/ (18*len(SEEDS)); R4_3[h]=s3/(18*3)
 if h==TARGET:
  TGT_12[:]=R4_12[h]; TGT_3[:]=R4_3[h]
np.savez(P/'transfer_linear_det.npz',R4_12=R4_12,R4_3=R4_3,TGT_12=TGT_12,TGT_3=TGT_3,seeds=np.array(SEEDS))
print('DONE',time.time()-t0,flush=True)
