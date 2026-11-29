"""Transfer heads trained with all m1 R1-3 plus other R4 and all m2 repeats.

Requires the two 70 MB hidden-feature caches in data/derived/transfer_head_v1/
(generated from the frozen production checkpoints; caches are .gitignored).

Target m1s1 R4 is excluded from every fitting set.  Dev folds are m1 s2-s4 R4.
"""
import os,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
CACHE=ROOT/'data/derived/transfer_head_v1'
K=100;DEV='cuda';SEEDS=(42,202,777,0,1,2,3,6,11,19,23,29);TARGET=0;EPOCHS=30
F1=np.load(CACHE/'m1_hidden.npz')['F'];F2=np.load(CACHE/'m2_hidden.npz')['F']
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
 # all m1 R1-3
 for s in range(4):
  for r in range(3):X.append(F1[ci,si,s,r]);y.append(np.arange(K))
 # m1 other sessions' R4, excluding target s1 R4 and held h R4
 for s in range(1,4):
  if s!=h:X.append(F1[ci,si,s,3]);y.append(np.arange(K))
 # all m2 repeats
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
np.savez(HERE/'transfer_linear_allm1_scores.npz',R4=R4,TGT=TGT,seeds=np.array(SEEDS));print('DONE',time.time()-t0,flush=True)

