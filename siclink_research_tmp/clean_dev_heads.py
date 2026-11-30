"""Clean development-fold transfer heads: target m1s1 R4 is excluded everywhere."""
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
def m1_dataset(h,ci,si):
 X=[];y=[]
 # held m1 session R1-3
 for r in range(3):X.append(F1[ci,si,h,r]);y.append(np.arange(K))
 # other non-target m1 sessions R4; target session 0 R4 is always excluded
 for s in range(1,4):
  if s!=h:X.append(F1[ci,si,s,3]);y.append(np.arange(K))
 # all m2 repeats
 for s in range(4):
  for r in range(4):X.append(F2[ci,si,s,r]);y.append(np.arange(K))
 return np.concatenate(X),np.concatenate(y)
def m2_dataset(h,ci,si):
 X=[];y=[]
 # held m2 session R1-3
 for r in range(3):X.append(F2[ci,si,h,r]);y.append(np.arange(K))
 # other m2 sessions R4
 for s in range(4):
  if s!=h:X.append(F2[ci,si,s,3]);y.append(np.arange(K))
 # m1 R1-3 all sessions, plus m1 s2-s4 R4 (target m1s1 R4 excluded)
 for s in range(4):
  for r in range(3):X.append(F1[ci,si,s,r]);y.append(np.arange(K))
 for s in range(1,4):X.append(F1[ci,si,s,3]);y.append(np.arange(K))
 return np.concatenate(X),np.concatenate(y)
out1=np.zeros((4,4,K,K),np.float32);out2=np.zeros((4,4,K,K),np.float32);t0=time.time()
for h in (1,2,3):
 acc=np.zeros((4,K,K),np.float64)
 for ci in range(6):
  for si in range(3):
   X,y=m1_dataset(h,ci,si)
   for seed in SEEDS:acc[3]+=pc1(train_score(X,y,F1[ci,si,h,3],seed))
   print(f'm1 fold{h} si{si} ci{ci} {time.time()-t0:.0f}s',flush=True)
 out1[h]=acc/(18*len(SEEDS))
for h in range(4):
 acc=np.zeros((4,K,K),np.float64)
 for ci in range(6):
  for si in range(3):
   X,y=m2_dataset(h,ci,si)
   for seed in SEEDS:acc[3]+=pc1(train_score(X,y,F2[ci,si,h,3],seed))
   print(f'm2 fold{h} si{si} ci{ci} {time.time()-t0:.0f}s',flush=True)
 out2[h]=acc/(18*len(SEEDS))
np.savez(P/'clean_dev_heads.npz',m1_R4=out1,m2_R4=out2,seeds=np.array(SEEDS));print('DONE',time.time()-t0,flush=True)
