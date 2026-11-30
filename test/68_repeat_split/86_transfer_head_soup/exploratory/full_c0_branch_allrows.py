"""Deployable full-gallery c0-99 correction: score all 2748 held trials."""
import os,time,numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
TMP=Path(r'D:/WORK/siclink/siclink_research_tmp');K=2748;NG=100;DEV='cuda';SEEDS=(42,202,777,0,1,2,3,6,11,19,23,29);EPOCHS=30
F1=np.load(TMP/'head100_prod_feats.npz')['F'][2,0] # e53_50e9 seed42,4s,4r,100,512
F2=np.load(TMP/'head100_prod_feats_m2.npz')['F'][2,0]
Hf=np.load(TMP/'full2748_e53_50e9_hidden_r4.npz')
class Lin(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Linear(512,NG)
 def forward(self,x):return self.net(x)
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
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
B=np.zeros((8,K,NG),np.float32);t0=time.time();idx=0
for mouse,F,H in [('mice1',F1,Hf),('mice2',F2,Hf)]:
 for hold in range(4):
  X=[];y=[]
  for s in range(4):
   for r in range(3):X.append(F[s,r]);y.append(np.arange(NG))
  for s in range(4):
   if s!=hold:X.append(F[s,3]);y.append(np.arange(NG))
  X=np.concatenate(X);y=np.concatenate(y);Xe=H[f'{mouse}_{hold+1}']
  acc=np.zeros((K,NG),np.float64)
  for seed in SEEDS:acc+=pc1(train_score(X,y,Xe,seed))
  B[idx]=acc/len(SEEDS);idx+=1
  print(mouse,hold+1,'sec',round(time.time()-t0,1),flush=True)
np.savez_compressed(TMP/'full_c0_branch_allrows.npz',B=B);print('DONE')
