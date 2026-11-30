"""Pilot: train new 2748-class 50ms MLP on all m1 data except held session R4."""
import sys,time,json
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
from src.neural import SpikeClassifier
from src.final import fit_session_normalizer,apply_session_normalizer
K=100;W=50;DEV='cuda';SEED=42;EPOCHS=10;HOLD=1;M='mice1'
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-pc1(a));return int((cc==np.arange(K)).sum()),int((pc1(a).argmax(1)==np.arange(K)).sum())
# load features and normalize per session using R1-R3 stats
X=[];y=[];evalx=None
for s in (1,2,3,4):
 with np.load(B.OUT/'e53_50e9/task3'/M/f'session{s}_normalizer.npz') as z: mu,sc=z['mean'],z['scale']
 for r in (1,2,3,4):
  raw,yy=B.count_features(M,s,r,W);rows=np.argsort(yy)[:100] if False else None
  x=apply_session_normalizer(raw,(mu,sc)).astype(np.float32)
  if s==HOLD and r==4:
   evalx=x[np.argsort(yy)[:K],:100] if False else None
   rows=np.argsort(yy); evalx_raw=x[rows] # keep all 2748 for full eval, but we only need first100 candidates
   eval_y=yy[rows]
  else:
   X.append(x);y.append(yy)
X=np.concatenate(X);y=np.concatenate(y)
print('train',X.shape,'eval',evalx_raw.shape,'sec',flush=True)
# model
torch.manual_seed(SEED);np.random.seed(SEED);torch.cuda.manual_seed_all(SEED)
net=SpikeClassifier(X.shape[1],n_classes=2748,hidden=512,dropout=.2,apply_log=False).to(DEV)
# set normalization? X already session-normalized; model internal std over all train
net.set_normalization(X);net.to(DEV)
# But forward with apply_log=False subtracts feature_mean/scale, good.
Xt=torch.from_numpy(X).to(DEV);yt=torch.from_numpy(y).long().to(DEV)
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
rng=torch.Generator(device=DEV).manual_seed(SEED)
t0=time.time()
for ep in range(EPOCHS):
 net.train();perm=torch.randperm(len(Xt),generator=rng,device=DEV);tot=0
 for idx in perm.split(256):
  logits=net(Xt[idx]);loss=Fn.cross_entropy(logits,yt[idx],label_smoothing=.05)
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();tot+=float(loss)
 print('epoch',ep+1,'loss',tot/len(perm)*256,'sec',round(time.time()-t0,1),flush=True)
net.eval()
with torch.inference_mode():
 out=[]
 for b in torch.from_numpy(evalx_raw).split(512):out.append(net(b.to(DEV)).float().cpu().numpy())
logits=np.concatenate(out)
# restrict true c0-99 rows and candidate cols0-99
idx=np.argsort(eval_y)[:K];sub=logits[idx][:,:K]
print('new model held s2 R4',ev(sub),flush=True)
