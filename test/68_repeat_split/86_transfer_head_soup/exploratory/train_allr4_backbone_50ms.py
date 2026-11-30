"""Train new 2748-class 50ms backbones with all available R4 blocks.

For held m1 session h, train on every m1 block except h/R4.  Evaluate h/R4
(and all repeats for target h=0).  Target m1s1 R4 is never fitted.
"""
import os,sys,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
ROOT=Path(r'D:/WORK/siclink');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
from src.neural import SpikeClassifier
from src.final import apply_session_normalizer
K=100;W=50;DEV='cuda';SEEDS=(42,202,777);EPOCHS=12;M='mice1';TARGET=0
D=B.OUT/'e53_50e9/task3'/M
norm={}
for s in range(1,5):
 with np.load(D/f'session{s}_normalizer.npz') as z:norm[s]=(z['mean'],z['scale'])
raw={}
for s in range(1,5):
 for r in range(1,5):
  x,y=B.count_features(M,s,r,W);raw[(s,r)]=(apply_session_normalizer(x,norm[s]).astype(np.float32),y)
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def train(h,seed):
 X=[];y=[]
 for s in range(1,5):
  for r in range(1,5):
   if s==h+1 and r==4:continue
   X.append(raw[(s,r)][0]);y.append(raw[(s,r)][1])
 X=np.concatenate(X);y=np.concatenate(y)
 torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
 net=SpikeClassifier(X.shape[1],n_classes=2748,hidden=512,dropout=.2,apply_log=False).to(DEV)
 net.set_normalization(X)
 Xt=torch.from_numpy(X).to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01);rng=torch.Generator(device=DEV).manual_seed(seed)
 for ep in range(EPOCHS):
  net.train();perm=torch.randperm(len(Xt),generator=rng,device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xt[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();return net
def eval_repeat(net,s,r):
 x,y=raw[(s,r)];rows=np.argsort(y)[:K];xe=x[rows]
 with torch.inference_mode():
  out=[]
  for b in torch.from_numpy(xe).split(512):out.append(net(b.to(DEV)).float().cpu().numpy())
 return np.concatenate(out)[:,:K]
R4=np.zeros((4,3,K,K),np.float32);TGT=np.zeros((3,4,K,K),np.float32);t0=time.time()
for h in range(4):
 for si,seed in enumerate(SEEDS):
  net=train(h,seed)
  for r in range(1,5):
   if h==TARGET or r==4:
    sc=pc1(eval_repeat(net,h+1,r))
    if h==TARGET:TGT[si,r-1]=sc
    if r==4:R4[h,si]=sc
  del net;print('fold',h,'seed',seed,'sec',round(time.time()-t0,1),flush=True)
np.savez(ROOT/'siclink_research_tmp'/'allr4_backbone_50ms.npz',R4=R4,TGT=TGT,seeds=np.array(SEEDS));print('DONE',time.time()-t0,flush=True)
