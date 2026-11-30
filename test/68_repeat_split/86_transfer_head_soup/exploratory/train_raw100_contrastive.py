"""Raw-signal 100-class contrastive MLP, all available m1 R4 blocks.

Multi-view 25ms+50ms log counts, per-session production normalizers.
For held session h, train on every m1 block except h/R4.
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
from src.final import apply_session_normalizer
K=100;DEV='cuda';SEEDS=(42,202,777);EPOCHS=40;TARGET=0;M='mice1'
CFG=[('e53_25e12',25),('e53_50e9',50)]
# build normalized multi-view features, selected first100 classes
blocks={};norm={}
for name,ms in CFG:
 for s in range(1,5):
  with np.load(B.OUT/name/'task3'/M/f'session{s}_normalizer.npz') as z:norm[(name,s)]=(z['mean'],z['scale'])
for s in range(1,5):
 for r in range(1,5):
  parts=[]
  for name,ms in CFG:
   x,y=B.count_features(M,s,r,ms);rows=np.argsort(y)[:K]
   parts.append(apply_session_normalizer(x[rows],norm[(name,s)]).astype(np.float32))
  blocks[(s,r)]=np.concatenate(parts,1)
print('blocks ready',blocks[(1,1)].shape,flush=True)
class Enc(nn.Module):
 def __init__(self,inp):
  super().__init__();self.body=nn.Sequential(nn.Linear(inp,1024),nn.LayerNorm(1024),nn.GELU(),nn.Dropout(.3),nn.Linear(1024,512),nn.GELU(),nn.Dropout(.3));self.cls=nn.Linear(512,K)
 def forward(self,x):
  h=self.body(x);return self.cls(h),h
def supcon(h,y,temp=.1):
 z=Fn.normalize(h,dim=1);sim=z@z.t()/temp;sim.fill_diagonal_(-1e9);pos=(y[:,None]==y[None,:]);pos.fill_diagonal_(False)
 lp=sim-torch.logsumexp(sim,1,keepdim=True);return (-(lp*pos).sum(1)/pos.sum(1).clamp_min(1)).mean()
def train(h,seed):
 X=[];y=[]
 for s in range(1,5):
  for r in range(1,5):
   if s==h+1 and r==4:continue
   X.append(blocks[(s,r)]);y.append(np.arange(K))
 X=np.concatenate(X);y=np.concatenate(y);mu=X.mean(0);sd=X.std(0).clip(1e-5)
 Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);ys=torch.from_numpy(y).long().to(DEV)
 torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
 net=Enc(X.shape[1]).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01);rng=np.random.default_rng(seed)
 by_class=[np.where(y==c)[0] for c in range(K)]
 for ep in range(EPOCHS):
  net.train()
  for it in range(8):
   cls=rng.permutation(K)[:25];idx=[]
   for c in cls:idx.extend(rng.choice(by_class[c],size=8,replace=True))
   idx=np.array(idx);logits,hh=net(Xs[idx]);yb=ys[idx]
   loss=Fn.cross_entropy(logits,yb,label_smoothing=.05)+.1*supcon(hh,yb)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();return net,mu,sd
R4=np.zeros((4,3,K,K),np.float32);TGT=np.zeros((3,4,K,K),np.float32);t0=time.time()
for h in range(4):
 for si,seed in enumerate(SEEDS):
  net,mu,sd=train(h,seed)
  with torch.inference_mode():
   for r in range(1,5):
    if h==TARGET or r==4:
     x=blocks[(h+1,r)];xe=torch.from_numpy((x-mu)/sd).float().to(DEV);sc=net(xe)[0].float().cpu().numpy()
     if h==TARGET:TGT[si,r-1]=sc
     if r==4:R4[h,si]=sc
  del net;print('fold',h,'seed',seed,'sec',round(time.time()-t0,1),flush=True)
np.savez(ROOT/'siclink_research_tmp'/'raw100_contrastive_allr4.npz',R4=R4,TGT=TGT,seeds=np.array(SEEDS));print('DONE',time.time()-t0,flush=True)
