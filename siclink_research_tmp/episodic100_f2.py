"""Episodic prototypical 100-class model on m1, F2 dev (R1/R2 -> R3)."""
import sys,time,itertools,math
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
DEV='cuda'; K=100; SESS=(1,2,3,4); D=1340

def load():
 tr={}; ev={}
 for s in SESS:
  mu=[]; sd=[]
  for r in (1,2):
   raw,y=B.count_features('mice1',s,r,25); rows=np.argsort(y)[:K]
   raw=raw[rows].astype(np.float32); tr[(s,r)]=raw; mu.append(np.log1p(raw)); sd.append(np.log1p(raw))
  mu=np.concatenate(mu).mean(0); sc=np.concatenate(sd).std(0).clip(1e-5); 
  for r in (1,2):
   tr[(s,r,'mu')]=mu.astype(np.float32); tr[(s,r,'sd')]=sc.astype(np.float32)
  raw,y=B.count_features('mice1',s,3,25); rows=np.argsort(y)[:K]
  ev[s]=(raw[rows].astype(np.float32),mu.astype(np.float32),sc.astype(np.float32))
 return tr,ev

class Enc(nn.Module):
 def __init__(self,w=1024,d=256,drop=.3):
  super().__init__()
  self.net=nn.Sequential(nn.Linear(D,w),nn.LayerNorm(w),nn.GELU(),nn.Dropout(drop),
                         nn.Linear(w,w//2),nn.LayerNorm(w//2),nn.GELU(),nn.Dropout(drop),
                         nn.Linear(w//2,d))
 def forward(self,x): return self.net(x)

def prep(raw,mu,sc):
 return (torch.log1p(raw.clamp_min(0))-mu)/sc

def augment(raw,mu,sc,rng,poisson=1.0,shift=0,unitdrop=0.0):
 x=raw
 if poisson:
  # Poission resample counts; approximate gaussian on counts for speed? use torch poisson
  x=torch.poisson(x).float()
 if shift:
  # reshape units x bins and roll time by +/- shift
  x=x.reshape(len(x),134,10)
  sh=int(rng.integers(-shift,shift+1))
  if sh: x=torch.roll(x,sh,dims=2)
  x=x.reshape(len(x),-1)
 if unitdrop:
  mask=(torch.rand(len(x),134,1,device=x.device)>unitdrop).float()
  x=(x.reshape(len(x),134,10)*mask).reshape(len(x),-1)
 return prep(x,mu,sc)
def pc(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def evscore(score):
 rr,cc=linear_sum_assignment(-pc(score)); return int((cc==np.arange(K)).sum()),int((pc(score).argmax(1)==np.arange(K)).sum())
def supcon(z,y,temp=.1):
 z=Fn.normalize(z,dim=1); sim=z@z.t()/temp; sim.fill_diagonal_(-1e9)
 pos=(y[:,None]==y[None,:]);pos.fill_diagonal_(False)
 lp=sim-torch.logsumexp(sim,1,keepdim=True); return (-(lp*pos).sum(1)/pos.sum(1).clamp_min(1)).mean()

def run(seed,epochs,tau,sup,poisson,shift,unitdrop,lr,width,dim):
 tr,ev=load(); torch.manual_seed(seed); np.random.seed(seed); rng=np.random.default_rng(seed)
 net=Enc(width,dim).to(DEV); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
 for ep in range(epochs):
  net.train()
  # swap support/query per session
  for s in SESS:
   for a,b in ((1,2),(2,1)):
    xa=torch.from_numpy(tr[(s,a)]).to(DEV); xb=torch.from_numpy(tr[(s,b)]).to(DEV)
    mu=torch.from_numpy(tr[(s,a,'mu')]).to(DEV); sc=torch.from_numpy(tr[(s,a,'sd')]).to(DEV)
    # same stats for both
    xs=augment(xa,mu,sc,rng,poisson,shift,unitdrop); xq=augment(xb,mu,sc,rng,poisson,shift,unitdrop)
    zs=Fn.normalize(net(xs),dim=1); zq=Fn.normalize(net(xq),dim=1)
    logits=zq@zs.t()/tau
    loss=Fn.cross_entropy(logits,torch.arange(K,device=DEV))
    if sup:
     z=Fn.normalize(torch.cat([net(xs),net(xq)]),dim=1); y=torch.arange(K,device=DEV).repeat(2)
     loss=loss+sup*supcon(z,y)
    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
 # eval prototypes from R1,R2 (no aug)
 net.eval(); scores=[]
 with torch.inference_mode():
  for s in SESS:
   zs=[]
   for r in (1,2):
    x=torch.from_numpy(tr[(s,r)]).to(DEV); mu=torch.from_numpy(tr[(s,r,'mu')]).to(DEV); sc=torch.from_numpy(tr[(s,r,'sd')]).to(DEV)
    zs.append(Fn.normalize(net(prep(x,mu,sc)),dim=1))
   prot=Fn.normalize(torch.stack(zs).mean(0),dim=1)
   raw,mu,sc=ev[s]; zq=Fn.normalize(net(prep(torch.from_numpy(raw).to(DEV),torch.from_numpy(mu).to(DEV),torch.from_numpy(sc).to(DEV))),dim=1)
   scores.append((zq@prot.t()).cpu().numpy())
 return [evscore(x) for x in scores]
if __name__=='__main__':
 grid=[]
 for tau in (.05,.1,.2):
  for sup in (0,.1):
   for poisson,shift,unitdrop in [(0,0,0),(1,0,0),(1,1,0),(1,1,.05),(0,1,.05)]:
    grid.append((tau,sup,poisson,shift,unitdrop))
 for g in grid:
  t=time.time(); out=run(42,40,g[0],g[1],g[2],g[3],g[4],1e-3,1024,256)
  print(g,'->',out,'mean',np.mean([x[0] for x in out]),'s1',out[0],'sec',round(time.time()-t,1),flush=True)
