"""Episodic prototypical 100-class model, final-like R1-3 -> R4, m1 all sessions."""
import sys,time,itertools,math,argparse
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
DEV='cuda'; K=100; SESS=(1,2,3,4); WIDTHS=(10,25,50)

def load(widths=WIDTHS):
 tr={}; ev={}; dims={}
 for s in SESS:
  allraw={r:[] for r in (1,2,3,4)}
  for r in (1,2,3,4):
   parts=[]
   for w in widths:
    raw,y=B.count_features('mice1',s,r,w); rows=np.argsort(y)[:K]; parts.append(raw[rows].astype(np.float32))
   allraw[r]=parts
  for r in (1,2,3):
   mu=[];sc=[]
   for w,raw in enumerate(allraw[r]): pass
   mus=[np.log1p(np.concatenate([allraw[t][j] for t in (1,2,3)])).mean(0) for j in range(len(widths))]
   scs=[np.log1p(np.concatenate([allraw[t][j] for t in (1,2,3)])).std(0).clip(1e-5) for j in range(len(widths))]
   tr[(s,r)]=[allraw[r][j] for j in range(len(widths))]; tr[(s,r,'mu')]=mus; tr[(s,r,'sd')]=scs
  raws=[allraw[4][j] for j in range(len(widths))]
  # test stats same R1-3
  mus=[np.log1p(np.concatenate([allraw[t][j] for t in (1,2,3)])).mean(0) for j in range(len(widths))]
  scs=[np.log1p(np.concatenate([allraw[t][j] for t in (1,2,3)])).std(0).clip(1e-5) for j in range(len(widths))]
  ev[s]=(raws,mus,scs)
 return tr,ev

class Enc(nn.Module):
 def __init__(self,dims,w=1024,d=256,drop=.3):
  super().__init__()
  self.proj=nn.ModuleList([nn.Linear(d,128) for d in dims])
  self.net=nn.Sequential(nn.Linear(128*len(dims),w),nn.LayerNorm(w),nn.GELU(),nn.Dropout(drop),
                         nn.Linear(w,w//2),nn.LayerNorm(w//2),nn.GELU(),nn.Dropout(drop),nn.Linear(w//2,d))
 def forward(self,xs):
  hs=[Fn.gelu(p(x)) for p,x in zip(self.proj,xs)]
  return self.net(torch.cat(hs,1))

def prep(raws,mus,scs):
 return [ (torch.log1p(torch.as_tensor(r).clamp_min(0))-torch.as_tensor(m))/torch.as_tensor(s) for r,m,s in zip(raws,mus,scs)]
def augment(raws,mus,scs,rng,poisson,shift,unitdrop,units):
 out=[]
 for raw,mu,sc in zip(raws,mus,scs):
  x=raw
  if poisson: x=torch.poisson(x).float()
  if shift:
   bins=round(250/((raw.shape[1]//units))) if False else None
  out.append((torch.log1p(x.clamp_min(0))-mu)/sc)
 return out
def pc(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def evscore(score):
 rr,cc=linear_sum_assignment(-pc(score)); return int((cc==np.arange(K)).sum()),int((pc(score).argmax(1)==np.arange(K)).sum())
def supcon(z,y,temp=.1):
 z=Fn.normalize(z,dim=1); sim=z@z.t()/temp; sim.fill_diagonal_(-1e9)
 pos=(y[:,None]==y[None,:]);pos.fill_diagonal_(False)
 lp=sim-torch.logsumexp(sim,1,keepdim=True); return (-(lp*pos).sum(1)/pos.sum(1).clamp_min(1)).mean()
def run(seed,epochs,tau,sup,poisson,shift,unitdrop,lr,width,dim,widths=WIDTHS):
 tr,ev=load(widths); torch.manual_seed(seed); np.random.seed(seed); rng=np.random.default_rng(seed)
 net=Enc([134*round(250/w) for w in widths],width,dim).to(DEV); opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
 combos=[(a,b) for a in (1,2,3) for b in (1,2,3) if a!=b]
 for ep in range(epochs):
  net.train(); rng.shuffle(combos) if False else None
  for s in SESS:
   for a,b in combos:
    xs=prep(tr[(s,a)],tr[(s,a,'mu')],tr[(s,a,'sd')]); xq=prep(tr[(s,b)],tr[(s,b,'mu')],tr[(s,b,'sd')])
    xs=[x.to(DEV) for x in xs]; xq=[x.to(DEV) for x in xq]
    # simple augmentation: Poisson on prepped not possible; reconstruct approximate lambda via expm1
    if poisson:
     xs=[(torch.log1p(torch.poisson(torch.expm1(x.clamp(min=0))))-mu.to(DEV))/sc.to(DEV) for x,mu,sc in zip(xs,tr[(s,a,'mu')],tr[(s,a,'sd')])]
     xq=[(torch.log1p(torch.poisson(torch.expm1(x.clamp(min=0))))-mu.to(DEV))/sc.to(DEV) for x,mu,sc in zip(xq,tr[(s,b,'mu')],tr[(s,b,'sd')])]
    zs=Fn.normalize(net(xs),dim=1); zq=Fn.normalize(net(xq),dim=1)
    loss=Fn.cross_entropy(zq@zs.t()/tau,torch.arange(K,device=DEV))
    if sup:
     z=Fn.normalize(torch.cat([net(xs),net(xq)]),dim=1); y=torch.arange(K,device=DEV).repeat(2); loss=loss+sup*supcon(z,y)
    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
 net.eval(); scores=[]
 with torch.inference_mode():
  for s in SESS:
   zs=[]
   for r in (1,2,3):
    x=prep(tr[(s,r)],tr[(s,r,'mu')],tr[(s,r,'sd')]); zs.append(Fn.normalize(net([t.to(DEV) for t in x]),dim=1))
   prot=Fn.normalize(torch.stack(zs).mean(0),dim=1)
   raws,mus,scs=ev[s]; zq=Fn.normalize(net([t.to(DEV) for t in prep(raws,mus,scs)]),dim=1)
   scores.append((zq@prot.t()).cpu().numpy())
 return [evscore(x) for x in scores]
if __name__=='__main__':
 for widths in [(25,),(25,50),(10,25,50)]:
  for tau in (.1,.2):
   for sup in (0,.1,.3):
    for poisson in (0,1):
     t=time.time(); out=run(42,25,tau,sup,poisson,0,0,1e-3,1024,256,widths)
     print('W',widths,'tau',tau,'sup',sup,'pois',poisson,'->',out,'s234',np.mean([x[0] for x in out[1:]]),'s1',out[0],'sec',round(time.time()-t,1),flush=True)
