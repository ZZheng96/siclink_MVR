"""Fine-tune production 2748-class backbones on c0-99, eval R4 (m1)."""
import sys,time,itertools
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
from src.neural import load_classifier
from src.final import checkpoint_path,apply_session_normalizer
DEV='cuda'; K=100; SESS=(1,2,3,4); SEED=42
CFG=[('e53_10e7',10),('e53_25e12',25),('e53_50e9',50),('v5_125e7',125),('v5_250e7',250),('v5_50e7',50)]
DATA={}
def data_for(name,width):
 if name in DATA: return DATA[name]
 d=B.OUT/name/'task3'/'mice1'; net=load_classifier(checkpoint_path(B.OUT/name,'task3','mice1',SEED),device=DEV)
 with np.load(d/f'session1_normalizer.npz') as z: pass
 tr=[]; trs=[]; trr=[]
 ev=[]
 for s in SESS:
  with np.load(d/f'session{s}_normalizer.npz') as z: mu,sc=z['mean'],z['scale']
  for r in (1,2,3):
   raw,y=B.count_features('mice1',s,r,width); rows=np.argsort(y)[:K]
   tr.append(apply_session_normalizer(raw[rows],(mu,sc)).astype(np.float32)); trs.append(np.full(K,s)); trr.append(np.full(K,r))
  raw,y=B.count_features('mice1',s,4,width); rows=np.argsort(y)[:K]
  ev.append(apply_session_normalizer(raw[rows],(mu,sc)).astype(np.float32))
 DATA[name]=(net,np.stack(tr).reshape(len(SESS),3,K,-1),np.stack(trs).reshape(len(SESS),3,K),np.stack(trr).reshape(len(SESS),3,K),np.stack(ev))
 return DATA[name]

def pc(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def evlogits(a):
 raw=int((pc(a).argmax(1)==np.arange(K)).sum())
 rr,cc=linear_sum_assignment(-pc(a)); return raw,int((cc==np.arange(K)).sum())
def suploss(h,y,temp=.1):
 z=Fn.normalize(h,dim=1); sim=z@z.t()/temp; sim.fill_diagonal_(-1e9)
 pos=(y[:,None]==y[None,:]); pos.fill_diagonal_(False)
 logp=sim-torch.logsumexp(sim,1,keepdim=True); return (-(logp*pos).sum(1)/pos.sum(1).clamp_min(1)).mean()

def run(name,width,lr,epochs,sup,noise,unit,freeze=False,seed=42):
 net0,X,S,R,E=data_for(name,width)
 # fresh copy of network; use manual normalization inside
 # X are session-normalized; model forward requires internal normalization too
 mean=net0.feature_mean.detach().clone(); scale=net0.feature_scale.detach().clone()
 trunk=nn.Sequential(*[nn.Linear(mean.numel(),512),nn.LayerNorm(512),nn.SiLU(),nn.Dropout(.2),nn.Linear(512,512),nn.SiLU(),nn.Dropout(.2)]).to(DEV)
 # better exact architecture copy
 import copy
 trunk=copy.deepcopy(net0.network[:7]).to(DEV)
 head=nn.Linear(512,K).to(DEV)
 with torch.no_grad():
  head.weight.copy_(net0.network[-1].weight[:K]); head.bias.copy_(net0.network[-1].bias[:K])
 if freeze:
  for p in trunk.parameters(): p.requires_grad=False
 torch.manual_seed(seed); np.random.seed(seed); rng=np.random.default_rng(seed)
 opt=torch.optim.AdamW([p for p in list(trunk.parameters())+list(head.parameters()) if p.requires_grad],lr=lr,weight_decay=.01)
 Xt=torch.from_numpy(X).to(DEV); St=torch.from_numpy(S).to(DEV); Rt=torch.from_numpy(R).to(DEV)
 def enc(normalized):
  z=(normalized-mean)/scale; return trunk(z)
 for ep in range(epochs):
  for it in range(40):
   cls=rng.permutation(K)[:25]
   # 4 random views per class, distinct (s,r) as possible
   combos=np.array([(s,r) for s in SESS for r in (1,2,3)])
   # choose 4 random combos, ideally distinct but duplicates acceptable
   ci=rng.choice(len(combos),size=4,replace=False)
   xs=[];ys=[]
   for s,r in combos[ci]:
    if s==1: si=0
    else: si=s-1
    xs.append(X[si,r-1,cls]); ys.append(cls)
   xb=torch.from_numpy(np.concatenate(xs)).to(DEV); yb=torch.from_numpy(np.concatenate(ys)).long().to(DEV)
   if noise: xb=xb+torch.randn_like(xb)*noise
   if unit:
    mask=(torch.rand(len(xb),X.shape[-1]//10,1,device=DEV)>unit).float()
    xb=(xb.reshape(len(xb),X.shape[-1]//10,10)*mask).reshape(len(xb),-1)
   h=enc(xb); logits=head(h)
   loss=Fn.cross_entropy(logits,yb,label_smoothing=.05)
   if sup: loss=loss+sup*suploss(h,yb)
   opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(list(trunk.parameters())+list(head.parameters()),5); opt.step()
 # eval
 outs=[]
 with torch.inference_mode():
  for s in SESS:
   x=torch.from_numpy(E[s-1]).to(DEV)
   outs.append(head(enc(x)).float().cpu().numpy())
 return [evlogits(o) for o in outs]

if __name__=='__main__':
 tests=[('e53_25e12',25),('e53_50e9',50),('v5_125e7',125),('v5_250e7',250),('v5_50e7',50)]
 for name,w in tests:
  print('CONFIG',name,flush=True)
  settings=[]
  for freeze in (True,False):
   lrs=[1e-3] if freeze else [3e-5,1e-4,3e-4]
   for lr in lrs:
    for sup in (0,.1,.3):
     for noise,unit in ((0,0),(.1,0),(0,.05)):
      settings.append((freeze,lr,sup,noise,unit))
  for st in settings:
   t=time.time(); out=run(name,w,st[1],20 if st[0] else 8,st[2],st[3],st[4],st[0])
   print(st,'->',out,'s234',np.mean([x[1] for x in out[1:]]),'s1',out[0][1],'sec',round(time.time()-t,1),flush=True)


