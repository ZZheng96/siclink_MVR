"""Fine-tune F2 2748-class backbone to 100 classes; R1-2 train, R3 eval."""
import sys,time,itertools,argparse
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
from train_repeat import Decoder
RUN=ROOT/'data/derived/repeat_run_v1'; DEV='cuda'; K=100; SESS=(1,2,3,4)

def get_data(model, bin_ms=25):
 d=RUN/'F2'/'mice1'; ck=d/model/'seed42'/'epoch4.pt'
 with np.load(d/'scaler.npz') as z: mu,sc=z['mean'],z['scale']
 tr={}; ev={}
 for s in SESS:
  for r in (1,2):
   raw,y=B.count_features('mice1',s,r,bin_ms); rows=np.argsort(y)[:K]
   tr[(s,r)]=((np.log1p(np.maximum(raw[rows],0))-mu)/sc).astype(np.float32)
  raw,y=B.count_features('mice1',s,3,bin_ms); rows=np.argsort(y)[:K]
  ev[s]=((np.log1p(np.maximum(raw[rows],0))-mu)/sc).astype(np.float32)
 return tr,ev,ck

def pc(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def evlogits(a):
 raw=int((pc(a).argmax(1)==np.arange(K)).sum())
 rr,cc=linear_sum_assignment(-pc(a)); return raw,int((cc==np.arange(K)).sum())

class Net100(nn.Module):
 def __init__(self,hidden,cls):
  super().__init__(); self.hidden=hidden; self.cls=nn.Linear(512,K)
  with torch.no_grad():
   self.cls.weight.copy_(cls.weight[:K]); self.cls.bias.copy_(cls.bias[:K])
 def forward(self,x):
  h=self.hidden(x); return self.cls(h),h

def augment(x,rng,noise,unit):
 if noise: x=x+torch.randn_like(x)*noise
 if unit:
  mask=(torch.rand(len(x),134,1,device=x.device)>unit).float()
  x=(x.reshape(len(x),134,10)*mask).reshape(len(x),-1)
 return x

def suploss(h,y,temp=.1):
 z=Fn.normalize(h,dim=1); sim=z@z.t()/temp; sim.fill_diagonal_(-1e9)
 pos=(y[:,None]==y[None,:]); pos.fill_diagonal_(False)
 logp=sim-torch.logsumexp(sim,1,keepdim=True); return (-(logp*pos).sum(1)/pos.sum(1).clamp_min(1)).mean()

def run(model,ft_lr,epochs,sup,seed,noise,unit,freeze=False):
 tr,ev,ck=get_data(model)
 torch.manual_seed(seed); np.random.seed(seed)
 ckpt=torch.load(ck,map_location='cpu',weights_only=True)['state_dict']
 net=Net100(nn.Sequential(*[nn.Linear(1340,512),nn.ReLU(),nn.Dropout(.2)]),nn.Linear(512,2748))
 # Actually load exact hidden
 base=Decoder(1,model); base.load_state_dict(ckpt); net.hidden=base.hidden; del base
 net=net.to(DEV)
 if freeze:
  for p in net.hidden.parameters(): p.requires_grad=False
 opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=ft_lr,weight_decay=.01)
 rng=np.random.default_rng(seed)
 for ep in range(epochs):
  net.train()
  # full data repeated in class-balanced batches
  for it in range(24):
   cls=rng.permutation(K)[:24]
   ss=rng.choice(SESS,size=2,replace=False); rr=rng.choice((1,2),size=2,replace=False)
   xs=[]; ys=[]
   for s in ss:
    for r in rr:
     xs.append(tr[(s,r)][cls]); ys.append(cls)
   xb=torch.from_numpy(np.concatenate(xs)).to(DEV); yb=torch.from_numpy(np.concatenate(ys)).long().to(DEV)
   xb=augment(xb,rng,noise,unit)
   logits,h=net(xb)
   loss=Fn.cross_entropy(logits,yb,label_smoothing=.05)
   if sup: loss=loss+sup*suploss(h,yb)
   opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
 net.eval(); out={}
 with torch.inference_mode():
  for s in SESS:
   logits=net(torch.from_numpy(ev[s]).to(DEV))[0].float().cpu().numpy(); out[s]=evlogits(logits)
 return out

if __name__=='__main__':
 for model in ['B','C']:
  for freeze in [True,False]:
   for lr in ([1e-3] if freeze else [1e-4,3e-5]):
    for sup in [0,.1,.3]:
     for noise,unit in [(0,0),(.1,0),(0,.05)]:
      t=time.time(); out=run(model,lr,20 if freeze else 8,sup,42,noise,unit,freeze)
      print(model,'freeze',freeze,'lr',lr,'sup',sup,'noise',noise,'unit',unit,'->',out,'mean',np.mean([out[s][1] for s in SESS]),'sec',round(time.time()-t,1),flush=True)
