"""Production-backbone hidden-feature head probe, m1 all sessions."""
import sys,numpy as np,torch,time
from pathlib import Path
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
from src.neural import load_classifier
from src.final import checkpoint_path,apply_session_normalizer
DEV='cuda'; K=100; SESS=(1,2,3,4); SEEDS=B.SEEDS
CFG=[('e53_10e7',10),('e53_25e12',25),('e53_50e9',50),('v5_125e7',125),('v5_250e7',250),('v5_50e7',50)]
OUT=B.OUT

def load_norm(name,s):
 with np.load(OUT/name/'task3'/'mice1'/f'session{s}_normalizer.npz') as z: return z['mean'],z['scale']
@torch.inference_mode()
def hidden(net,x):
 x=torch.from_numpy(np.asarray(x,dtype=np.float32))
 # config session_norm -> apply_log False, model expects already normalised
 out=[]
 for b in x.split(512):
  b=b.to(DEV)
  if net.apply_log: b=torch.log1p(b.clamp_min(0))
  b=(b-net.feature_mean)/net.feature_scale
  h=net.network[:7](b)
  out.append(h.float().cpu().numpy())
 return np.concatenate(out)
def pc(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 raw=int((pc(a).argmax(1)==np.arange(K)).sum())
 rr,cc=linear_sum_assignment(-pc(a)); return raw,int((cc==np.arange(K)).sum())

def get_features():
 cache=Path(r'D:/WORK/siclink/siclink_research_tmp/head100_prod_feats.npz')
 if cache.exists():
  z=np.load(cache); return z['F'],z['logits']
 F=np.zeros((len(CFG),len(SEEDS),4,4,K,512),np.float32)
 LO=np.zeros((len(CFG),len(SEEDS),4,4,K,K),np.float32)
 for ci,(name,ms) in enumerate(CFG):
  for si,seed in enumerate(SEEDS):
   net=load_classifier(checkpoint_path(OUT/name,'task3','mice1',seed),device=DEV)
   for s in SESS:
    mu,sc=load_norm(name,s)
    for r in (1,2,3,4):
     raw,y=B.count_features('mice1',s,r,ms); rows=np.argsort(y)[:K]; raw=raw[rows]
     x=apply_session_normalizer(raw,(mu,sc))
     F[ci,si,s-1,r-1]=hidden(net,x)
     with torch.inference_mode():
      lo=[]
      for b in torch.from_numpy(x).split(512): lo.append(net(b.to(DEV)).float().cpu().numpy())
     LO[ci,si,s-1,r-1]=np.concatenate(lo)[:,:K]
   del net
   print('done',name,seed,flush=True)
 np.savez(cache,F=F,logits=LO)
 return F,LO

F,L=get_features(); print('shapes',F.shape,L.shape)
# Head train using each config/seed, R1-3, all sessions or session subsets
for ci,(name,ms) in enumerate(CFG):
 for si,seed in enumerate(SEEDS):
  X=F[ci,si,:,:3].reshape(-1,512); Y=np.tile(np.arange(K),12)
  Xe=F[ci,si,:,3]
  # standardize global on train
  mu=X.mean(0); sd=X.std(0).clip(1e-5); Xs=(X-mu)/sd
  onehot=np.eye(K)[Y]
  best=[]
  for lam in (0.1,1,10,100,1000):
   A=Xs@Xs.T
   alpha=np.linalg.solve(A+lam*np.eye(len(A)),onehot)
   W=Xs.T@alpha
   vals=[]
   for s in (2,3,4):
    sc=((Xe[s-1]-mu)/sd)@W
    vals.append(ev(sc)[1])
   best.append((np.mean(vals),lam,vals))
  best.sort(reverse=True)
  print(name,seed,'ridge best',best[0])
