"""Cache production hidden features + logits for mice2 all sessions/repeats."""
import sys,numpy as np,torch
from pathlib import Path
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
from src.neural import load_classifier
from src.final import checkpoint_path,apply_session_normalizer
DEV='cuda'; K=100; SESS=(1,2,3,4); SEEDS=B.SEEDS
CFG=[('e53_10e7',10),('e53_25e12',25),('e53_50e9',50),('v5_125e7',125),('v5_250e7',250),('v5_50e7',50)]
OUT=B.OUT; M='mice2'; P=ROOT/'siclink_research_tmp'
@torch.inference_mode()
def hidden(net,x):
 x=torch.from_numpy(np.asarray(x,dtype=np.float32)); out=[]
 for b in x.split(512):
  b=b.to(DEV)
  if net.apply_log: b=torch.log1p(b.clamp_min(0))
  b=(b-net.feature_mean)/net.feature_scale
  out.append(net.network[:7](b).float().cpu().numpy())
 return np.concatenate(out)
F=np.zeros((len(CFG),len(SEEDS),4,4,K,512),np.float32)
L=np.zeros((len(CFG),len(SEEDS),4,4,K,K),np.float32)
for ci,(name,ms) in enumerate(CFG):
 for si,seed in enumerate(SEEDS):
  net=load_classifier(checkpoint_path(OUT/name,'task3',M,seed),device=DEV)
  for s in SESS:
   with np.load(OUT/name/'task3'/M/f'session{s}_normalizer.npz') as z: mu,sc=z['mean'],z['scale']
   for r in (1,2,3,4):
    raw,y=B.count_features(M,s,r,ms); rows=np.argsort(y)[:K]; x=apply_session_normalizer(raw[rows],(mu,sc))
    F[ci,si,s-1,r-1]=hidden(net,x)
    with torch.inference_mode():
     lo=[net(b.to(DEV)).float().cpu().numpy() for b in torch.from_numpy(x).split(512)]
    L[ci,si,s-1,r-1]=np.concatenate(lo)[:,:K]
  del net; print('done',name,seed,flush=True)
np.savez(P/'head100_prod_feats_m2.npz',F=F,logits=L)
