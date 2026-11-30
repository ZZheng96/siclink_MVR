"""Feature-head probe on F2 repeat-run models: R1-2 -> R3 c1..c100, m1 all sessions."""
import sys,numpy as np,torch,time
from pathlib import Path
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
from train_repeat import Decoder
RUN=ROOT/'data/derived/repeat_run_v1'; DEV='cuda'; K=100; SESS=(1,2,3,4)
@torch.inference_mode()
def feats(net,x):
 out=[]
 for b in torch.from_numpy(x).split(512):
  h=net.hidden(b.to(DEV)); out.append(h.float().cpu().numpy())
 return np.concatenate(out)
def pc(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(logits):
 rr,cc=linear_sum_assignment(-pc(logits)); return int((cc==np.arange(K)).sum()),int((np.argmax(pc(logits),1)==np.arange(K)).sum())
# load eval raw
raws={};
for s in SESS:
 x,y=B.count_features('mice1',s,3,25); rows=np.argsort(y)[:K]; raws[s]=x[rows].astype(np.float32)
allhits=[]
for model in ['B','C']:
 for seed in B.SEEDS:
  d=RUN/'F2'/'mice1'
  ck=d/model/f'seed{seed}'/'epoch4.pt'
  net=Decoder(1,model); net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict']); net.to(DEV).eval()
  with np.load(d/'scaler.npz') as z: mu,sc=z['mean'],z['scale']
  Xtr=[];Ytr=[]
  for s in SESS:
   for r in (1,2):
    x,y=B.count_features('mice1',s,r,25); rows=np.argsort(y)[:K]
    v=((np.log1p(np.maximum(x[rows],0))-mu)/sc).astype(np.float32)
    Xtr.append(feats(net,v)); Ytr.append(np.arange(K))
  Xtr=np.concatenate(Xtr); Ytr=np.concatenate(Ytr)
  Xev={s:feats(net,((np.log1p(np.maximum(raws[s],0))-mu)/sc).astype(np.float32)) for s in SESS}
  # ridge closed form variants
  for lam in (1,10,100,1000):
   Xc=Xtr-Xtr.mean(0); Xe={s:(x-Xtr.mean(0)) for s,x in Xev.items()}
   # dual ridge n=800
   A=Xc@Xc.T; onehot=np.eye(K)[Ytr]
   alpha=np.linalg.solve(A+lam*np.eye(len(A)),onehot)
   W=Xc.T@alpha
   preds={s:Xe[s]@W for s in SESS}
   # combine constant bias irrelevant; accuracy
   hits=[ev(preds[s])[0] for s in SESS]
   print(model,seed,'ridge',lam,hits,np.mean(hits))
  # nearest centroid cosine
  cents=np.stack([Xtr[Ytr==g].mean(0) for g in range(K)])
  def norm(a): return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9)
  preds={s:norm(Xev[s])@norm(cents).T for s in SESS}
  hits=[ev(preds[s])[0] for s in SESS]
  print(model,seed,'centroid',hits,np.mean(hits))
