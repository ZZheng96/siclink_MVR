"""Pilot: literature-inspired population/timing spike features for m1 c100."""
import os,sys,time,numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
from scipy.optimize import linear_sum_assignment
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
ROOT=Path(r'D:/WORK/siclink');SPLIT=ROOT/'data/derived/repeat_split_v1/mice1';K=100;DEV='cuda';SEEDS=(42,202,777);EPOCHS=40
UNITS=134

def load_trial(row,ptr,t,u):
 sl=slice(ptr[row],ptr[row+1]);tt=t[sl];uu=u[sl]
 ms=np.bincount(tt//30,minlength=250*UNITS).reshape(250,UNITS).astype(np.float32)
 b50=ms.reshape(5,50,UNITS).sum(1) # 5 x 50ms x U
 # population coupling: correlation across time between each unit and population rate, 5ms smoothing
 pop=b50.sum(1,keepdims=True)
 # normalized time courses
 x=b50-b50.mean(0,keepdims=True); p=pop-pop.mean(0,keepdims=True)
 den=np.linalg.norm(x,axis=0)*np.linalg.norm(p)+1e-9
 coup=(x*p).sum(0)/den
 # participation ratio / low-dimensional geometry on b50
 s=np.linalg.svd(b50,compute_uv=False);e=s*s;pr=(e.sum()**2)/((e*e).sum()+1e-12)
 # first spike latency, center of mass, peak bin
 first=np.where(ms>0,np.arange(250)[:,None],250).min(0).astype(np.float32)/250.
 denom=ms.sum(0)+1e-6;com=(ms*np.arange(250)[:,None]).sum(0)/denom/250.;peak=(ms.argmax(0)/249.).astype(np.float32)
 # population temporal profile at 5ms + simple scalar geometry
 pp=ms.sum(1).reshape(50,5).sum(1);pp=pp/(pp.sum()+1e-9)
 # 8 DCT coefficients of profile
 from scipy.fftpack import dct
 ppc=dct(pp,type=2,norm='ortho')[:8]
 fano=float(ms.sum(0).var()/(ms.sum(0).mean()+1e-9));active=float((ms.sum(0)>0).mean())
 # coincidence at 5ms bins
 cnt=ms.reshape(50,5,UNITS).sum(1).sum(1);coinc=float(np.maximum(cnt*(cnt-1)/2,0).sum())
 scal=np.array([pr,fano,active,coinc/(UNITS*(UNITS-1)/2*50+1e-9)],np.float32)
 return np.concatenate([b50.ravel(),coup.astype(np.float32),first,com.astype(np.float32),peak,ppc.astype(np.float32),scal])

def extract():
 F=np.zeros((4,4,K,0),np.float32);allf=[]
 for s in range(4):
  sess=[]
  for r in range(4):
   with np.load(SPLIT/f'session{s+1}_repeat{r+1}.npz') as z:
    y=z['target'].astype(np.int64);ptr=z['trial_ptr'];t=z['spike_samples'];u=z['unit_index'];rows=np.argsort(y)[:K]
    feat=np.stack([load_trial(row,ptr,t,u) for row in rows]).astype(np.float32)
   sess.append(feat)
  sess=np.stack(sess)
  # normalize each feature by R1-R3 session stats
  ref=sess[:3].reshape(-1,sess.shape[-1]);mu=ref.mean(0);sd=ref.std(0)+1e-5
  sess=(sess-mu)/sd
  allf.append(sess)
 return np.stack(allf) # 4s,4r,K,D

class MLP(nn.Module):
 def __init__(self,d):super().__init__();self.net=nn.Sequential(nn.Linear(d,512),nn.GELU(),nn.Dropout(.3),nn.Linear(512,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,K))
 def forward(self,x):return self.net(x)
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def train(X,y,Xe,seed):
 torch.manual_seed(seed);np.random.seed(seed);mu=X.mean(0);sd=X.std(0)+1e-5;Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=MLP(X.shape[1]).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=.02)
 for ep in range(EPOCHS):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();xe=torch.from_numpy((Xe-mu)/sd).float().to(DEV)
 with torch.inference_mode():return net(xe).cpu().numpy()
def ev(a):
 rr,cc=linear_sum_assignment(-pc1(a));return int((cc==np.arange(K)).sum())
t0=time.time();F=extract();print('F',F.shape,'sec',time.time()-t0,flush=True)
for h in range(4):
 X=[];y=[]
 for s in range(4):
  for r in range(3):X.append(F[s,r]);y.append(np.arange(K))
 for s in range(4):
  if s!=h:X.append(F[s,3]);y.append(np.arange(K))
 X=np.concatenate(X);y=np.concatenate(y)
 sc=np.mean([pc1(train(X,y,F[h,3],seed)) for seed in SEEDS],0)
 print('fold',h,'acc',ev(sc),'sec',round(time.time()-t0,1),flush=True)
