"""Dev-only CORAL sweep on all 18 hidden banks, 3 seeds, m1 s2-s4."""
import os,time,numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
from scipy.optimize import linear_sum_assignment
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
P=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;D=512;DEV='cuda';SEEDS=(42,202,777);EPOCHS=30
F1=np.load(P/'head100_prod_feats.npz')['F'];F2=np.load(P/'head100_prod_feats_m2.npz')['F']
def zref_bank(F):
 X=F.copy().astype(np.float64)
 for s in range(4):
  ref=F[s,:3].reshape(-1,D);mu=ref.mean(0);sd=ref.std(0)+1e-6;X[s]=(F[s]-mu)/sd
 return X
def coral_ref(ref,target,shrink):
 mu_r=ref.mean(0);mu_t=target.mean(0);Rc=(ref-mu_r).T@(ref-mu_r)/(len(ref)-1);Tc=(target-mu_t).T@(target-mu_t)/(len(target)-1)
 Rc=(1-shrink)*Rc+shrink*np.diag(np.diag(Rc))+1e-6*np.eye(D);Tc=(1-shrink)*Tc+shrink*np.diag(np.diag(Tc))+1e-6*np.eye(D)
 er,Ur=np.linalg.eigh(Rc);et,Ut=np.linalg.eigh(Tc)
 Wt=Ut@np.diag(1/np.sqrt(np.maximum(et,1e-8)))@Ut.T;Wr=Ur@np.diag(np.sqrt(np.maximum(er,1e-8)))@Ur.T
 return (target-mu_t)@Wt@Wr+mu_r
def aligned_bank(F,shrink):
 X=zref_bank(F)
 if shrink is not None:
  for s in range(4):X[s,3]=coral_ref(F[s,:3].reshape(-1,D),F[s,3],shrink)
 return X.astype(np.float32)
class Lin(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Linear(D,K)
 def forward(self,x):return self.net(x)
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def train_score(X,y,Xe,seed):
 torch.manual_seed(seed);np.random.seed(seed)
 mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=torch.from_numpy((X-mu)/sd).float().to(DEV);yt=torch.from_numpy(y).long().to(DEV)
 net=Lin().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01)
 for ep in range(EPOCHS):
  perm=torch.randperm(len(Xs),device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xs[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();xe=torch.from_numpy((Xe-mu)/sd).float().to(DEV)
 with torch.inference_mode():return net(xe).cpu().numpy()
def ev(a):
 rr,cc=linear_sum_assignment(-a);return int((cc==np.arange(K)).sum())
res={}
for shrink in [None,0.9,0.5,0.1,0.0]:
 A1=np.stack([[aligned_bank(F1[ci,si],shrink) for si in range(3)] for ci in range(6)])
 A2=np.stack([[aligned_bank(F2[ci,si],shrink) for si in range(3)] for ci in range(6)])
 S=np.zeros((3,18,3,K,K),np.float32);t0=time.time()
 for hi,h in enumerate((1,2,3)):
  for ci in range(6):
   for si in range(3):
    X=[];y=[]
    for s in range(4):
     for r in range(3):X.append(A1[ci,si,s,r]);y.append(np.arange(K))
    for s in range(4):
     if s!=h:X.append(A1[ci,si,s,3]);y.append(np.arange(K))
    for s in range(4):X.append(A2[ci,si,s,3]);y.append(np.arange(K))
    X=np.concatenate(X);y=np.concatenate(y)
    for qi,seed in enumerate(SEEDS):S[hi,ci*3+si,qi]=pc1(train_score(X,y,A1[ci,si,h,3],seed))
  print('shrink',shrink,'fold',h,'sec',round(time.time()-t0,1),flush=True)
 ens=S.mean((1,2));res[str(shrink)]=ens
 print('RESULT',shrink,[ev(ens[i]) for i in range(3)],flush=True)
np.savez_compressed(P/'coral_c100_dev_scores.npz',**res)
print('DONE')
