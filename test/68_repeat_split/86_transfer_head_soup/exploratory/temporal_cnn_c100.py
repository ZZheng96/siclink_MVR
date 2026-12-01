"""c100 temporal CNN on 5ms x unit spike counts, m1 only."""
import os,time,numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
from scipy.optimize import linear_sum_assignment
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
ROOT=Path(r'D:/WORK/siclink');SPLIT=ROOT/'data/derived/repeat_split_v1/mice1';K=100;U=134;T=50;DEV='cuda';SEEDS=(42,202,777);EPOCHS=30
X=np.zeros((4,4,K,T,U),np.float32)
for s in range(4):
 for r in range(4):
  with np.load(SPLIT/f'session{s+1}_repeat{r+1}.npz') as z:
   y=z['target'];rows=np.argsort(y)[:K];ptr=z['trial_ptr'];tt=z['spike_samples'];uu=z['unit_index']
   for i,row in enumerate(rows):
    sl=slice(ptr[row],ptr[row+1]);ms=np.bincount(tt[sl]//300,minlength=T*U).reshape(T,U)
    X[s,r,i]=np.sqrt(ms)
 # normalize each unit by R1-R3 stats
 ref=X[s,:3].reshape(-1,T,U);mu=ref.mean((0,1));sd=ref.std((0,1))+1e-5;X[s]=(X[s]-mu)/sd
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(
   nn.Conv1d(U,128,5,padding=2),nn.BatchNorm1d(128),nn.GELU(),
   nn.Conv1d(128,128,5,padding=2),nn.BatchNorm1d(128),nn.GELU(),
   nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(128,K))
 def forward(self,x):return self.net(x.transpose(1,2))
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def ev(a):
 rr,cc=linear_sum_assignment(-a);return int((cc==np.arange(K)).sum())
def train(h,seed):
 tr=[];y=[]
 for s in range(4):
  for r in range(3):tr.append(X[s,r]);y.append(np.arange(K))
 for s in range(4):
  if s!=h:tr.append(X[s,3]);y.append(np.arange(K))
 Xtr=torch.from_numpy(np.concatenate(tr)).float().to(DEV);yt=torch.from_numpy(np.concatenate(y)).long().to(DEV)
 torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
 net=Net().to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=.02);rng=torch.Generator(device=DEV).manual_seed(seed)
 for ep in range(EPOCHS):
  net.train();perm=torch.randperm(len(Xtr),generator=rng,device=DEV)
  for idx in perm.split(256):
   loss=Fn.cross_entropy(net(Xtr[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval()
 with torch.inference_mode():return net(torch.from_numpy(X[h,3]).float().to(DEV)).cpu().numpy()
t0=time.time()
for h in range(4):
 sc=np.mean([pc1(train(h,seed)) for seed in SEEDS],0);print('fold',h,'acc',ev(sc),'sec',round(time.time()-t0,1),flush=True)
