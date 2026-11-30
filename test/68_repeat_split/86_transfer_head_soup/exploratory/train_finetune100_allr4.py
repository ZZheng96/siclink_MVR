"""Full fine-tuned 100-class e53_50e9 branch, all m1 blocks except held R4."""
import os,sys,time,copy
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from torch import nn
from torch.nn import functional as Fn
from pathlib import Path
torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
ROOT=Path(r'D:/WORK/siclink');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
from src.neural import load_classifier
from src.final import checkpoint_path,apply_session_normalizer
K=100;DEV='cuda';M='mice1';W=50;LR=1e-4;EPOCHS=25;SEEDS=(42,202,777);TARGET=0
raw={};norm={}
for s in range(1,5):
 with np.load(B.OUT/'e53_50e9/task3'/M/f'session{s}_normalizer.npz') as z:norm[s]=(z['mean'],z['scale'])
 for r in range(1,5):
  x,y=B.count_features(M,s,r,W);rows=np.argsort(y)[:K];raw[(s,r)]=(apply_session_normalizer(x[rows],norm[s]).astype(np.float32),y[rows])
base=load_classifier(checkpoint_path(B.OUT/'e53_50e9','task3',M,42),device=DEV)
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def train(h,seed):
 X=[];y=[]
 for s in range(1,5):
  for r in range(1,5):
   if s==h+1 and r==4:continue
   X.append(raw[(s,r)][0]);y.append(np.arange(K))
 X=np.concatenate(X);y=np.concatenate(y)
 torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
 net=copy.deepcopy(base).to(DEV)
 oldw=net.network[-1].weight.detach()[:K].clone();oldb=net.network[-1].bias.detach()[:K].clone()
 net.network[-1]=nn.Linear(512,K).to(DEV)
 with torch.no_grad():net.network[-1].weight.copy_(oldw);net.network[-1].bias.copy_(oldb)
 def fwd(x):
  z=torch.log1p(x.clamp_min(0)) if net.apply_log else x
  z=(z-net.feature_mean)/net.feature_scale
  h=net.network[:-1](z);return net.network[-1](h)
 net.forward=fwd
 opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01)
 Xt=torch.from_numpy(X).to(DEV);yt=torch.from_numpy(y).long().to(DEV);rng=torch.Generator(device=DEV).manual_seed(seed)
 for ep in range(EPOCHS):
  net.train();perm=torch.randperm(len(Xt),generator=rng,device=DEV)
  for idx in perm.split(128):
   loss=Fn.cross_entropy(net(Xt[idx]),yt[idx],label_smoothing=.05);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
 net.eval();return net
R4=np.zeros((4,3,K,K),np.float32);TGT=np.zeros((3,4,K,K),np.float32);t0=time.time()
for h in range(4):
 for si,seed in enumerate(SEEDS):
  net=train(h,seed)
  with torch.inference_mode():
   for r in range(1,5):
    if h==TARGET or r==4:
     xe=torch.from_numpy(raw[(h+1,r)][0]).to(DEV);sc=net(xe).float().cpu().numpy()
     if h==TARGET:TGT[si,r-1]=pc1(sc)
     if r==4:R4[h,si]=pc1(sc)
  del net;print('fold',h,'seed',seed,'sec',round(time.time()-t0,1),flush=True)
np.savez(ROOT/'siclink_research_tmp'/'finetune100_allr4_e53.npz',R4=R4,TGT=TGT,seeds=np.array(SEEDS));print('DONE',time.time()-t0,flush=True)
