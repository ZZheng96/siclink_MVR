"""Quick dev probe: 100-class models on m1 sessions, R1/R2 -> R3."""
import os,sys,time,argparse,json
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
DEV='cuda'; K=100; SESS=(1,2,3,4); UNITS=134; BINS=10; DIM=UNITS*BINS

def load(train_reps):
    data=[]
    for s in SESS:
        reps=[]
        for r in train_reps:
            x,y=B.count_features('mice1',s,r,25)
            rows=np.argsort(y)[:K]
            reps.append(np.log1p(np.maximum(x[rows],0)).astype(np.float32))
        X=np.stack(reps)
        mu=X.mean((0,1)); sd=X.std((0,1)).clip(1e-5)
        data.append({'s':s,'tr':(X-mu)/sd,'mu':mu,'sd':sd})
    return data

def add_eval(data,eval_rep):
    for d in data:
        x,y=B.count_features('mice1',d['s'],eval_rep,25)
        rows=np.argsort(y)[:K]
        d['te']=((np.log1p(np.maximum(x[rows],0))-d['mu'])/d['sd']).astype(np.float32)
    return data

class Net(nn.Module):
    def __init__(self,width=512,drop=.2):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(DIM,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(drop),
                                 nn.Linear(width,width),nn.SiLU(),nn.Dropout(drop))
        self.head=nn.Linear(width,K)
    def forward(self,x):
        h=self.trunk(x); return self.head(h),h

def assign_acc(logits):
    rr,cc=linear_sum_assignment(-logits)
    return int((cc==np.arange(K)).sum()),int((logits.argmax(1)==np.arange(K)).sum())

def train(data,epochs,seed,sup=0.0,lr=1e-3,wd=.01,aug=0.0,drop=.2,width=512,batch_classes=32):
    torch.manual_seed(seed); np.random.seed(seed)
    net=Net(width,drop).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    X=np.concatenate([d['tr'].reshape(-1,DIM) for d in data])
    S=np.concatenate([np.full(d['tr'].shape[:2],d['s']) for d in data]).reshape(-1)
    R=np.concatenate([np.tile(np.arange(d['tr'].shape[0]),K) for d in data])
    Y=np.tile(np.arange(K),sum(d['tr'].shape[0] for d in data))
    n=len(X); rng=np.random.default_rng(seed)
    for ep in range(epochs):
        # class-balanced mini-batches across all sessions/repeats
        classes=rng.permutation(K)[:batch_classes]
        idx=np.concatenate([np.where(Y==c)[0] for c in classes])
        xb=torch.from_numpy(X[idx]).to(DEV); yb=torch.from_numpy(Y[idx]).long().to(DEV)
        if aug:
            xb=xb+torch.randn_like(xb)*aug
            # unit dropout: 1340=134*10 bins, zero some units
            mask=(torch.rand(len(idx),UNITS,1,device=DEV)>0.05).float()
            xb=(xb.reshape(len(idx),UNITS,BINS)*mask).reshape(len(idx),-1)
        logits,h=net(xb)
        loss=F.cross_entropy(logits,yb,label_smoothing=.05)
        if sup:
            z=F.normalize(h,dim=1); sim=z@z.t()/.1; sim.fill_diagonal_(-1e9)
            pos=(yb[:,None]==yb[None,:]); pos.fill_diagonal_(False)
            logp=sim-torch.logsumexp(sim,1,keepdim=True)
            cnt=pos.sum(1).clamp_min(1)
            loss=loss+sup*(-(logp*pos).sum(1)/cnt).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
    net.eval(); return net

def predict(net,x):
    with torch.inference_mode():
        out=[]
        for b in torch.from_numpy(x).split(256): out.append(net(b.to(DEV))[0].float().cpu().numpy())
    return np.concatenate(out)

def main():
    tr=load((1,2)); add_eval(tr,3)
    for seed in (42,):
      for aug in (0.,.1,.3):
       for sup in (0.,.1,.3):
        net=train(tr,epochs=60,seed=seed,aug=aug,sup=sup)
        out=[]
        for d in tr:
            logits=predict(net,d['te']); a,r=assign_acc(logits); out.append((d['s'],a,r))
        print('seed',seed,'aug',aug,'sup',sup,'per',out,'mean_asg',np.mean([x[1] for x in out]))
if __name__=='__main__': main()

