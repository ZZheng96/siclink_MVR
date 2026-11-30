"""Session-held-out learned fusion on m1 R4 blocks, using unlabeled score features."""
import numpy as np, torch, itertools
from pathlib import Path
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'; K=100
z=np.load(P+'/fixed100_allreadouts_m1.npz',allow_pickle=True); A=z['arr']; names=list(z['names'])
L=np.load(P+'/head100_prod_feats.npz')['logits']; cfg=[f'c{i}' for i in range(6)]
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def pr1(a):
 r=np.empty((K,K),np.float32)
 for i in range(K):
  o=np.argsort(-a[i],kind='stable'); r[i,o]=np.arange(K)
 return 1-r/99.
def build(block_indices, add_log=True, rank=True, rowz=False, selected=None):
 # returns list of feature tensors n x K x K
 fs=[]
 for s in block_indices:
  parts=[]
  keys=selected if selected is not None else names
  for n in keys:
   a=A[s,3,names.index(n)]; parts.append(pc1(a))
   if rank: parts.append(pr1(a))
   if rowz:
    r=(a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-9); parts.append(r)
  if add_log:
   for ci in range(6): parts.append(pc1(L[ci,:,s,3].mean(0)))
  fs.append(np.stack(parts,-1).astype(np.float32))
 return fs
def fit(fs, lam=1.0, iters=1000, lr=.05):
 d=fs[0].shape[-1]; w=torch.zeros(d,requires_grad=True,device='cuda'); opt=torch.optim.Adam([w],lr=lr)
 X=[torch.from_numpy(x).cuda() for x in fs]; y=torch.arange(K,device='cuda').repeat(len(fs),1)
 for it in range(iters):
  loss=0
  for x,yy in zip(X,y):
   logits=x@w; loss=loss+torch.nn.functional.cross_entropy(logits,yy)
  loss=loss/len(X)+lam*(w*w).sum()
  opt.zero_grad();loss.backward();opt.step()
 return w.detach().cpu().numpy()
def ev(block_s, w=None, idxs=None):
 a=A[block_s,3,names.index('csls')]
 if w is None:
  m=pc1(a)+pc1(A[block_s,3,names.index('column')])
 else:
  m=np.zeros((K,K),np.float32)
  f=build([block_s], add_log=add_log,rank=rank,rowz=rowz,selected=selected)[0]
  m=f@w
 rr,cc=linear_sum_assignment(-m); return int((cc==np.arange(K)).sum())
for selected_label,selected in [
 ('all21',names),
 ('csls_col',['csls','column']),
 ('prod8',['csls','column','mlp10','mlp25','mlp50','mlp250','encoding50','soft_dct50']),
 ('top6',['csls','column','mlp50','soft_dct50','bins50','ridge_stroke']),
 ('all_no_weak',[n for n in names if n not in ('total250','early_minus_late125','lda50','rdg' if False else '')]),
]:
 for add_log in [False,True]:
  for rank in [False,True]:
   for rowz in [False,True]:
    fs=build([1,2,3],add_log=add_log,rank=rank,rowz=rowz,selected=selected)
    for lam in [0.001,0.01,0.1,1.0]:
     w=fit(fs,lam=lam,iters=600,lr=.05)
     # LOO dev
     acc=[]
     for hold in [1,2,3]:
      tr=[i for i in [1,2,3] if i!=hold]
      wt=fit(build(tr,add_log=add_log,rank=rank,rowz=rowz,selected=selected),lam=lam,iters=600,lr=.05)
      acc.append(ev(hold,wt))
     # train all dev then s1 (record separately for evaluation only)
     s1=ev(0,w)
     print(selected_label,'log',add_log,'rank',rank,'rowz',rowz,'lam',lam,'LOO',acc,'mean',np.mean(acc),'s1',s1,flush=True)
