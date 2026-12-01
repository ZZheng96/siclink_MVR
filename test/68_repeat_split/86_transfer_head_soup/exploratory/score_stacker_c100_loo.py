"""Learned score-vector stacker over common c100 branches, 7-block LOO."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
D=Path(r'D:/WORK/siclink/test/68_repeat_split/86_transfer_head_soup');P=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100
m1b=np.load(D/'base_scores.npz');m1l=np.load(D/'config_logits.npz');lin=np.load(D/'transfer_linear_allm1_scores.npz');m1=np.load(P/'transfer_linear_m1only_det.npz');mlpa=np.load(P/'transfer_mlp_allm1_clean.npz');ali=np.load(P/'transfer_linear_aligned_clean.npz')
m2b=np.load(D/'base_scores_m2.npz');m2l=np.load(D/'config_logits_m2.npz');z2=np.load(P/'m2_fourbranch_validation.npz');D2,M2,N2,A2=z2['D'],z2['M'],z2['N'],z2['A']
def z(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def feat(mats):
 # mats list KxK; features row vector of class-z scores per branch
 return np.concatenate([z(m) for m in mats],axis=1) # K x (B*K)
blocks=[];names=[]
for s in (1,2,3):
 mats=[m1b['csls'][s,3],m1b['column'][s,3],m1l['c0'][s,3],m1l['c4'][s,3],m1l['mean6'][s,3],lin['R4'][s,3],m1['R4'][s,3],mlpa['R4'][s,3],ali['R4'][s,3]]
 blocks.append(feat(mats));names.append(f'm1s{s+1}')
for s in range(4):
 mats=[m2b['csls'][s,3],m2b['column'][s,3],m2l['c0'][s,3],m2l['c4'][s,3],m2l['mean6'][s,3],D2[s],M2[s],N2[s],A2[s]]
 blocks.append(feat(mats));names.append(f'm2s{s+1}')
Xall=np.concatenate(blocks);Yall=np.tile(np.eye(K),(len(blocks),1))
print('X',Xall.shape,flush=True)
def acc(S):
 rr,cc=linear_sum_assignment(-S);return int((cc==np.arange(K)).sum())
for lam in [10,100,1000,10000,100000]:
 vals=[]
 for h in range(len(blocks)):
  tr=[i for i in range(len(blocks)) if i!=h];X=Xall[np.concatenate([np.arange(i*K,(i+1)*K) for i in tr])];Y=Yall[np.concatenate([np.arange(i*K,(i+1)*K) for i in tr])]
  mu=X.mean(0);sd=X.std(0).clip(1e-5);Z=(X-mu)/sd;W=np.linalg.solve(Z.T@Z+lam*np.eye(Z.shape[1]),Z.T@Y)
  te=(blocks[h]-mu)/sd;vals.append(acc(te@W))
 print('lam',lam,vals,'mean',round(np.mean(vals),2),flush=True)
