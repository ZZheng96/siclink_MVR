"""Full-gallery coverage with c0-99 candidate correction; exploratory grid."""
import numpy as np
from pathlib import Path
TMP=Path(r'D:/WORK/siclink/siclink_research_tmp');d=Path(r'D:/WORK/siclink/test/68_repeat_split/86_transfer_head_soup');K=2748;NG=100
f=np.load(TMP/'full_csls_c0_rest_r4.npz');C=f['c0'];R=f['restmax'];Arest=f['restarg'];basepred=f['basepred'];truth=f['truth']
z2=np.load(TMP/'m2_fourbranch_validation.npz');D2,M2,N2,A2=z2['D'],z2['M'],z2['N'],z2['A']
D1=np.load(d/'transfer_linear_allm1_scores.npz');M1=np.load(TMP/'transfer_linear_m1only_det.npz');N1=np.load(TMP/'transfer_mlp_allm1_clean.npz');A1=np.load(TMP/'transfer_linear_aligned_clean.npz')
Br={'D':[],'M':[],'N':[],'A':[]}
for key,src in [('D',D1['TGT']),('M',M1['TGT']),('N',N1['TGT']),('A',A1['TGT'])]:Br[key].append(src[3])
for s in (1,2,3):
 for key,src in [('D',D1['R4']),('M',M1['R4']),('N',N1['R4']),('A',A1['R4'])]:Br[key].append(src[s,3])
for s in range(4):
 for key,src in [('D',D2),('M',M2),('N',N2),('A',A2)]:Br[key].append(src[s])
def z(a):a=np.asarray(a,dtype=np.float64);return (a-a.mean(0,keepdims=True))/np.maximum(a.std(0,keepdims=True),1e-9)
nonc0=set()
for i in range(8):
 ok=basepred[i]==truth[i];nonc0|={int(x) for x in truth[i][ok] if int(x)>=100}
print('nonc0 unique',len(nonc0),'base c0 hits',sum(int((basepred[i,:100]==truth[i,:100]).sum()) for i in range(8)))
def coverage(Blist,alpha,beta):
 hits=0;chars=set(nonc0)
 for i in range(8):
  Ci=C[i].astype(np.float64);cs=float(np.std(Ci));B=z(Blist[i])
  F=Ci.copy();F[:100]+=alpha*cs*B+beta*cs
  cm=F.argmax(1);pred=Arest[i].copy();mask=F[np.arange(K),cm]>R[i];pred[mask]=cm[mask]
  ok=pred==truth[i];hits+=int(ok.sum());chars|={int(x) for x in truth[i][ok]}
 return hits,len(chars),len(chars & set(range(100)))
combos={
 'D':Br['D'],'M':Br['M'],'N':Br['N'],'A':Br['A'],
 'M+N':[z(Br['M'][i])+z(Br['N'][i]) for i in range(8)],
 'D+M+N':[z(Br['D'][i])+z(Br['M'][i])+z(Br['N'][i]) for i in range(8)],
 'D+M+N+A':[z(Br['D'][i])+z(Br['M'][i])+z(Br['N'][i])+z(Br['A'][i]) for i in range(8)],
}
best=[]
for name,B in combos.items():
 for alpha in np.arange(0,3.01,.25):
  for beta in np.arange(-1,2.01,.1):
   h,u,u0=coverage(B,alpha,beta);best.append((u,h,u0,name,float(alpha),float(beta)))
for x in sorted(best,key=lambda x:(x[0],x[1]),reverse=True)[:40]:print(x)
