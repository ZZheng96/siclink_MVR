"""Dev-only fusion: csls + production hidden-feature ridge heads on m1 s2-s4 R4."""
import numpy as np
from scipy.optimize import linear_sum_assignment
P=r'D:/WORK/siclink/siclink_research_tmp'
z=np.load(P+'/head100_prod_feats.npz'); F=z['F']; L=z['logits']
C=np.load(P+'/fixed100_csls_all.npz')['arr']
K=100; cfg=['e53_10e7','e53_25e12','e53_50e9','v5_125e7','v5_250e7','v5_50e7']
def pc1(a): return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def pcs(a): return np.stack([pc1(x) for x in a])
def ev1(a):
 rr,cc=linear_sum_assignment(-a); return int((cc==np.arange(K)).sum()),int((a.argmax(1)==np.arange(K)).sum())
def evs(a): return [ev1(x) for x in a]
# ridge heads
H=[]
for ci in range(6):
 for si in range(3):
  X=F[ci,si,:,:3].reshape(-1,512); Y=np.tile(np.arange(K),12)
  mu=X.mean(0); sd=X.std(0).clip(1e-5); Xs=(X-mu)/sd
  alpha=np.linalg.solve(Xs@Xs.T+1000*np.eye(len(Xs)),np.eye(K)[Y]); W=Xs.T@alpha
  H.append(np.stack([((F[ci,si,s,3]-mu)/sd)@W for s in range(4)]))
H=np.stack(H)
print('individual')
for name,x in [('csls',C[:,3,0]),('column',C[:,3,1]),('headmean',H.mean(0)),('logmean',L[:,:,:,3].mean((0,1)))]:
 print(name,evs(x))
base=pcs(C[:,3,0])+pcs(C[:,3,1])
Hm=pcs(H.mean(0)); Lm=pcs(L[:,:,:,3].mean((0,1)))
for w in [0,.05,.1,.2,.3,.5,.75,1,1.5,2,3]:
 for tag,extra in [('heads',Hm),('log',Lm),('both',Hm+0.5*Lm)]:
  m=base+w*extra
  vals=evs(m)
  print(f'w={w:<4} {tag:5s} s1={vals[0]} s234={[v[0] for v in vals[1:]]} mean234={np.mean([v[0] for v in vals[1:]]):.2f}')

