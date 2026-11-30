"""Cache all 21 fixed100 readouts for mice2 all sessions/repeats."""
import sys,time,numpy as np
from pathlib import Path
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_learned_fusion as R
E,B,F=R.E,R.B,R.F
P=ROOT/'siclink_research_tmp'; M='mice2'; SESS=(1,2,3,4); K=100
t0=time.time(); banks=E.build_banks(); print('banks',round(time.time()-t0,1),flush=True)
wg,norm,fits,wave=R.prepare(B.OUT,4,banks,M); print('prep',round(time.time()-t0,1),flush=True)
arr=np.zeros((4,4,len(R.NAMES),K,K),np.float32)
for s in SESS:
 for r in (1,2,3,4):
  scores=R.build_scores(B.OUT,M,s,r,banks,wg,norm,fits,wave)
  y=F.labels(M,s,r); rows=np.argsort(y)[:K]
  for k,name in enumerate(R.NAMES): arr[s-1,r-1,k]=scores[name][np.ix_(rows,np.arange(K))]
  del scores; print('done',s,r,round(time.time()-t0,1),flush=True)
np.savez(P/'fixed100_allreadouts_m2.npz',arr=arr,names=np.array(R.NAMES))
