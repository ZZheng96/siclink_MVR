import sys,time,numpy as np
from pathlib import Path
ROOT=Path(r'D:/WORK/siclink'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
B.CENTERED=B.dct_encode(B.IMAGES,16); B.CENTERED-=B.CENTERED.mean(0,keepdims=True)
import sync_oracle as O
K=100; arr=np.zeros((4,4,2,K,K),np.float32) # session, repeat, readout
t0=time.time()
for s in (1,2,3,4):
 for r in (1,2,3,4):
  sc=O.score(B.OUT,'mice1',s,r,B.CENTERED)
  y=B.count_features('mice1',s,r,25)[1]; rows=np.argsort(y)[:K]
  for j,k in enumerate(['csls','column']): arr[s-1,r-1,j]=sc[k][np.ix_(rows,np.arange(K))]
  print('done',s,r,round(time.time()-t0,1),flush=True); del sc
np.savez(r'D:/WORK/siclink/siclink_research_tmp/fixed100_csls_all.npz',arr=arr)
