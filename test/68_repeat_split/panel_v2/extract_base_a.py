"""Extract the pre-CSLS full Task3 ensemble score matrix for all 8 R4 blocks."""
import sys,time,numpy as np
from pathlib import Path
ROOT=Path(r'D:/WORK/siclink');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B, r4_coverage_fusion as F
centered=B.dct_encode(B.IMAGES,16);centered-=centered.mean(0,keepdims=True)
out=np.zeros((8,B.K,B.K),np.float32);t0=time.time();i=0
for m in B.MICE:
 for s in B.SESSIONS:
  a=F.full_scores(B.OUT,m,s,4,centered);y=F.labels(m,s,4);order=np.argsort(y)
  if not np.array_equal(y[order],np.arange(B.K)):raise RuntimeError('labels not full')
  out[i]=a[order].astype(np.float32);i+=1
  print(m,s,round(time.time()-t0,1),flush=True)
np.savez_compressed(ROOT/'siclink_research_tmp/panel_base_a_r4.npz',a=out,blocks=np.array([f'{m}:s{s}' for m in B.MICE for s in B.SESSIONS]))
print('DONE',round(time.time()-t0,1))
