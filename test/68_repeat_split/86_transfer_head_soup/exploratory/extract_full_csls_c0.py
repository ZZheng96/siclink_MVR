"""Extract full-gallery CSLS scores for c0-99 vs rest max on all 8 R4 blocks."""
import sys,time,numpy as np
from pathlib import Path
ROOT=Path(r'D:/WORK/siclink');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
B.CENTERED=B.dct_encode(B.IMAGES,16);B.CENTERED-=B.CENTERED.mean(0,keepdims=True)
import sync_oracle as O
OUT=ROOT/'siclink_research_tmp';K=2748;NG=100
c0=np.zeros((8,K,NG),np.float32);restmax=np.zeros((8,K),np.float32);restarg=np.zeros((8,K),np.int16);basepred=np.zeros((8,K),np.int16);truth=np.zeros((8,K),np.int16)
idx=0;t0=time.time()
for m in ['mice1','mice2']:
 for s in range(1,5):
  sc=O.score(B.OUT,m,s,4,B.CENTERED);y=B.count_features(m,s,4,25)[1];order=np.argsort(y);S=sc['csls'][order]
  c0[idx]=S[:,:NG]
  rest=S[:,NG:];restarg[idx]=np.argmax(rest,1)+NG;restmax[idx]=rest[np.arange(K),restarg[idx]-NG]
  pred=restarg[idx].copy();cmax=np.argmax(c0[idx],1);mask=c0[idx][np.arange(K),cmax]>restmax[idx];pred[mask]=cmax[mask]
  basepred[idx]=pred;truth[idx]=np.arange(K)
  print(m,s,'hits',int((pred==np.arange(K)).sum()),round(time.time()-t0,1),flush=True)
  idx+=1
# baseline coverage
hits=0;chars=set()
for i in range(8):
 ok=basepred[i]==truth[i];hits+=int(ok.sum());chars|=set(truth[i][ok].tolist())
print('BASELINE hits',hits,'unique',len(chars))
# c0-99 subset baseline
h0=sum(int((basepred[i,:NG]==truth[i,:NG]).sum()) for i in range(8));u0=set()
for i in range(8):u0|=set(truth[i,:NG][basepred[i,:NG]==truth[i,:NG]].tolist())
print('c0-99 baseline hits',h0,'unique',len(u0))
np.savez_compressed(OUT/'full_csls_c0_rest_r4.npz',c0=c0,restmax=restmax,restarg=restarg,basepred=basepred,truth=truth)
