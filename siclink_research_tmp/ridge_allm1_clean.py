"""Clean all-m1 ridge-head branch on production hidden features."""
import time
import numpy as np
from pathlib import Path
CACHE=Path(r'D:/WORK/siclink/data/derived/transfer_head_v1');OUT=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;LAM=30000.0;TARGET=0
F1=np.load(CACHE/'m1_hidden.npz')['F'];F2=np.load(CACHE/'m2_hidden.npz')['F']
def pc1(a):return (a-a.mean(0,keepdims=True))/(a.std(0,keepdims=True)+1e-9)
def dataset(h,ci,si):
 X=[];y=[]
 # all m1 R1-3
 for s in range(4):
  for r in range(3):X.append(F1[ci,si,s,r]);y.append(np.arange(K))
 # other m1 R4, never target s1 R4 and never held h R4
 for s in range(1,4):
  if s!=h:X.append(F1[ci,si,s,3]);y.append(np.arange(K))
 # all m2 repeats
 for s in range(4):
  for r in range(4):X.append(F2[ci,si,s,r]);y.append(np.arange(K))
 return np.concatenate(X),np.concatenate(y)
R4=np.zeros((4,4,K,K),np.float32);TGT=np.zeros((4,K,K),np.float32);t0=time.time()
for h in range(4):
 acc=np.zeros((4,K,K),np.float64)
 for ci in range(6):
  for si in range(3):
   X,y=dataset(h,ci,si);X=X.astype(np.float64)
   mu=X.mean(0);sd=X.std(0).clip(1e-5);Xs=(X-mu)/sd
   # dual ridge, n x n
   A=Xs@Xs.T
   alpha=np.linalg.solve(A+LAM*np.eye(len(Xs)),np.eye(K)[y])
   W=Xs.T@alpha
   for r in range(4):
    if h==TARGET or r==3:
     sc=((F1[ci,si,h,r]-mu)/sd)@W;acc[r]+=pc1(sc)
   print(f'fold{h} ci{ci} si{si} {time.time()-t0:.0f}s',flush=True)
 R4[h]=acc/18.0
 if h==TARGET:TGT[:]=R4[h]
np.savez(OUT/'ridge_allm1_clean.npz',R4=R4,TGT=TGT);print('DONE',time.time()-t0,flush=True)
