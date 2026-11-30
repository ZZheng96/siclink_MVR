"""Target evaluation of the joint m1+m2 dev-selected weights.

Selection rule fixed before target: maximise the minimum robust 4/4 over all
7 clean dev blocks (m1 s2-s4 + m2 s1-s4), then m1 mean, then m2 mean.
Selected: linear_m1only=0, mlp_allm1=0.25, aligned=-0.5.
"""
import json,hashlib,numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
d=Path(r'D:/WORK/siclink/test/68_repeat_split/86_transfer_head_soup');tmp=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;EPS=1e-3;J=100;SEED=20261129
WM,WN,WA=0.0,0.25,-0.5
base=np.load(d/'base_scores.npz');log=np.load(d/'config_logits.npz');lin=np.load(d/'transfer_linear_allm1_scores.npz');m1=np.load(tmp/'transfer_linear_m1only_det.npz');mlp=np.load(tmp/'transfer_mlp_allm1_clean.npz');ali=np.load(tmp/'transfer_linear_aligned_clean.npz')
r=json.loads((d/'base_variant_soup.json').read_text(encoding='utf-8'));sel=r['selected_variants']
def z(a):a=np.asarray(a,dtype=np.float64);return (a-a.mean(0,keepdims=True))/np.maximum(a.std(0,keepdims=True),1e-9)
def bmat(rr,b0,b4,bm):return z(base['csls'][0,rr])+z(base['column'][0,rr])+b0*z(log['c0'][0,rr])+b4*z(log['c4'][0,rr])+bm*z(log['mean6'][0,rr])
def robust(S,rng):
 F=np.zeros((K,K));scale=float(np.std(S)) or 1.
 for _ in range(J):
  rr,cc=linear_sum_assignment(-(S+EPS*scale*rng.standard_normal((K,K))));F[rr,cc]+=1
 rr,cc=linear_sum_assignment(-F);p=np.empty(K,dtype=np.int64);p[rr]=cc;return p
def tally(p):
 agree=np.all(p==p[:1],axis=0);v,c=np.unique(p[0],return_counts=True);u=np.isin(p[0],v[c==1]);b=agree&u
 return dict(same_code_all_four=int(agree.sum()),same_and_mutually_unique=int(b.sum()),correct_and_same_and_unique=int(((p[0]==np.arange(K))&b).sum()))
S=np.zeros((4,K,K),np.float64)
for rr in range(4):
 mats=[]
 for v in sel:
  m=np.mean([bmat(rr,v['b0'],v['b4'],v['bm'])+ww*lin['TGT'][rr] for ww in v['weight_soup']],0);mats.append(z(m))
 S[rr]=z(np.mean(mats,0)+WM*z(m1['TGT'][rr])+WN*z(mlp['TGT'][rr])+WA*z(ali['TGT'][rr]))
rng=np.random.default_rng(SEED);pred=np.stack([robust(S[i],rng) for i in range(4)]);final=tally(pred)
bp=np.stack([robust(bmat(rr,0,0,0),np.random.default_rng(SEED+1)) for rr in range(4)]);baseline=tally(bp)
vals=[]
for seed in range(50):
 rrng=np.random.default_rng(seed);p=np.stack([robust(S[i],rrng) for i in range(4)]);vals.append(tally(p)['same_and_mutually_unique'])
res={'protocol':'m1+m2 seven-fold maximin selected four-branch ensemble','target':'m1s1R4','weights':{'linear_m1only':WM,'mlp_allm1':WN,'linear_aligned':WA},'dev_selection':'maximise minimum robust 4/4 across m1 s2-s4 + m2 s1-s4, then m1 mean, then m2 mean','selected_dev':{'m1':[25,22,25],'m1_mean':24.0,'m1_min':22,'m2':[12,21,16,12],'m2_mean':15.25,'m2_min':12,'all_mean':19.0,'all_min':12},'target_result':final,'target_jitter_50x':{'mean':float(np.mean(vals)),'min':int(min(vals)),'max':int(max(vals)),'all_equal':bool(len(set(vals))==1)},'target_repeat_identity':[int((pred[r]==np.arange(K)).sum()) for r in range(4)],'baseline_csls_column':baseline,'handoff_best_before':19,'delta_vs_handoff':final['same_and_mutually_unique']-19,'target_r4_previously_inspected_exploratory':True,'production_v5_changed':False,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(d/'FROZEN_SEVENFOLD_RESULTS.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');np.savez_compressed(d/'frozen_sevenfold_predictions.npz',pred=pred,baseline_pred=bp)
print(json.dumps(res,indent=2,ensure_ascii=False))
