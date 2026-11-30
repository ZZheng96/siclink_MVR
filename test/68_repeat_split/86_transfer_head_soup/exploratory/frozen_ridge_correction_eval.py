"""Frozen ridge-correction branch selected on clean m1 dev."""
import json,hashlib,numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
d=Path(r'D:/WORK/siclink/test/68_repeat_split/86_transfer_head_soup');tmp=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;EPS=1e-3;J=100;SEED=20261129;W=-0.25
base=np.load(d/'base_scores.npz');log=np.load(d/'config_logits.npz');lin=np.load(d/'transfer_linear_allm1_scores.npz');ridge=np.load(tmp/'ridge_allm1_clean.npz')
r=json.loads((d/'RESULTS.json').read_text(encoding='utf-8'));sel=r['selected_variants']
def z(a):a=np.asarray(a,dtype=np.float64);return (a-a.mean(0,keepdims=True))/np.maximum(a.std(0,keepdims=True),1e-9)
def bmat(r,b0,b4,bm):return z(base['csls'][0,r])+z(base['column'][0,r])+b0*z(log['c0'][0,r])+b4*z(log['c4'][0,r])+bm*z(log['mean6'][0,r])
def robust(S,rng):
 F=np.zeros((K,K));scale=float(np.std(S)) or 1.
 for _ in range(J):
  rr,cc=linear_sum_assignment(-(S+EPS*scale*rng.standard_normal((K,K))));F[rr,cc]+=1
 rr,cc=linear_sum_assignment(-F);p=np.empty(K,dtype=np.int64);p[rr]=cc;return p
def tally(p):
 agree=np.all(p==p[:1],axis=0);v,c=np.unique(p[0],return_counts=True);u=np.isin(p[0],v[c==1]);b=agree&u
 return dict(same_code_all_four=int(agree.sum()),same_and_mutually_unique=int(b.sum()),correct_and_same_and_unique=int(((p[0]==np.arange(K))&b).sum()))
# target linear soup
reps=[]
for r in range(4):
 mats=[]
 for v in sel:
  m=np.mean([bmat(r,v['b0'],v['b4'],v['bm'])+ww*lin['TGT'][r] for ww in v['weight_soup']],0);mats.append(z(m))
 reps.append(np.mean(mats,0))
L=np.stack(reps);R=ridge['TGT']
rng=np.random.default_rng(SEED);pred=np.stack([robust(z(L[i]+W*z(R[i])),rng) for i in range(4)]);final=tally(pred)
bp=np.stack([robust(bmat(r,0,0,0),np.random.default_rng(SEED+1)) for r in range(4)]);baseline=tally(bp)
res={'protocol':'canonical linear soup + clean all-m1 ridge correction','target':'m1s1R4','ridge_weight':W,'dev_selection':'max mean/min robust 4/4 on clean m1 s2-s4; selected w=-0.25 with dev [23,24,23] mean 23.333 min 23','target_result':final,'target_repeat_identity':[int((pred[r]==np.arange(K)).sum()) for r in range(4)],'baseline_csls_column':baseline,'handoff_best_before':19,'delta_vs_handoff':final['same_and_mutually_unique']-19,'target_r4_previously_inspected_exploratory':True,'production_v5_changed':False,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(d/'FROZEN_RIDGE_CORRECTION_RESULTS.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');np.savez_compressed(d/'frozen_ridge_correction_predictions.npz',pred=pred,baseline_pred=bp)
print(json.dumps(res,indent=2,ensure_ascii=False))
