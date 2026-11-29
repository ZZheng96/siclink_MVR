"""Frozen all-m1-R13 transfer-head protocol; target evaluated once."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(r'D:/WORK/siclink/test/68_repeat_split/86_transfer_head_soup');TMP=Path(r'D:/WORK/siclink/siclink_research_tmp')
K=100;EPS=1e-3;J=100;SEED=20261129;B0,B4,BM=0.0,0.0,0.1
WSOUP=(0.625,0.75,0.875,1.0,1.125,1.25,1.625,1.75,1.875,2.0,2.125,2.25,2.375,2.5)
m1b=np.load(HERE/'base_scores.npz');m1l=np.load(HERE/'config_logits.npz');th=np.load(TMP/'transfer_linear_allm1_det.npz')['TGT']
def z(a):a=np.asarray(a,dtype=np.float64);return (a-a.mean(0,keepdims=True))/np.maximum(a.std(0,keepdims=True),1e-9)
def base(r):return z(m1b['csls'][0,r])+z(m1b['column'][0,r])+B0*z(m1l['c0'][0,r])+B4*z(m1l['c4'][0,r])+BM*z(m1l['mean6'][0,r])
def robust(S,rng):
 F=np.zeros((K,K));scale=float(np.std(S)) or 1.
 for _ in range(J):
  rr,cc=linear_sum_assignment(-(S+EPS*scale*rng.standard_normal((K,K))));F[rr,cc]+=1
 rr,cc=linear_sum_assignment(-F);p=np.empty(K,dtype=np.int64);p[rr]=cc;return p
def tally(p):
 agree=np.all(p==p[0:1],axis=0);v,c=np.unique(p[0],return_counts=True);u=np.isin(p[0],v[c==1]);b=agree&u
 return dict(same_code_all_four=int(agree.sum()),same_and_mutually_unique=int(b.sum()),correct_and_same_and_unique=int(((p[0]==np.arange(K))&b).sum()))
rng=np.random.default_rng(SEED);pred=np.stack([robust(np.mean([base(r)+w*th[r] for w in WSOUP],0),rng) for r in range(4)])
final=tally(pred);bp=np.stack([robust(base(r),np.random.default_rng(SEED+1)) for r in range(4)]);baseline=tally(bp)
res={'protocol':'frozen all-m1-R13 transfer-head soup','target':'m1s1R4','selected_variant':{'b0':B0,'b4':B4,'bm':BM,'weight_soup':list(WSOUP)},'dev_selection':'max mean robust accuracy on clean m1 s2-s4 R4; tie-break min then fewer nonzero betas; weights within 1.0 dev point','dev_result_selected':[22,24,27],'target_result':final,'target_repeat_identity':[int((pred[r]==np.arange(K)).sum()) for r in range(4)],'baseline_csls_column_target':baseline,'handoff_best_before':19,'delta_vs_handoff':final['same_and_mutually_unique']-19,'target_r4_previously_inspected_exploratory':True,'comparable_to_hidden_leaderboard':False,'production_v5_changed':False,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(HERE/'FROZEN_ALLM1_RESULTS.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');np.savez_compressed(HERE/'frozen_allm1_predictions.npz',pred=pred,baseline_pred=bp)
print(json.dumps(res,indent=2,ensure_ascii=False))
