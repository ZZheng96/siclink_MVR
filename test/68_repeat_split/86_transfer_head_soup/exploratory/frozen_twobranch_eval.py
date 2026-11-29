"""Frozen two-branch transfer-head ensemble selected on clean m1 s2-s4 R4."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(r'D:/WORK/siclink/test/68_repeat_split/86_transfer_head_soup');TMP=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;EPS=1e-3;J=100;SEED=20261129
B0,B4,BM=0.0,0.0,0.1;W1,W2=0.5,0.5
m1b=np.load(HERE/'base_scores.npz');m1l=np.load(HERE/'config_logits.npz')
th1=np.load(HERE/'transfer_linear_scores.npz')['TGT_12'];th2=np.load(TMP/'transfer_linear_allm1_det.npz')['TGT']
def z(a):a=np.asarray(a,dtype=np.float64);return (a-a.mean(0,keepdims=True))/np.maximum(a.std(0,keepdims=True),1e-9)
def base(r):return z(m1b['csls'][0,r])+z(m1b['column'][0,r])+BM*z(m1l['mean6'][0,r])
def robust(S,rng):
 F=np.zeros((K,K));scale=float(np.std(S)) or 1.
 for _ in range(J):
  rr,cc=linear_sum_assignment(-(S+EPS*scale*rng.standard_normal((K,K))));F[rr,cc]+=1
 rr,cc=linear_sum_assignment(-F);p=np.empty(K,dtype=np.int64);p[rr]=cc;return p
def tally(p):
 agree=np.all(p==p[0:1],axis=0);v,c=np.unique(p[0],return_counts=True);u=np.isin(p[0],v[c==1]);b=agree&u
 return dict(same_code_all_four=int(agree.sum()),same_and_mutually_unique=int(b.sum()),correct_and_same_and_unique=int(((p[0]==np.arange(K))&b).sum()))
rng=np.random.default_rng(SEED);pred=np.stack([robust(base(r)+W1*th1[r]+W2*th2[r],rng) for r in range(4)])
final=tally(pred);bp=np.stack([robust(base(r),np.random.default_rng(SEED+1)) for r in range(4)]);baseline=tally(bp)
res={'protocol':'frozen two-branch transfer-head ensemble','target':'m1s1R4','selected':{'b0':B0,'b4':B4,'bm':BM,'w_branch1':W1,'w_branch2':W2},'dev_selection':'max mean/min robust accuracy on clean m1 s2-s4 R4; tie-break fewer nonzero coefficients then smaller total weight; selected dev acc [27,24,25] mean 25.333 min 24','target_result':final,'target_repeat_identity':[int((pred[r]==np.arange(K)).sum()) for r in range(4)],'baseline_csls_column_target':baseline,'handoff_best_before':19,'delta_vs_handoff':final['same_and_mutually_unique']-19,'target_r4_previously_inspected_exploratory':True,'comparable_to_hidden_leaderboard':False,'production_v5_changed':False,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(HERE/'FROZEN_TWOBRANCH_RESULTS.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');np.savez_compressed(HERE/'frozen_twobranch_predictions.npz',pred=pred,baseline_pred=bp)
print(json.dumps(res,indent=2,ensure_ascii=False))
