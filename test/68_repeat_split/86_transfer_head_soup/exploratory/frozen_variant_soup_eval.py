"""Frozen variant soup over clean-m1-dev bands, all-m1-R13 heads; target once."""
import json,hashlib,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=Path(r'D:/WORK/siclink/test/68_repeat_split/86_transfer_head_soup');TMP=Path(r'D:/WORK/siclink/siclink_research_tmp');K=100;EPS=1e-3;J=100;SEED=20261129;BAND=1.0;WB=1.0
A=np.load(HERE/'base_scores.npz');L=np.load(HERE/'config_logits.npz');Hdev=np.load(TMP/'transfer_linear_allm1_det.npz')['R4'][:,3];Htgt=np.load(TMP/'transfer_linear_allm1_det.npz')['TGT']
def z(a):a=np.asarray(a,dtype=np.float64);return (a-a.mean(0,keepdims=True))/np.maximum(a.std(0,keepdims=True),1e-9)
def base(s,r,b0,b4,bm):return z(A['csls'][s,r])+z(A['column'][s,r])+b0*z(L['c0'][s,r])+b4*z(L['c4'][s,r])+bm*z(L['mean6'][s,r])
def robust(S,rng,JJ):
 F=np.zeros((K,K));scale=float(np.std(S)) or 1.
 for _ in range(JJ):
  rr,cc=linear_sum_assignment(-(S+EPS*scale*rng.standard_normal((K,K))));F[rr,cc]+=1
 rr,cc=linear_sum_assignment(-F);p=np.empty(K,dtype=np.int64);p[rr]=cc;return p
def acc(S,rng):return int((robust(S,rng,20)==np.arange(K)).sum())
var=[]
for b0 in (0,.1,.2,.3,.4):
 for b4 in (0,.1,.2,.3):
  for bm in (0,.1,.2):
   rng=np.random.default_rng(SEED);cs=[]
   for w in np.arange(0,2.5001,.125):
    ac=[acc(base(s,3,b0,b4,bm)+w*Hdev[s],rng) for s in (1,2,3)];cs.append((w,np.mean(ac),min(ac)))
   best=max(cs,key=lambda x:(x[1],x[2]));soup=[x[0] for x in cs if x[1]>=best[1]-WB]
   var.append(dict(b0=b0,b4=b4,bm=bm,best=best,soup=soup))
M=max(v['best'][1] for v in var);Mmin=max(v['best'][2] for v in var);sel=[v for v in var if v['best'][1]>=M-BAND and v['best'][2]>=Mmin-BAND]
print('selected',len(sel),[(v['b0'],v['b4'],v['bm'],v['best'][1],v['best'][2],v['soup']) for v in sel])
# target scores per variant, class-z, average
mats=[]
for v in sel:
 reps=[]
 for r in range(4):
  m=np.mean([base(0,r,v['b0'],v['b4'],v['bm'])+w*Htgt[r] for w in v['soup']],0);reps.append(z(m))
 mats.append(np.stack(reps))
S=np.mean(mats,0);rng=np.random.default_rng(SEED);pred=np.stack([robust(S[r],rng,J) for r in range(4)])
agree=np.all(pred==pred[:1],0);vals,cnt=np.unique(pred[0],return_counts=True);u=np.isin(pred[0],vals[cnt==1]);b=agree&u
final=dict(same_code_all_four=int(agree.sum()),same_and_mutually_unique=int(b.sum()),correct_and_same_and_unique=int(((pred[0]==np.arange(K))&b).sum()))
res={'protocol':'frozen dev-band variant soup; clean m1 s2-s4 selection','target':'m1s1R4','band':BAND,'n_variants':len(sel),'selected_variants':[(v['b0'],v['b4'],v['bm'],v['best'][1],v['best'][2],list(v['soup'])) for v in sel],'target_result':final,'target_repeat_identity':[int((pred[r]==np.arange(K)).sum()) for r in range(4)],'handoff_best_before':19,'delta_vs_handoff':final['same_and_mutually_unique']-19,'target_r4_previously_inspected_exploratory':True,'production_v5_changed':False,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(HERE/'FROZEN_VARIANT_SOUP_RESULTS.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');np.savez_compressed(HERE/'frozen_variant_soup_predictions.npz',pred=pred)
print(json.dumps(res,indent=2,ensure_ascii=False))
