"""Build frozen c100 panel suite v1 from full R4 baseline scores.

Target c0-c99 is reserved and never used for panel construction.
Classes 100-2499: 24 balanced panels (12 dev, 12 confirm).
Classes 2500-2747: reserve.
"""
import hashlib,json,sys,time
import numpy as np
from pathlib import Path
from scipy.special import ndtri
from scipy.stats import rankdata
ROOT=Path(r'D:/WORK/siclink');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'test/68_repeat_split'))
import r4_benchmark as B
TMP=ROOT/'siclink_research_tmp';OUT=ROOT/'test/68_repeat_split/panel_v2';K=B.K;KNN=100
z=B.row_zscore
def blend(scores):
 g=np.empty_like(scores)
 for j in range(0,scores.shape[1],128):
  cols=slice(j,j+128);r=rankdata(scores[:,cols],axis=0,method='average');g[:,cols]=ndtri((r-.5)/len(scores))
 return .5*z(scores)+.5*z(g)
def csls(a):
 row=np.partition(a,-KNN,axis=1)[:,-KNN:].mean(1,keepdims=True)
 col=np.partition(a,-KNN,axis=0)[-KNN:,:].mean(0,keepdims=True)
 return 2*a-row-col
def full_score(a):
 c=csls(a);return z(c)+z(blend(c))
a=np.load(TMP/'panel_base_a_r4.npz')['a']
# blocks 0..7; use blocks 1..7 (exclude target m1s1 R4 at block0)
ranks=[]
t0=time.time()
for bi in range(1,8):
 s=full_score(a[bi].astype(np.float64));true=np.arange(K)
 # rank of true candidate: 1 + # candidates strictly higher
 r=(s>s[true,true][:,None]).sum(1)+1
 ranks.append(r.astype(np.float32));print('block',bi,'sec',round(time.time()-t0,1),flush=True)
mean_rank=np.mean(np.stack(ranks),0)
target=list(range(0,100));eligible=np.arange(100,2500);reserve=list(range(2500,K))
order=eligible[np.argsort(mean_rank[eligible],kind='stable')]
rng=np.random.default_rng(20261201);panels=[[] for _ in range(24)]
for start in range(0,len(order),24):
 chunk=order[start:start+24].copy();rng.shuffle(chunk)
 for j,c in enumerate(chunk):panels[j].append(int(c))
panels=[sorted(p) for p in panels]
assert all(len(p)==100 for p in panels);assert len(set(sum(panels,[])))==2400
assert not (set(sum(panels,[])) & set(target)) and not (set(sum(panels,[])) & set(reserve))
payload={
 'version':'panels_v1',
 'created_utc':'2026-12-01',
 'protocol':'target c0-c99 reserved; 24 balanced c100 panels from c100-c2499; c2500-c2747 reserve',
 'target_classes':target,
 'dev_panels':panels[:12],
 'confirm_panels':panels[12:],
 'reserve_classes':reserve,
 'scale_groups':{
  'dev_k300':[[0,1,2],[3,4,5],[6,7,8],[9,10,11]],
  'confirm_k300':[[12,13,14],[15,16,17],[18,19,20],[21,22,23]],
  'dev_k1200':[list(range(12))],
  'confirm_k1200':[list(range(12,24))]
 },
 'balance':{
  'stratified_by':'mean full-gallery rank of true class over clean blocks m1s2-4 + m2s1-4',
  'rank_block_indices':list(range(1,8)),
  'stratification_rng_seed':20261201,
  'panels_per_difficulty_stratum':24
 },
 'selection_rules':{
  'target_never_used_for_panel_construction_or_selection':True,
  'dev_used_for_exploration':True,
  'confirm_only_after_dev_gate':True,
  'target_only_after_confirm_gate':True,
  'k_values':[100,300,1200],
  'primary_metric':'same_and_mutually_unique / K on R4; R1-R3 identity as in fixed-c100 protocol'
 }
}
canon=json.dumps(payload,sort_keys=True,separators=(',',':'))
payload['sha256']=hashlib.sha256(canon.encode('utf-8')).hexdigest()
(OUT/'panels_v1.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
(OUT/'panels_v1.sha256').write_text(payload['sha256']+'\n',encoding='ascii')
print('panels',payload['sha256'])
