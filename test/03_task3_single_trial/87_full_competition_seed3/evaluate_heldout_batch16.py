"""Heldout-only Task3 final OCF with batch=16 official path."""
import json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(r'D:/WORK/siclink');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'test'))
from src.dataloader import load_images
from src.features import load_feature_blocks
from src.final import DATA,predict_task
import evaluate_final as E
cfg=json.loads((ROOT/'test/03_task3_single_trial/87_full_competition_seed3/config_task3_seed3.json').read_text(encoding='utf-8'))
out=ROOT/'test/.cache/evaluate_final_task3_seed3_v1';images=(load_images(DATA)>=128).astype(np.float32);blocks=load_feature_blocks(DATA,'train',bin_ms=cfg['task3']['bin_ms']);split,parts,_=E.public_protocol('task3',blocks,len(images))
prediction=predict_task(cfg,'task3',out/'models',images=images,blocks=blocks,split=split,device='cuda',candidate_top_n=0)
pics=parts['heldout'];mask=np.isin(prediction['targets'],pics);final=prediction['predictions'][mask];targets=images[prediction['targets'][mask]];groups=prediction['groups'][mask]
t0=time.time();m=E.official_evaluate(final,targets,groups,'cuda',16);print('heldout batch16',m['ocf_mean'],'sec',time.time()-t0)
(ROOT/'test/03_task3_single_trial/87_full_competition_seed3/heldout_batch16.json').write_text(json.dumps(m,indent=2)+'\n',encoding='utf-8')
