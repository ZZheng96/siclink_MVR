"""Fast final-only OCF evaluation reusing frozen evaluate-final models."""
import json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(r'D:/WORK/siclink');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'test'))
from src.dataloader import load_images
from src.features import load_feature_blocks
from src.final import DATA,predict_task
import evaluate_final as E
config_path=ROOT/'test/03_task3_single_trial/87_full_competition_seed3/config_task3_seed3.json'
out=ROOT/'test/.cache/evaluate_final_task3_seed3_v1'
config=json.loads(config_path.read_text(encoding='utf-8'));images=(load_images(DATA)>=128).astype(np.float32);blocks=load_feature_blocks(DATA,'train',bin_ms=config['task3']['bin_ms'])
split,partitions,protocol=E.public_protocol('task3',blocks,len(images))
t0=time.time();prediction=predict_task(config,'task3',out/'models',images=images,blocks=blocks,split=split,device='cuda',candidate_top_n=0)
res={'name':config['name'],'config':str(config_path),'config_sha256':E.file_sha256(config_path) if hasattr(E,'file_sha256') else None,'protocol':protocol,'tasks':{'task3':{'tune':{},'heldout':{}}}}
for part,pictures in partitions.items():
 mask=np.isin(prediction['targets'],pictures)
 final=prediction['predictions'][mask];targets=images[prediction['targets'][mask]];groups=prediction['groups'][mask]
 print(part,'rows',len(final),'scoring',flush=True)
 metrics=E.official_evaluate(final,targets,groups,'cuda',128)
 res['tasks']['task3'][part]['final']=metrics
 print(part,'ocf',metrics['ocf_mean'],'sec',round(time.time()-t0,1),flush=True)
(out/'results_final_only.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps({'tune':res['tasks']['task3']['tune']['final']['ocf_mean'],'heldout':res['tasks']['task3']['heldout']['final']['ocf_mean']},indent=2))
