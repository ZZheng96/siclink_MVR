"""固定字形划分，对照一一匹配和候选笔画投票。"""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from seen_local import base, prod, local_kernel, responses


def vote(a, y, rows, temperature):
    s = torch.as_tensor(a, device='cuda')
    s = s - s.mean(0)
    s = (s - s.mean(1,keepdim=True))/s.std().clamp_min(1e-6)
    p = torch.softmax(s*temperature,1)
    for _ in range(35):
        p /= p.sum(0).clamp_min(1e-20)
        p /= p.sum(1,keepdim=True).clamp_min(1e-20)
    p = p[rows]
    mean = (p @ torch.as_tensor(y,device='cuda').flatten(1)).reshape(-1,64,64)
    return p.max(1).values.cpu().numpy(),mean.cpu().numpy()


def ocf(x,y):
    return float(base.score_predictions(x.astype(np.float32),y,device='cuda',batch_size=64).mean())


@torch.inference_mode()
def evaluate():
    y = (prod.load_images(prod.DATA)>=128).astype(np.float32)
    n = len(y)
    k = local_kernel(y,n)
    blocks = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    rng = np.random.default_rng(3917)
    selected = np.random.default_rng(621).permutation(n)[:128]
    report = {}
    for mouse in ('mice1','mice2'):
        trials = []
        for b in blocks:
            if b.mouse==mouse:
                rows = np.argsort(b.trial_targets,kind='stable').reshape(n,4)
                trials.append(b.features[np.take_along_axis(rows,rng.random(rows.shape).argsort(1),axis=1)])
        x = torch.as_tensor(np.stack(trials),device='cuda',dtype=torch.float32)
        for task in (2,3):
            if task==2:
                fit,q = x[:3].mean(2),x[3:].mean(2)
            else:
                fit,q = x[:,:,:3].mean(2),x[:,:,3]
            perm = rng.permutation(n)
            rows = np.argsort(perm)[selected]
            scores = responses(k,fit,q[:,perm])[task-2]
            a = scores[0]
            hard = y[linear_sum_assignment(a,maximize=True)[1][rows]]
            ref = y[selected]
            item = {'hard':ocf(hard,ref)}
            for scale in (.7,.85):
                item[str(scale)] = ocf(hard*scale,ref)
            for temp in (3,5):
                prob,m = vote(a,y,rows,temp)
                for name,img in [('mean',m),('sharp',np.clip((m-.22)*3,0,1)),('binary',m>.34)]:
                    item[f'{temp}_{name}'] = ocf(np.where(prob[:,None,None]>.45,hard,img),ref)
            print(mouse,task,item,flush=True)
            report[f'{mouse}_{task}']=item
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    evaluate()
