"""模拟正式分组输入：每字16次，缺失40个候选，跨会话聚合仅为代理。"""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from render_holdout import chars,render,prod,local_kernel,responses,base
from seen_local import responses as seen


def unseen(images,blocks):
    t,labels = chars()
    # 仅向模型提供300个留出字符和40个干扰项，缺失字不提供身份。
    # 按公开差集的笔画顺序分布构建近似留出集，最后40字取高笔画组。
    ranks = np.array([t.index(c) for c in labels])
    missing = np.array([i for i,c in enumerate(t[:3048]) if c not in labels])
    rng = np.random.default_rng(3918)
    parts = []
    for start in range(0,3048,250):
        group = np.flatnonzero((ranks>=start)&(ranks<start+250))
        number = np.sum((missing>=start)&(missing<start+250))
        parts.append(rng.choice(group,number,replace=False))
    first = np.concatenate(parts)
    last = rng.choice(np.setdiff1d(np.flatnonzero(ranks>=2600),first),40,replace=False)
    p = np.r_[first,last,np.setdiff1d(np.arange(len(images)),np.r_[first,last])]
    held = p[:340]
    train = p[340:]
    n = len(train)
    text = ''.join(labels[i] for i in np.r_[train,held[:300]])+t[3100:3140]
    bank = render(text,images[train],n)
    k = local_kernel(np.concatenate((images[train]/np.float32(255),bank)),n)
    result = []
    for mouse in ('mice1','mice2'):
        x = np.stack([prod.aggregate_by_target(b.features,b.trial_targets)[1] for b in blocks if b.mouse==mouse]).astype(np.float32)
        rows = np.random.default_rng(72).permutation(340)
        grouped = x[:,held[rows]].mean(0)
        q = np.stack([grouped+x[s,train].mean(0)-x[:,train].mean((0,1)) for s in range(4)])
        scores,_ = responses(k,torch.tensor(x[:,train],device='cuda'),n,torch.tensor(q,device='cuda'))
        a = scores.mean(0)
        a -= a.mean(0)
        # 未知40行分配到虚拟列，按神经评分检索最接近的候选输出。
        a /= a.std(0).clip(.01)
        cost = np.concatenate([a[:,:300],np.zeros((340,40))],axis=1)
        idx = linear_sum_assignment(cost,maximize=True)[1]
        idx = np.where(idx<300,idx,a.argmax(1))
        ocf = base.score_predictions((bank[idx]>=.5).astype(np.float32),(images[held[rows]]>=128).astype(np.float32),device='cuda',batch_size=64)
        result.append(float(ocf.mean()))
        print('task1',mouse,result[-1],flush=True)
    return result


@torch.inference_mode()
def known(images,blocks):
    y = (images>=128).astype(np.float32)
    n = len(y)
    k = local_kernel(y,n)
    rng = np.random.default_rng(3917)
    subset = np.arange(n)
    result = {'task2':[],'task3':[]}
    for mouse in ('mice1','mice2'):
        trials = []
        for b in blocks:
            if b.mouse==mouse:
                rows = np.argsort(b.trial_targets,kind='stable').reshape(n,4)
                trials.append(b.features[np.take_along_axis(rows,rng.random(rows.shape).argsort(1),axis=1)])
        x = torch.as_tensor(np.stack(trials),device='cuda',dtype=torch.float32)
        for task in result:
            if task=='task2':
                fit,query = x[:3].mean(2),x[3:].mean(2)
            else:
                fit,query = x[:,:,:3].mean(2),x[:,:,3]
            rows = rng.permutation(n)
            white,both = seen(k,fit,query[:,rows])
            scores = white if task=='task2' else both
            idx = np.stack([linear_sum_assignment(a,maximize=True)[1] for a in scores])[:,np.argsort(rows)]
            ocf = base.score_predictions(y[idx[:,subset].ravel()],np.tile(y[subset],(len(idx),1,1)),device='cuda',batch_size=64)
            result[task].append(float(ocf.mean()))
            print(task,mouse,result[task][-1],flush=True)
    return result


if __name__=='__main__':
    images = prod.load_images(prod.DATA)
    blocks = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    report = {'task1':unseen(images,blocks),**known(images,blocks)}
    report['mean'] = float(np.mean(list(report.values())))
    report['protocol'] = 'Proxy only: T1 seed3918 matched rank histogram, 300/340 known identities, 16 trials grouped by train labels across sessions instead of 20 within session; T2 held session4; T3 one held repeat per session seed3917. T2/3 OCF on all 2748 glyphs.'
    print(report,flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
