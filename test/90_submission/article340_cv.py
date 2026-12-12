"""训练字逐字留一校准，比较固定时间窗和自适应响应读出。"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from article340 import prod, match, base


def kernels(images, n):
    x = torch.as_tensor(images[:,None],device='cuda')
    features = []
    for s in (2,4,8):
        f = F.avg_pool2d(x,s).flatten(1)
        f = f - f[:n].mean(0)
        features.append(f / f[:n].square().sum(1).mean().sqrt())
    f = torch.cat(features,1)
    k = f @ f.T / len(features)
    dist = k.diag()[:,None] + k.diag()[None,:] - 2*k
    return k, k + .5*torch.exp(-dist*.7)


def decode(k, counts, n):
    x = counts[:,:n]
    mu = x.mean(1,keepdim=True)
    y = (counts-mu)/(mu+.03).sqrt()
    fit = y[:,:n].mean(0)
    # 用解析留一误差选择每个特征的收缩强度。
    risk = torch.full_like(mu[0,0],float('inf'))
    pred = torch.zeros_like(y[0,n:])
    loo = torch.zeros_like(fit)
    for lam in (.2,1.,5.,25.,125.):
        inv = torch.linalg.inv(k[:n,:n] + lam*torch.eye(n,device='cuda'))
        coef = inv @ fit
        residual = coef/inv.diag()[:,None]
        loss = residual.square().mean(0)
        best = loss < risk
        pred = torch.where(best,k[n:,:n]@coef,pred)
        loo = torch.where(best,fit-residual,loo)
        risk = torch.minimum(loss,risk)
    # 共享同一个神经元内的时间窗信息，去掉预测能力极弱的响应模式。
    d = counts.shape[-1]//10
    a,b = [t.reshape(n,d,10).transpose(0,1) for t in (loo,fit)]
    c = a.mT @ b / n
    eig,v = torch.linalg.eigh((c+c.mT)/2)
    gain = eig.clamp_min(0)/(eig.clamp_min(0)+.002)
    smooth = (v*gain[:,None]) @ v.mT
    projected = torch.einsum('gdt,dtu->gdu',pred.reshape(-1,d,10),smooth).flatten(1)
    r = (y[:,:n] - loo).flatten(0,1)
    cov = r.T@r/len(r)
    cov.diagonal().add_(.04)
    q = y[:,n:]
    return [(q @ torch.linalg.solve(cov,p.T)).cpu().numpy() for p in (pred,projected)]


@torch.inference_mode()
def main():
    images = (prod.load_images(prod.DATA)>=128).astype(np.float32)
    blocks = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    report = {'protocol':'340 known candidate glyphs, separate and label-aligned pooled diagnosis only'}
    for seed in (39,3901):
        order = np.random.default_rng(seed).permutation(len(images))
        held = order[:340]
        order = np.r_[order[340:],held]
        n = len(order)-340
        ks = kernels(images[order],n)
        for mouse in ('mice1','mice2'):
            data = np.stack([prod.aggregate_by_target(b.features,b.trial_targets)[1][order] for b in blocks if b.mouse==mouse])
            counts = torch.as_tensor(data,device='cuda',dtype=torch.float32)
            item = {}
            for name,k in zip(('linear','rbf'),ks):
                for suffix,s in zip(('raw','temporal'),decode(k,counts,n)):
                    single = np.stack([match(a) for a in s])
                    pooled = match(s.sum(0))
                    result = dict(single=float((single==np.arange(340)).mean()), pooled=float((pooled==np.arange(340)).mean()))
                    if name=='rbf' and suffix=='temporal':
                        result['single_ocf'] = float(base.score_predictions(images[held[single.ravel()]],np.tile(images[held],(4,1,1)),device='cuda',batch_size=64).mean())
                    item[name+'_'+suffix] = result
            print(seed,mouse,item,flush=True)
            report[f'{seed}_{mouse}'] = item
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
