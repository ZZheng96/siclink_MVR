"""340 字已知候选诊断；合并条件使用公开标签对齐，仅供定位。"""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from build_shared_set import prod, embed, base


def kernel(bank, n):
    x = torch.tensor(bank[:,None],device='cuda')
    features = [embed(bank)] + [F.normalize(F.avg_pool2d(x, s).flatten(1),dim=1) for s in (2,4,8)]
    k = sum(f @ f.T for f in features)/len(features)
    k -= k[:,:n].mean(1,keepdims=True)
    k -= k[:n].mean(0,keepdims=True)
    k /= k.diag()[:n].mean()
    return k


def whitened(k, fit, query):
    n = fit.shape[1]
    x = torch.as_tensor(fit,device='cuda',dtype=torch.float32)
    q = torch.as_tensor(query,device='cuda',dtype=torch.float32)
    mu = x.mean(1,keepdim=True)
    scale = (mu+.04).sqrt()
    x = (x-mu)/scale
    q = (q-mu)/scale
    gram = k[:n,:n] + torch.eye(n,device='cuda')
    coef = torch.linalg.solve(gram,x.mean(0))
    residual = (x-k[:n,:n]@coef).flatten(0,1)
    cov = residual.T @ residual / len(residual)
    cov.diagonal().add_(.06)
    pred = k[n:,:n] @ coef
    return (q @ torch.linalg.solve(cov,pred.T)).cpu().numpy()


def score(k, fit, query):
    n = len(fit)
    x = torch.tensor(fit, device='cuda',dtype=torch.float32)
    q = torch.tensor(query, device='cuda',dtype=torch.float32)
    mu = x.mean(0)
    gram = k[:n,:n] + .25 * torch.eye(n,device='cuda')
    pred = (mu + k[n:,:n] @ torch.linalg.solve(gram,x-mu)).clamp_min(.003)
    reliability = (x.var(0)-mu/4).clamp_min(0)/(x.var(0)+.01)
    w = .5 + .5*reliability/reliability.mean()
    a = (q*w) @ pred.log().T - (q @ w)[:,None] * (pred @ w).log()
    return a.cpu().numpy()


def match(a):
    idx = np.random.default_rng(391).permutation(len(a))
    return idx[linear_sum_assignment(a[:,idx],maximize=True)[1]]


@torch.inference_mode()
def main():
    images = (prod.load_images(prod.DATA)>=128).astype(np.float32)
    split = np.random.default_rng(39).permutation(len(images))
    train, held = split[340:],split[:340]
    blocks = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    k = kernel(images[np.r_[train,held]],len(train))
    out = {'seed':39,'protocol':'Known held glyphs as candidates, 4 trials/session. Pooled alignment via public labels only. Not competition predictions.'}
    for mouse in ('mice1','mice2'):
        fits, queries, scores = [], [], []
        for b in blocks:
            if b.mouse!=mouse:
                continue
            ids,x = prod.aggregate_by_target(b.features,b.trial_targets)
            assert np.array_equal(ids,np.arange(len(images)))
            scores.append(score(k,x[train],x[held]))
            fits.append(x[train])
            queries.append(x[held])
        white = whitened(k,np.stack(fits),np.stack(queries))
        item = {}
        for key,idx in [('single',np.stack([match(a) for a in scores])),('pooled',match(np.sum(scores,axis=0))[None]),
                        ('white_single',np.stack([match(a) for a in white])),('white_pooled',match(white.sum(0))[None])]:
            pred = images[held[idx.ravel()]]
            truth = np.tile(images[held],(len(idx),1,1))
            ocf = base.score_predictions(pred,truth,device='cuda',batch_size=64)
            item[key] = dict(acc=float((idx==np.arange(340)).mean()),ocf=float(ocf.mean()))
        print(mouse,item,flush=True)
        out[mouse]=item
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
