"""局部笔画能量核、时间模式降噪和增益似然对照。"""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F
from article340 import match, prod, base
from src.retrieval import _blur


def local_kernel(images,n):
    x = torch.as_tensor(images[:,None],device='cuda')
    gram = []
    for s in (1.,2.,4.):
        b = _blur(x,s)
        dy,dx = torch.gradient(b,dim=(2,3))
        for field in (b, torch.cat([dx.abs(),dy.abs(),(dx+dy).abs()*.707,(dx-dy).abs()*.707],1)):
            f = F.avg_pool2d(field,4).flatten(1)
            f = f - f[:n].mean(0)
            g = f @ f.T
            gram.append(g/g.diag()[:n].mean())
    k = sum(gram)/len(gram)
    dist = k.diag()[:,None]+k.diag()[None,:]-2*k
    return k+.5*torch.exp(-dist*.7)


def responses(k,counts,n,query=None):
    mu = counts[:,:n].mean(1,keepdim=True)
    if query is not None:
        counts = torch.cat((counts[:,:n],query),1)
    y = (counts-mu)/(mu+.03).sqrt()
    fit = y[:,:n].mean(0)
    d = fit.shape[1]//10
    # 用不同会话的同字响应互协方差学习时间方向，避免选择单次噪声。
    z = y[:,:n].reshape(4,n,d,10).permute(2,0,1,3)
    a = z.mean(1)
    c = (a.mT@a - (z.mT@z).mean(1)/4) / (.75*n)
    eig,v = torch.linalg.eigh(c)
    gain = eig.clamp_min(0)/(eig.clamp_min(0)+.004)
    def rotate(t,m):
        return torch.einsum('gdt,dtu->gdu',t.reshape(-1,d,10),m).flatten(1)
    rotated = rotate(fit,v)
    risk = torch.full_like(rotated[0],float('inf'))
    loo = torch.zeros_like(fit)
    pred = torch.zeros((len(k)-n,fit.shape[1]),device='cuda')
    for lam in (.1,.5,2.,8.,32.,128.):
        inv = torch.linalg.inv(k[:n,:n]+lam*torch.eye(n,device='cuda'))
        coef = inv@rotated
        residual = coef/inv.diag()[:,None]
        loss = residual.square().mean(0)
        best = loss<risk
        pred = torch.where(best,k[n:,:n]@coef,pred)
        loo = torch.where(best,rotated-residual,loo)
        risk = torch.minimum(loss,risk)
    pred,loo = [rotate(t,gain[:,:,None]*v.mT) for t in (pred,loo)]
    r = (y[:,:n]-loo).flatten(0,1)
    cov = r.T@r/len(r)
    cov.diagonal().add_(.08)
    white = y[:,n:] @ torch.linalg.solve(cov,pred.T)
    ratio = (pred*(mu+.03).sqrt()/(mu+.03)).clip(-.8,2)
    rate = mu * (1+ratio)
    q = counts[:,n:]
    profile = q @ torch.log1p(ratio).mT - q.sum(2,keepdim=True)*(rate.sum(2)/mu.sum(2)).log()[:,None]
    return white.cpu().numpy(),profile.cpu().numpy()


@torch.inference_mode()
def main():
    images = (prod.load_images(prod.DATA)>=128).astype(np.float32)
    blocks = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    report = {'protocol':'known 340 candidates; pooled uses label alignment, diagnostic only'}
    for seed in (39,3901,3902):
        order = np.random.default_rng(seed).permutation(len(images))
        held = order[:340]
        order = np.r_[order[340:],held]
        n = len(order)-340
        k = local_kernel(images[order],n)
        for mouse in ('mice1','mice2'):
            data = np.stack([prod.aggregate_by_target(b.features,b.trial_targets)[1][order] for b in blocks if b.mouse==mouse])
            white,profile = responses(k,torch.as_tensor(data,device='cuda',dtype=torch.float32),n)
            item = {}
            for name,s in [('white',white),('gain',profile),('both',white+4*profile)]:
                single = np.stack([match(a) for a in s])
                pooled = match(s.sum(0))
                result = dict(single=float((single==np.arange(340)).mean()), pooled=float((pooled==np.arange(340)).mean()))
                if name=='both':
                    result['single_ocf'] = float(base.score_predictions(images[held[single.ravel()]],np.tile(images[held],(4,1,1)),device='cuda',batch_size=64).mean())
                item[name] = result
            print(seed,mouse,item,flush=True)
            report[f'{seed}_{mouse}'] = item
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
