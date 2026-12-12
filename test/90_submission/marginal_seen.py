"""用整批候选概率而非总分最大的一一分配预测每个字。"""
import json
from pathlib import Path
import numpy as np
import torch
from seen_improve import responses as improved
from seen_local import base, prod, local_kernel


def contour_kernel(images):
    import torch.nn.functional as F
    x = torch.as_tensor(images,device='cuda')[:,None]
    u = torch.arange(-4,5,device='cuda',dtype=x.dtype)
    h,w = torch.meshgrid(u,u,indexing='ij')
    g = torch.exp(-(h*h+w*w)/2)
    filters = torch.stack([(d*d-1)*g for d in (h,w,(h+w)/2**.5,(h-w)/2**.5)])
    fields = F.conv2d(x,filters[:,None],padding=4)
    # 分开正负响应，局部池化允许相邻笔画有轻微错位。
    v = F.avg_pool2d(torch.cat((fields.relu(),(-fields).relu()),1),4).flatten(1)
    v = F.normalize(v)
    similarity = (v@v.T).square()
    return similarity/(2-similarity)


def posterior(a,temperature):
    s = torch.as_tensor(a,device='cuda')
    s = s-s.mean(0)
    s -= s.mean(1,keepdim=True)
    p = torch.softmax(s*(temperature/s.std()),1)
    for _ in range(48):
        p /= p.sum(0).clamp_min(1e-20)
        p /= p.sum(1,keepdim=True).clamp_min(1e-20)
    return p


def marginal(a,temperature,kernel=None):
    p = posterior(a,temperature)
    if kernel is not None:
        p = p @ kernel
    return p.argmax(1).cpu().numpy()


@torch.inference_mode(False)
def gray_mbr(p, images, idx):
    import torch.nn.functional as F
    # 以局部方向能量近似 OCF，不包含官方的弹性配准。
    u = torch.arange(-4,5,device='cuda',dtype=torch.float32)
    h,w = torch.meshgrid(u,u,indexing='ij')
    g = torch.exp(-(h*h+w*w)/2)
    filters = torch.stack([(d*d-1)*g for d in (h,w,(h+w)/2**.5,(h-w)/2**.5)])[:,None]
    def fields(x):
        return F.conv2d(x[:,None], filters, padding=4).reshape(len(x),4,16,4,16,4).permute(0,2,4,1,3,5).reshape(len(x),256,64)
    bank = torch.as_tensor(images,device='cuda')
    out = bank[idx].clone()
    uncertain = torch.where(p.max(1).values < .55)[0]
    for rows in uncertain.split(32):
        if not len(rows):
            continue
        weights, ids = p[rows].topk(12)
        weights = weights/weights.sum(1,keepdim=True)
        target = fields(bank[ids.flatten()]).reshape(len(rows),12,256,64)
        b = target.square().sum(-1)
        x = out[rows].clone().requires_grad_()
        opt = torch.optim.Adam([x],lr=.035)
        for _ in range(12):
            f = fields(x)[:,None]
            a = f.square().sum(-1)
            cross = (target*f).sum(-1).relu()
            overlap = cross.square()/torch.maximum(a,b).clamp_min(1e-5)
            utility = overlap.sum(-1)/(a+b-overlap).sum(-1).clamp_min(1e-5)
            opt.zero_grad()
            (-(utility*weights).sum()).backward()
            opt.step()
            with torch.no_grad():
                x.clamp_(0,1)
        out[rows] = x.detach()
    return (out*255).round().cpu().numpy()/255


@torch.inference_mode()
def evaluate(confirm=False, gray=False):
    y = (prod.load_images(prod.DATA)>=128).astype(np.float32)
    n = len(y)
    k = local_kernel(y,n)
    blocks = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    rng = np.random.default_rng(3917)
    contour = contour_kernel(y)
    centered = contour-contour.mean(0)
    order = np.random.default_rng(621).permutation(n)
    selected = order[1152:] if confirm else order[640:1152]
    methods = [('combined',4,None),('centered',4,centered)]
    if not confirm:
        methods.extend([('contour',4,contour),('diffuse',2.5,contour),('sharper',6,None)])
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
            if confirm and task==2:
                continue
            scores = improved(k,fit,q[:,perm])
            item = {}
            paired = []
            if gray:
                sel = order[:128] if not confirm else order[128:640]
                cols = np.argsort(perm)[sel]
                targets = np.tile(y[sel],(len(scores),1,1))
                hard,soft = [],[]
                for a in scores:
                    p = posterior(a,4)[cols]
                    idx = (p@centered if task==3 else p).argmax(1).cpu().numpy()
                    hard.extend(y[idx])
                    soft.extend(gray_mbr(p,y,idx))
                for name,pics in [('binary',hard),('gray',soft)]:
                    ocf = base.score_predictions(np.stack(pics),targets,device='cuda',batch_size=64)
                    paired.append(np.asarray(ocf).reshape(len(scores),-1).mean(0))
                    item[name]=float(ocf.mean())
                delta = paired[1]-paired[0]
                item.update(n=len(targets),se=float(delta.std(ddof=1)/len(sel)**.5))
            for name,temp,kernel in ([] if gray else methods):
                idx = np.stack([marginal(a,temp,kernel) for a in scores])[:,np.argsort(perm)]
                ocf = base.score_predictions(y[idx[:,selected].ravel()],np.tile(y[selected],(len(idx),1,1)),device='cuda',batch_size=64)
                paired.append(np.asarray(ocf).reshape(len(idx),-1).mean(0))
                diff = paired[-1]-paired[0]
                item[name]=[float((idx==np.arange(n)).mean()),float(ocf.mean()),float(diff.std(ddof=1)/len(diff)**.5)]
            print(mouse,task,item,flush=True)
            report[f'{mouse}_{task}']=item
    filename = 'contour_confirm.json' if confirm else 'contour_seen.json'
    if gray:
        filename = 'gray_confirm.json' if confirm else 'gray_seen.json'
    Path(__file__).with_name(filename).write_text(json.dumps(report,indent=2),encoding='utf8')


def build(gray=False):
    from build_local39 import generate, package, tensor
    result = generate(task1_only=True)
    assert len(result)==2720
    images = (prod.load_images(prod.DATA)>=128).astype(np.float32)
    contour = contour_kernel(images)
    centered = contour-contour.mean(0)
    k = local_kernel(images,len(images))
    train = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    for task in (2,3):
        test = prod.load_feature_blocks(prod.DATA,'test',task=f'task{task}',bin_ms=25)
        for mouse in ('mice1','mice2'):
            group = [b for b in test if b.mouse==mouse]
            fit = tensor([prod.aggregate_by_target(b.features,b.trial_targets)[1] for b in train if b.mouse==mouse])
            scores = improved(k,fit,tensor([b.aggregate() for b in group]))
            for b,a in zip(group,scores):
                p = posterior(a,4)
                idx = (p@centered if task==3 else p).argmax(1).cpu().numpy()
                pics = gray_mbr(p,images,idx) if gray else images[idx]
                result.update(zip(b.sample_ids,(pics*255).round().astype(np.uint8)))
    package(result,'gray_mbr' if gray else 'contour_seen',allow_gray=gray)


if __name__=='__main__':
    import sys
    if '--build' in sys.argv:
        build('--gray' in sys.argv)
    else:
        evaluate('--confirm' in sys.argv, '--gray' in sys.argv)
