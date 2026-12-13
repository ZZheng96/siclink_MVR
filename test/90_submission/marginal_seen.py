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


@torch.inference_mode(False)
def aligned_mbr(p, images, idx):
    from src.ocf.ocf_cuda import rigid_candidates, smooth_reference, directional_fields, blur, kernel_spectrum
    # Cached filters from inference-only OCF cannot participate in backward.
    kernel_spectrum.cache_clear()
    import torch.nn.functional as F
    bank = torch.as_tensor(images, device=p.device)
    out = bank[idx].clone()
    for rows in torch.where(p.amax(1) < .25)[0].split(24):
        if not len(rows):
            continue
        weights, ids = p[rows].topk(8)
        weights /= weights.sum(1, keepdim=True)
        x = out[rows].clone()
        _, fixed, rigid, _, _ = rigid_candidates(x.repeat_interleave(8, 0), bank[ids.flatten()])
        fitted = smooth_reference(fixed, rigid)
        # Freeze registration; use zero-shift agreement as a differentiable proxy.
        def energy(t):
            return blur(t.square().sum(1), 2).clamp_min(0)
        targets = [directional_fields(fitted, s) for s in (1, 2, 4)]
        powers = [energy(t) for t in targets]
        x.requires_grad_()
        opt = torch.optim.Adam([x], lr=.025)
        for _ in range(6):
            shared = total = 0
            for s, t, b in zip((1, 2, 4), targets, powers):
                f = directional_fields(F.pad(x, (8,)*4), s).repeat_interleave(8, 0)
                a = energy(f)
                cross = blur((t*f).sum(1), 2).relu()
                overlap = cross.square() / torch.maximum(a, b).clamp_min(1e-9)
                shared = shared + overlap.sum((1, 2))
                total = total + (a+b-overlap).sum((1, 2))
            opt.zero_grad()
            (-(weights * (shared/total.clamp_min(1e-8)).view_as(weights)).sum()).backward()
            opt.step()
            with torch.no_grad():
                x.clamp_(0, 1)
        out[rows] = x.detach()
    return (out*255).round().cpu().numpy()/255


def stroke_consensus(p, images, idx, method):
    import torch.nn.functional as F
    bank = torch.as_tensor(images, device=p.device)
    chosen = bank[idx]
    # 先汇总后验墨迹，再在两个空间尺度估计候选对所选笔画的支持度。
    expected = (p @ bank.flatten(1)).view_as(chosen)
    support = torch.zeros_like(chosen)
    for size in (5, 13):
        density = F.avg_pool2d(torch.stack((expected, chosen), 1), size, 1, size//2)
        support += .5 * ((density[:, 0] + .02) / (density[:, 1] + .02)).clamp_max(1)
    uncertain = p.amax(1)[:, None, None] < .25
    if method == 'stroke':
        gray = chosen * (.55 + .45 * support)
    else:
        gray = chosen * (.8 + .2 * support)
    return (torch.where(uncertain, gray, chosen)*255).round().cpu().numpy()/255


def edge_kernel(images):
    from src.ocf.ocf_cuda import directional_fields
    import torch.nn.functional as F
    bank = torch.as_tensor(images, device='cuda')
    gram = 0
    for sigma in (1, 2, 4):
        features = []
        for chunk in bank.split(128):
            v = directional_fields(chunk, sigma)
            rect = torch.cat((v.relu(), (-v).relu()), 1)
            features.append(F.avg_pool2d(rect, 4).flatten(1))
        z = torch.cat(features)
        z -= z.mean(0)
        g = z @ z.T
        gram = gram + g / g.diag().mean()
    gram /= 3
    dist = gram.diag()[:, None] + gram.diag()[None, :] - 2*gram
    return gram + .5*torch.exp(-.7*dist)


def calibrated(a, method):
    if method in ('aligned', 'compress', 'late', 'taper', 'base', 'within', 'weak', 'strong', 'partial', 'prior', 'stroke', 'light', 'edge', 'mix', 'adapt25', 'adapt75', 'session', 'joint'):
        return posterior(a, 4)
    s = torch.as_tensor(a, device='cuda')
    s = s - s.mean(0)
    s -= s.mean(1, keepdim=True)
    if method == 'row':
        s /= s.std(1, keepdim=True).clamp_min(1e-6)
    if method == 'decorrelate':
        gram = s.T @ s
        gram.diagonal().add_(100 * gram.diag().mean())
        s = torch.linalg.solve(gram, s.T).T
    return posterior(s, 2.5 if method == 'soft' else 4)


@torch.inference_mode()
def folds(methods, confirm, full=False):
    y = (prod.load_images(prod.DATA) >= 128).astype(np.float32)
    n = len(y)
    k = local_kernel(y, n)
    c = contour_kernel(y)
    centered = c - c.mean(0)
    blocks = prod.load_feature_blocks(prod.DATA, bin_ms=25)
    if set(methods) & {'edge', 'mix'}:
        edges = edge_kernel(y)
    order = np.random.default_rng(6210).permutation(n)
    sel = order[512:1536] if confirm else order[:512]
    print('mouse fold task method raw top1 top12 top100 rank confidence nll final ocf delta se')
    if full:
        sel = np.arange(n)
    rng = np.random.default_rng(3917 if full else 39170)
    for mouse in ('mice1', 'mice2'):
        trials = []
        for b in blocks:
            if b.mouse == mouse:
                rows = np.argsort(b.trial_targets, kind='stable').reshape(n, 4)
                trials.append(b.features[np.take_along_axis(rows, rng.random(rows.shape).argsort(1), axis=1)])
        x = torch.as_tensor(np.stack(trials), device='cuda', dtype=torch.float32)
        for f in ([0, 1] if confirm else [3]):
            other = [j for j in range(4) if j != f]
            for task in (2, 3):
                if confirm and methods == ['mix'] and task == 3:
                    continue
                if task == 2 and set(methods) <= {'partial', 'prior'}:
                    continue
                if task == 2:
                    fit, q = x[other].mean(2), x[f:f+1].mean(2)
                else:
                    fit, q = x[:, :, other].mean(2), x[:, :, f]
                perm = (rng if full else np.random.default_rng(6200 + 10*f + task)).permutation(n)
                if full and task == 2:
                    continue
                cols = np.argsort(perm)[sel]
                personal = bool(set(methods) & {'aligned', 'compress', 'late', 'taper'})
                sw = .5 if personal and task == 3 and mouse == 'mice1' else 0.
                scores = improved(k, fit, q[:, perm], session_weight=sw)
                truth = torch.as_tensor(sel, device='cuda', dtype=torch.long)
                targets = np.tile(y[sel], (len(q), 1, 1))
                for method in ['base', *methods]:
                    current = scores
                    if method == 'compress':
                        z = x.log1p() / np.log(2)
                        if task == 2:
                            train, query = z[other].mean(2), z[f:f+1].mean(2)
                        else:
                            train, query = z[:, :, other].mean(2), z[:, :, f]
                        current = improved(k, train, query[:, perm], session_weight=sw)
                    elif method in ('late', 'taper'):
                        scale = fit.new_ones(10)
                        scale[:4] = 0 if method == 'late' else .25
                        scale = scale.repeat(fit.size(-1)//10)
                        current = improved(k, fit*scale, q[:, perm]*scale, session_weight=sw)
                    elif method in ('session', 'joint'):
                        if task == 2:
                            continue
                        current = improved(k, fit, q[:, perm], session_weight=.5, adapt=.25 if method == 'joint' else 0.)
                    elif method in ('adapt25', 'adapt75'):
                        current = improved(k, fit, q[:, perm], adapt=.25 if method == 'adapt25' else .75)
                    elif method == 'within':
                        repeats = x[other] if task == 2 else x[:, :, other]
                        current = improved(k, fit, q[:, perm], repeats)
                    elif method in ('edge', 'mix'):
                        current = improved(edges if method == 'edge' else .5*(edges+k), fit, q[:, perm])
                    elif method in ('weak', 'strong'):
                        current = improved(k, fit, q[:, perm], shrink=.0005 if method == 'weak' else .025)
                    stats, picks = [], []
                    for a in current:
                        p = calibrated(a, method)[cols]
                        rank = 1 + (p > p.gather(1, truth[:, None])).sum(1)
                        conf, top = p.max(1)
                        if task == 3:
                            fraction = {'partial': .5, 'prior': .8}.get(method, 1.)
                            idx = (p @ centered + (1 - fraction)*c.mean(0)).argmax(1)
                        else:
                            idx = top
                        if method == 'aligned':
                            picks.append(aligned_mbr(p, y, idx))
                        elif method in ('stroke', 'light'):
                            picks.append(stroke_consensus(p, y, idx, method))
                        else:
                            picks.append(y[idx.cpu().numpy()])
                        stats.append(torch.stack([torch.as_tensor(a[cols], device='cuda').argmax(1) == truth,
                                                  top == truth, rank <= 12, rank <= 100, rank, conf,
                                                  -p.gather(1, truth[:, None]).flatten().clamp_min(1e-30).log(), idx == truth]))
                    ocf = np.asarray(base.score_predictions(np.concatenate(picks), targets, device='cuda', batch_size=64)).reshape(len(q), -1).mean(0)
                    if method == 'base':
                        ref = ocf
                    diff = ocf - ref
                    metrics = torch.cat(stats, 1).mean(1).tolist() + [ocf.mean(), diff.mean(), diff.std(ddof=1)/len(sel)**.5]
                    print(mouse, f+1, task, method, ' '.join(f'{v:.4f}' for v in metrics), flush=True)


def build(gray=False, personalized=False, aligned=False):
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
            sessions = {b.session: b for b in train if b.mouse == mouse}
            use_session = personalized and task == 3 and mouse == 'mice1'
            matched = [sessions[b.session] for b in group] if use_session else sessions.values()
            fit = tensor([prod.aggregate_by_target(b.features,b.trial_targets)[1] for b in matched])
            scores = improved(k,fit,tensor([b.aggregate() for b in group]), session_weight=.5 if use_session else 0.)
            for b,a in zip(group,scores):
                p = posterior(a,4)
                idx = (p@centered if task==3 else p).argmax(1).cpu().numpy()
                if aligned:
                    pics = aligned_mbr(p, images, idx)
                else:
                    pics = gray_mbr(p,images,idx) if gray else images[idx]
                result.update(zip(b.sample_ids,(pics*255).round().astype(np.uint8)))
    run = 'aligned_mbr' if aligned else 'gray_mbr' if gray else 'contour_seen'
    package(result, run + '_session' if personalized else run, allow_gray=gray or aligned)


if __name__=='__main__':
    import sys
    if '--folds' in sys.argv:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('--folds', nargs='+', choices=['aligned', 'compress', 'late', 'taper', 'soft', 'row', 'decorrelate', 'within', 'weak', 'strong', 'partial', 'prior', 'stroke', 'light', 'edge', 'mix', 'adapt25', 'adapt75', 'session', 'joint'])
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument('--confirm', action='store_true')
        mode.add_argument('--full-task3', action='store_true')
        args = parser.parse_args()
        folds(args.folds, args.confirm, args.full_task3)
    elif '--build' in sys.argv:
        build('--gray' in sys.argv, '--personalized' in sys.argv, '--aligned' in sys.argv)
    else:
        evaluate('--confirm' in sys.argv, '--gray' in sys.argv)
