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


def marginal(a,temperature,kernel=None):
    s = torch.as_tensor(a,device='cuda')
    s = s-s.mean(0)
    s -= s.mean(1,keepdim=True)
    p = torch.softmax(s*(temperature/s.std()),1)
    for _ in range(48):
        p /= p.sum(0).clamp_min(1e-20)
        p /= p.sum(1,keepdim=True).clamp_min(1e-20)
    if kernel is not None:
        p = p @ kernel
    return p.argmax(1).cpu().numpy()


@torch.inference_mode()
def evaluate(confirm=False):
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
            for name,temp,kernel in methods:
                idx = np.stack([marginal(a,temp,kernel) for a in scores])[:,np.argsort(perm)]
                ocf = base.score_predictions(y[idx[:,selected].ravel()],np.tile(y[selected],(len(idx),1,1)),device='cuda',batch_size=64)
                paired.append(np.asarray(ocf).reshape(len(idx),-1).mean(0))
                diff = paired[-1]-paired[0]
                item[name]=[float((idx==np.arange(n)).mean()),float(ocf.mean()),float(diff.std(ddof=1)/len(diff)**.5)]
            print(mouse,task,item,flush=True)
            report[f'{mouse}_{task}']=item
    filename = 'contour_confirm.json' if confirm else 'contour_seen.json'
    Path(__file__).with_name(filename).write_text(json.dumps(report,indent=2),encoding='utf8')


@torch.inference_mode()
def build():
    from build_local39 import package, tensor, csv, io, base64, zipfile, Image
    result = {}
    with zipfile.ZipFile(base.HERE/'artifacts/local39/kaggle_submission.zip') as archive:
        with archive.open('submission.csv') as raw:
            for key, data in csv.reader(io.TextIOWrapper(raw)):
                if key.startswith('test_task1_'):
                    result[key] = np.array(Image.open(io.BytesIO(base64.b64decode(data))))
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
                idx = marginal(a,4,centered if task==3 else None)
                result.update(zip(b.sample_ids,images[idx].astype(np.uint8)*255))
    package(result,'contour_seen')


if __name__=='__main__':
    import sys
    if '--build' in sys.argv:
        build()
    else:
        evaluate('--confirm' in sys.argv)
