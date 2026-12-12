"""给定候选文字而非测试字形，训练折内学习字体差异。"""
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import ImageFont
from article340_local import prod, base, match, local_kernel, responses
import character_pool


def chars():
    cache = Path(tempfile.gettempdir())/'sic39chars.npz'
    if not cache.exists():
        t = character_pool.table()[:3500]
        np.savez(cache,t=t,labels=character_pool.match(t))
    with np.load(cache) as a:
        return str(a['t']),str(a['labels'])


def render(text,truth,n):
    banks = []
    from PIL import Image
    for size in (52,104,208):
        font = ImageFont.truetype(str(base.FONT),size)
        font.set_variation_by_name('Regular')
        def normalized(c):
            mask = font.getmask(c,'L')
            glyph = Image.frombytes('L',mask.size,bytes(mask))
            glyph = glyph.crop(glyph.getbbox())
            w,h = [round(48*i/max(glyph.size)) for i in glyph.size]
            canvas = Image.new('L',(64,64))
            canvas.paste(glyph.resize((w,h),Image.Resampling.LANCZOS),((64-w)//2,(64-h)//2))
            return np.asarray(canvas)
        banks.append(np.stack([normalized(c) for c in text]))
    x = torch.as_tensor(np.stack(banks,1),device='cuda',dtype=torch.float32)/255
    axis = torch.linspace(-1,1,64,device='cuda')
    xy = torch.stack(torch.meshgrid(axis,axis,indexing='ij'))
    x = torch.cat([x,xy.expand(len(x),2,64,64)],1).contiguous(memory_format=torch.channels_last)
    y = torch.tensor(truth[:n,None],device='cuda',dtype=torch.float32)/255
    torch.manual_seed(39)
    model = nn.Sequential(nn.Conv2d(5,24,5,padding=2),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,1,3,padding=1)).to('cuda',memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    for _ in range(10):
        for ids in torch.randperm(n,device='cuda').split(48):
            with torch.autocast('cuda',dtype=torch.float16):
                loss = nn.functional.binary_cross_entropy_with_logits(model(x[ids]),y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return torch.cat([model(t).sigmoid() for t in x[n:].split(64)])[:,0].cpu().numpy()


@torch.no_grad()
def evaluate(images,bank,order,n,blocks):
    k = local_kernel(np.concatenate([images[order[:n]]/np.float32(255),bank]),n)
    truth = (images[order[n:]]>=128).astype(np.float32)
    out = {}
    for mouse in ('mice1','mice2'):
        a = np.stack([prod.aggregate_by_target(b.features,b.trial_targets)[1][order] for b in blocks if b.mouse==mouse])
        s,_ = responses(k,torch.as_tensor(a,device='cuda',dtype=torch.float32),n)
        idx = np.stack([match(t) for t in s])
        scores = base.score_predictions((bank[idx.ravel()]>=.5).astype(np.float32),np.tile(truth,(4,1,1)),device='cuda',batch_size=64)
        pooled = match(s.sum(0))
        pooled_ocf = base.score_predictions((bank[pooled]>=.5).astype(np.float32),truth,device='cuda',batch_size=64)
        out[mouse] = {'accuracy':float((idx==np.arange(340)).mean()),'ocf':float(scores.mean()),
                      'aligned16_acc':float((pooled==np.arange(340)).mean()),'aligned16_ocf':float(pooled_ocf.mean())}
    return out


if __name__=='__main__':
    t,labels = chars()
    images = prod.load_images(prod.DATA)
    blocks = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    report = {'protocol':'340 known candidate characters via public training OCR, no held glyph pixels fitted. Single uses 4 trials. Aligned16 uses labels across sessions only for diagnostics.'}
    for seed in [3903,3904]:
        p = np.random.default_rng(seed).permutation(len(images))
        order = np.r_[p[340:],p[:340]]
        n = len(order)-340
        bank = render(''.join(labels[i] for i in order),images[order[:n]],n)
        result = evaluate(images,bank,order,n,blocks)
        result['render_only'] = float(base.score_predictions((bank>=.5).astype(np.float32),(images[p[:340]]>=128).astype(np.float32),device='cuda',batch_size=64).mean())
        print(seed,result,flush=True)
        report[seed]=result
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
