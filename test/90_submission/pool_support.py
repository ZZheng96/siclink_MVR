"""检验公开字表差集中各段的无标签神经支持，不使用样本编号。"""
from pathlib import Path
import json
import numpy as np
import torch
from render_holdout import chars,render,prod,local_kernel,responses


def main():
    t,labels = chars()
    pool = ''.join(c for c in t if c not in labels)
    images = prod.load_images(prod.DATA)
    n = len(labels)
    bank = render(labels+pool,images,n)
    k = local_kernel(np.concatenate((images/np.float32(255),bank)),n)
    train = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    test = prod.load_feature_blocks(prod.DATA,'test',task='task1',bin_ms=25)
    assert [b.key for b in train]==[b.key for b in test]
    out = {}
    for mouse in ('mice1','mice2'):
        a = np.stack([prod.aggregate_by_target(b.features,b.trial_targets)[1] for b in train if b.mouse==mouse])
        q = np.stack([b.aggregate() for b in test if b.mouse==mouse])
        scores,_ = responses(k,torch.as_tensor(a,device='cuda',dtype=torch.float32),n,torch.as_tensor(q,device='cuda',dtype=torch.float32))
        scores -= scores.mean(1,keepdims=True)
        scores /= scores.std(1,keepdims=True).clip(.01)
        strength = scores.max(1).mean(0)
        summary = [float(s.mean()) for s in np.split(strength,[100,200,300,340,440])]
        corr = np.corrcoef(scores.reshape(4,-1))
        print(mouse,summary,corr,flush=True)
        out[mouse] = dict(mean_max_z=summary,same_row_correlation=corr.tolist())
    out['ranges'] = [0,100,200,300,340,440,len(pool)]
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
