"""三任务独立预测，跨会话仅共享训练模板，测试样本在块内匹配。"""
import csv
import io
import base64
import zipfile
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from render_holdout import chars,render,prod,local_kernel,responses,base
from seen_local import responses as seen


def tensor(x):
    return torch.as_tensor(np.stack(x),device='cuda',dtype=torch.float32)


def generate(task1_only=False):
    t,labels = chars()
    images = prod.load_images(prod.DATA)
    n = len(images)
    pool = ''.join(c for c in t[:3088] if c not in labels)
    assert len(pool)==340 and t.index(pool[299])<3048 and t.index(pool[300])==3048
    bank = render(labels+pool,images,n)
    ku = local_kernel(np.concatenate((images/np.float32(255),bank)),n)
    ks = local_kernel((images>=128).astype(np.float32),n)
    blocks = prod.load_feature_blocks(prod.DATA,bin_ms=25)
    tasks = ['task1'] if task1_only else base.TASK_COUNTS
    test = {task:prod.load_feature_blocks(prod.DATA,'test',task=task,bin_ms=25) for task in tasks}
    result = {}
    for mouse in ('mice1','mice2'):
        fit = tensor([prod.aggregate_by_target(b.features,b.trial_targets)[1] for b in blocks if b.mouse==mouse])
        for task,all_blocks in test.items():
            group = [b for b in all_blocks if b.mouse==mouse]
            query = tensor([b.aggregate() for b in group])
            if task=='task1':
                scores,_ = responses(ku,fit,n,query)
            else:
                white,both = seen(ks,fit,query)
                scores = white if task=='task2' else both
            for b,a in zip(group,scores):
                if task=='task1':
                    a -= a.mean(0)
                    a /= a.std(0).clip(.01)
                    cost = np.concatenate([a[:,:300],np.zeros((340,40))],axis=1)
                    idx = linear_sum_assignment(cost,maximize=True)[1]
                    idx = np.where(idx<300,idx,a.argmax(1))
                    pics = bank[idx]>=.5
                else:
                    idx = linear_sum_assignment(a,maximize=True)[1]
                    pics = images[idx]>=128
                result.update(zip(b.sample_ids,pics.astype(np.uint8)*255))
    return result


def package(result, run='local39', allow_gray=False):
    with base.SAMPLE.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.reader(f))
    assert len(rows)==30201 and set(result)=={r[0] for r in rows[1:]}
    text = io.StringIO(newline='')
    writer = csv.writer(text,lineterminator='\n')
    writer.writerow(rows[0])
    for row in rows[1:]:
        buf = io.BytesIO()
        Image.fromarray(result[row[0]]).save(buf,format='PNG')
        writer.writerow([row[0],base64.b64encode(buf.getvalue()).decode('ascii')])
    archive = io.BytesIO()
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr(zipfile.ZipInfo('submission.csv'),text.getvalue().encode(),compress_type=zipfile.ZIP_DEFLATED)
    print(base.verify_archive(archive,allow_gray=allow_gray))
    out = base.HERE/'artifacts'/run
    out.mkdir(exist_ok=True)
    (out/'kaggle_submission.zip').write_bytes(archive.getvalue())


if __name__=='__main__':
    report = json.loads(Path(__file__).with_name('partial340.json').read_text())
    if report['mean']>=39:
        package(generate())
