"""Task1：训练字排除、多尺度神经编码和无序跨块候选支持。"""
import base64, csv, io, json, sys, zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFont
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

import build_article_render as base
import src.final as prod
from src.retrieval import _retrieval_embedding
from src.splits import make_split

OUT = base.HERE / 'artifacts/shared_set'
RESULT = base.HERE / 'shared_set_eval.json'
MODELS = base.ROOT / 'test/.cache/evaluate_final_task1_v2/models'


def embed(x):
    return torch.cat([F.normalize(_retrieval_embedding(t[:, None], 'directional2'), dim=1)
                      for t in torch.as_tensor(x, device='cuda', dtype=torch.float32).split(128)])


def standardized(x):
    x = x - x.mean(0)
    return x / x.std(0).clip(0.15)


def encode(kernel, counts, query):
    # 岭回归预测候选响应，用训练残差协方差降低相关噪声的权重。
    x, y = [torch.as_tensor(standardized(a), device='cuda', dtype=torch.float32) for a in (counts, query)]
    n = len(x)
    k = kernel[:n, :n]
    eye = torch.eye(n, device='cuda')
    coef = torch.linalg.solve(k + .5 * eye, x)
    fit = k @ coef
    residual = x - fit
    cov = residual.T @ residual / n
    cov.diagonal().add_(cov.diagonal().mean() * .6)
    pred = kernel[n:, :n] @ coef
    precision = torch.linalg.solve(cov, pred.T)
    return (y @ precision - .5 * (pred.T * precision).sum(0)).cpu().numpy()


def z(x):
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-6)


def assign(scores):
    # 每块内列容量为一，仅用其他块的软支持调整先验。
    logits = scores * 3
    support = []
    for block in logits:
        a = block.copy()
        for _ in range(12):
            a -= logsumexp(a, axis=1, keepdims=True)
            a -= np.maximum(logsumexp(a, axis=0, keepdims=True), 0)
        support.append(np.exp(a).sum(0))
    total = np.sum(support, axis=0)
    return np.stack([linear_sum_assignment(a + 2 * np.log(.5 + total - s), maximize=True)[1]
                     for a, s in zip(logits, support)])


@torch.inference_mode()
def run(test):
    train = prod.load_feature_blocks(prod.DATA, bin_ms=25)
    images = (prod.load_images(prod.DATA) >= 128).astype(np.float32)
    ids = np.arange(len(images))
    blocks = prod.load_feature_blocks(prod.DATA, 'test', task='task1', bin_ms=25) if test else train
    models = base.BASE.parent / 'models' if test else MODELS
    if not test:
        held = make_split(train, 'task1', seed=42).validation_pictures
        ids = np.setdiff1d(ids, held)
    font = ImageFont.truetype(str(base.FONT), 52)
    font.set_variation_by_name('Regular')
    raster = [base.raster(font, c) for c in base.gb2312_characters()]
    bank = np.stack([base.center(g, 152) for g in raster])
    ref = embed(images[ids])
    rendered = embed(bank / 255.)
    # 公开校准字绝大多数匹配一级汉字，已见字只用拟合部分排除。
    sim = (ref @ rendered.T).cpu().numpy()
    excluded = np.unique(sim.argmax(1))
    pool = np.setdiff1d(np.arange(3755), excluded)
    print('candidates', len(pool), flush=True)
    joint = torch.cat([ref, rendered[pool]])
    kernel = joint @ joint.T
    kernel = kernel - kernel[:, :len(ids)].mean(1, keepdims=True)
    kernel -= kernel[:len(ids)].mean(0, keepdims=True)
    kernel /= kernel.diag()[:len(ids)].mean()
    del joint, rendered, ref
    original = embed(np.stack([base.center(g, 128) for g in raster]) / 255.)
    baseline, combined, samples = [], [], []
    for b, t in zip(blocks, train):
        assert b.key == t.key
        labels, counts = prod.aggregate_by_target(t.features, t.trial_targets)
        assert np.array_equal(labels, np.arange(len(images)))
        query = b.aggregate() if test else counts[held]
        model = prod.load_regressor(prod.checkpoint_path(models, 'task1', b.mouse, 42), 'cuda')
        recon = prod.dct_decode(prod.predict_logits(model, query, device='cuda'), 32)
        scores = (embed(recon) @ original.T).cpu().numpy()
        baseline.append(scores.argmax(1))
        forward = encode(kernel, counts[ids], query)
        combined.append(z(.5 * z(scores[:, pool]) + .5 * z(forward)))
        if test:
            samples.extend(b.sample_ids.tolist())
    pred = pool[assign(np.stack(combined))]
    if test:
        package(dict(zip(samples, bank[pred.ravel()])))
        return
    truth = images[held]
    report = dict(protocol='Task1 seed42, all held glyphs; historical split, four repeats; paired bootstrap by glyph',
                  pool=len(pool), held=held.tolist(), blocks=[b.key for b in blocks])
    values = []
    for key, idx in [('baseline', np.stack(baseline)), ('shared', pred)]:
        a = np.stack([base.score_predictions(bank[row], truth, device='cuda', batch_size=64) for row in idx])
        report[key] = dict(mean=float(a.mean()), mouse=a.reshape(2,-1).mean(1).tolist(), by_block=a.mean(1).tolist(), scores=a.tolist())
        print(key, a.mean(), report[key]['mouse'], flush=True)
        values.append(a)
    diff = (values[1] - values[0]).mean(0)
    report['delta'] = float(diff.mean())
    report['interval'] = np.percentile(np.random.default_rng(117).choice(diff,(5000,len(diff))).mean(1), [2.5,97.5]).tolist()
    print(report['delta'], report['interval'])
    RESULT.write_text(json.dumps(report), encoding='utf8')


def package(pred):
    path = base.OUT / 'kaggle_submission.zip'
    with zipfile.ZipFile(path) as z:
        rows = list(csv.reader(io.StringIO(z.read('submission.csv').decode())))
    with base.SAMPLE.open(encoding='utf-8-sig', newline='') as f:
        assert [r[0] for r in rows] == [r[0] for r in csv.reader(f)]
    assert set(pred) == {r[0] for r in rows if '_task1_' in r[0]}
    changes = 0
    for row in rows:
        if row[0] in pred:
            buf = io.BytesIO()
            Image.fromarray(pred[row[0]]).save(buf, format='PNG')
            changes += not np.array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(row[1])))), pred[row[0]])
            row[1] = base64.b64encode(buf.getvalue()).decode('ascii')
    text = io.StringIO(newline='')
    csv.writer(text, lineterminator='\n').writerows(rows)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr(zipfile.ZipInfo('submission.csv'), text.getvalue().encode(), compress_type=zipfile.ZIP_DEFLATED)
    print(base.verify_archive(archive), 'changed', changes)
    OUT.mkdir(exist_ok=True)
    (OUT / 'kaggle_submission.zip').write_bytes(archive.getvalue())


if __name__ == '__main__':
    run('--test' in sys.argv)
