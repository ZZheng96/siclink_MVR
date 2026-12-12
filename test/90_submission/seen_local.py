"""已见字诊断：双鼠各自训练 session1–3，外部查询均来自 session4。"""
import json
from pathlib import Path

import numpy as np
import torch

from article340_local import base, local_kernel, match, prod


def responses(k, counts, query):
    sessions, n, width = counts.shape
    mu = counts.mean(1, keepdim=True)
    y = (counts - mu) / (mu + .03).sqrt()
    z = y.reshape(sessions, n, -1, 10).permute(2, 0, 1, 3)
    a = z.mean(1)
    cov = (a.mT @ a - (z.mT @ z).mean(1) / sessions) / ((1 - 1/sessions) * n)
    eig, v = torch.linalg.eigh(cov)
    fit = (a @ v).transpose(0, 1).reshape(n, width)
    noise = ((z @ v[:, None]).var(1).mean(1) / sessions).flatten()
    risk = torch.full_like(noise, torch.inf)
    loo = torch.zeros_like(fit)
    eye = torch.eye(n, device=k.device)
    for lam in (.1, .5, 2., 8., 32., 128.):
        inv = torch.linalg.inv(k + lam * eye)
        residual = (inv @ fit) / inv.diag()[:, None]
        loss = residual.square().mean(0)
        loo = torch.where(loss < risk, fit - residual, loo)
        risk = torch.minimum(loss, risk)

    # 留一字预测误差超过三会话均值噪声的部分，用该字经验模板补回。
    weight = (1 - noise / risk.clamp_min(1e-8)).clamp(0, 1)
    gain = eig.clamp_min(0) / (eig.clamp_min(0) + .004)
    def restore(t):
        return torch.einsum('ndt,dtu->ndu', t.reshape(n, -1, 10), gain[:, :, None] * v.mT).flatten(1)
    pred = restore(loo + weight * (fit - loo))
    r = (y - restore(loo)).flatten(0, 1)
    cov = r.T @ r / len(r)
    cov.diagonal().add_(.08)
    mu = query.mean(1, keepdim=True)
    white = ((query - mu) / (mu + .03).sqrt()) @ torch.linalg.solve(cov, pred.T)
    ratio = (pred / (mu + .03).sqrt()).clip(-.8, 2)
    rate = mu * (1 + ratio)
    profile = query @ torch.log1p(ratio).mT - query.sum(2, keepdim=True) * (rate.sum(2) / mu.sum(2)).log()[:, None]
    return white.cpu().numpy(), (white + 4 * profile).cpu().numpy()


@torch.inference_mode()
def main():
    images = (prod.load_images(prod.DATA) >= 128).astype(np.float32)
    n = len(images)
    assert n == 2748
    selected = np.random.default_rng(39).permutation(n)[:512]
    k = local_kernel(images, n)
    blocks = prod.load_feature_blocks(prod.DATA, bin_ms=25)
    report = {'protocol': 'Train s1-s3; s4 four-repeat mean (task2) and four separate single-repeat assignments (task3). Labels define repeat sets for local diagnostics only.',
              'candidates': n, 'ocf_seed': 39, 'ocf_glyphs': len(selected)}
    for mouse in ('mice1', 'mice2'):
        train = []
        for b in blocks:
            if b.mouse != mouse:
                continue
            ids = b.trial_targets
            assert np.array_equal(np.bincount(ids), np.full(n, 4))
            if b.session == 'session4':
                rows = np.argsort(ids, kind='stable').reshape(n, 4).T
                trials = b.features[rows]
            else:
                train.append(prod.aggregate_by_target(b.features, ids)[1])
        assert len(train) == 3
        queries = np.concatenate([trials.mean(0, keepdims=True), trials])
        scores = responses(k, torch.as_tensor(np.stack(train), device='cuda', dtype=torch.float32),
                           torch.as_tensor(queries, device='cuda'))
        result = {}
        for task, group in [('task2', scores[1][:1]), ('task3', scores[1][1:]), ('white2', scores[0][:1]), ('white3', scores[0][1:])]:
            pred = np.stack([match(s) for s in group])
            ocf = base.score_predictions(images[pred[:, selected].ravel()], np.tile(images[selected], (len(group), 1, 1)), device='cuda', batch_size=64)
            result[task] = {'accuracy_all': float((pred == np.arange(n)).mean()), 'ocf': float(ocf.mean())}
            print(mouse, task, result[task], flush=True)
        report[mouse] = result
    report['mean_ocf'] = {task: (report['mice1'][task]['ocf'] + report['mice2'][task]['ocf']) / 2 for task in ('task2', 'task3')}
    print(report['mean_ocf'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
