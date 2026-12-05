"""Exp116 weights and likelihood on exp115's public-train s1 folds."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / '115_simon_repeat_poisson'
sys.path.insert(0, str(BASE))
from run import IDS, K, ROOT, SUB, load_counts, score_predictions


def evaluate(mouse, images, device, reference):
    counts, bin_counts = load_counts(mouse)
    blocks = [bin_counts(counts[i], 25).astype(np.float64) for i in range(4)]
    folds = []
    for b in range(4):
        fit = np.stack([block for i, block in enumerate(blocks) if i != b])
        rng = np.random.default_rng(11500 + b)
        rows, cols = rng.permutation(K), rng.permutation(K)
        x = blocks[b][rows]
        lam = ((fit.sum(0) + 0.5) / 3)[cols]
        between = 3 * fit.mean(0).var(0, ddof=1)
        within = fit.var(0, ddof=1).mean(0)
        icc = np.clip((between - within) / np.maximum(between + 2 * within, 1e-12), 0, 1)
        weights = 0.5 + 0.5 * icc / max(icc.mean(), 1e-12)
        record = {'held_repeat': b + 1}
        for arm, w in [('fixed', np.ones_like(weights)), ('icc', weights)]:
            score = (x * w) @ np.log(lam).T - lam @ w
            pre, post = np.empty_like(IDS), np.empty_like(IDS)
            pre[rows] = cols[score.argmax(1)]
            rr, cc = linear_sum_assignment(score, maximize=True)
            post[rows[rr]] = cols[cc]
            assert np.array_equal(np.sort(post), IDS)
            record[arm] = {}
            for stage, pred in [('pre', pre), ('post', post)]:
                values = np.asarray(score_predictions(images[pred[SUB]], images[SUB], device=device, batch_size=16), dtype=float)
                entry = dict(ocf=float(values.mean()), correct=int((pred == IDS).sum()), paired_ocf=values.tolist())
                if arm == 'fixed':
                    ref = reference['folds'][b][stage]
                    entry.update(delta_ocf_115=entry['ocf'] - ref['ocf'], delta_correct_115=entry['correct'] - ref['correct'])
                record[arm][stage] = entry
        folds.append(record)
    summary = {a: {s: np.mean([f[a][s]['ocf'] for f in folds]) for s in ('pre', 'post')} for a in ('fixed', 'icc')}
    diff = np.mean([[np.asarray(f['icc']['post']['paired_ocf']) - f['fixed']['post']['paired_ocf'] for f in folds]], axis=(0, 1))
    ci = np.quantile(np.random.default_rng(1161).choice(diff, (5000, len(SUB))).mean(1), [.025, .975])
    baseline = [(f['fixed'][s]['delta_ocf_115'], f['fixed'][s]['delta_correct_115']) for f in folds for s in ('pre', 'post')]
    print(mouse, summary, 'post ICC-fixed', diff.mean(), ci, 'fixed differences vs 115', baseline, flush=True)
    return dict(summary=summary, post_paired_delta=float(diff.mean()), post_glyph_bootstrap_95=ci.tolist(), folds=folds)


if __name__ == '__main__':
    reference = json.loads((BASE / 'results.json').read_text(encoding='utf-8'))
    assert SUB.tolist() == reference['ocf_ids']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    images = np.load(ROOT / 'test/.cache/shared_preprocessing_v1/pictures.npy') >= 128
    report = dict(protocol=reference['protocol'], order=reference['order'], ocf_ids=SUB.tolist(), device=device,
                  results={m: evaluate(m, images, device, reference['results'][m]['fixed']) for m in ('mice1', 'mice2')})
    (OUT / 'matched_s1_results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
