"""Public-train exp116: locked additional OCF sample, post-assignment only."""
import json

import numpy as np
from matched_s1 import (IDS, K, OUT, ROOT, SUB, linear_sum_assignment, load_counts,
                        score_predictions, torch)

SEED = 116512
SAMPLE = np.sort(np.random.default_rng(SEED).choice(np.setdiff1d(IDS, SUB), 512, replace=False))
ARMS = ('fixed', 'icc', 'icc_profile')


def evaluate(mouse, images, device):
    counts, bin_counts = load_counts(mouse)
    blocks = [bin_counts(counts[i], 25).astype(np.float64) for i in range(4)]
    del counts
    folds = []
    for b in range(4):
        fit = np.stack([v for i, v in enumerate(blocks) if i != b])
        rng = np.random.default_rng(11500 + b)
        rows, cols = rng.permutation(K), rng.permutation(K)
        x = blocks[b][rows]
        lam = ((fit.sum(0) + 0.5) / 3)[cols]
        between = 3 * fit.mean(0).var(0, ddof=1)
        within = fit.var(0, ddof=1).mean(0)
        icc = np.clip((between - within) / np.maximum(between + 2 * within, 1e-12), 0, 1)
        w = 0.5 + 0.5 * icc / max(icc.mean(), 1e-12)
        loglam = np.log(lam).T
        record = {'held_repeat': b + 1}
        for arm in ARMS:
            if arm != 'icc_profile':
                weight = np.ones_like(w) if arm == 'fixed' else w
                dot = (x * weight) @ loglam
                total = lam @ weight
                score = dot - total
            else:
                # Reuse ICC dot and weighted template total; omit only row constants.
                score = dot - (x @ w)[:, None] * np.log(total)
            rr, cc = linear_sum_assignment(score, maximize=True)
            pred = np.empty_like(IDS)
            pred[rows[rr]] = cols[cc]
            assert np.array_equal(np.sort(pred), IDS)
            values = np.asarray(score_predictions(images[pred[SAMPLE]], images[SAMPLE], device=device, batch_size=16), dtype=float)
            assert values.shape == SAMPLE.shape and np.isfinite(values).all()
            record[arm] = dict(ocf=float(values.mean()), correct_all=int((pred == IDS).sum()), paired_ocf=values.tolist())
        folds.append(record)
        print(mouse, b + 1, [record[a]['ocf'] for a in ARMS], flush=True)
    return folds


def summarize(values, draws):
    means = {a: float(v.mean()) for a, v in zip(ARMS, values)}
    pairs = {}
    for i, j in ((1, 0), (2, 1), (2, 0)):
        d = values[i] - values[j]
        pairs[f'{ARMS[i]}-{ARMS[j]}'] = dict(delta=float(d.mean()), ci95=np.quantile(d[draws].mean(1), [.025, .975]).tolist())
    return dict(post_ocf=means, paired=pairs)


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    images = np.load(ROOT / 'test/.cache/shared_preprocessing_v1/pictures.npy') >= 128
    assert images.shape == (K, 64, 64) and not np.intersect1d(SAMPLE, SUB).size
    report = dict(protocol='public train s1 only; matched_s1.py fit, ICC and ordering; full 2748-way assignment; post OCF only',
                  device=device, sample_seed=SEED, excluded_old_ids=SUB.tolist(), ocf_ids=SAMPLE.tolist(),
                  interval='paired percentile glyph bootstrap; mean over folds first; same draws across arms and mice; pooled mean weights mice equally; 5000 draws, seed 1161', folds={}, summary={})
    draws = np.random.default_rng(1161).integers(len(SAMPLE), size=(5000, len(SAMPLE)))
    glyph_means = []
    for m in ('mice1', 'mice2'):
        folds = evaluate(m, images, device)
        report['folds'][m] = folds
        values = np.array([[f[a]['paired_ocf'] for f in folds] for a in ARMS]).mean(1)
        glyph_means.append(values)
        report['summary'][m] = summarize(values, draws)
    report['summary']['two_mouse_mean'] = summarize(np.mean(glyph_means, axis=0), draws)
    (OUT / 'matched_s1_extra_results.json').write_text(json.dumps(report, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report['summary'], indent=2), flush=True)
