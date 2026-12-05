"""Locked seen-glyph repeat experiment, public train only; not leaderboard evaluation."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT.parent / '107_feature_stability'))
from diagnose import K, load_counts
from src.evaluation import score_predictions

IDS = np.arange(K)
SUB = np.sort(np.random.default_rng(115).choice(K, 64, replace=False))


def diagnostic(codes):
    stable = np.all(codes[:, :100] == codes[0, :100], axis=0)
    hits = np.bincount(codes.ravel(), minlength=K)
    # A stable code accounts for exactly four hits unless another glyph used it.
    keep = np.flatnonzero(stable & (hits[codes[0, :100]] == 4))
    return {'n': 100, 'stable': int(stable.sum()), 'exclusive': len(keep),
            'glyph_to_code': {int(i): int(codes[0, i]) for i in keep}}


def evaluate(mouse, images, device):
    counts, bin_counts = load_counts(mouse)
    blocks = [bin_counts(counts[b], 25).astype(np.float64) for b in range(4)]
    arms = ('fixed', 'profile')
    codes = {a: np.empty((4, K), dtype=int) for a in arms}
    folds = {a: [] for a in arms}
    for b in range(4):
        rng = np.random.default_rng(11500 + b)
        rows, cols = rng.permutation(K), rng.permutation(K)
        x = blocks[b][rows]
        lam = ((sum(blocks[i] for i in range(4) if i != b) + 0.5) / 3)[cols]
        total = lam.sum(axis=1)
        dot = x @ np.log(lam).T
        for arm in arms:
            # Profile g=sum(x)/sum(lambda); omit only row constants, including for zero spikes.
            score = dot - (total if arm == 'fixed' else x.sum(axis=1)[:, None] * np.log(total))
            local = score.argmax(axis=1)
            rr, cc = linear_sum_assignment(score, maximize=True)
            pre = codes[arm][b]
            post = np.empty(K, dtype=int)
            pre[rows] = cols[local]
            post[rows[rr]] = cols[cc]
            assert np.array_equal(np.sort(post), IDS)
            record = {'held_repeat': b + 1, 'exact_top_tie_rows': int(np.sum((score == score[np.arange(K), local, None]).sum(axis=1) > 1))}
            for stage, pred in [('pre', pre), ('post', post)]:
                values = score_predictions(images[pred[SUB]], images[SUB], device=device, batch_size=16)
                record[stage] = {'correct': int((pred == IDS).sum()), 'n': K,
                                 'ocf': float(np.mean(values, dtype=np.float64)), 'ocf_n': len(SUB)}
            folds[arm].append(record)
    result = {}
    for arm in arms:
        summary = {}
        for stage in ('pre', 'post'):
            rec = [f[stage] for f in folds[arm]]
            summary[stage] = {'correct': sum(x['correct'] for x in rec), 'n': 4*K,
                              'ocf': float(np.mean([x['ocf'] for x in rec])), 'ocf_n': 4*len(SUB)}
        diag = diagnostic(codes[arm])
        result[arm] = {'folds': folds[arm], 'summary': summary, 'c0_99': diag}
        print(mouse, arm, summary, 'stable/exclusive:', diag['stable'], diag['exclusive'], flush=True)
    return result


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    images = np.load(ROOT / 'test/.cache/shared_preprocessing_v1/pictures.npy') >= 128
    assert images.shape == (K, 64, 64)
    report = {'scope': 'public train, seen glyph repeated trials only; not original leaderboard',
              'protocol': 'mice1/mice2 independently; s1 repeats 1-4 leave one out; candidates 0..2747 once per block; 250ms in 25ms bins; lambda=(sum of three raw count vectors+0.5)/3; no tuning',
              'order': 'default_rng(11500 + zero-based fold), consecutive independent permutations for rows and columns; shared across arms and mice',
              'ocf': 'score_predictions; fixed pictures.npy >=128 for prediction and reference; uniform subset default_rng(115).choice without replacement',
              'ocf_ids': SUB.tolist(), 'device': device,
              'results': {m: evaluate(m, images, device) for m in ('mice1', 'mice2')}}
    (OUT / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
