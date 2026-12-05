"""Public train, mice1 session 2; fixed unseen repeat of seen glyphs."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path[:0] = [str(ROOT), str(OUT.parent / '101_open_feature_cover')]
from core import CACHE, K, bin_counts
from src.evaluation import score_predictions


def main():
    counts = np.load(CACHE, mmap_mode='r')
    assert counts.shape == (16, K, 6700)
    fit = np.stack([bin_counts(counts[b], 25) for b in (4, 5, 6)]).astype(np.float64)
    lam = (fit.sum(0) + 0.5) / 3
    # One-way random effects: reliability of one trial, estimated across glyphs.
    between = 3 * fit.mean(0).var(0, ddof=1)
    within = fit.var(0, ddof=1).mean(0)
    icc = np.clip((between - within) / np.maximum(between + 2 * within, 1e-12), 0, 1)
    weights = 0.5 + 0.5 * icc / max(icc.mean(), 1e-12)
    rng = np.random.default_rng(116)
    rows, cols = rng.permutation(K)[:256], rng.permutation(K)
    x = bin_counts(counts[7, rows], 25).astype(np.float64)
    preds = []
    for w in (np.ones_like(weights), weights):
        scores = (x * w) @ np.log(lam[cols]).T - lam[cols] @ w
        preds.append(cols[scores.argmax(1)])
    images = np.load(ROOT / 'test/.cache/shared_preprocessing_v1/pictures.npy') >= 128
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ocf = [np.asarray(score_predictions(images[p], images[rows], device=device), dtype=float) for p in preds]
    d = ocf[1] - ocf[0]
    ci = np.quantile(np.random.default_rng(1161).choice(d, (5000, len(d))).mean(1), [0.025, 0.975])
    report = dict(protocol='public train mice1 s2 repeats 1-3 fit, repeat 4 validation; no assignment; seed 116; 256 queries, all 2748 candidates', device=device,
                  arms={name: dict(mean_ocf=float(v.mean()), correct=int((p == rows).sum())) for name, v, p in zip(('fixed_poisson', 'icc_poisson'), ocf, preds)},
                  paired_delta=float(d.mean()), paired_glyph_bootstrap_95=ci.tolist(), changed=int((preds[0] != preds[1]).sum()), ids=rows.tolist(), paired_ocf=[v.tolist() for v in ocf])
    (OUT / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(report['arms'], report['paired_delta'], ci, report['changed'])


if __name__ == '__main__':
    main()
