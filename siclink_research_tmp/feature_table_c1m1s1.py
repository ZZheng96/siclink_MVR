"""Per-feature values on c1m1s1 (glyph 1 = target 0, mice1, session1, 4 repeats).

Each readout produces a 2748-way score vector per trial.  The table reports, for the
correct glyph, its rank and score under every readout on repeats 1-4, plus the top1
prediction.  Raw 50 ms counts are summarised by spike totals and repeat-to-repeat
cosine.  Repeats 1-3 were seen by the production models; repeat 4 is held out.
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, C = 'mice1', 1, 0
WIDTH = 50


def main():
    banks = E.build_banks()
    models = R.prepare(B.OUT, 4, banks, M)
    wg, norm, fits, wave = models
    rows = {}
    raws = []
    for r in (1, 2, 3, 4):
        scores = R.build_scores(B.OUT, M, S, r, banks, wg, norm, fits, wave)
        y = F.labels(M, S, r)
        i = int(np.where(y == C)[0][0])
        for k in R.NAMES:
            s = scores[k][i]
            rank = int((s > s[C]).sum()) + 1
            rows.setdefault(k, []).append((rank, float(s[C]), int(s.argmax())))
        raw = F.counts(M, S, r, WIDTH)
        raws.append(raw[i])
        del scores
        print(f'  repeat {r} done', flush=True)
    print('\nfeature | ' + ' | '.join(f'repeat{r} rank(score) top1' for r in range(1, 5)))
    print('--- | ' + ' | '.join('---' for _ in range(4)))
    for k in R.NAMES:
        cells = []
        for rank, sc, top in rows[k]:
            cells.append(f'{rank:4d} ({sc:+.3f}) {top}')
        print(f'`{k}` | ' + ' | '.join(cells))
    Rraw = np.stack([np.log1p(x) for x in raws])
    Rraw /= np.maximum(np.linalg.norm(Rraw, axis=1, keepdims=True), 1e-9)
    print('\nraw 50ms counts per repeat:')
    for r, x in enumerate(raws, 1):
        print(f'  repeat{r}: total spikes {int(x.sum())}, active units {int((x.sum(0) > 0).sum())}, '
              f'nonzero bins {int((x > 0).sum())}')
    print('raw repeat-to-repeat cosine:')
    print(np.round(Rraw @ Rraw.T, 3))


if __name__ == '__main__':
    main()
