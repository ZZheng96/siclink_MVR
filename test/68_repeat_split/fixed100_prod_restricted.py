"""把生产读出的 argmax 限制在 100 个候选字上，统计四次一致且互不重复。"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, GLYPHS = 'mice1', 1, np.arange(100)


def tally(pred):
    pred = np.stack(pred)
    agree = np.all(pred == pred[:1], axis=0)
    vals, cnt = np.unique(pred[0], return_counts=True)
    return int(agree.sum()), int((agree & np.isin(pred[0], vals[cnt == 1])).sum()), len(vals)


def main():
    banks = E.build_banks()
    wg, norm, fits, wave = R.prepare(B.OUT, 4, banks, M)
    preds = {k: [] for k in R.NAMES}
    for r in (1, 2, 3, 4):
        scores = R.build_scores(B.OUT, M, S, r, banks, wg, norm, fits, wave)
        y = F.labels(M, S, r)
        idx = [int(np.where(y == g)[0][0]) for g in GLYPHS]
        for k in R.NAMES:
            sub = scores[k][np.ix_(idx, GLYPHS)]
            preds[k].append(sub.argmax(1))
        del scores
        print(f'  repeat {r} done', flush=True)
    rows = sorted(((*(tally(v),), k) for k, v in preds.items()), reverse=True)
    print('读出 | 4/4 | 一致且互不重复 | 用到的编码数')
    for (n4, both, used), k in rows:
        print(f'{k:22s} {n4:3d} {both:3d} {used:3d}')


if __name__ == '__main__':
    main()
