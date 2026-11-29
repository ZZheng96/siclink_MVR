"""按前三次 3/3 稳定度贪心挑选读出并等权融合。"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, GLYPHS = 'mice1', 1, np.arange(100)


def tally(pred):
    agree = np.all(pred == pred[:1], axis=0)
    vals, cnt = np.unique(pred[0], return_counts=True)
    return int(agree.sum()), int((agree & np.isin(pred[0], vals[cnt == 1])).sum())


def main():
    banks = E.build_banks()
    wg, norm, fits, wave = R.prepare(B.OUT, 4, banks, M)
    sub = {k: [] for k in R.NAMES}
    for r in (1, 2, 3, 4):
        scores = R.build_scores(B.OUT, M, S, r, banks, wg, norm, fits, wave)
        y = F.labels(M, S, r)
        idx = [int(np.where(y == g)[0][0]) for g in GLYPHS]
        for k in R.NAMES:
            a = scores[k][np.ix_(idx, GLYPHS)].astype(np.float32)
            sub[k].append((a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9))
        del scores
        print(f'  repeat {r} done', flush=True)

    sel = []
    while len(sel) < 8:
        best = None
        for k in R.NAMES:
            if k in sel:
                continue
            blend = np.concatenate([np.mean([sub[j][r] for j in sel + [k]], axis=0) for r in range(4)])
            pred = np.stack([blend[r * 100:(r + 1) * 100].argmax(1) for r in range(4)])
            n3 = int(np.all(pred[:3] == pred[:1], axis=0).sum())
            n4 = tally(pred)[0]
            if best is None or n3 > best[0]:
                best = (n3, n4, k)
        sel.append(best[2])
        blend = np.concatenate([np.mean([sub[j][r] for j in sel], axis=0) for r in range(4)])
        pred = np.stack([blend[r * 100:(r + 1) * 100].argmax(1) for r in range(4)])
        a, b = tally(pred)
        print(f'+{best[2]:20s} 3/3={best[0]:3d} 4/4={a:3d} 互不重复={b:3d}', flush=True)


if __name__ == '__main__':
    main()
