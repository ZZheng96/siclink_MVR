"""把 21 路读出在 100 个候选内的分数拼成特征，训练正则化 100 类线性分类器。"""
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
    blocks = []
    for r in (1, 2, 3, 4):
        scores = R.build_scores(B.OUT, M, S, r, banks, wg, norm, fits, wave)
        y = F.labels(M, S, r)
        idx = [int(np.where(y == g)[0][0]) for g in GLYPHS]
        mats = []
        for k in R.NAMES:
            a = scores[k][np.ix_(idx, GLYPHS)].astype(np.float64)
            mats.append((a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9))
        blocks.append(np.concatenate(mats, axis=1))
        del scores
        print(f'  repeat {r} done', flush=True)
    x = np.stack(blocks)
    x = x / (x[:3].reshape(3 * 100, -1).std(0) + 1e-9)
    tr = x[:3].reshape(3 * 100, -1)
    onehot = np.eye(100)[np.tile(np.arange(100), 3)]
    for lam in (0.3, 1., 3., 10., 30., 100.):
        w = np.linalg.solve(tr.T @ tr + lam * np.trace(tr.T @ tr) / len(tr.T) * np.eye(tr.shape[1]),
                            tr.T @ onehot)
        pred = (x.reshape(4 * 100, -1) @ w).reshape(4, 100, -1).argmax(2)
        a, b = tally(pred)
        print(f'λ={lam:<5g} 4/4={a:3d} 一致且互不重复={b:3d}', flush=True)


if __name__ == '__main__':
    main()
