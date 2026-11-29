"""用字图相似度平滑候选分数，检验稳定性是否提高。"""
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
    img = B.IMAGES[GLYPHS].reshape(100, -1).astype(np.float64)
    img = img - img.mean(1, keepdims=True)
    img /= np.linalg.norm(img, axis=1, keepdims=True) + 1e-9
    sim = img @ img.T
    sim = np.maximum(sim, 0)
    banks = E.build_banks()
    wg, norm, fits, wave = R.prepare(B.OUT, 4, banks, M)
    keys = ['csls', 'column', 'mlp50', 'mlp25']
    sub = {k: [] for k in R.NAMES}
    for r in (1, 2, 3, 4):
        scores = R.build_scores(B.OUT, M, S, r, banks, wg, norm, fits, wave)
        y = F.labels(M, S, r)
        idx = [int(np.where(y == g)[0][0]) for g in GLYPHS]
        for k in R.NAMES:
            a = scores[k][np.ix_(idx, GLYPHS)].astype(np.float64)
            sub[k].append((a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9))
        del scores
        print(f'  repeat {r} done', flush=True)
    for name, ks in (('csls', ['csls']), ('四路', keys)):
        raw = [np.mean([sub[k][r] for k in ks], axis=0) for r in range(4)]
        for beta in (0., 0.1, 0.3, 0.5, 1.0):
            pred = []
            for r in range(4):
                a = raw[r] / (raw[r].std(1, keepdims=True) + 1e-9)
                a = a + beta * (a @ sim) / len(sim)
                pred.append(a.argmax(1))
            a, b = tally(np.stack(pred))
            print(f'{name:5s} beta={beta:<4g} 4/4={a:3d} 互不重复={b:3d}', flush=True)


if __name__ == '__main__':
    main()
