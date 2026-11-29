"""候选内的逐试次/逐类归一化与多读出融合。"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, GLYPHS = 'mice1', 1, np.arange(100)


def tally(pred):
    agree = np.all(pred == pred[:1], axis=0)
    vals, cnt = np.unique(pred[0], return_counts=True)
    return int(agree.sum()), int((agree & np.isin(pred[0], vals[cnt == 1])).sum()), len(vals)


def main():
    banks = E.build_banks()
    wg, norm, fits, wave = R.prepare(B.OUT, 4, banks, M)
    sub = {k: [] for k in R.NAMES}
    for r in (1, 2, 3, 4):
        scores = R.build_scores(B.OUT, M, S, r, banks, wg, norm, fits, wave)
        y = F.labels(M, S, r)
        idx = [int(np.where(y == g)[0][0]) for g in GLYPHS]
        for k in R.NAMES:
            sub[k].append(scores[k][np.ix_(idx, GLYPHS)].astype(np.float32))
        del scores
        print(f'  repeat {r} done', flush=True)

    def norm_trial(a):
        return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)

    def norm_class(a):  # 每次重复内按候选类去均值，抵消整体漂移
        return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)

    combos = {
        'csls 原样': ['csls'],
        'csls 逐试次': ['csls'],
        'csls 逐类': ['csls'],
        'csls+column 逐试次': ['csls', 'column'],
        'csls+column 逐类': ['csls', 'column'],
        '四路逐试次': ['csls', 'column', 'mlp50', 'mlp25'],
        '四路逐类': ['csls', 'column', 'mlp50', 'mlp25'],
        '全部逐试次': list(R.NAMES),
    }
    for name, keys in combos.items():
        pred = []
        for r in range(4):
            mats = []
            for k in keys:
                a = sub[k][r]
                if '逐试次' in name or '四路逐试次' in name or '全部' in name:
                    a = norm_trial(a)
                elif '逐类' in name:
                    a = norm_class(a)
                mats.append(a)
            pred.append(np.mean(mats, axis=0).argmax(1))
        n4, both, used = tally(np.stack(pred))
        print(f'{name:20s} 4/4={n4:3d} 一致且互不重复={both:3d} 编码数={used:3d}', flush=True)


if __name__ == '__main__':
    main()
