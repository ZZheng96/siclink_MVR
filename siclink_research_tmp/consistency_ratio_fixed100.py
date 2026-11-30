"""Fixed 100 glyphs (ID 0-99), m1s1, 4 repeats: does each readout output the same class?

For every readout the per-trial output is argmax over the 2748 classes (the nearest
quantisation of its score vector).  A glyph is consistent when all four repeats output
the identical class.  Also reports how many of those identical outputs are correct.
"""
import sys

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, GLYPHS = 'mice1', 1, np.arange(100)

MEANING = {
    'csls': '生产 4 路 MLP+encoding+DCT 的行/列归一化融合',
    'column': 'CSLS 的列排名读出',
    'mlp10': '10 ms MLP logits', 'mlp25': '25 ms MLP logits',
    'mlp50': '50 ms MLP logits', 'mlp250': '250 ms MLP logits',
    'encoding50': '50 ms 均值计数 ridge 到字图 bank 的编码相似度',
    'soft_dct50': 'logits 与字图 DCT 的软相似度',
    'ridge_dct16': 'ridge 回归到 DCT16', 'ridge_hv': 'ridge 回归到水平/垂直墨量',
    'ridge_dct32': 'ridge 回归到 DCT32', 'ridge_pix16': 'ridge 回归到 16x16 像素',
    'ridge_stroke': 'ridge 回归到 4x4x8 笔画方向直方图',
    'corr25': '25 ms 跨天模板相关', 'corr10': '10 ms 跨天模板相关',
    'corr50': '50 ms 跨天模板相关',
    'lda25': '25 ms 对角高斯/LDA', 'lda50': '50 ms 对角高斯/LDA',
    'softmax25': '25 ms 轻量 softmax',
    'binar25': '25 ms 二值放电存在性模板', 'binar50': '50 ms 二值放电存在性模板',
    'eventstats25': '25 ms 事件统计（log/比例）',
    'pca_centroid25': '25 ms PCA 白化最近质心', 'pca_centroid50': '50 ms PCA 白化最近质心',
    'ridge_tsum50': '50 ms 时间均值/方差/最大 ridge',
    'total250': '250 ms 总量统计读出', 'bins50': '50 ms 分箱统计读出',
    'early_minus_late125': '125 ms 前后半窗对比读出',
}


def main():
    banks = E.build_banks()
    wg, norm, fits, wave = R.prepare(B.OUT, 4, banks, M)
    preds = {k: {} for k in R.NAMES}
    for r in (1, 2, 3, 4):
        scores = R.build_scores(B.OUT, M, S, r, banks, wg, norm, fits, wave)
        y = F.labels(M, S, r)
        for g in GLYPHS:
            i = int(np.where(y == g)[0][0])
            for k in R.NAMES:
                preds[k].setdefault(g, []).append(int(scores[k][i].argmax()))
        del scores
        print(f'  repeat {r} done', flush=True)
    rows = []
    for k in R.NAMES:
        same = sum(len(set(v)) == 1 for v in preds[k].values())
        correct = sum(len(set(v)) == 1 and v[0] == g for g, v in preds[k].items())
        rows.append((same, correct, k))
    rows.sort(reverse=True)
    print('\nfeature | 含义 | 4r 输出一致占比 | 一致且正确')
    print('--- | --- | ---: | ---:')
    for same, correct, k in rows:
        print(f'`{k}` | {MEANING[k]} | {same}/100 = {same}% | {correct}/100')


if __name__ == '__main__':
    main()
