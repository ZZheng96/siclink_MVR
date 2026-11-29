"""生产网络 512 维嵌入上的 100 类最近质心，统计四次一致且互不重复。"""
import sys

import numpy as np
import torch

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
sys.path.insert(0, r'd:\WORK\siclink\siclink_research_tmp')
import r4_learned_fusion as R
import prod_embed_c100 as P

E, B, F = R.E, R.B, R.F
M, S, GLYPHS = 'mice1', 1, np.arange(100)


def main():
    feats = []
    for r in (1, 2, 3, 4):
        pen, _, y = P.extract(r)
        idx = [int(np.where(y == g)[0][0]) for g in GLYPHS]
        feats.append(pen[idx].astype(np.float64))
        print(f'  repeat {r} done', flush=True)
    x = np.stack(feats)
    x = x / (x[:3].reshape(3 * 100, -1).std(0) + 1e-9)
    for dim in (0, 50, 100, 200):
        pred = np.zeros((4, 100), int)
        for r in range(4):
            others = [i for i in range(4) if i != r]
            tr = x[others].reshape(3 * 100, -1)
            mu = tr.mean(0)
            trc = tr - mu
            te = x[r] - mu
            if dim:
                _, _, vt = np.linalg.svd(trc, full_matrices=False)
                b = vt[:dim].T
                trc, te = trc @ b, te @ b
            cents = trc.reshape(3, 100, -1).mean(0)
            cents /= np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9
            te = te / (np.linalg.norm(te, axis=1, keepdims=True) + 1e-9)
            pred[r] = (te @ cents.T).argmax(1)
        agree = np.all(pred == pred[:1], axis=0)
        vals, cnt = np.unique(pred[0], return_counts=True)
        print(f'嵌入 dim={dim:<4d} 4/4={int(agree.sum()):3d} '
              f'一致且互不重复={int((agree & np.isin(pred[0], vals[cnt == 1])).sum()):3d}', flush=True)


if __name__ == '__main__':
    main()
