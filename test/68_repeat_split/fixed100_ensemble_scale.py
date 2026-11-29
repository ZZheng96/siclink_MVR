"""共激活集合规模与判定规则扫描，均配同边际置换对照。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixed100_unit_presence import load  # noqa: E402

K, U = 100, 134


def m(bit):
    return int((np.maximum(bit.sum(0), 4 - bit.sum(0)) >= 3).sum()), int(np.all(bit == bit[:1], 0).sum())


def null_of(bit, rng, n=200):
    a, b = [], []
    for _ in range(n):
        p = np.stack([bit[r][rng.permutation(K)] for r in range(4)])
        x, y = m(p)
        a.append(x)
        b.append(y)
    return float(np.mean(a)), float(np.mean(b))


if __name__ == '__main__':
    c = np.stack([load(r) for r in range(1, 5)]).sum(2)
    fire = c >= 1
    rng = np.random.default_rng(0)
    sel = [98]
    rows = []
    for step in range(14):
        best = None
        for j in range(U):
            if j in sel:
                continue
            v = fire[:, :, sel + [j]].mean(2)
            b = v > 0.5
            if not np.all((b.mean(1) >= 0.3) & (b.mean(1) <= 0.7)):
                continue
            n3 = int(np.all(b[:3] == b[:1], 0).sum())
            if best is None or n3 > best[0]:
                best = (n3, j)
        if best is None:
            break
        sel.append(best[1])
        v = fire[:, :, sel].mean(2)
        for rule, b in (('过半', v > 0.5), ('全放', v >= 1), ('任意', v > 0)):
            n3, n4 = m(b)
            if not np.all((b.mean(1) >= 0.3) & (b.mean(1) <= 0.7)):
                continue
            mu3, mu4 = null_of(b, rng)
            rows.append((n3, n4, len(sel), rule, mu3, mu4))
    rows.sort(reverse=True)
    print('3/4 4/4 集合大小 规则 置换3/4 置换4/4')
    for r in rows[:12]:
        print(f'{r[0]:3d} {r[1]:3d} {r[2]:3d} {r[3]} {r[4]:6.1f} {r[5]:6.1f}')
