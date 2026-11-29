"""跨 6 个训练配置、3 个种子的 logits 集成，再做 100 候选一对一分配。"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, GLYPHS = 'mice1', 1, np.arange(100)
CONFIGS = ['e53_10e7', 'e53_25e12', 'e53_50e9', 'v5_125e7', 'v5_250e7', 'v5_50e7']
WIDTH = {'e53_10e7': 10, 'e53_25e12': 25, 'e53_50e9': 50,
         'v5_125e7': 125, 'v5_250e7': 250, 'v5_50e7': 50}
CACHE = Path(tempfile.gettempdir()) / 'siclink_logits_ensemble.npz'
DEV = F.H.DEVICE


def logits(name, rep):
    raw = F.counts(M, S, rep, WIDTH[name])
    with np.load(B.OUT / name / 'task3' / M / f'session{S}_normalizer.npz') as f:
        x = ((np.log1p(np.maximum(raw, 0)) - f['mean']) / f['scale']).astype(np.float32)
    y = F.labels(M, S, rep)
    rows = [int(np.where(y == g)[0][0]) for g in GLYPHS]
    out = []
    for seed in B.SEEDS:
        model = B.load_classifier(B.checkpoint_path(B.OUT / name, 'task3', M, seed), device=DEV)
        out.append(B.predict_logits(model, x, device=DEV)[rows][:, GLYPHS])
    return np.mean(out, axis=0)


def per_class(a):
    return (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-9)


def assign(m):
    pred = np.zeros((4, 100), int)
    for r in range(4):
        row, col = linear_sum_assignment(-per_class(m[r]))
        pred[r, row] = col
    return int(np.all(pred == pred[:1], axis=0).sum())


if __name__ == '__main__':
    if CACHE.exists():
        z = np.load(CACHE)
        mats = z['mats']
    else:
        mats = np.zeros((len(CONFIGS), 4, 100, 100), np.float32)
        for i, name in enumerate(CONFIGS):
            for r in (1, 2, 3, 4):
                mats[i, r - 1] = logits(name, r)
            print(f'  {name} done', flush=True)
        np.savez(CACHE, mats=mats)
    for i, name in enumerate(CONFIGS):
        print(f'{name:10s} 4/4={assign(mats[i])}', flush=True)
    print('全集成 4/4=', assign(mats.mean(0)))
    for drop in range(len(CONFIGS)):
        keep = [i for i in range(len(CONFIGS)) if i != drop]
        print(f'去掉 {CONFIGS[drop]:10s} 集成 4/4={assign(mats[keep].mean(0))}', flush=True)
