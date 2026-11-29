"""Consistency metrics on held-out repeat 4 (8 trials/glyph, 2 mice x 4 sessions).

Two representations: the 50 ms MLP penultimate (512-d) and its 2748-d logits.
Sibling R@1 is the fraction of trials whose best same-glyph score beats the best
other-glyph score (the earlier version of this check was tautological).

Host RAM estimate: features 0.05-0.25 GB, float32 cosine workspace < 1 GB.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
DEV = F.H.DEVICE
WIDTH = 50
BLOCKS = 8
CACHE = R.HERE.parents[1] / 'siclink_research_tmp' / 'consistency_cache'
CACHE.mkdir(parents=True, exist_ok=True)


def norm_rows(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def embed_pen(name='e53_50e9'):
    path = CACHE / f'{name}.npy'
    if path.exists():
        return np.load(path)
    out = []
    for m in B.MICE:
        for s in B.SESSIONS:
            raw = F.counts(m, s, 4, WIDTH)
            with np.load(B.OUT / name / 'task3' / m / f'session{s}_normalizer.npz') as f:
                x = B.apply_session_normalizer(raw, (f['mean'], f['scale']))
            xt = torch.from_numpy(x.astype(np.float32)).to(DEV)
            per_seed = []
            for seed in B.SEEDS:
                model = B.load_classifier(B.checkpoint_path(B.OUT / name, 'task3', m, seed),
                                          device=DEV)
                model.eval()
                grab = {}
                h = model.network[6].register_forward_hook(
                    lambda mod, inp, o, g=grab: g.__setitem__('z', o.detach()))
                with torch.no_grad():
                    model(xt)
                h.remove()
                per_seed.append(grab['z'].float().cpu().numpy())
            out.append(np.mean(per_seed, axis=0).astype(np.float32))
    out = np.concatenate(out)
    np.save(path, out)
    return out


def embed_logits(name='e53_50e9'):
    path = CACHE / f'logits_{name}.npy'
    if path.exists():
        return np.load(path)
    out = []
    for m in B.MICE:
        for s in B.SESSIONS:
            raw = F.counts(m, s, 4, WIDTH)
            with np.load(B.OUT / name / 'task3' / m / f'session{s}_normalizer.npz') as f:
                x = B.apply_session_normalizer(raw, (f['mean'], f['scale']))
            per_seed = []
            for seed in B.SEEDS:
                model = B.load_classifier(B.checkpoint_path(B.OUT / name, 'task3', m, seed),
                                          device=DEV)
                per_seed.append(B.predict_logits(model, x, device=DEV))
            out.append(np.mean(per_seed, axis=0).astype(np.float32))
    out = np.concatenate(out)
    np.save(path, out)
    return out


def metrics(Zn, tag, cross=False):
    n, g = len(Zn), B.K
    idx = np.arange(n).reshape(BLOCKS, g).T
    within = []
    for a in range(0, g, 256):
        sub = Zn[idx[a:a + 256]]
        gram = np.einsum('bik,bjk->bij', sub, sub)
        within.append(gram[:, ~np.eye(BLOCKS, dtype=bool)].mean())
    within = float(np.mean(within))
    rng = np.random.default_rng(0)
    pa = rng.integers(0, n, 200000)
    pb = rng.integers(0, n, 200000)
    ok = pa // g != pb // g
    between = float(np.mean(np.einsum('ij,ij->i', Zn[pa[ok]], Zn[pb[ok]])))
    pos, ranks, margins = 0, [], []
    for a in range(0, n, 512):
        part = Zn[a:a + 512]
        sc = part @ Zn.T
        rows = np.arange(len(part))
        sc[rows, a + rows] = -2.0
        gg = (a + rows) % g
        same = (np.arange(n)[None] % g) == gg[:, None]
        sib_best = np.where(same, sc, -2.0).max(1)
        other_best = np.where(same, -2.0, sc).max(1)
        margin = sib_best - other_best
        margins.append(margin)
        pos += int((margin > 0).sum())
        ranks.append((sc > sib_best[:, None]).sum(1) + 1)
    ranks, margins = np.concatenate(ranks), np.concatenate(margins)
    line = (f'{tag:30s} within {within:+.4f} between {between:+.4f} '
            f'gap {within - between:+.4f} sibR1 {pos / n:.3f} '
            f'rankMed {int(np.median(ranks))} marginMed {np.median(margins):+.4f} '
            f'P(margin>0.01) {float((margins > 0.01).mean()):.3f}')
    print(line, flush=True)
    if cross:
        c1 = norm_rows(np.stack([Zn[i * g:(i + 1) * g] for i in range(4)]).mean(0))
        c2 = norm_rows(np.stack([Zn[i * g:(i + 1) * g] for i in range(4, 8)]).mean(0))
        cs = c1 @ c2.T
        top1 = float(np.mean(cs.argmax(1) == np.arange(g)))
        print(f'{"":30s} crossMouse centroid top1 {top1:.4f}', flush=True)


def report(Z, tag):
    # file rows follow each block's own target order, so reorder by glyph id first
    zs = []
    for b, (m, s) in enumerate([(m, s) for m in B.MICE for s in B.SESSIONS]):
        with np.load(B.SPLIT / m / f'session{s}_repeat4.npz') as f:
            o = np.argsort(f['target'])
        zs.append(Z[b * B.K:(b + 1) * B.K][o])
    Z = np.concatenate(zs)
    metrics(norm_rows(Z - Z.mean(0)), tag + ' global')
    Zd = Z.copy()
    for i in range(BLOCKS):
        sl = slice(i * B.K, (i + 1) * B.K)
        Zd[sl] -= Zd[sl].mean(0)
    metrics(norm_rows(Zd), tag + ' domain', cross=True)


if __name__ == '__main__':
    t0 = time.time()
    pen = embed_pen()
    report(pen, '50ms penultimate')
    logits = embed_logits()
    report(logits, '50ms logits')
    print(f'seconds {time.time() - t0:.0f}', flush=True)
