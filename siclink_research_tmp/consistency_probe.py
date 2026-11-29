"""Consistency baseline (CPU only): do the 8 held-out (repeat 4) trials of one glyph
share a feature direction, and does that direction transfer across mice?

Penultimate features of the four production runs (trained on repeats 1-3) are cached
once.  Two views are reported:
  * global centering   -> within/between cosine, sibling nearest-neighbour rank;
  * per-domain centering (mouse-day) -> the same, plus cross-mouse centroid matching.
Centering is mandatory: uncentered SiLU features are dominated by one shared offset.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
DEV = 'cpu'
BLOCKS = 8
CACHE = R.HERE.parents[1] / 'siclink_research_tmp' / 'consistency_cache'
CACHE.mkdir(parents=True, exist_ok=True)


def norm_rows(a):
    a = np.asarray(a, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def embed_run(name, width):
    path = CACHE / f'{name}.npy'
    if path.exists():
        return np.load(path)
    out = []
    for m in B.MICE:
        root = B.OUT / name
        for s in B.SESSIONS:
            raw = F.counts(m, s, 4, width)
            with np.load(root / 'task3' / m / f'session{s}_normalizer.npz') as f:
                x = B.apply_session_normalizer(raw, (f['mean'], f['scale']))
            xt = torch.from_numpy(x.astype(np.float32))
            per_seed = []
            for seed in B.SEEDS:
                model = B.load_classifier(B.checkpoint_path(root, 'task3', m, seed), device=DEV)
                model.eval()
                grab = {}
                handle = model.network[6].register_forward_hook(
                    lambda mod, inp, o, g=grab: g.__setitem__('z', o.detach()))
                with torch.no_grad():
                    model(xt)
                handle.remove()
                per_seed.append(grab['z'].float().numpy())
            out.append(np.mean(per_seed, axis=0))
    out = np.concatenate(out)
    np.save(path, out)
    return out


def core(Zn, tag):
    n, g = len(Zn), B.K
    idx = np.arange(n).reshape(BLOCKS, g).T
    within = []
    for a in range(0, g, 256):
        sub = Zn[idx[a:a + 256]]
        gram = np.einsum('bik,bjk->bij', sub, sub)
        within.append(gram[:, ~np.eye(BLOCKS, dtype=bool)].mean())
    within = float(np.mean(within))
    rng = np.random.default_rng(0)
    pa = rng.integers(0, n, 400000)
    pb = rng.integers(0, n, 400000)
    ok = pa // g != pb // g
    between = float(np.mean(np.einsum('ij,ij->i', Zn[pa[ok]], Zn[pb[ok]])))
    rank1, ranks, margins = 0, [], []
    for a in range(0, n, 512):
        part = Zn[a:a + 512]
        sc = part @ Zn.T
        rows = np.arange(len(part))
        sc[rows, a + rows] = -2.0
        gg = (a + rows) // g
        same = (np.arange(n)[None] // g) == gg[:, None]
        sib = np.where(same, sc, -2.0)
        best = sib.max(1)
        rank1 += int((sib.argmax(1) // g == gg).sum())
        ranks.append((sc > best[:, None]).sum(1) + 1)
        margins.append(best - np.where(same, -2.0, sc).max(1))
    ranks, margins = np.concatenate(ranks), np.concatenate(margins)
    print(f'{tag:24s} within {within:.5f} between {between:.5f} gap {within - between:+.5f} '
          f'sibR1 {rank1 / n:.3f} rankMed {int(np.median(ranks))} '
          f'marginMed {np.median(margins):.4f}', flush=True)


def cross_mouse(Zn, tag):
    g = B.K
    c1 = norm_rows(np.stack([Zn[i * g:(i + 1) * g] for i in range(4)]).mean(0))
    c2 = norm_rows(np.stack([Zn[i * g:(i + 1) * g] for i in range(4, 8)]).mean(0))
    cs = c1 @ c2.T
    top1 = float(np.mean(cs.argmax(1) == np.arange(g)))
    top5 = float(np.mean([i in np.argsort(-cs[i])[:5] for i in range(g)]))
    print(f'{tag:24s} crossMouse top1 {top1:.4f} top5 {top5:.4f}', flush=True)


def per_domain_center(Z):
    Zd = Z.astype(np.float64)
    for i in range(BLOCKS):
        sl = slice(i * B.K, (i + 1) * B.K)
        Zd[sl] -= Zd[sl].mean(0)
    return Zd


if __name__ == '__main__':
    t0 = time.time()
    feats = {name: embed_run(name, width) for name, width, _ in F.RUNS}
    print(f'features {time.time() - t0:.0f}s', flush=True)
    variants = (('50ms penultimate', feats['e53_50e9']),
                ('4-run concat', np.concatenate([feats[n] for n, _, _ in F.RUNS], axis=1)))
    for tag, Z in variants:
        core(norm_rows(Z.astype(np.float64) - Z.mean(0)), tag + ' global')
        Zd = norm_rows(per_domain_center(Z))
        core(Zd, tag + ' domain')
        cross_mouse(Zd, tag + ' domain')
    print(f'seconds {time.time() - t0:.0f}', flush=True)
