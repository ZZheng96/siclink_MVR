"""Production-model embeddings on the same 100-glyph m1s1 probe.

Extracts the 50 ms run penultimate (512-d) and logits (2748-d), then does the same
leave-one-repeat nearest-centroid test (100 classes, chance 1%).  Repeat 4 is the only
fold the production model never saw.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
M, S, NG, SEED, NAME = 'mice1', 1, 100, 0, 'e53_50e9'
DEV = F.H.DEVICE


def extract(rep):
    raw = F.counts(M, S, rep, 50)
    y = F.labels(M, S, rep)
    with np.load(B.OUT / NAME / 'task3' / M / f'session{S}_normalizer.npz') as f:
        x = ((np.log1p(np.maximum(raw, 0)) - f['mean']) / f['scale']).astype(np.float32)
    xt = torch.from_numpy(x).to(DEV)
    pens, logs = [], []
    for seed in B.SEEDS:
        model = B.load_classifier(B.checkpoint_path(B.OUT / NAME, 'task3', M, seed), device=DEV)
        model.eval()
        grab = {}
        h = model.network[6].register_forward_hook(
            lambda mod, inp, o, g=grab: g.__setitem__('z', o.detach()))
        with torch.no_grad():
            model(xt)
        h.remove()
        pens.append(grab['z'].float().cpu().numpy())
        logs.append(B.predict_logits(model, x, device=DEV))
    return np.mean(pens, 0), np.mean(logs, 0), y


def evaluate(Z, y, rep, row_center=True):
    classes = np.unique(y)
    accs = []
    for r in range(4):
        tr, te = rep != r, rep == r
        Ztr, Zte = Z[tr].astype(np.float64), Z[te].astype(np.float64)
        mu = Ztr.mean(0)
        Ztr, Zte = Ztr - mu, Zte - mu
        if row_center:
            Ztr = Ztr - Ztr.mean(1, keepdims=True)
            Zte = Zte - Zte.mean(1, keepdims=True)
        nz = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        cents = nz(np.stack([Ztr[y[tr] == c].mean(0) for c in classes]))
        pred = np.argmax(nz(Zte) @ cents.T, 1)
        accs.append(float(np.mean(pred == np.searchsorted(classes, y[te]))))
    return accs


def main():
    keep = np.random.default_rng(SEED).choice(B.K, NG, replace=False)
    P, L, Y = [], [], []
    for r in (1, 2, 3, 4):
        p, l, y = extract(r)
        sel = np.isin(y, keep)
        P.append(p[sel]); L.append(l[sel]); Y.append(y[sel])
    P, L, Y = np.concatenate(P), np.concatenate(L), np.concatenate(Y)
    o = np.argsort(Y, kind='stable')
    P, L, Y = P[o], L[o], Y[o]
    rep = np.arange(len(Y)) % 4
    for name, Z in (('penultimate512', P), ('logits2748', L)):
        for rc in (True, False):
            accs = evaluate(Z, Y, rep, row_center=rc)
            print(f'{name:16s} row_center={rc} per-fold {np.round(accs, 3).tolist()} '
                  f'mean {np.mean(accs):.3f}', flush=True)


if __name__ == '__main__':
    main()
