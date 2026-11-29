"""Probe: can a wider / longer / lightly augmented MLP beat the production 50 ms run?

Train on repeats 1-2 of all four sessions and evaluate repeat 3 (dev fold).  The
production e53_50e9 control is reproduced with the same features and schedule so
the harness is calibrated before any R4 training is attempted.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r'd:\WORK\siclink')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'test' / '68_repeat_split'))

import r4_learned_fusion as R

from src.neural import SpikeClassifier, SpikeTemporalClassifier

E, B, F = R.E, R.B, R.F
DEV = F.H.DEVICE
WIDTH = 50
BINS = round(250 / WIDTH)


def fold_data(m, r_train):
    xs, ys, norm = [], [], {}
    for s in B.SESSIONS:
        parts = [B.count_features(m, s, t, WIDTH) for t in range(1, r_train)]
        raw = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        z = np.log1p(np.maximum(raw, 0))
        mu, sd = z.mean(0), np.maximum(z.std(0), 1e-5)
        norm[s] = (mu, sd)
        xs.append(((z - mu) / sd).astype(np.float32))
        ys.append(y.astype(np.int64))
    return np.concatenate(xs), np.concatenate(ys), norm


def block_logits(model, m, r, norm):
    model.eval()
    out = []
    for s in B.SESSIONS:
        raw, y = B.count_features(m, s, r, WIDTH)
        mu, sd = norm[s]
        x = ((np.log1p(np.maximum(raw, 0)) - mu) / sd).astype(np.float32)
        lg = []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                lg.append(model(torch.from_numpy(x[i:i + 512]).to(DEV)).float().cpu().numpy())
        out.append(np.concatenate(lg))
    return out


def evaluate(models, m, r, norm):
    per = [block_logits(md, m, r, norm) for md in models]
    hits, correct = 0, []
    for k, s in enumerate(B.SESSIONS):
        pred = np.mean([p[k] for p in per], axis=0).argmax(1)
        y = F.labels(m, s, r)
        hits += int((pred == y).sum())
        correct.append(y[pred == y])
    return hits, set(np.concatenate(correct).tolist())


def train_one(m, hidden, dropout, epochs, seed, aug, lr=3e-4, wd=1e-3, schedule='const',
              arch='mlp'):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x, y, norm = fold_data(m, 3)
    nf = x.shape[1]
    drop = 0.35 if (m == 'mice2' and WIDTH != 250) else dropout
    if arch == 'temporal':
        model = SpikeTemporalClassifier(nf, B.UNITS[m], BINS, B.K, hidden, drop,
                                        apply_log=False).to(DEV)
    else:
        model = SpikeClassifier(nf, B.K, hidden, drop, apply_log=False).to(DEV)
    model.feature_mean.zero_()
    model.feature_scale.fill_(1.)
    xb_all = torch.from_numpy(x).to(DEV)
    yb_all = torch.from_numpy(y).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = None
    if schedule == 'cos':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y), device=DEV, generator=gen)
        total = 0.0
        for ix in perm.split(256):
            bx, by = xb_all[ix], yb_all[ix]
            if aug:
                bx = bx + 0.05 * torch.randn(bx.shape, device=DEV, generator=gen)
                bx = bx * (torch.rand(bx.shape, device=DEV, generator=gen) > 0.05).float()
            loss = torch.nn.functional.cross_entropy(model(bx).float(), by, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss) * len(ix)
        if sched is not None:
            sched.step()
    return model, norm


def main():
    torch.set_num_threads(4)
    configs = (
        ('control_512e9', dict(hidden=512, dropout=0.2, epochs=9, aug=False)),
        ('temporal_512e9', dict(hidden=512, dropout=0.2, epochs=9, aug=False, arch='temporal')),
        ('temporal_512e20', dict(hidden=512, dropout=0.2, epochs=20, aug=False, arch='temporal')),
    )
    t0 = time.time()
    for tag, cfg in configs:
        total_h, glyphs = 0, set()
        for m in B.MICE:
            models, norm = [], None
            for seed in (42, 202, 777):
                model, norm = train_one(m, seed=seed, **cfg)
                models.append(model)
            hits, correct = evaluate(models, m, 3, norm)
            total_h += hits
            glyphs |= correct
            print(f'  {tag} {m} ensemble hits {hits} unique {len(correct)} '
                  f'{time.time() - t0:.0f}s', flush=True)
        print(f'{tag:14s} R3 hits {total_h} unique {len(glyphs)} ({time.time() - t0:.0f}s)',
              flush=True)


if __name__ == '__main__':
    main()
