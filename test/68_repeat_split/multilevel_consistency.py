"""Multi-level consistency encoder: low level -> session level -> mouse level -> semantic.

Losses are supervised-contrastive at each data level:
  sem  : same glyph anywhere (including across mice)
  subj : same glyph inside one mouse (across sessions)
  sess : same glyph inside one session (across repeats)
Domain means are subtracted between levels so each level removes one nuisance factor.
Evaluation is retrieval only; no labels are used for fitting the encoder.

Host RAM: train features ~0.2 GB, eval ~0.06 GB, batch activations < 0.1 GB.
The two mice have different unit counts, so the smaller feature vector is zero-padded
to the larger one; each mouse still has its own input adapter.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, T = R.E, R.B, R.F
MICE = B.MICE
SESSIONS = B.SESSIONS
WIDTH = 50
DIM = 512
ZD = 256
TAU = 0.07
EPOCHS = int(os.environ.get('EPOCHS', '30'))
GLYPHS_PER_BATCH = 48
NF = {m: B.UNITS[m] * round(250 / WIDTH) for m in MICE}
MAXF = max(NF.values())


def norm_rows(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def pad(x, m):
    if NF[m] == MAXF:
        return x
    return np.pad(x, ((0, 0), (0, MAXF - NF[m])))


def load_fold(train_repeats, eval_repeat):
    train = {m: [] for m in MICE}
    stats = {}
    for m in MICE:
        for si, s in enumerate(SESSIONS):
            parts = [B.count_features(m, s, r, WIDTH) for r in train_repeats]
            raw = np.concatenate([p[0] for p in parts])
            yy = np.concatenate([p[1] for p in parts])
            z = np.log1p(np.maximum(raw, 0))
            mu, sd = z.mean(0), np.maximum(z.std(0), 1e-5)
            stats[(m, s)] = (mu, sd)
            for k, r in enumerate(train_repeats):
                sl = slice(k * B.K, (k + 1) * B.K)
                train[m].append(dict(dom=MICE.index(m) * 4 + si,
                                     x=pad(((z[sl] - mu) / sd).astype(np.float32), m),
                                     y=yy[sl].astype(np.int64)))
    ev = []
    for m in MICE:
        for si, s in enumerate(SESSIONS):
            raw, y = B.count_features(m, s, eval_repeat, WIDTH)
            mu, sd = stats[(m, s)]
            x = pad(((np.log1p(np.maximum(raw, 0)) - mu) / sd).astype(np.float32), m)
            ev.append(dict(mouse=MICE.index(m), dom=MICE.index(m) * 4 + si,
                           x=x, y=y.astype(np.int64)))
    return train, ev


def stack_train(train):
    xs, ys, ds, ms, gs = [], [], [], [], []
    for mi, m in enumerate(MICE):
        for blk in train[m]:
            n = len(blk['y'])
            xs.append(blk['x'])
            ys.append(blk['y'])
            ds.append(np.full(n, blk['dom'], dtype=np.int64))
            ms.append(np.full(n, mi, dtype=np.int64))
            gs.append(blk['y'])
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(ds),
            np.concatenate(ms), np.concatenate(gs))


class MultiLevel(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapters = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(MAXF, DIM), nn.LayerNorm(DIM), nn.SiLU(),
                             nn.Dropout(0.2))
            for m in MICE})
        self.head = nn.Sequential(nn.Linear(DIM, ZD), nn.LayerNorm(ZD))
        self.class_w = nn.Parameter(torch.randn(B.K, ZD) * 0.02)
        self.cls = nn.Linear(DIM, B.K)
        self.register_buffer('dom_mean', torch.zeros(8, DIM))
        self.register_buffer('mouse_mean', torch.zeros(len(MICE), DIM))
        self.register_buffer('z_mean', torch.zeros(ZD))

    def forward(self, x, mi, dom):
        h0 = torch.zeros(len(x), DIM, device=x.device)
        for k, m in enumerate(MICE):
            sel = mi == k
            if sel.any():
                h0[sel] = self.adapters[m](x[sel])
        h1 = h0 - self.dom_mean[dom]
        h2 = h1 - self.mouse_mean[mi]
        hz = self.head(h2)
        if self.training:
            with torch.no_grad():
                self.z_mean.mul_(0.9).add_(0.1 * hz.mean(0))
        z = F.normalize(hz - self.z_mean, dim=1)
        return h0, h1, h2, z


def supcon(z, group, mask, tau=TAU):
    sim = z @ z.t() / tau
    sim.fill_diagonal_(-1e4)
    pos = (group[:, None] == group[None, :]) & mask
    pos.fill_diagonal_(False)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    cnt = pos.sum(1)
    loss = -(logp * pos).sum(1) / cnt.clamp_min(1)
    return loss[cnt > 0].mean()


def spread(z):
    return torch.cdist(z, z).pow(2).mean().clamp_min(1e-6).log()


@torch.no_grad()
def estimate_means(model, x, mi, dom):
    model.eval()
    sums = torch.zeros(8, DIM, device=x.device)
    cnt = torch.zeros(8, device=x.device)
    for a in range(0, len(x), 4096):
        n = min(4096, len(x) - a)
        sl = slice(a, a + n)
        h0 = torch.zeros(n, DIM, device=x.device)
        for k, m in enumerate(MICE):
            sel = mi[sl] == k
            if sel.any():
                h0[sel] = model.adapters[m](x[sl][sel])
        sums.index_add_(0, dom[sl], h0)
        cnt.index_add_(0, dom[sl], torch.ones(len(h0), device=x.device))
    dom_mean = sums / cnt.clamp_min(1)[:, None]
    sums_m = torch.zeros(len(MICE), DIM, device=x.device)
    cnt_m = torch.zeros(len(MICE), device=x.device)
    for a in range(0, len(x), 4096):
        n = min(4096, len(x) - a)
        sl = slice(a, a + n)
        h0 = torch.zeros(n, DIM, device=x.device)
        for k, m in enumerate(MICE):
            sel = mi[sl] == k
            if sel.any():
                h0[sel] = model.adapters[m](x[sl][sel])
        h1 = h0 - dom_mean[dom[sl]]
        sums_m.index_add_(0, mi[sl], h1)
        cnt_m.index_add_(0, mi[sl], torch.ones(len(h1), device=x.device))
    return dom_mean, sums_m / cnt_m.clamp_min(1)[:, None]


def train_model(train, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    x, y, dom, mi, g = (torch.from_numpy(v) for v in stack_train(train))
    model = MultiLevel().cuda()
    x, y, dom, mi = x.cuda(), y.cuda(), dom.cuda(), mi.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    rows_of = {}
    for i, gy in enumerate(y.tolist()):
        rows_of.setdefault(gy, []).append(i)
    keys = np.array(sorted(rows_of))
    for ep in range(EPOCHS):
        model.dom_mean, model.mouse_mean = estimate_means(model, x, mi, dom)
        model.train()
        perm = np.random.permutation(keys)
        tot, nb = 0.0, 0
        ce_sum = 0.0
        for a in range(0, len(perm), GLYPHS_PER_BATCH):
            gs = perm[a:a + GLYPHS_PER_BATCH].tolist()
            rows = torch.tensor([i for gy in gs for i in rows_of[gy]],
                                dtype=torch.long, device='cuda')
            xb = x[rows]
            _, _, h2b, z = model(xb, mi[rows], dom[rows])
            grp = y[rows]
            sess_mask = dom[rows][:, None] == dom[rows][None, :]
            subj_mask = mi[rows][:, None] == mi[rows][None, :]
            all_mask = torch.ones_like(sess_mask, dtype=torch.bool)
            logits = model.cls(h2b)
            l_ce = F.cross_entropy(logits, grp, label_smoothing=0.05)
            l_sem = supcon(z, grp, all_mask)
            l_ses = supcon(z, grp, sess_mask)
            l_sub = supcon(z, grp, subj_mask)
            loss = l_ce
            if ep >= 8 and os.environ.get('CE_ONLY') != '1':
                loss = (l_ce + 0.1 * (l_sem + l_ses + l_sub) + 0.02 * spread(z))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ep % 10 == 0 and nb == 0:
                gA = sum(float(p.grad.norm()) for p in model.adapters.parameters()
                         if p.grad is not None)
                gH = sum(float(p.grad.norm()) for p in model.head.parameters()
                         if p.grad is not None)
                with torch.no_grad():
                    sim = z @ z.t()
                    print(f'    ce {float(l_ce):.2f} sem {float(l_sem):.2f} '
                          f'ses {float(l_ses):.2f} sub {float(l_sub):.2f} '
                          f'sim mean {float(sim.mean()):.3f} max {float(sim.max()):.3f} '
                          f'gradW {float(model.cls.weight.grad.norm()):.2e} '
                          f'gradA {gA:.2e} gradH {gH:.2e}', flush=True)
            opt.step()
            tot += float(loss)
            ce_sum += float(l_ce)
            nb += 1
        sched.step()
        print(f'  epoch {ep + 1}/{EPOCHS} loss {tot / nb:.4f} ce {ce_sum / nb:.4f}', flush=True)
    model.dom_mean, model.mouse_mean = estimate_means(model, x, mi, dom)
    return model


@torch.no_grad()
def eval_levels(model, ev):
    model.eval()
    outs = {'h0': [], 'h1': [], 'h2': [], 'z': []}
    logits_all, ys = [], []
    for blk in ev:
        order = np.argsort(blk['y'])
        x = torch.from_numpy(blk['x'][order]).cuda()
        mi = torch.full((len(x),), blk['mouse'], dtype=torch.long, device='cuda')
        dom = torch.full((len(x),), blk['dom'], dtype=torch.long, device='cuda')
        h0, h1, h2, z = model(x, mi, dom)
        for k, v in (('h0', h0), ('h1', h1), ('h2', h2), ('z', z)):
            outs[k].append(v.cpu().numpy().astype(np.float32))
        logits_all.append(model.cls(h2).cpu().numpy())
        ys.append(blk['y'][order])
    return ({k: np.concatenate(v) for k, v in outs.items()}, np.concatenate(ys),
            np.concatenate(logits_all))


def report(feats, y):
    g = B.K
    idx = np.arange(len(y)).reshape(8, g).T
    for name, Z in feats.items():
        Zn = norm_rows(Z - Z.mean(0))
        within = []
        for a in range(0, g, 256):
            sub = Zn[idx[a:a + 256]]
            gram = np.einsum('bik,bjk->bij', sub, sub)
            within.append(gram[:, ~np.eye(8, dtype=bool)].mean())
        rng = np.random.default_rng(0)
        pa, pb = rng.integers(0, len(Zn), 200000), rng.integers(0, len(Zn), 200000)
        ok = pa // g != pb // g
        between = float(np.mean(np.einsum('ij,ij->i', Zn[pa[ok]], Zn[pb[ok]])))
        pos, ranks = 0, []
        for a in range(0, len(Zn), 512):
            part = Zn[a:a + 512]
            sc = part @ Zn.T
            r = np.arange(len(part))
            sc[r, a + r] = -2
            gg = (a + r) % g
            same = (np.arange(len(Zn))[None] % g) == gg[:, None]
            sib = np.where(same, sc, -2).max(1)
            other = np.where(same, -2, sc).max(1)
            pos += int((sib > other).sum())
            ranks.append((sc > sib[:, None]).sum(1) + 1)
        ranks = np.concatenate(ranks)
        c1 = norm_rows(np.stack([Zn[i * g:(i + 1) * g] for i in range(4)]).mean(0))
        c2 = norm_rows(np.stack([Zn[i * g:(i + 1) * g] for i in range(4, 8)]).mean(0))
        cross = float(np.mean((c1 @ c2.T).argmax(1) == np.arange(g)))
        print(f'{name:4s} within {float(np.mean(within)):+.4f} between {between:+.4f} '
              f'sibR1 {pos / len(Zn):.3f} rankMed {int(np.median(ranks))} '
              f'crossMouse {cross:.4f}', flush=True)


def main(train_repeats, eval_repeat):
    t0 = time.time()
    train, ev = load_fold(train_repeats, eval_repeat)
    n = sum(len(b['y']) for m in MICE for b in train[m])
    print(f'data {time.time() - t0:.0f}s train {n} rows', flush=True)
    model = train_model(train)
    print(f'trained {time.time() - t0:.0f}s', flush=True)
    feats, y, logits = eval_levels(model, ev)
    report(feats, y)
    ok = logits.argmax(1) == y
    print(f'cosine top1 hits {int(ok.sum())} unique {len(set(y[ok].tolist()))}', flush=True)
    print(f'seconds {time.time() - t0:.0f}', flush=True)


if __name__ == '__main__':
    tr = tuple(int(v) for v in sys.argv[1].split(',')) if len(sys.argv) > 1 else (1, 2)
    ev = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    main(tr, ev)
