"""Bottom level: within one session, do the 4 repeats of a glyph cluster together?

For every mouse/session the four repeats (2748 trials each) are pooled and each trial
retrieves its nearest neighbour among the other 10,991 trials.  A trial is consistent
when that neighbour is one of the same glyph's other three repeats.  Reports trial R@1
per repeat and how many glyphs get 4/4, 3/4 ... consistent trials.

Features: 50 ms production MLP penultimate (3 seeds averaged).  The model saw repeats
1-3 during training, so repeat 4 is the honest column.
Host RAM: one session at a time, ~200 MB peak.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
DEV = F.H.DEVICE
NAME = 'e53_50e9'
WIDTH = 50
K = B.K
REPEATS = (1, 2, 3, 4)


def normalise(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def nn_correct(Z, y):
    """Trial R@1 inside one pooled session."""
    Zn = normalise(Z)
    n = len(Zn)
    ok = np.zeros(n, dtype=bool)
    for a in range(0, n, 512):
        part = Zn[a:a + 512]
        sc = part @ Zn.T
        sc[np.arange(len(part)), a + np.arange(len(part))] = -2
        pred = sc.argmax(1)
        ok[a:a + len(part)] = y[pred] == y[a:a + len(part)]
    return ok


def session_report(m, s):
    zs, ys = [], []
    for r in REPEATS:
        raw, y = B.count_features(m, s, r, WIDTH)
        with np.load(B.OUT / NAME / 'task3' / m / f'session{s}_normalizer.npz') as f:
            x = ((np.log1p(np.maximum(raw, 0)) - f['mean']) / f['scale']).astype(np.float32)
        xt = torch.from_numpy(x).to(DEV)
        per_seed = []
        for seed in B.SEEDS:
            model = B.load_classifier(B.checkpoint_path(B.OUT / NAME, 'task3', m, seed), device=DEV)
            model.eval()
            grab = {}
            h = model.network[6].register_forward_hook(
                lambda mod, inp, o, g=grab: g.__setitem__('z', o.detach()))
            with torch.no_grad():
                model(xt)
            h.remove()
            per_seed.append(grab['z'].float().cpu().numpy())
        zs.append(np.mean(per_seed, axis=0))
        ys.append(y)
    Z = np.concatenate(zs)
    y = np.concatenate(ys)
    out = {}
    for tag, Zc in (('global', Z - Z.mean(0)),):
        ok = nn_correct(Zc, y)
        per = [float(ok[i * K:(i + 1) * K].mean()) for i in range(4)]
        # glyph-level counts
        counts = np.zeros(K, dtype=np.int64)
        for i in range(4):
            counts += ok[i * K:(i + 1) * K][np.argsort(y[i * K:(i + 1) * K])]
        dist = {k: int((counts == k).sum()) for k in range(5)}
        out[tag] = dict(per_repeat=per, glyph_dist=dist, trial_r1=float(ok.mean()))
    Zp = Z.copy()
    for i in range(4):
        sl = slice(i * K, (i + 1) * K)
        Zp[sl] -= Zp[sl].mean(0)
    ok = nn_correct(Zp, y)
    per = [float(ok[i * K:(i + 1) * K].mean()) for i in range(4)]
    counts = np.zeros(K, dtype=np.int64)
    for i in range(4):
        counts += ok[i * K:(i + 1) * K][np.argsort(y[i * K:(i + 1) * K])]
    out['domain'] = dict(per_repeat=per, glyph_dist={k: int((counts == k).sum()) for k in range(5)},
                         trial_r1=float(ok.mean()))
    return out


if __name__ == '__main__':
    agg = {'global': np.zeros(5, dtype=np.int64), 'domain': np.zeros(5, dtype=np.int64)}
    rows = []
    for m in B.MICE:
        for s in B.SESSIONS:
            r = session_report(m, s)
            rows.append((m, s, r))
            for tag in ('global', 'domain'):
                agg[tag] += np.array([r[tag]['glyph_dist'][k] for k in range(5)])
            g = r['global']
            print(f'{m} s{s} trialR1 {g["trial_r1"]:.4f} perRepeat '
                  f'{[round(v, 3) for v in g["per_repeat"]]} glyphs 4/4 {g["glyph_dist"][4]} '
                  f'3/4 {g["glyph_dist"][3]} 2/4 {g["glyph_dist"][2]} '
                  f'1/4 {g["glyph_dist"][1]} 0/4 {g["glyph_dist"][0]}', flush=True)
    print('--- totals over 8 sessions (chance trial R1 = 3/10991 = 0.00027) ---')
    for tag in ('global', 'domain'):
        d = agg[tag]
        print(f'{tag}: trial R1 {d.sum() and (d[1] + 2 * d[2] + 3 * d[3] + 4 * d[4]) / (4 * K * 8):.4f} '
              f'glyph 4/4 {d[4]} 3/4 {d[3]} 2/4 {d[2]} 1/4 {d[1]} 0/4 {d[0]}', flush=True)
    for tag in ('global', 'domain'):
        per = np.mean([r[tag]['per_repeat'] for _, _, r in rows], axis=0)
        print(f'{tag} mean per-repeat R1 {np.round(per, 4).tolist()}', flush=True)
