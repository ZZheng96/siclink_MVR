"""Per-run / per-seed top1 for one fold, to size the headroom of the base models."""
import sys
import time

import numpy as np

sys.path.insert(0, r'd:\WORK\siclink\test\68_repeat_split')
import r4_learned_fusion as R

E, B, F = R.E, R.B, R.F
dev = F.H.DEVICE


def run_logits(out, name, width, m, s, r):
    root = out / name
    folder = root / 'task3' / m
    raw = F.counts(m, s, r, width)
    with np.load(folder / f'session{s}_normalizer.npz') as f:
        x = B.apply_session_normalizer(raw, (f['mean'], f['scale']))
    out_lg = []
    for seed in B.SEEDS:
        model = B.load_classifier(B.checkpoint_path(root, 'task3', m, seed), device=dev)
        out_lg.append(B.predict_logits(model, x, device=dev))
    return np.stack(out_lg)


def analyse(r, out, tag):
    t0 = time.time()
    runs = list(F.RUNS)
    blocks = []
    for m in B.MICE:
        for s in B.SESSIONS:
            blocks.append((F.labels(m, s, r),
                           [run_logits(out, name, width, m, s, r) for name, width, _ in runs]))
    y = np.concatenate([b[0] for b in blocks])
    run_pred = [[] for _ in runs]
    seed_pred = [[] for _ in range(len(runs) * len(B.SEEDS))]
    for _, lgs in blocks:
        for k, lg in enumerate(lgs):
            run_pred[k].append(lg.mean(0).argmax(1))
            for i in range(len(B.SEEDS)):
                seed_pred[k * len(B.SEEDS) + i].append(lg[i].argmax(1))
    tr = np.stack([np.concatenate(v) for v in run_pred])
    ts = np.stack([np.concatenate(v) for v in seed_pred])

    def show(t, pred):
        ok = pred == y
        print(f'{tag} {t:26s} hits {ok.sum():5d} unique {len(set(y[ok].tolist())):4d}', flush=True)

    for i, (name, _, _) in enumerate(runs):
        show(f'run {name}', tr[i])
    for i in range(len(ts)):
        show(f'seed {i}', ts[i])
    show('oracle over 4 runs', np.where((tr == y).any(0), y, tr[0]))
    show('oracle over 12 seeds', np.where((ts == y).any(0), y, ts[0]))
    print(f'{tag} seconds {time.time() - t0:.0f}', flush=True)


if __name__ == '__main__':
    analyse(4, B.OUT, 'R4')
    analyse(3, R.DEV, 'R3')
