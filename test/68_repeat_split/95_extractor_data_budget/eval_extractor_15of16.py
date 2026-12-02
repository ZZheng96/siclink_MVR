"""Evaluate the 15/16 extractor on the c100 target (m1s1 R4) with the same readout.

Old extractor : repeat_bench_v1 models, trained on repeat1-3 of every session.
New extractor : data/derived/c100_loo_v1, trained on 15/16 mice1 blocks (all but
                m1s1 repeat4) and all 16 mice2 blocks.
Both are evaluated with the identical 3-bank (3-seed) shrinkage-LDA soup on the
same 100 c0-c99 classes, so the only difference is the extractor.
"""
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:/WORK/siclink")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test/68_repeat_split"))
sys.path.insert(0, str(ROOT / "test/68_repeat_split/panel_v2"))

import c100_core as C  # noqa: E402
import r4_benchmark as B  # noqa: E402
from src.final import apply_session_normalizer, checkpoint_path  # noqa: E402
from src.neural import load_classifier  # noqa: E402

K = 100
SESS = (0, 1, 2, 3)
SEEDS = (42, 202, 777)
WIDTH = 50
SPLIT = ROOT / "data/derived/repeat_split_v1"
NEW = ROOT / "data/derived/c100_loo_v1"
OLD = ROOT / "data/derived/repeat_bench_v1/e53_50e9"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAMS = (0.7, 0.85, 0.95)
ALPHAS = (0.0, 0.25)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def counts(mouse, s, r):
    with np.load(SPLIT / mouse / f"session{s+1}_repeat{r+1}.npz", allow_pickle=False) as z:
        ev = SimpleNamespace(spike_samples=z["spike_samples"], unit_index=z["unit_index"],
                             trial_ptr=z["trial_ptr"], n_units=B.UNITS[mouse],
                             sample_rate_hz=30000, window_ms=250)
        y = z["target"].astype(np.int64)
        x = B.trial_count_features(ev, WIDTH)
    order = np.argsort(y, kind="stable")
    return x[order[np.searchsorted(y[order], np.arange(K))]]


def hidden(run, mouse):
    out = np.zeros((3, 4, 4, K, 512), np.float32)
    for s in SESS:
        for r in range(4):
            raw = counts(mouse, s, r)
            folder = run / "task3" / mouse
            with np.load(folder / f"session{s+1}_normalizer.npz") as f:
                x = apply_session_normalizer(raw, (f["mean"], f["scale"]))
            xt = torch.from_numpy(x.astype(np.float32)).to(DEVICE)
            for si, seed in enumerate(SEEDS):
                model = load_classifier(checkpoint_path(run, "task3", mouse, seed), device=DEVICE)
                with torch.inference_mode():
                    out[si, s, r] = model.network[:-1](xt).float().cpu().numpy()
            print(mouse, s, r, "done", flush=True)
    return out


def soup(F):
    out = {}
    for h in SESS:
        mats = []
        for lam in LAMS:
            for alpha in ALPHAS:
                per_bank = []
                for b in range(F.shape[0]):
                    feats = {s: {r: F[b, s, r].astype(np.float64) for r in range(4)} for s in SESS}
                    train = [feats[s][r] for s in SESS for r in range(4)
                             if not (s == h and r == 3)]
                    X = np.concatenate(train)
                    y = np.tile(np.arange(K), len(train))
                    mu, sd = X.mean(0), X.std(0) + 1e-6
                    Xn = (X - mu) / sd
                    pooled = np.stack([Xn[y == c].mean(0) for c in range(K)])
                    sess_m = ((np.stack([feats[h][r] for r in range(3)]) - mu) / sd).mean(0)
                    probe = (feats[h][3] - mu) / sd
                    resid = Xn - pooled[y]
                    W = resid.T @ resid / max(len(Xn) - K, 1)
                    tr = np.trace(W) / W.shape[0]
                    Ws = (1 - lam) * W + lam * tr * np.eye(W.shape[0])
                    ev, evec = np.linalg.eigh(Ws)
                    ev = np.clip(ev, 1e-8, None)
                    Wh = (evec / np.sqrt(ev)) @ evec.T
                    centre = alpha * (sess_m @ Wh) + (1 - alpha) * (pooled @ Wh)
                    pr = probe @ Wh
                    per_bank.append(z0(-((pr[:, None, :] - centre[None, :, :]) ** 2).sum(-1)))
                mats.append(np.mean(per_bank, 0))
        out[h] = z0(np.mean(mats, 0))
    return out


def main():
    res = {}
    for name, run in (("ctl_12of16", ROOT / "data/derived/c100_12of16_v1"),
                      ("new_15of16", ROOT / "data/derived/c100_15of16_v1"),
                      ("bench_r1r3", OLD)):
        F = hidden(run, "mice1")
        sc = soup(F)
        res[name] = {
            "target": C.acc_exact(sc[0]),
            "dev": [C.acc_exact(sc[h]) for h in (1, 2, 3)],
        }
        print(name, res[name], flush=True)
    (ROOT / "siclink_research_tmp/extractor_15of16.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
