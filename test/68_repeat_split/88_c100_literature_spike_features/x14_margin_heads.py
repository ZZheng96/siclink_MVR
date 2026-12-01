"""X14: angular-margin (CosFace) 100-class heads on the production hidden banks.

Mechanism: the c100 heads in experiment 86 are plain cross-entropy linear maps.
Metric-learning heads with an additive angular margin (CosFace/ArcFace) are the
standard recipe for embeddings that transfer with few enrolment samples; here the
features are frozen, so only the head changes.  Does a margin head give a better
3-shot 100-class readout, and does its soup add anything to the canonical score
on the 7 clean dev blocks?

Margin and plain cosine heads are trained with identical data/seeds so the margin
effect is isolated.  Target is not touched.
"""
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fn

import c100_core as C

K = 100
SESS = (0, 1, 2, 3)
DEV1 = (1, 2, 3)
SEEDS = (42, 202, 777)
EPOCHS = 30
SCALE = 20.0
MARGIN = 0.2
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class CosHead(nn.Module):
    def __init__(self, d, margin):
        super().__init__()
        self.w = nn.Parameter(torch.randn(K, d) * 0.02)
        self.margin = margin

    def forward(self, x, y=None):
        w = Fn.normalize(self.w, dim=1)
        logits = SCALE * (x @ w.T)
        if y is not None and self.margin > 0:
            logits = logits.clone()
            logits[torch.arange(len(y)), y] -= self.margin * SCALE
        return logits


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def train_head(X, y, probe, margin, seed):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = Fn.normalize(torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(DEV), dim=1)
    Xe = Fn.normalize(torch.from_numpy(((probe - mu) / sd).astype(np.float32)).to(DEV), dim=1)
    yt = torch.from_numpy(y).long().to(DEV)
    net = CosHead(X.shape[1], margin).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(Xs), device=DEV)
        for idx in perm.split(256):
            loss = Fn.cross_entropy(net(Xs[idx], yt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.inference_mode():
        return net(Xe).float().cpu().numpy()


def per_bank_XY(F, h):
    xs, ys = [], []
    for s in SESS:
        for r in range(4):
            if s == h and r == 3:
                continue
            xs.append(F[:, s, r])       # (18,K,D)
            ys.append(np.arange(K))
    X = np.concatenate(xs, 1)           # (18, N, D)
    y = np.concatenate(ys)
    probe = F[:, h, 3]                  # (18,K,D)
    return X, y, probe


def main():
    res = {"standalone": {}, "fusion": {}}
    soups = {}
    for mouse in ("m1", "m2"):
        F, _ = C.hidden(mouse)
        F = F.reshape(18, 4, 4, K, -1)
        for margin in (0.0, MARGIN):
            mats = {h: [] for h in SESS}
            t0 = time.time()
            for h in SESS:
                X, y, probe = per_bank_XY(F, h)
                for b in range(18):
                    for seed in SEEDS:
                        mats[h].append(z0(train_head(X[b], y, probe[b], margin, seed)))
            soups[(mouse, margin)] = {h: np.mean(mats[h], 0) for h in SESS}
            acc = {h: C.acc_exact(soups[(mouse, margin)][h]) for h in SESS}
            res["standalone"][f"{mouse}_margin{margin}"] = acc
            print(mouse, "margin", margin, acc, f"{time.time()-t0:.0f}s", flush=True)

    canon = {h: C.canonical_block_score(h, 3) for h in SESS}
    with np.load(C.HERE / "base_scores_m2.npz") as z:
        base2 = {h: C.zscore(z["csls"][h, 3]) + C.zscore(z["column"][h, 3]) for h in SESS}
    res["reference"] = {
        "m1_canonical": {h: C.acc_exact(canon[h]) for h in DEV1},
        "m2_base": {h: C.acc_exact(base2[h]) for h in SESS},
    }
    print(res["reference"], flush=True)
    for margin in (0.0, MARGIN):
        for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
            m1 = [C.acc_exact(z0(canon[h]) + beta * z0(soups[("m1", margin)][h])) for h in DEV1]
            m2 = [C.acc_exact(z0(base2[h]) + beta * z0(soups[("m2", margin)][h])) for h in SESS]
            res["fusion"][f"margin{margin}_b{beta}"] = {"m1": m1, "m2": m2}
            print("margin", margin, "beta", beta, "m1", m1, "m2", m2, flush=True)
    (C.ROOT / "siclink_research_tmp/x14_margin_heads.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
