from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np

REPO = Path(r"D:\WORK\siclink")
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(REPO / "test" / "90_submission" / "task4_v5"), str(REPO / "test" / "90_submission" / "t23_eocf")):
    if p not in sys.path:
        sys.path.insert(0, p)

import src
assert str(src.__file__).startswith(str(REPO / "src"))
from gpu_lock import gpu_session
from compact_eocf import compact_eocf


def main():
    with np.load(REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset" / "train" / "pictures.npz") as z:
        bank = (z["images"] >= 128).astype(np.float32)
    ll = np.load(r"E:\siclink_work\order_recon\ll_oof_char_mice1_s1.npy")[:128].astype(np.float32)
    with gpu_session(poll_s=0.15):
        import torch
        L0 = torch.as_tensor(ll[None], device="cuda:0") / 0.65
        lu = torch.zeros((1, 2748), device="cuda:0")
        lv = torch.zeros((1, 2748), device="cuda:0")
        for _ in range(40):
            lu = -torch.logsumexp(L0 + lv[:, None, :], dim=2)
            lv = -torch.logsumexp(L0 + lu[:, :, None], dim=1)
        S = (L0 + lu[:, :, None] + lv[:, None, :])[0].cpu().numpy().astype(np.float32)
        P = torch.softmax(torch.as_tensor(S, device="cuda:0"), dim=1)
        p_top1 = P.max(1).values.mean().item()
        p_top10 = torch.topk(P, 10, dim=1).values.sum(1).mean().item()
        p_top32 = torch.topk(P, 32, dim=1).values.sum(1).mean().item()
        p_top64 = torch.topk(P, 64, dim=1).values.sum(1).mean().item()
        print(f"Posterior mass: top1={p_top1:.3f} top10={p_top10:.3f} top32={p_top32:.3f} top64={p_top64:.3f}; S row std={S.std(1).mean():.3f}", flush=True)
        torch.cuda.empty_cache()

    for mc in (32, 64):
        t0 = time.time()
        with gpu_session(poll_s=0.15):
            import torch
            torch.cuda.empty_cache()
            r = compact_eocf(S[:64], bank, T=1.0, top_mask_k=mc, m_cache=mc, deterministic_k=mc,
                             param_mode="gray", init_mode="pmean", n_steps=40, lr=0.1, pad=12,
                             batch_rows=4, align_shift=True, seed=101)
            dt = time.time() - t0
            torch.cuda.empty_cache()
        pf = r["final"]
        print(f"m_cache={mc} dk={mc}: 64 rows in {dt:.1f}s -> {64/dt:.2f} rows/s (full 2748 fold est {2748/(64/dt):.0f}s); P max mean={pf.max((1,2)).mean():.3f} mean={pf.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
