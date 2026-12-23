"""Fast paired CV validation of posterior fusion and hard-prior fusion rules."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "v10_port" / "src"))
from siclink_core import sinkhorn_log
from ocf_helper import exact_ocf

ROOT = Path(r"D:\WORK\siclink")
PICS = np.load(ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset/train/pictures.npz")["images"]
BIN = (PICS >= 128).astype(np.float32)


def znorm_rows(ll):
    return (ll - ll.mean(1, keepdims=True)) / (ll.std(1, keepdims=True) + 1e-6)


def main():
    mouse = "mice1"
    a_ll = [np.load(rf"D:\data\siclink\work\lean_run\A1\{mouse}\oof_T2_s{s}.npy") for s in (3, 4)]
    k_ll = [np.load(rf"D:\data\siclink\work\krr_ll\oof_T2_s{s}_{mouse}.npz")["ll_both"] for s in (3, 4)]
    # Fixed subsample of 1200 character indices per fold for fast exact scoring (paired across rules)
    sel = np.random.default_rng(2026).choice(2748, 1200, replace=False)
    gt_sub = np.concatenate([sel, sel], 0)
    bin_gt = BIN[gt_sub]

    rules = {}
    # oof files saved as ll/t_cal_fold -> divide by fold temperature t_cv stored ~ 1.93, 1.21? Use NLL fit on fold for consistent T=1
    from scipy.special import logsumexp
    def fit_t(ll):
        best=(1e18,1.0)
        for t in (0.5,0.7,1.0,1.3,1.6,2.0,2.5,3.0):
            z=ll/t
            nll=float((logsumexp(z,1)-z[np.arange(len(ll)),np.arange(len(ll))]).mean())
            if nll<best[0]: best=(nll,t)
        return best[1]
    a_n = [a/fit_t(a) for a in a_ll]
    k_n = [k/fit_t(k) for k in k_ll]
    rules["A1_argmax"] = [a.argmax(1)[sel] for a in a_ll]
    rules["A1_sk_t1"] = [sinkhorn_log(a, temp=1.0, n_iters=40).argmax(1)[sel] for a in a_n]
    rules["KRR_sk_t1"] = [sinkhorn_log(k, temp=1.0, n_iters=40).argmax(1)[sel] for k in k_n]
    for w in (0.15, 0.25, 0.4):
        fused = [sinkhorn_log(a + w * k, temp=1.0, n_iters=40).argmax(1)[sel] for a, k in zip(a_n, k_n)]
        rules[f"LL_A1+{w}KRR"] = fused
    # Hard partner (A1 sk MAP) + weaker KRR LL with log-space prior bonus in temperature-1 units
    for bonus in (1.0, 2.0, 4.0):
        ps = []
        for k, an in zip(k_n, a_n):
            kt = sinkhorn_log(an, temp=1.0, n_iters=40).argmax(1)
            prior = np.zeros_like(k)
            prior[np.arange(len(kt)), kt] = bonus
            P = sinkhorn_log(k + prior, temp=1.0, n_iters=40)
            ps.append(P.argmax(1)[sel])
        rules[f"HardA1+b{bonus}_KRRLL"] = ps
    # Base A1_sk with standard temperature scaling (no row std norm!)
    rules["A1_sk_plain_t1"] = [sinkhorn_log(a, temp=1.0, n_iters=40).argmax(1)[sel] for a in a_n]

    names = list(rules.keys())
    stack_p = np.concatenate([BIN[np.concatenate(rules[n], 0)] for n in names], 0)
    stack_g = np.concatenate([bin_gt] * len(names), axis=0)
    s = exact_ocf(stack_p, stack_g).reshape(len(names), -1)
    base = s[names.index("A1_sk_t1")]
    print(f"Scored {len(names)} rules on {len(gt_sub)} paired samples:", flush=True)
    for i, n in enumerate(names):
        d = s[i] - base
        se = d.std(ddof=1) / np.sqrt(len(d))
        print(f"{n:24s}: OCF={s[i].mean():.4f}  delta_vs_A1_sk={d.mean():+.4f} (+-{se:.4f})", flush=True)


if __name__ == "__main__":
    main()
