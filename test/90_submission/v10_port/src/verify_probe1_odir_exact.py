"""Fast 2x2 Disambiguation of Part D's +1.02 OCF O_dir(64-tgt) Jump on Task 3 v4 OOF!

Separates:
  (1) Temperature effect: P_mbr (0.90*T) vs P_cal (1.00*T) vs higher T on O_sym (full 2,748 x 2 mice = 5,496 rows!)
  (2) Directed OCF(pred, gt) vs Symmetric O_sym at IDENTICAL posteriors P_mbr & P_cal (all 512 rows + <0.05 bucket!)
      using BOTH 64-target AND 128-target exact official OCF (top-64 + 64 stratified tail) + SwapGuard!
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import (
    N_CHARS_TRAIN,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
)
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features
from probe1_binary_ocf_ceiling import build_v4_t3_oof


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_sym = load_ocf_matrix(prefer_exact=True)
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    rng = np.random.default_rng(2026)
    all_P090_r, all_P090_s, all_P100_r, all_P100_s, all_P115_r, all_P115_s, all_gt = [], [], [], [], [], [], []
    print("=" * 100)
    print("FULL 5,496-ROW (m1 s4 + m2 s4) O_sym TEMPERATURE SWEEP (0.80 .. 1.30 * T_sink)")
    print("=" * 100, flush=True)

    lls = {}
    for mouse in ("mice1", "mice2"):
        ll_vf, t_sink = build_v4_t3_oof(mouse, "s4", K_full, device=device)
        lls[mouse] = (ll_vf, t_sink)
        p_full = np.random.default_rng(12345).permutation(N_CHARS_TRAIN)
        for mult in (0.80, 0.90, 1.00, 1.15, 1.30):
            P = sinkhorn_log(ll_vf, temp=t_sink * mult, n_iters=40, device=device)
            mbr = mbr_select(P, O_sym, device=device)
            sr = official_ocf_score(bin_pics[mbr], bin_pics, device=device, batch_size=256)
            ss = official_ocf_score(bin_pics[mbr[p_full]], bin_pics, device=device, batch_size=256)
            mp = P.max(1)
            lo = mp < 0.05
            print(f"  [{mouse} s4] mult={mult:.2f}: ALL real={sr.mean():.3f} null={ss.mean():.3f} dSG={sr.mean()-ss.mean():+.3f} | <0.05(n={lo.sum():4d}) real={sr[lo].mean():.3f}", flush=True)

        P090 = sinkhorn_log(ll_vf, temp=t_sink * 0.90, n_iters=40, device=device)
        P100 = sinkhorn_log(ll_vf, temp=t_sink * 1.00, n_iters=40, device=device)
        P115 = sinkhorn_log(ll_vf, temp=t_sink * 1.15, n_iters=40, device=device)
        sl = np.sort(rng.choice(N_CHARS_TRAIN, size=256, replace=False))
        perm = rng.permutation(N_CHARS_TRAIN)[sl]
        all_P090_r.append(P090[sl]); all_P090_s.append(P090[perm])
        all_P100_r.append(P100[sl]); all_P100_s.append(P100[perm])
        all_P115_r.append(P115[sl]); all_P115_s.append(P115[perm])
        all_gt.append(bin_pics[sl])

    P090_r = np.concatenate(all_P090_r); P090_s = np.concatenate(all_P090_s)
    P100_r = np.concatenate(all_P100_r); P100_s = np.concatenate(all_P100_s)
    P115_r = np.concatenate(all_P115_r); P115_s = np.concatenate(all_P115_s)
    gt_512 = np.concatenate(all_gt)
    lo_mask = P090_r.max(1) < 0.05
    lo_s = P090_s.max(1) < 0.05

    print("\n" + "=" * 100)
    print(f"2x2 DISAMBIGUATION ON ALL 512 ROWS (and <0.05 n={lo_mask.sum()}): O_sym vs O_dir(128-tgt) at IDENTICAL P")
    print("=" * 100, flush=True)

    def eval_img(lbl, pr, ps, b_r, b_s):
        sr = official_ocf_score(pr, gt_512, device=device, batch_size=256)
        ss = official_ocf_score(ps, gt_512, device=device, batch_size=256)
        dr = sr.mean() - b_r.mean()
        ds = (sr.mean() - ss.mean()) - (b_r.mean() - b_s.mean())
        dr_lo = sr[lo_mask].mean() - b_r[lo_mask].mean()
        ds_lo = (sr[lo_mask].mean() - ss[lo_s].mean()) - (b_r[lo_mask].mean() - b_s[lo_s].mean())
        print(f"  {lbl:34s} | ALL(512): real={sr.mean():6.3f}({dr:+6.3f}) null={ss.mean():6.3f} dSG={sr.mean()-ss.mean():+6.3f}({ds:+6.3f}) | <0.05: real={sr[lo_mask].mean():6.3f}({dr_lo:+6.3f}, dSG{ds_lo:+6.3f})", flush=True)
        return sr, ss

    m090_r = mbr_select(P090_r, O_sym, device=device); m090_s = mbr_select(P090_s, O_sym, device=device)
    m100_r = mbr_select(P100_r, O_sym, device=device); m100_s = mbr_select(P100_s, O_sym, device=device)
    m115_r = mbr_select(P115_r, O_sym, device=device); m115_s = mbr_select(P115_s, O_sym, device=device)

    b_r = official_ocf_score(bin_pics[m090_r], gt_512, device=device, batch_size=256)
    b_s = official_ocf_score(bin_pics[m090_s], gt_512, device=device, batch_size=256)
    eval_img("O_sym (P_0.90, v4 base)", bin_pics[m090_r], bin_pics[m090_s], b_r, b_s)
    eval_img("O_sym (P_1.00)", bin_pics[m100_r], bin_pics[m100_s], b_r, b_s)
    eval_img("O_sym (P_1.15)", bin_pics[m115_r], bin_pics[m115_s], b_r, b_s)

    def run_odir_exact(P_use: np.ndarray, n_top_t: int = 64, n_tail_t: int = 64, n_cand: int = 10, seed: int = 1):
        """Low-variance 128-target exact directed OCF(pred, gt) over top-10 O_sym candidates at IDENTICAL P_use!"""
        rg = np.random.default_rng(seed)
        T_tot = n_top_t + n_tail_t
        with torch.inference_mode():
            exp_s = (torch.as_tensor(P_use, device=device) @ torch.as_tensor(O_sym, device=device).T).cpu().numpy()
        out = np.zeros((len(P_use), 64, 64), dtype=np.float32)
        out_sym_mc = np.zeros((len(P_use), 64, 64), dtype=np.float32)  # Exact control: O_sym evaluated on SAME 128 targets!
        for i in range(len(P_use)):
            p = P_use[i].astype(np.float64); p /= max(p.sum(), 1e-12)
            ti = np.argpartition(p, -n_top_t)[-n_top_t:]; ti = ti[np.argsort(p[ti])[::-1]]
            tw = p[ti]; pt = p.copy(); pt[ti] = 0.0; tm = pt.sum()
            tai = rg.choice(N_CHARS_TRAIN, size=n_tail_t, replace=True, p=pt / tm) if tm > 1e-6 else ti[:n_tail_t]
            taw = np.full(n_tail_t, tm / n_tail_t) if tm > 1e-6 else np.zeros(n_tail_t)
            t_idx = np.concatenate([ti, tai]); w = np.concatenate([tw, taw]); w /= w.sum()
            c_ids = np.argpartition(exp_s[i], -n_cand)[-n_cand:]
            P_rep = np.repeat(bin_pics[c_ids], T_tot, axis=0)
            T_rep = np.tile(bin_pics[t_idx], (n_cand, 1, 1))
            sc_dir = official_ocf_score(P_rep, T_rep, device=device, batch_size=512).reshape(n_cand, T_tot)
            out[i] = bin_pics[c_ids[int(np.argmax(sc_dir @ w))]]
            # Exact control using O_sym on the EXACT SAME 128 targets (isolates directedness vs MC noise!)
            sc_sym_mc = O_sym[np.ix_(c_ids, t_idx)]
            out_sym_mc[i] = bin_pics[c_ids[int(np.argmax(sc_sym_mc @ w))]]
        return out, out_sym_mc

    # Run on ALL 512 rows for BOTH P_0.90 and P_1.00!
    for lbl, Pr, Ps, sd in [("P_0.90", P090_r, P090_s, 10), ("P_1.00", P100_r, P100_s, 20)]:
        d_r, smc_r = run_odir_exact(Pr, n_top_t=48, n_tail_t=48, n_cand=8, seed=sd)
        d_s, smc_s = run_odir_exact(Ps, n_top_t=48, n_tail_t=48, n_cand=8, seed=sd + 1)
        eval_img(f"O_sym_MC96 ({lbl}, MC ctrl)", smc_r, smc_s, b_r, b_s)
        eval_img(f"O_dir_96   ({lbl}, directed)", d_r, d_s, b_r, b_s)

    print(f"\nDONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
