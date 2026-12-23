"""Ultra-Lean (<0.8 GB VRAM, polite VRAM guard) Verification of Shift-Invariant ZCA + Exact Delta-Null Z-Score Gate:
Fixes the vertical-offset bug (`delta_ref = ref_c - ref_c[:, idx_00:idx_00+1]`) so `null_sd` measures the
EXACT std of `gain(dy, dx) - gain(0, 0)` under unit-permutation null!
Tests adaptive `K_sub` (16, 24, 32, auto_s>0.35) + Wiener-ZCA across:
  - ALL 8 sharp SessionSTN_v2 A1 LOSO folds (8 real + 40 held-out unit-perm nulls!)
  - Blind test/task2 session5 (2 real + 10 held-out unit-perm nulls!)
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
)
from prod_common import load_scorer, preprocess_train_and_test_cross_day
from stn_v5 import PROD_V5_DIR, DifferentiableGabor, load_v5_v1_checkpoint, predict_stn_tta, wait_for_free_vram


@torch.inference_mode()
def zca_weighted_unit(X: torch.Tensor, w_vec: torch.Tensor | None = None, reg: float = 0.05) -> torch.Tensor:
    Xc = X - X.mean(dim=0, keepdim=True)
    N = Xc.shape[0]
    cov = (Xc.T @ Xc) / float(N)
    tr_scale = cov.diag().mean().clamp_min(1e-6)
    evals, evecs = torch.linalg.eigh(cov + (reg * tr_scale) * torch.eye(cov.shape[0], device=X.device, dtype=X.dtype))
    inv_sqrt = (evecs / evals.clamp_min(1e-6).sqrt()[None, :]) @ evecs.T
    Xw = Xc @ inv_sqrt
    if w_vec is not None:
        Xw = Xw * w_vec[None, :]
    return F.normalize(Xw, dim=1)


@torch.inference_mode()
def sinkhorn_ecos(A_hat: torch.Tensor, B_hat: torch.Tensor, temp_cos: float = 0.05, n_iters: int = 15) -> float:
    cos_mat = A_hat @ B_hat.T
    L = cos_mat / temp_cos
    Ls = L - L.max(dim=1, keepdim=True).values
    lu = torch.zeros(Ls.shape[0], device=Ls.device, dtype=Ls.dtype)
    lv = torch.zeros(Ls.shape[1], device=Ls.device, dtype=Ls.dtype)
    for _ in range(n_iters):
        lu = -torch.logsumexp(Ls + lv[None, :], dim=1)
        lv = -torch.logsumexp(Ls + lu[:, None], dim=0)
    P = torch.exp(Ls + lu[:, None] + lv[None, :])
    P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return float((P * cos_mat).sum().item() / cos_mat.shape[0])


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    wait_for_free_vram(1.4, max_wait_s=900.0)
    g9 = DifferentiableGabor(2).to(device)

    coarse = [(dy, dx) for dy in range(-6, 7, 2) for dx in range(-6, 7, 2)]
    idx_00 = coarse.index((0, 0))
    grid = list(coarse)
    for extra_sh in [(1, -4), (2, -2), (-3, 4), (0, 2), (-2, 0), (2, 0), (1, 0), (2, -1)]:
        if extra_sh not in grid:
            grid.append(extra_sh)

    configs = [
        ("ZCA_K16_t05", 16, 0.0, 0.05),
        ("ZCA_K24_t05", 24, 0.0, 0.05),
        ("ZCA_K32_t05", 32, 0.0, 0.05),
        ("ZCA_auto_t05", -1, 0.0, 0.05),
        ("W_K48_p05_t05", 48, 0.5, 0.05),
        ("W_K48_p10_t05", 48, 1.0, 0.05),
        ("W_K64_p10_t05", 64, 1.0, 0.05),
    ]
    res = {c[0]: {"real": [], "null_z": [], "s5_real": [], "s5_null_z": []} for c in configs}

    print("=" * 118)
    print("EXACT DELTA-NULL Z-SCORE AUDIT: ZCA & WIENER-ZCA SHIFT FINDER (`find_day_shift_v6`) — 8 REAL + 2 S5 + 50 HELD-OUT NULLS")
    print("=" * 118, flush=True)

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"

        for tag, val_s in [("s1", 0), ("s2", 1), ("s3", 2), ("s4", 3), ("s5", -1)]:
            wait_for_free_vram(1.4, max_wait_s=900.0)
            if val_s >= 0:
                tr_ss = [s for s in range(4) if s != val_s]
                Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
                Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D); n_tr = 4.0
                res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)
                ms = [load_v5_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(2)]
                p0 = predict_stn_tta(ms, raw_1ch, g9, 0.0, 0.0, tta=False, batch_size=128, device=device)
                sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p0)
                W_mat = sc_tmp.W
            else:
                sc_tmp, _ = load_scorer(a1_dir / "calib_t2.npz")
                W_mat = sc_tmp.W
                s5_blk = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="anscombe")[0]
                _, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], s5_blk["ev"], s5_blk["pre"])
                Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, -1, D); n_tr = float(Y_val_tr.shape[1])
                ms = [load_v5_v1_checkpoint(a1_dir / f"full_seed_{sd}.pt", device=device)[0] for sd in range(4)]
                p0 = predict_stn_tta(ms, raw_1ch, g9, 0.0, 0.0, tta=False, batch_size=128, device=device)

            wait_for_free_vram(1.4, max_wait_s=900.0)
            W_t = torch.as_tensor(W_mat, dtype=torch.float32, device=device)
            V_real = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
            isd_real = torch.as_tensor(1.0 / np.sqrt(np.maximum(V_real / n_tr, 1e-5)), dtype=torch.float32, device=device)
            Pw0 = (torch.as_tensor(p0, dtype=torch.float32, device=device) @ W_t) * isd_real[None, :]
            Pw0_c = Pw0 - Pw0.mean(0, keepdim=True)
            _, S_svd, Vh_svd = torch.linalg.svd(Pw0_c, full_matrices=False)
            V_top64 = Vh_svd[:64].T.contiguous()
            s_snr64 = S_svd[:64] / float(np.sqrt(N_CHARS_TRAIN))
            k_auto = int(np.clip(int((s_snr64 > 0.45).sum().item()), 16, 40))

            B_grid_64 = []
            for dy, dx in grid:
                wait_for_free_vram(1.3, max_wait_s=900.0)
                if dy == 0 and dx == 0:
                    B_grid_64.append(Pw0_c @ V_top64)
                else:
                    p = predict_stn_tta(ms, raw_1ch, g9, float(dy), float(dx), tta=False, batch_size=128, device=device)
                    Pw = (torch.as_tensor(p, dtype=torch.float32, device=device) @ W_t) * isd_real[None, :]
                    B_grid_64.append((Pw - Pw.mean(0, keepdim=True)) @ V_top64)
            del ms, Pw0, Pw0_c; torch.cuda.empty_cache()

            n_test_up, n_ref_up = 5, 6
            Y_nulls = []
            for k in range(n_test_up + n_ref_up):
                up = np.random.default_rng(8500 + (val_s + 2) * 30 + k + (0 if mouse == "mice1" else 500)).permutation(U)
                Y_up_tr = Y_val_2[:, :, up, :].reshape(N_CHARS_TRAIN, int(n_tr), D)
                V_up = sc_tmp.estimate_trial_var_from_block(Y_up_tr)
                isd_up = torch.as_tensor(1.0 / np.sqrt(np.maximum(V_up / n_tr, 1e-5)), dtype=torch.float32, device=device)
                Yw_up = (torch.as_tensor(Y_up_tr.mean(1), dtype=torch.float32, device=device) @ W_t) * isd_up[None, :]
                Y_nulls.append((Yw_up - Yw_up.mean(0, keepdim=True)) @ V_top64)

            Yw_real = (torch.as_tensor(Y_val_tr.mean(1), dtype=torch.float32, device=device) @ W_t) * isd_real[None, :]
            A_real_64 = (Yw_real - Yw_real.mean(0, keepdim=True)) @ V_top64
            del W_t, Yw_real; torch.cuda.empty_cache()

            for cname, K_raw, p_exp, tc in configs:
                wait_for_free_vram(1.2, max_wait_s=900.0)
                K_sub = k_auto if K_raw < 0 else K_raw
                sk = s_snr64[:K_sub]
                w_vec = ((sk ** 2) / (sk ** 2 + 1.0)).pow(p_exp) if p_exp > 0 else None
                B_hats = [zca_weighted_unit(Bg[:, :K_sub], w_vec, reg=0.05) for Bg in B_grid_64]
                A_r = zca_weighted_unit(A_real_64[:, :K_sub], w_vec, reg=0.05)
                sc_r = np.array([sinkhorn_ecos(A_r, Bh, temp_cos=tc) for Bh in B_hats])
                dr_r = sc_r - sc_r[idx_00]  # Exact gain relative to (0,0)!

                ref_d = np.stack([
                    (lambda s_n: s_n - s_n[idx_00])(
                        np.array([sinkhorn_ecos(zca_weighted_unit(Y_nulls[k][:, :K_sub], w_vec, reg=0.05), Bh, temp_cos=tc) for Bh in B_hats])
                    )
                    for k in range(n_test_up, n_test_up + n_ref_up)
                ], axis=0)
                mu_delta = ref_d.mean(axis=0)  # Exact per-shift geometric null bias relative to (0,0)!
                # Exact SD of residual null delta over all non-(0,0) shifts!
                mask_nz = np.arange(len(grid)) != idx_00
                null_sd = float(np.std((ref_d - mu_delta[None, :])[:, mask_nz]))

                r_corr = dr_r - mu_delta
                bi = int(np.argmax(r_corr))
                rg = float(r_corr[bi])
                rz = rg / max(null_sd, 1e-6)

                uz = []
                for k in range(n_test_up):
                    An = zca_weighted_unit(Y_nulls[k][:, :K_sub], w_vec, reg=0.05)
                    sn = np.array([sinkhorn_ecos(An, Bh, temp_cos=tc) for Bh in B_hats])
                    dn = (sn - sn[idx_00]) - mu_delta
                    uz.append(float(dn.max()) / max(null_sd, 1e-6))

                if val_s >= 0:
                    res[cname]["real"].append((f"{mouse}_{tag}", grid[bi], rg, rz))
                    res[cname]["null_z"].extend(uz)
                else:
                    res[cname]["s5_real"].append((mouse, grid[bi], rg, rz))
                    res[cname]["s5_null_z"].extend(uz)

            c_show = res["W_K48_p10_t05"]
            if val_s >= 0:
                info = c_show["real"][-1]; nz5 = c_show["null_z"][-5:]
                print(f"  [{mouse} {tag} k_auto={k_auto:2d}] W_K48_p10 REAL={str(info[1]):8s} g={info[2]:+.5f} z={info[3]:+5.1f} | 5_NULL_z={[round(x,1) for x in nz5]} (max={max(nz5):.1f})", flush=True)
            else:
                info = c_show["s5_real"][-1]; nz5 = c_show["s5_null_z"][-5:]
                print(f"  [{mouse} s5 k_auto={k_auto:2d}] W_K48_p10 REAL={str(info[1]):8s} g={info[2]:+.5f} z={info[3]:+5.1f} | 5_NULL_z={[round(x,1) for x in nz5]} (max={max(nz5):.1f})", flush=True)
            del B_grid_64, Y_nulls, A_real_64; torch.cuda.empty_cache()

    print("\n" + "=" * 118)
    print("SUMMARY EXACT DELTA-NULL Z-SCORE ACROSS ALL 50 HELD-OUT UNIT-PERM NULLS & ALL 8 REAL + 2 S5 FOLDS:")
    print("=" * 118, flush=True)
    for cname, _, _, _ in configs:
        d = res[cname]
        all_nz = d["null_z"] + d["s5_null_z"]
        real_big = [(x[0], x[1], round(x[3], 1)) for x in d["real"] if x[0] not in ("mice2_s3", "mice2_s4")]
        s5_info = [(x[0], x[1], round(x[3], 1)) for x in d["s5_real"]]
        fp45 = sum(z > 4.5 for z in all_nz)
        fp50 = sum(z > 5.0 for z in all_nz)
        fp55 = sum(z > 5.5 for z in all_nz)
        print(
            f"  {cname:15s}: max_null_z={max(all_nz):4.1f} | FP(>4.5/>5.0/>5.5)={fp45:2d}/{fp50:2d}/{fp55:2d} of 50 "
            f"| min_real_big_z={min(x[2] for x in real_big):4.1f} | real_big={real_big} | s5={s5_info}",
            flush=True,
        )
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
