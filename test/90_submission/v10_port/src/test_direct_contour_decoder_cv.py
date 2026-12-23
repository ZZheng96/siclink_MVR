"""Zero-Leakage Full 2,748-Row Task 3 Audit of Direct Neural-to-Contour Supervision + SwapGuard.

Tests two principled OCF-aligned direct neural-to-contour supervision approaches on FULL 2,748-row Task 3
single-trial folds (rep=0..2 -> rep=3 on mice1 s4 & mice2 s3), gated strictly on beating crisp binary MBR
on BOTH real OCF and Delta_SwapGuard:
  1. Direct Neural-to-Binary-Contour Image Generator: maps single-trial spikes (U, 12) -> 64x64 stroke
     probability map trained with BCE + multi-scale OCF directional contour-field cosine/L2 loss,
     evaluated as both soft grayscale AND crisp binarized (`p >= thresh`) output!
  2. Direct Neural-to-Contour Retrieval Scorer: predicts 12-ch multi-scale OCF directional contour maps
     (sigma=1, 2, 4 x 4 orientations at 16x16) directly from neural spikes and scores all 2,748 candidates
     (evaluated standalone AND fused with v2 OOF LL!).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.ocf_cuda import directional_fields

from siclink_core import (
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
)
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"


@torch.inference_mode()
def extract_ocf_contour_targets(bin_pics: np.ndarray, device: str = "cuda:0") -> torch.Tensor:
    """Compute exact multi-scale OCF directional fields (N, 12, 16, 16) for all 2,748 glyphs."""
    P = torch.as_tensor(bin_pics, dtype=torch.float32, device=device)
    P_pad = F.pad(P, (16,) * 4)  # 96x96 -> central 64x64 has zero boundary artifact
    outs = []
    for sig in (1, 2, 4):
        chunks = []
        for s in range(0, len(P), 256):
            df = directional_fields(P_pad[s:s + 256], sig)[:, :, 16:80, 16:80]  # (B, 4, 64, 64)
            chunks.append(F.avg_pool2d(df, 4))  # (B, 4, 16, 16)
        c = torch.cat(chunks, dim=0)
        # Normalize scale energy so sigma=1,2,4 contribute evenly
        c = c / (c.square().mean().sqrt() + 1e-6)
        outs.append(c)
    return torch.cat(outs, dim=1)  # (2748, 12, 16, 16)


class DirectNeuralToContourNet(nn.Module):
    """Compact neural-to-contour decoder predicting BOTH 12-ch 16x16 OCF directional fields AND 64x64 stroke logits."""

    def __init__(self, n_units: int, n_bins: int = 12, n_sessions: int = 4):
        super().__init__()
        in_dim = n_units * n_bins
        self.sess_emb = nn.Embedding(n_sessions, 64)
        self.enc = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )
        # Spatial feature seed: 8x8 x 64
        self.to_map = nn.Linear(512 + 64, 64 * 8 * 8)
        self.up16 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.contour_head = nn.Conv2d(64, 12, 1)  # predicts 12-ch 16x16 OCF directional fields!
        self.up64 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def forward(self, x_flat: torch.Tensor, sess_id: torch.Tensor):
        h = self.enc(x_flat)
        h = torch.cat([h, self.sess_emb(sess_id)], dim=-1)
        f8 = self.to_map(h).view(-1, 64, 8, 8)
        f16 = self.up16(f8)
        c16 = self.contour_head(f16)
        pix_logits = self.up64(f16)[:, 0]  # (B, 64, 64)
        return c16, pix_logits


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)
    gt_imgs = bin_pics[all_chars]
    C_target = extract_ocf_contour_targets(bin_pics, device=device)  # (2748, 12, 16, 16)
    C_flat_norm = F.normalize(C_target.flatten(1), dim=1)
    B_target = torch.as_tensor(bin_pics, dtype=torch.float32, device=device)

    w_v2 = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C_contrastive_fine24": 0.12,
    }
    oof_k = OOF_DIR / "F2_gabor_krr_rc12_loo"
    oof_c = OOF_DIR / "F3_contrastive_fine24"

    print("=" * 96)
    print("DIRECT NEURAL-TO-CONTOUR SUPERVISION AUDIT (FULL 2,748-ROW TASK 3 FOLDS + SWAPGUARD)")
    print("=" * 96, flush=True)

    for mouse, eval_s, cal_s in [("mice1", 3, 2), ("mice2", 2, 3)]:
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_a.shape[-1]; D = U * B
        Y_tr, Y_te = [], []
        for s in range(4):
            tr, te = preprocess_train_and_test_same_session(ev_a[s, :, :3], pre_a[s, :, :3], ev_a[s, :, 3:4], pre_a[s, :, 3:4])
            Y_tr.append(tr.reshape(N_CHARS_TRAIN, 3, D))
            Y_te.append(te[:, 0].reshape(N_CHARS_TRAIN, D))

        # Train DirectNeuralToContourNet STRICTLY on rep=0..2 (all 4 sessions, zero leakage onto rep=3!)
        # Wait: to prevent character memorization overfitting in Task 3? Actually Task 3 characters ARE seen in rep=0..2!
        # So training on rep=0..2 of all 2,748 characters IS the exact leak-free Task 3 training setup!
        X_tr_t = torch.stack([torch.as_tensor(Y_tr[s], dtype=torch.float32, device=device) for s in range(4)], dim=0)  # (4, 2748, 3, D)
        model = DirectNeuralToContourNet(n_units=U, n_bins=B, n_sessions=4).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
        epochs = 55
        bs = 128
        steps = ((N_CHARS_TRAIN + bs - 1) // bs) * epochs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
        model.train()
        for ep in range(epochs):
            perm = torch.randperm(N_CHARS_TRAIN, device=device)
            for st in range(0, N_CHARS_TRAIN, bs):
                idx = perm[st:st + bs]
                s_id = torch.randint(0, 4, (len(idx),), device=device)
                r_id = torch.randint(0, 3, (len(idx),), device=device)
                xb = X_tr_t[s_id, idx, r_id]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    c_pred, pix_log = model(xb, s_id)
                    loss_c = F.mse_loss(c_pred, C_target[idx])
                    loss_p = F.binary_cross_entropy_with_logits(pix_log, B_target[idx])
                    loss = loss_c + loss_p
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
        model.eval()

        # Predict on held-out rep=3 for cal_s & eval_s!
        preds = {}
        with torch.inference_mode():
            for s_idx in (cal_s, eval_s):
                x_ev = torch.as_tensor(Y_te[s_idx], dtype=torch.float32, device=device)
                sid_ev = torch.full((N_CHARS_TRAIN,), s_idx, dtype=torch.long, device=device)
                c_out, p_out = [], []
                for st in range(0, N_CHARS_TRAIN, 256):
                    co, po = model(x_ev[st:st + 256], sid_ev[st:st + 256])
                    c_out.append(co.float()); p_out.append(torch.sigmoid(po.float()))
                c_all = torch.cat(c_out, dim=0)
                p_all = torch.cat(p_out, dim=0).cpu().numpy()
                ll_ret = (F.normalize(c_all.flatten(1), dim=1) @ C_flat_norm.T).cpu().numpy().astype(np.float32) * 20.0
                preds[s_idx] = (p_all, ll_ret)
        del X_tr_t, model
        torch.cuda.empty_cache()

        # Build v2 OOF baseline for comparison
        val_tag, cal_tag = f"s{eval_s+1}", f"s{cal_s+1}"
        cl, cw, ct, vl, vw, vt = [], [], [], [], [], []
        for vn in [v["name"] for v in CNN_VIEWS] + [A5_NAME]:
            vd = PROD_DIR / mouse / vn
            lc, lv = np.load(vd / f"oof_T3_{cal_tag}.npy"), np.load(vd / f"oof_T3_{val_tag}.npy")
            tc = fit_global_temp_nll(lc, all_chars, device=device)
            cl.append(lc); cw.append(w_v2[vn]); ct.append(tc)
            vl.append(lv); vw.append(w_v2[vn]); vt.append(tc)
        for nm, fc, fv in [
            ("KRR", oof_k / f"ll_T3_{mouse}_{cal_tag}.npy", oof_k / f"ll_T3_{mouse}_{val_tag}.npy"),
            ("C_contrastive_fine24", oof_c / f"ll_T3_{mouse}_{cal_tag}.npy", oof_c / f"ll_T3_{mouse}_{val_tag}.npy"),
        ]:
            lc, lv = np.load(fc), np.load(fv)
            tc = fit_global_temp_nll(lc, all_chars, device=device)
            cl.append(lc); cw.append(w_v2[nm]); ct.append(tc)
            vl.append(lv); vw.append(w_v2[nm]); vt.append(tc)
        ll_v2_cal = fuse_calibrated_lls(cl, cw, ct)
        ll_v2_val = fuse_calibrated_lls(vl, vw, vt)
        t_v2 = fit_global_temp_nll(ll_v2_cal, all_chars, device=device)
        r_v2 = eval_ll_with_swapguard(ll_v2_val, all_chars, bin_pics, O_mat, sink_temp=t_v2 * 0.85, device=device)

        perm = np.random.default_rng(12345).permutation(N_CHARS_TRAIN)
        p_val, ll_ret_val = preds[eval_s]
        _, ll_ret_cal = preds[cal_s]

        # 1) Direct generated soft grayscale & binarized images
        ocf_soft_r = float(official_ocf_score(p_val, gt_imgs, device=device, batch_size=256).mean())
        ocf_soft_s = float(official_ocf_score(p_val[perm], gt_imgs, device=device, batch_size=256).mean())
        print(f"\n=== {mouse.upper()} T3 {val_tag} (FULL 2,748 ROWS) ===", flush=True)
        print(f"  v2 Crisp Binary MBR          : OCF={r_v2['OCF_mbr']:6.3f} | swap={r_v2['OCF_swap']:5.2f} | dSG={r_v2['Delta_SwapGuard']:+6.3f} | MI={r_v2['MI_bits']:.3f}b", flush=True)
        print(f"  Direct Contour Soft Gray     : OCF={ocf_soft_r:6.3f} | swap={ocf_soft_s:5.2f} | dSG={ocf_soft_r-ocf_soft_s:+6.3f}", flush=True)
        for th in (0.25, 0.35, 0.45):
            b_img = (p_val >= th).astype(np.float32)
            sr = float(official_ocf_score(b_img, gt_imgs, device=device, batch_size=256).mean())
            ss = float(official_ocf_score(b_img[perm], gt_imgs, device=device, batch_size=256).mean())
            print(f"  Direct Contour Binary(>={th:.2f}): OCF={sr:6.3f} | swap={ss:5.2f} | dSG={sr-ss:+6.3f} | ink={b_img.mean():.3f}", flush=True)

        # 2) Direct contour retrieval standalone & fused (+5%, +10%) with v2!
        t_ret = fit_global_temp_nll(ll_ret_cal, all_chars, device=device)
        r_ret = eval_ll_with_swapguard(ll_ret_val, all_chars, bin_pics, O_mat, sink_temp=t_ret * 0.85, device=device)
        print(f"  Direct Contour Retrieval Only: OCF={r_ret['OCF_mbr']:6.3f} | swap={r_ret['OCF_swap']:5.2f} | dSG={r_ret['Delta_SwapGuard']:+6.3f} | MI={r_ret['MI_bits']:.3f}b", flush=True)
        for w_r in (0.05, 0.10):
            t_f = fit_global_temp_nll(fuse_calibrated_lls([ll_v2_cal, ll_ret_cal], [1.0 - w_r, w_r], [t_v2, t_ret]), all_chars, device=device)
            ll_f = fuse_calibrated_lls([ll_v2_val, ll_ret_val], [1.0 - w_r, w_r], [t_v2, t_ret])
            rf = eval_ll_with_swapguard(ll_f, all_chars, bin_pics, O_mat, sink_temp=t_f * 0.85, device=device)
            print(f"  v2 + {int(w_r*100):2d}% Contour Retrieval   : OCF={rf['OCF_mbr']:6.3f} ({rf['OCF_mbr']-r_v2['OCF_mbr']:+.3f}) | dSG={rf['Delta_SwapGuard']:+6.3f} ({rf['Delta_SwapGuard']-r_v2['Delta_SwapGuard']:+.3f}) | MI={rf['MI_bits']:.3f}b", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
