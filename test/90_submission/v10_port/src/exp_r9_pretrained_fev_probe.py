"""Round 9 — Track 9.1B: Pretrained Mid-Level Vision Backbones & SSL Stroke Autoencoder `FEV_20..100` Probe (`exp_r9_pretrained_fev_probe.py`).

Tests whether open-weight pretrained mid-level vision backbones (ImageNet `ResNet34` frozen & fine-tuned,
ImageNet `ConvNeXt-Tiny` fine-tuned) or an in-dataset **Self-Supervised Masked/Denoising Multi-Scale Stroke Autoencoder**
(pretraining `SharedVisualCoreV8A5` on all 2,748 official glyphs) can break the `modes 20..100` Whitened FEV ceiling
when paired with `SessionSTN` + `V7` `K=4` multi-subunit readout!

Strict Go/No-Go Gate (100% matched to `fk3` & `v8c`):
  1. Canonical `FK3` `W_ref` Whitened `FEV_0..20 / FEV_20..100` (`c0` & `tta`) + own `W` FEV.
  2. ALL-8 Task 3 OCF (`TTA`, `MG25`, `MG49`) + exact `ex_dSG` + `MI`.
  3. Exact Spec435 Fusion Gain onto `v7.1` 10-view `MG49` (`25.434`)!

All artifacts saved strictly under `/data/siclink/work/prod_v9/pretrained_fev/`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r7_fk1a_t3_mg49_and_rankr import FK1_DIR
from exp_r7_fk3_encoder_poc import (
    MultiSubunitMouseReadoutV7,
    compute_unbiased_fev_bands_t3,
)
from exp_r8_crossmouse_pyramid_hires4 import SharedVisualCoreV8A5
from exp_r9_v8c_t1_t2_eval import build_canonical_fk3_w_ref
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import GRID_9_1PX, GRID_25_2PX, load_spec_cluster_bank, score_grid_microgaze_gpu
from prod_task3_v6 import CNN_T3_V6_SPECS, W_V6_T3, compute_krr_t3_ptgain_oof
from session_adapt import detect_train_sess_unit_mask
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import (
    PROD_V5_DIR,
    extract_v1_pyramid_features_warped,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v1_encoder import compute_whitener
from v1_pyramid_se import SEResBlock2D
from v6_cross_mouse import DifferentiableGaborDoG, _eocf_aux_loss_v6

OUT_DIR = Path("/data/siclink/work/prod_v9/pretrained_fev")


# =============================================================================
# 1. PRETRAINED BACKBONE CORES (EXACT 64x64 / 32x32 / 16x16 OUTPUT INTERFACE!)
# =============================================================================
class ResNet34EarlyMidCore(nn.Module):
    """ImageNet-pretrained ResNet34 on 128x128 upsampled RGB glyphs -> exact (64x64, 32x32, 16x16) multi-scale maps!"""

    def __init__(self, high_ch: int = 32, fine_ch: int = 64, core_ch: int = 128, freeze_backbone: bool = False):
        super().__init__()
        self.freeze_backbone = freeze_backbone
        rn = tvm.resnet34(weights=tvm.ResNet34_Weights.IMAGENET1K_V1)
        self.conv1 = rn.conv1
        self.bn1 = rn.bn1
        self.relu = rn.relu
        self.maxpool = rn.maxpool
        self.layer1 = rn.layer1  # 64 ch @ 32x32 for 128x128 input
        self.layer2 = rn.layer2  # 128 ch @ 16x16 for 128x128 input
        del rn

        if freeze_backbone:
            for p in self.backbone_params():
                p.requires_grad_(False)

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        # Lightweight 1x1 + 3x3 adapters mapping ImageNet channels to V7 readout space
        self.ad64 = nn.Sequential(nn.Conv2d(64, high_ch, 1, bias=False), nn.BatchNorm2d(high_ch), nn.ELU(inplace=True))
        self.ad32 = nn.Sequential(nn.Conv2d(64, fine_ch, 1, bias=False), nn.BatchNorm2d(fine_ch), nn.ELU(inplace=True))
        self.ad16 = nn.Sequential(nn.Conv2d(128, core_ch, 1, bias=False), nn.BatchNorm2d(core_ch), nn.ELU(inplace=True))

    def backbone_params(self) -> List[nn.Parameter]:
        mods = [self.conv1, self.bn1, self.layer1, self.layer2]
        return [p for m in mods for p in m.parameters()]

    def adapter_params(self) -> List[nn.Parameter]:
        return [p for m in (self.ad64, self.ad32, self.ad16) for p in m.parameters()]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            for m in (self.conv1, self.bn1, self.layer1, self.layer2):
                m.eval()
        return self

    def forward(self, raw_1ch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # raw_1ch: (B, 1, 64, 64) -> upsample to 128x128 & ImageNet normalize
        x = F.interpolate(raw_1ch, size=(128, 128), mode="bilinear", align_corners=False)
        x = (x.expand(-1, 3, -1, -1) - self.im_mean) / self.im_std
        if self.freeze_backbone:
            with torch.no_grad():
                c1 = self.relu(self.bn1(self.conv1(x)))   # (B, 64, 64, 64)
                l1 = self.layer1(self.maxpool(c1))        # (B, 64, 32, 32)
                l2 = self.layer2(l1)                      # (B, 128, 16, 16)
        else:
            c1 = self.relu(self.bn1(self.conv1(x)))
            l1 = self.layer1(self.maxpool(c1))
            l2 = self.layer2(l1)
        f64 = self.ad64(c1)
        f32 = self.ad32(l1)
        f16 = self.ad16(l2).flatten(2)
        return f64, f32, f16


class ConvNeXtTinyEarlyMidCore(nn.Module):
    """ImageNet-pretrained ConvNeXt-Tiny (`features[0..3]` on 128x128 -> 32x32 + 16x16) + crisp 64x64 GaborDoG branch!"""

    def __init__(self, fe_dog: DifferentiableGaborDoG, high_ch: int = 32, fine_ch: int = 64, core_ch: int = 128, freeze_backbone: bool = False):
        super().__init__()
        self.freeze_backbone = freeze_backbone
        self.fe_dog = fe_dog
        cn = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.stage0 = nn.Sequential(cn.features[0], cn.features[1])  # 96 ch @ 32x32 for 128x128 input
        self.stage1 = nn.Sequential(cn.features[2], cn.features[3])  # 192 ch @ 16x16 for 128x128 input
        del cn

        if freeze_backbone:
            for p in self.backbone_params():
                p.requires_grad_(False)

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        # Crisp 64x64 branch for 1px stroke acuity
        self.high_branch = nn.Sequential(
            nn.Conv2d(fe_dog.out_ch, high_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(high_ch),
            nn.ELU(inplace=True),
            SEResBlock2D(high_ch, dilation=1),
        )
        self.ad32 = nn.Sequential(nn.Conv2d(96, fine_ch, 1, bias=False), nn.BatchNorm2d(fine_ch), nn.ELU(inplace=True))
        self.ad16 = nn.Sequential(nn.Conv2d(192, core_ch, 1, bias=False), nn.BatchNorm2d(core_ch), nn.ELU(inplace=True))

    def backbone_params(self) -> List[nn.Parameter]:
        return [p for m in (self.stage0, self.stage1) for p in m.parameters()]

    def adapter_params(self) -> List[nn.Parameter]:
        return [p for m in (self.high_branch, self.ad32, self.ad16) for p in m.parameters()]

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.stage0.eval()
            self.stage1.eval()
        return self

    def forward(self, raw_1ch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f64 = self.high_branch(self.fe_dog(raw_1ch))
        x = F.interpolate(raw_1ch, size=(128, 128), mode="bilinear", align_corners=False)
        x = (x.expand(-1, 3, -1, -1) - self.im_mean) / self.im_std
        if self.freeze_backbone:
            with torch.no_grad():
                s0 = self.stage0(x)
                s1 = self.stage1(s0)
        else:
            s0 = self.stage0(x)
            s1 = self.stage1(s0)
        f32 = self.ad32(s0)
        f16 = self.ad16(s1).flatten(2)
        return f64, f32, f16


class SSLStrokeCoreWrapper(nn.Module):
    """Wraps `SharedVisualCoreV8A5` (accepting raw_1ch -> GaborDoG -> core) with optional SSL Masked Stroke AE pretraining!"""

    def __init__(self, fe_dog: DifferentiableGaborDoG, high_ch: int = 32, fine_ch: int = 64, core_ch: int = 128):
        super().__init__()
        self.fe_dog = fe_dog
        self.core = SharedVisualCoreV8A5(in_ch=fe_dog.out_ch, high_ch=high_ch, fine_ch=fine_ch, core_ch=core_ch, use_complex_energy=False)

    def backbone_params(self) -> List[nn.Parameter]:
        return list(self.core.parameters())

    def adapter_params(self) -> List[nn.Parameter]:
        return []

    def forward(self, raw_1ch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.core(self.fe_dog(raw_1ch))


def pretrain_ssl_stroke_ae(raw_1ch: np.ndarray, fe_dog: DifferentiableGaborDoG, epochs: int = 120, device: str = "cuda:0") -> dict:
    """Self-Supervised Masked + Denoising Multi-Scale Stroke Autoencoder on all 2,748 official glyphs (`< 1 min`).

    Trains `SharedVisualCoreV8A5` to reconstruct masked strokes (both clean glyph AND multi-scale GaborDoG contour maps!)
    strictly from the 16x16 bottleneck + 32x32 fine scale (forcing mid-level stroke/junction representations!).
    """
    t0 = time.time()
    torch.manual_seed(9101)
    core = SharedVisualCoreV8A5(in_ch=fe_dog.out_ch, high_ch=32, fine_ch=64, core_ch=128, use_complex_energy=False).to(device)
    # Bottleneck-heavy decoder: reconstructs from f16 (primarily) + heavily dropped f32 so f16/f32 MUST encode full stroke geometry!
    dec16_to_32 = nn.Sequential(
        nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.GELU(),
        SEResBlock2D(64, dilation=1),
    ).to(device)
    dec32_to_64 = nn.Sequential(
        nn.Conv2d(128, 48, 3, padding=1, bias=False),
        nn.BatchNorm2d(48),
        nn.GELU(),
        nn.ConvTranspose2d(48, 32, 4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.GELU(),
        nn.Conv2d(32, fe_dog.out_ch, 3, padding=1),
    ).to(device)
    # Auxiliary f64 denoising head (masks 50% pixels)
    head64 = nn.Conv2d(32, 1, 3, padding=1).to(device)

    raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    N = len(raw_t)
    params = list(core.parameters()) + list(dec16_to_32.parameters()) + list(dec32_to_64.parameters()) + list(head64.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    core.train()
    dec16_to_32.train()
    dec32_to_64.train()
    head64.train()
    bs = 128
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for st in range(0, N, bs):
            rb = raw_t[perm[st : st + bs]]
            B = len(rb)
            # Random shift +-4px so SSL core learns translation-equivariant glyph geometry
            dy = torch.empty(B, device=device).uniform_(-4.0, 4.0)
            dx = torch.empty(B, device=device).uniform_(-4.0, 4.0)
            clean_img = warp_raw_bicubic(rb, dy, dx).clamp(0.0, 1.0)
            with torch.no_grad():
                target_dog = fe_dog(clean_img)

            # Block masking (8x8 patches, ~35% masked) + Gaussian noise
            mask_8 = (torch.rand(B, 1, 8, 8, device=device) > 0.35).float()
            mask_64 = F.interpolate(mask_8, size=(64, 64), mode="nearest")
            corrupted = (clean_img * mask_64 + 0.08 * torch.randn_like(clean_img)).clamp(0.0, 1.0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f64, f32, f16_flat = core(fe_dog(corrupted))
                f16 = f16_flat.reshape(B, 128, 16, 16)
                u32 = dec16_to_32(f16)
                # Drop f32 50% of the time so f16 carries full global glyph structure too!
                f32_use = f32 * (torch.rand(B, 1, 1, 1, device=device) > 0.50).float()
                rec_dog = dec32_to_64(torch.cat([u32, f32_use], dim=1))
                rec_64 = head64(f64)
            # Emphasize reconstruction on masked regions (2.5x weight on masked pixels!)
            w_m = 1.0 + 1.5 * (1.0 - mask_64)
            loss_dog = ((rec_dog.float() - target_dog).square() * w_m).mean()
            loss_bce = F.binary_cross_entropy_with_logits(rec_64.float(), clean_img)
            loss = loss_dog + 0.25 * loss_bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
        sched.step()

    print(f"  [SSL Masked Stroke AE Pretrained] {epochs} ep in {(time.time()-t0):.1f}s | final loss={float(loss.item()):.4f}", flush=True)
    sd = {k: v.detach().cpu() for k, v in core.state_dict().items()}
    del core, dec16_to_32, dec32_to_64, head64, raw_t
    torch.cuda.empty_cache()
    return sd


class BackboneV7ProbeModel(nn.Module):
    def __init__(self, core: nn.Module, mouse_specs: Dict[str, Tuple[int, int, int]]):
        super().__init__()
        self.core = core
        self.mouse_specs = dict(mouse_specs)
        self.readouts = nn.ModuleDict({
            m: MultiSubunitMouseReadoutV7(
                n_units=U, n_bins=B, n_sessions=S,
                high_ch=32, fine_ch=64, core_ch=128, temp_rank=6,
                use_surround=True, use_sp_resid=True,
                zero_mean_dmu=True, use_multisubunit=True, n_subunits=4,
            )
            for m, (U, B, S) in mouse_specs.items()
        })


def train_probe_model(
    model: BackboneV7ProbeModel,
    raw_1ch: np.ndarray,
    packs_t3: Dict[str, dict],
    O_dir: np.ndarray,
    backbone_lr_mult: float = 0.15,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[BackboneV7ProbeModel, Dict[str, np.ndarray]]:
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)

    mice = ("mice1", "mice2")
    N_tr = N_CHARS_TRAIN
    raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    O_tr_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)

    gpu_m, stn_params = {}, []
    for m in mice:
        pk = packs_t3[m]
        U, B, S = pk["U"], pk["B"], 4
        D = U * B
        ic = pk["init_shifts"][:, :2].astype(np.float32) - pk["init_shifts"][:, :2].mean(axis=0, keepdims=True)
        s_dy = nn.Parameter(torch.as_tensor(ic[:, 0], dtype=torch.float32, device=device))
        s_dx = nn.Parameter(torch.as_tensor(ic[:, 1], dtype=torch.float32, device=device))
        stn_params.extend([s_dy, s_dx])
        Ys_t = torch.stack([torch.as_tensor(Y.reshape(N_tr, 3, D), dtype=torch.float32, device=device) for Y in pk["Y_list"]], dim=0)
        W_t = torch.as_tensor(pk["W"], dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(np.repeat(pk["su_mask"].astype(np.float32), B, axis=1)[:, None, :], dtype=torch.float32, device=device)
        gpu_m[m] = {"S": S, "D": D, "s_dy": s_dy, "s_dx": s_dx, "Ys_t": Ys_t, "W_t": W_t, "mask_t": mask_t}

    bb_ids = {id(p) for p in model.core.backbone_params() if p.requires_grad}
    bb_p, rf_p, oth_p = [], [], []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in bb_ids:
            bb_p.append(p)
        elif any(k in nm for k in ("raw_mu", "raw_sig", "raw_rho", "raw_dmu2", "raw_sig2", "surr_w", "raw_sub_dmu")):
            rf_p.append(p)
        else:
            oth_p.append(p)

    param_groups = [{"params": oth_p, "lr": lr, "weight_decay": 1e-4}, {"params": rf_p, "lr": lr * 3.0, "weight_decay": 0.0}]
    max_lrs = [lr, lr * 3.0]
    if bb_p:
        param_groups.append({"params": bb_p, "lr": lr * backbone_lr_mult, "weight_decay": 1e-4})
        max_lrs.append(lr * backbone_lr_mult)

    opt_m = torch.optim.AdamW(param_groups)
    steps_ep = (N_tr + batch_size - 1) // batch_size
    sched_m = torch.optim.lr_scheduler.OneCycleLR(opt_m, max_lr=max_lrs, epochs=epochs, steps_per_epoch=steps_ep, pct_start=0.15, anneal_strategy="cos")
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_p, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    train_params = [p for p in model.parameters() if p.requires_grad]

    model.train()
    for ep in range(epochs):
        stn_a = ep >= stn_warmup
        for p in stn_params:
            p.requires_grad_(stn_a)
        perm = torch.randperm(N_tr, device=device)
        for st in range(0, N_tr, batch_size):
            idx = perm[st : st + batch_size]
            bs = len(idx)
            rb = raw_t[idx]
            opt_m.zero_grad(set_to_none=True)
            if stn_a:
                opt_stn.zero_grad(set_to_none=True)

            for m in mice:
                gm = gpu_m[m]
                D = gm["D"]
                jy = torch.randint(-1, 2, (bs,), device=device).float()
                jx = torch.randint(-1, 2, (bs,), device=device).float()
                for s in range(4):
                    dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                    dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                    img_w = warp_raw_bicubic(rb, dy_c[s] + jy, dx_c[s] + jx)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f64, f32, f16 = model.core(img_w)
                    reps = torch.randint(0, 3, (bs,), device=device)
                    yb_w = torch.matmul(gm["Ys_t"][s, idx, reps] * gm["mask_t"][s], gm["W_t"])
                    ps = model.readouts[m].forward_single(f64.float(), f32.float(), f16.float(), sess_idx=s).reshape(bs, D)
                    pw = torch.matmul(ps * gm["mask_t"][s], gm["W_t"])
                    l_ms = (pw - yb_w).square().mean()
                    if ep >= 8 and bs >= 8:
                        l_ms = l_ms + _eocf_aux_loss_v6(pw[None], yb_w[None], O_tr_t, idx, 6.0, 50.0, D)
                    (l_ms * 0.125).backward()
                (0.50 * model.readouts[m].reg_loss(l2_delta=800.0)).backward()

            torch.nn.utils.clip_grad_norm_(train_params, 2.0)
            opt_m.step()
            sched_m.step()
            if stn_a:
                torch.nn.utils.clip_grad_norm_(stn_params, 2.0)
                opt_stn.step()
            if ep >= ema_start:
                with torch.no_grad():
                    if ema_p is None:
                        ema_p = [p.detach().clone() for p in train_params]
                        ema_stn = [p.detach().clone() for p in stn_params]
                    else:
                        for e_p, p in zip(ema_p, train_params):
                            e_p.mul_(0.992).add_(p.detach(), alpha=0.008)
                        for e_p, p in zip(ema_stn, stn_params):
                            e_p.mul_(0.992).add_(p.detach(), alpha=0.008)
        if stn_a:
            sched_stn.step()

    with torch.no_grad():
        for p, e_p in zip(train_params, ema_p):
            p.copy_(e_p)
        for p, e_p in zip(stn_params, ema_stn):
            p.copy_(e_p)
        model.train()
        # Reset BN stats ONLY on non-frozen BN layers!
        frozen_bns = set()
        if getattr(model.core, "freeze_backbone", False):
            for mod_name in ("bn1", "layer1", "layer2", "stage0", "stage1"):
                sub = getattr(model.core, mod_name, None)
                if sub is not None:
                    for mod in sub.modules():
                        if isinstance(mod, nn.BatchNorm2d):
                            frozen_bns.add(id(mod))
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d) and id(mod) not in frozen_bns:
                mod.reset_running_stats()
                mod.momentum = None
        for m in mice:
            gm = gpu_m[m]
            dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
            dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
            for s in range(4):
                for st in range(0, N_tr, 128):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _ = model.core(warp_raw_bicubic(raw_t[st : st + 128], dy_c[s], dx_c[s]))
    model.eval()
    shifts_out = {
        m: np.stack([
            (gpu_m[m]["s_dy"] - gpu_m[m]["s_dy"].mean()).clamp(-7.0, 7.0).detach().cpu().numpy(),
            (gpu_m[m]["s_dx"] - gpu_m[m]["s_dx"].mean()).clamp(-7.0, 7.0).detach().cpu().numpy(),
        ], axis=1).astype(np.float32)
        for m in mice
    }
    return model, shifts_out


@torch.inference_mode()
def predict_probe_grid(
    model: BackboneV7ProbeModel,
    mouse: str,
    raw_1ch: np.ndarray,
    base_shift: Tuple[float, float],
    shift_coords: List[Tuple[float, float]],
    sess_idx: Optional[int] = None,
    batch_size: int = 192,
    device: str = "cuda:0",
) -> np.ndarray:
    model.eval()
    ro = model.readouts[mouse]
    D = ro.n_units * ro.n_bins
    M = len(raw_1ch)
    S_grid = len(shift_coords)
    vy, vx = float(base_shift[0]), float(base_shift[1])
    out = np.empty((S_grid, M, D), dtype=np.float32)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    for si, (oy, ox) in enumerate(shift_coords):
        dy_t = torch.tensor(float(vy + oy), dtype=torch.float32, device=device)
        dx_t = torch.tensor(float(vx + ox), dtype=torch.float32, device=device)
        for st in range(0, M, batch_size):
            rb = raw_gpu[st : st + batch_size]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f64, f32, f16 = model.core(warp_raw_bicubic(rb, dy_t, dx_t))
            y = ro.forward_single(f64.float(), f32.float(), f16.float(), sess_idx=sess_idx).reshape(len(rb), D)
            out[si, st : st + batch_size] = y.cpu().numpy()
    del raw_gpu
    return out


def eval_probe_full(
    model: BackboneV7ProbeModel,
    sh_by_m: Dict[str, np.ndarray],
    t3_data: dict,
    W_ref_by_m: Dict[str, np.ndarray],
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    O_exp: np.ndarray,
    base_10v_cache: dict,
    device: str = "cuda:0",
) -> dict:
    all_chars = np.arange(N_CHARS_TRAIN)
    idx_9 = [GRID_49_3PX.index(sh) for sh in GRID_9_1PX]
    idx_25 = [GRID_49_3PX.index(sh) for sh in GRID_25_2PX]
    c0_idx = GRID_49_3PX.index((0.0, 0.0))

    res_m, mg49_lls_by_m = {}, {}
    for m in ("mice1", "mice2"):
        td = t3_data[m]
        D = td["D"]
        sh = sh_by_m[m]
        pg_all = []
        preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        preds_c0 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pg = predict_probe_grid(model, m, raw_1ch, (float(sh[s, 0]), float(sh[s, 1])), GRID_49_3PX, sess_idx=s, device=device)
            pg_all.append(pg)
            preds_tta[s] = pg[idx_9].mean(axis=0)
            preds_c0[s] = pg[c0_idx]

        fev_ref_c0 = compute_unbiased_fev_bands_t3(td["Y_tr"], td["Y_val"], preds_c0, W_ref_by_m[m])
        fev_ref_tta = compute_unbiased_fev_bands_t3(td["Y_tr"], td["Y_val"], preds_tta, W_ref_by_m[m])

        same_l = [td["Y_tr"][s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
        oth_l = []
        for s in range(4):
            oths = [os for os in range(4) if os != s]
            ds = np.sqrt((sh[oths, 0] - sh[s, 0]) ** 2 + (sh[oths, 1] - sh[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2)
            wp /= np.maximum(wp.sum(), 1e-8)
            oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

        sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(td["res_tr"], preds_tta.mean(0))
        W_inv = np.linalg.inv(sc3.W)
        V_s3 = [sc3.estimate_trial_var_from_block(td["Y_tr"][s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        fev_own = compute_unbiased_fev_bands_t3(td["Y_tr"], td["Y_val"], preds_tta, sc3.W)

        lls_mg25, lls_mg49 = [], []
        for vs in range(4):
            cal_ss = [s for s in range(4) if s != vs]
            sc_cv = CalibratedWhitenedScorer(alpha=0.45)
            sc_cv.W = sc3.W.copy()
            sc_cv.V_base = sc3.V_base.copy()
            srcs_c = [np.concatenate([preds_tta[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
            Yc = np.concatenate([td["Y_val"][cs] for cs in cal_ss], 0)
            Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
            sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
            W_gpu = torch.as_tensor(sc_cv.W, dtype=torch.float32, device=device)
            b_gpu = torch.as_tensor(sc_cv.b, dtype=torch.float32, device=device)
            w0_g = torch.as_tensor(Web[:, 0], dtype=torch.float32, device=device)
            w1_g = torch.as_tensor(Web[:, 1], dtype=torch.float32, device=device)
            w2_g = torch.as_tensor(Web[:, 2], dtype=torch.float32, device=device)
            base_w_g = (torch.as_tensor(same_l[vs], dtype=torch.float32, device=device) @ W_gpu) * w1_g[None, :] + (torch.as_tensor(oth_l[vs], dtype=torch.float32, device=device) @ W_gpu) * w2_g[None, :]
            mu_49_w = [
                (b_gpu[None, :] * ((torch.as_tensor(pg_all[vs][si], dtype=torch.float32, device=device) @ W_gpu) * w0_g[None, :] + base_w_g)).cpu().numpy().astype(np.float32)
                for si in range(len(GRID_49_3PX))
            ]
            mu_25_w = [mu_49_w[i] for i in idx_25]
            del W_gpu, b_gpu, w0_g, w1_g, w2_g, base_w_g
            lls_mg25.append(score_grid_microgaze_gpu(td["Y_val"][vs], mu_25_w, GRID_25_2PX, sc_cv, V_s3[vs], kappa=0.5, gain_sigma=0.20, temp_gaze=0.80, prior_gaze=0.25, device=device, templates_in_w_space=True))
            lls_mg49.append(score_grid_microgaze_gpu(td["Y_val"][vs], mu_49_w, GRID_49_3PX, sc_cv, V_s3[vs], kappa=0.5, gain_sigma=0.20, temp_gaze=0.65, prior_gaze=0.15, device=device, templates_in_w_space=True))
        del pg_all
        mg49_lls_by_m[m] = lls_mg49

        ts25 = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_mg25]
        ts49 = [fit_sinkhorn_temp_nll(ll, all_chars, n_iters=40, device=device) for ll in lls_mg49]
        r25 = [eval_ll_exact_analytical(lls_mg25[vs], all_chars, O_dir, sink_temp=float(np.mean([ts25[cs] for cs in range(4) if cs != vs])) * 0.90, device=device) for vs in range(4)]
        r49 = [eval_ll_exact_analytical(lls_mg49[vs], all_chars, O_dir, sink_temp=float(np.mean([ts49[cs] for cs in range(4) if cs != vs])) * 0.90, device=device) for vs in range(4)]
        res_m[m] = {
            "fev_ref_c0": fev_ref_c0, "fev_ref_tta": fev_ref_tta, "fev_own": fev_own,
            "mg25_OCF": float(np.mean([r["OCF"] for r in r25])), "mg25_ex_dSG": float(np.mean([r["ex_dSG"] for r in r25])), "mg25_MI": float(np.mean([r["MI"] for r in r25])),
            "mg49_OCF": float(np.mean([r["OCF"] for r in r49])), "mg49_ex_dSG": float(np.mean([r["ex_dSG"] for r in r49])), "mg49_MI": float(np.mean([r["MI"] for r in r49])),
        }

    # Fusion check onto v7.1 10-view T3 (`25.434`)!
    keys_10v = [k for k, w in W_V6_T3.items() if w > 0]
    ws_10v = [W_V6_T3[k] for k in keys_10v]
    fuse_out = {}
    for w_add in (0.05, 0.08, 0.12):
        m_o, m_d, m_mi = [], [], []
        for m in ("mice1", "mice2"):
            mult = 0.85 if m == "mice1" else 0.95
            oof_lls, oof_ts = base_10v_cache[m]
            t_new = [fit_global_temp_nll(ll, all_chars, device=device) for ll in mg49_lls_by_m[m]]
            fused_s, ts_s = [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                ks = keys_10v + ["probe"]
                ws = [w * (1.0 - w_add) for w in ws_10v] + [w_add]
                t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys_10v] + [float(np.mean([t_new[cs] for cs in cal_ss]))]
                ll_f = fuse_calibrated_lls([oof_lls[k][s] for k in keys_10v] + [mg49_lls_by_m[m][s]], ws, t_cal)
                fused_s.append(ll_f)
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))
            for vs in range(4):
                cal_ss = [cs for cs in range(4) if cs != vs]
                tc = float(np.mean([ts_s[cs] for cs in cal_ss]))
                P = sinkhorn_log(fused_s[vs], temp=tc * mult, n_iters=50, device=device)
                act = mbr_select(P, O_exp, device=device)
                ocf = float(O_exp[act, all_chars].mean())
                ex_n = float(O_exp[act].mean())
                r_mi = eval_ll_exact_analytical(fused_s[vs], all_chars, O_dir, sink_temp=tc * mult, device=device)
                m_o.append(ocf)
                m_d.append(ocf - ex_n)
                m_mi.append(r_mi["MI"])
        fuse_out[f"add_w{w_add:.2f}"] = {
            "ALL8_Spec435": float(np.mean(m_o)), "d_vs_v71": float(np.mean(m_o)) - 25.434,
            "ex_dSG": float(np.mean(m_d)), "MI": float(np.mean(m_mi)),
            "m1": float(np.mean(m_o[:4])), "m2": float(np.mean(m_o[4:])),
        }

    return {
        "ALL8_MG25": 0.5 * (res_m["mice1"]["mg25_OCF"] + res_m["mice2"]["mg25_OCF"]),
        "ALL8_MG25_ex_dSG": 0.5 * (res_m["mice1"]["mg25_ex_dSG"] + res_m["mice2"]["mg25_ex_dSG"]),
        "ALL8_MG25_MI": 0.5 * (res_m["mice1"]["mg25_MI"] + res_m["mice2"]["mg25_MI"]),
        "ALL8_MG49": 0.5 * (res_m["mice1"]["mg49_OCF"] + res_m["mice2"]["mg49_OCF"]),
        "ALL8_MG49_MI": 0.5 * (res_m["mice1"]["mg49_MI"] + res_m["mice2"]["mg49_MI"]),
        "mice1": res_m["mice1"],
        "mice2": res_m["mice2"],
        "fusion_v71_10v": fuse_out,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.5)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    W_ref_by_m = build_canonical_fk3_w_ref(raw_1ch, fe_dog, device=device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    _, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    # Prepare T3 data packs & cached 10-view v7.1 LLs once
    all_chars = np.arange(N_CHARS_TRAIN)
    packs_t3, t3_data, base_10v_cache = {}, {}, {}
    for m in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(m, rep_name="rc12", transform="pow75")
        B = ev_r.shape[-1]
        D = U * B
        Y_tr_l, Y_val_l = [], []
        for s in range(4):
            yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_l.append(yt)
            Y_val_l.append(yv[:, 0].reshape(N_CHARS_TRAIN, D))
        res_tr = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_l], axis=0) * np.sqrt(3.0 / 2.0)
        W_tr = compute_whitener(res_tr, alpha=0.60)
        su_m = detect_train_sess_unit_mask([ev_r[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh = np.load(PROD_V5_DIR / m / "init_shifts" / "init_t3.npy")
        packs_t3[m] = {"Y_list": Y_tr_l, "W": W_tr, "init_shifts": init_sh, "su_mask": su_m, "U": U, "B": B}
        t3_data[m] = {"Y_tr": Y_tr_l, "Y_val": Y_val_l, "res_tr": res_tr, "U": U, "B": B, "D": D}

        cdir_mg49 = FK1_DIR / "t3_mg49_oof_cache" / m
        oof_lls, oof_ts = {}, {}
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            with np.load(cdir_mg49 / f"{vk}_mg49_multi.npz", allow_pickle=False) as z:
                oof_lls[vk] = [z[f"mg49_t065_p15_s{s+1}"].astype(np.float32) for s in range(4)]
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls[vk]]
        oof_lls["KRR_v5"] = compute_krr_t3_ptgain_oof(m, raw_1ch, ref_stats, device=device)
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        oof_lls["C_v5"] = [np.load(PROD_V5_DIR / m / "C_contrastive_fine24_v5" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["C_v5"]]
        oof_lls["D_white_gated_v6"] = [np.load(PROD_V6_DIR / m / "D_white_gated_v6" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["D_white_gated_v6"]]
        base_10v_cache[m] = (oof_lls, oof_ts)

    mouse_specs = {m: (packs_t3[m]["U"], packs_t3[m]["B"], 4) for m in ("mice1", "mice2")}

    print("=" * 124)
    print("TRACK 9.1B: PRETRAINED MID-LEVEL VISION BACKBONES & SSL STROKE AE `FEV_20..100` PROBE (vs V7 22.959 / v8c 23.049)")
    print("=" * 124, flush=True)

    # Pretrain in-dataset SSL Masked Stroke AE once (~35s)
    ssl_sd = pretrain_ssl_stroke_ae(raw_1ch, fe_dog, epochs=120, device=device)

    specs = [
        ("resnet34_frozen",  lambda: ResNet34EarlyMidCore(freeze_backbone=True),                 0.00, 80),
        ("resnet34_ft",      lambda: ResNet34EarlyMidCore(freeze_backbone=False),                0.15, 80),
        ("convnext_tiny_ft", lambda: ConvNeXtTinyEarlyMidCore(fe_dog, freeze_backbone=False),    0.15, 80),
        ("ssl_stroke_ae_ft", lambda: SSLStrokeCoreWrapper(fe_dog),                               0.50, 90),
    ]

    summary_p = OUT_DIR / "r9_pretrained_fev_summary.json"
    summary = {"refs": {"V7_MG25": 22.959, "v8c_MG25": 23.049, "v71_10v_Spec435": 25.434}, "variants": {}}

    for tag, core_fn, bb_mult, ep in specs:
        t_v = time.time()
        wait_for_free_vram(2.5)
        core = core_fn().to(device)
        if tag == "ssl_stroke_ae_ft":
            core.core.load_state_dict(ssl_sd)
        model = BackboneV7ProbeModel(core, mouse_specs).to(device)

        ck_p = OUT_DIR / f"{tag}_t3_seed42.pt"
        if ck_p.exists():
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            sh_t3 = ck["shifts_by_mouse"]
        else:
            model, sh_t3 = train_probe_model(model, raw_1ch, packs_t3, O_dir, backbone_lr_mult=bb_mult, epochs=ep, batch_size=64, lr=2.5e-3, seed=42, device=device)
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "shifts_by_mouse": sh_t3}, ck_p)

        res = eval_probe_full(model, sh_t3, t3_data, W_ref_by_m, raw_1ch, O_dir, O_exp, base_10v_cache, device=device)
        res["train_eval_min"] = round((time.time() - t_v) / 60.0, 2)
        summary["variants"][tag] = res
        summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        best_f = max(res["fusion_v71_10v"].items(), key=lambda kv: kv[1]["ALL8_Spec435"])
        print(
            f"  [{tag:18s}] ({res['train_eval_min']:.1f}m) MG25={res['ALL8_MG25']:6.3f} (ex_dSG={res['ALL8_MG25_ex_dSG']:+6.3f}, MI={res['ALL8_MG25_MI']:.3f}b) "
            f"| MG49={res['ALL8_MG49']:6.3f} "
            f"| FEV_c0 m1={res['mice1']['fev_ref_c0']['FEV_0..20']:4.1f}/{res['mice1']['fev_ref_c0']['FEV_20..100']:4.1f}% "
            f"m2={res['mice2']['fev_ref_c0']['FEV_0..20']:4.1f}/{res['mice2']['fev_ref_c0']['FEV_20..100']:4.1f}% "
            f"| Best v7.1 Fusion ({best_f[0]}): {best_f[1]['ALL8_Spec435']:6.3f} ({best_f[1]['d_vs_v71']:+5.3f}, MI={best_f[1]['MI']:.3f}b)",
            flush=True,
        )
        del model, core
        torch.cuda.empty_cache()

    print(f"\n>>> TRACK 9.1B PRETRAINED FEV PROBE COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {summary_p} <<<", flush=True)


if __name__ == "__main__":
    main()
