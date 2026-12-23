# SiClink Mouse Visual Reconstruction BCI Challenge — Open Solution (`v10`, Public LB `63.03739`)

Complete open-source code, zero-leakage validation ledger, and lossless prediction index for our **7-for-7 monotonic solution** (**Public LB `63.03739`**, submission `ref=60246391`) to the [SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge).

- **Code license:** Apache-2.0 (all training, verification, SwapGuard audit, inference, and submission packaging scripts in `code_bundle.zip` and `rebuild_submission.py`).
- **Released predictions license:** CC BY 4.0 (`predictions_index.csv` + `own_pixels.npz`). No raw competition training pictures are redistributed; training-set glyph matches are stored strictly as indices into the competition's `train/pictures.npz`.
- **Verified Pixel SHA-256 (30,200 decoded `64x64` uint8 images):** `b41c259ab337671394ea604a7e72ce3508b89a1e2da490625effceb06524ed61`

---

## 1. Monotonic Public Leaderboard Progression (7-for-7 Wins)

By locking untouched tasks 100.00% pixel-identical across staggered single-task submissions (`prod_package_staggered.py`), every leaderboard delta measures exact ground-truth single-task gain $\Delta S_k = 3 \times \Delta\text{LB}$:

| Submission | Ref | Public LB OCF | $\Delta$LB | Implied $\Delta S_k$ | Upgraded Component |
|---|---|---:|---:|---:|---|
| Day 1 (`v1`) | `59920114` | `56.85283` | — | — | 3-paradigm whitened baseline |
| Day 2 (`v3`) | `59941664` | `58.58697` | `+1.73414` | — | 4-paradigm 8-view + exact OCF |
| Day 3 (`v5`) | `60000596` | `60.51165` | `+1.92468` | — | Full-family `SessionSTN_v2` + `c1b` Joint EM + `ptGain` + directed `O_dir` |
| Day 4 (`v5.2`) | `60032669` | `60.79722` | `+0.28557` | `T3 +0.85671` | Task 3 `W_CLEAN` + `MG25(±2px)` + offline `Spec435` prototypes |
| Day 5 (`v6.1`) | `60083327` | `61.98057` | `+1.18335` | `T2 +3.55005` | Task 2 9-view `eocf_t6` + `V6_CrossMouse` + `D_white_gated_v6` + `A_U`-mapped `MG49` |
| Day 6 (`v7.1`) | `60152843` | `62.22247` | `+0.24190` | `T3 +0.72570` | Task 3 10-view `MG49(±3px)` + `<36k` Pure-Spatial OCF FCN (`Crisp Best-of-4`) |
| **Day 7 (`v10`)** | **`60246391`** | **`63.03739`** | **`+0.81492`** | **`T2 +2.44476`** | **Task 2 5-seed `Triple-NeuroCLIP` (`Anscombe+Pow75+CrossMouse`, `MG49_t05`) + In-EM & 3-Subspace `Z_nc` Woodbury LOO-Ridge `SupEM_Aff6`** |

---

## 2. Architecture & Key Scientific Breakthroughs

### A. Core Retinotopic & Physiological Foundations (`siclink_core.py`, `stn_v5.py`, `prod_common.py`)
1. **`SessionSTN_v2` Joint Retinotopic Alignment**: Across days `s1..s4` and `session5`, mouse gaze/retinotopy shifts by `2–8 px` (`m1` X-span `7.5 px`, `m2` Y-span `5.5 px`). Warping raw `64x64` stimuli via bicubic `SessionSTN_v2` before differentiable Gabor/DoG frontends (`DifferentiableGabor` / `DifferentiableGaborDoG`) aligns all sessions into a shared canonical retinal frame.
2. **SwapGuard-Clean Wiener-ZCA Day-Shift Estimator (`find_day_shift_v5`)**: Whitened signal-subspace spectrum-locked cosine Sinkhorn with `n_null=8` exact predictive SE gating (`z_gate=2.5`) eliminates a `40%` false-positive rate on unit-permuted nulls down to **`0/30 FP`**, while cleanly recovering blind `session5` shifts (`m1 (+1.5, 0.0) z=10.7–11.8`, `m2 (+2.0, -0.5) z=2.9–3.5`).
3. **`/ D`-Normalized Expected-OCF Auxiliary Loss (`eocf_t6, lam=50, tau_m=6.0`)**: Normalizing expected-OCF auxiliary loss by response dimension `D` balances auxiliary/WMSE gradient norms (`0.10–0.18x`) and improves all 3 tasks simultaneously at zero inference cost.
4. **Cross-Mouse Shared Visual Core (`V6_CrossMouse`, `V7_CrossMouse_HiRes4`)**: Multi-scale `64->32->16` visual backbone trained jointly on both mice (`134 + 78 = 212` units x 4 sessions = `848` targets) with low-DOF anisotropic `Gaussian2D` spatial RF and `K=4` high-resolution subunit readouts.
5. **Whitened-Subspace Nonlinear Decoder (`D_white_gated_v6`)**: Strips the `35x` correlated cortical wave *before* Layer 1 via top-192 noise-whitened signal coordinates + 48 latency/burst modes, feeding a 3-block Residual SwiGLU network trained with OCF-soft cross-entropy.
6. **Per-Trial MicroGaze (`MG49 ±3px`) + Marginal Gain (`ptGain, sigma=0.20`)**: Marginalizing over a `7x7` `±3 px` microgaze grid per trial (`A_U`-mapped on Task 2; direct W-space `asub` on Task 3) plus closed-form per-trial gain invariance yields large monotonic gains on both Task 2 and Task 3.

### B. Task 1 (`v5`, `prod_task1_v5.py`) — Unseen Characters (340 chars, 20 trials)
- Own-block standardization (`zscore_test_by_train=False`) + `T0(300)`-centered predictions across 7 shift-aligned views (`A1..A5`, Woodbury-LOO Gabor KRR, Contrastive Fine24).
- 4-round Variational Subset-Prior EM over `T0(300) + T3(1,321) = 1,621` open-licensed glyphs (`SourceHanSansSC-Regular.otf`, SIL OFL 1.1; `characters.json`, MIT) achieving blind `M1<->M2` `34/40` consensus (`#40->#41` cliff `+0.827`, Synth-Drift NULL `1/40, 0/40`).
- `W_CLEAN` 340-way decoding + cross-session coupling (`w_xday=0.10`) + exact directed `340x340` OCF binary MBR.

### C. Task 2 (`v10`, `prod_task2_v10.py`) — Cross-Day `session5` (2,748 chars, 4 trials)
- **Paradigm 6 — 5-Seed `Triple-NeuroCLIP` (`Anscombe` + `Pow75` + `CrossMouse`, `exp_r9_neuroclip_poc.py`, `exp_r10_neuroclip_v2_poc.py`, `prod_train_v10.py`)**:
  - Dual-channel `(2, U, 12)` neural input (raw + unit-whitened) -> temporal depthwise conv + 2-layer Transformer self-attention + SwiGLU projection; GaborDoG SE-ResNet spatial-pyramid (`4x4+2x2+1x1`) visual tower; trained with symmetric OCF-soft InfoNCE + neural-to-neural (`N2N`) contrastive loss (`apply_aug=False` BN refresh).
  - Pure zero-shot (`sess_idx=None`) 5-seed `Triple-NeuroCLIP MG49_t05` reaches **`43.646 OCF`** (`MI 6.276b`, `TrueUnitSG 12.23 [0.07%]`) standalone across ALL-8 LOSO folds.
- **In-EM & Post-EM 3-Subspace Woodbury LOO-Ridge `SupEM_Aff6` (`verify_v10_t2_all8_em.py`, `exp_r10_t2_stage3c_peak.py`)**:
  - 5-seed `Triple-NeuroCLIP` enters Round 0..5 Joint EM directly (`w_nc_em=0.25, in_em_lam=1.25, in_em_bnc=0.55`) alongside the 10-view `v8` stack (`A1_v6, A5_v6, V7_CrossMouse_HiRes4, V6_CrossMouse, A3_v5, A4_v5, KRR_v5, C_v5, D_white_v6 + 8% FanoQP-EM`) + gated 6-DOF affine (`z_gate=2.5, 0/8` null FP).
  - Post-EM **3-Subspace (`Z_ansc + Z_pow75 + Z_nc`) Free-Rotation Target-Own-Subspace Alignment (`PostGW`)** uses **Exact Woodbury Leave-One-Out Ridge ($H_{jj}^{\text{LOO}} \equiv 0$, `max|H_jj| = 2.44e-8`)** over `B_em + 0.55 B_nc_vis` (`w_nc=0.32, lam_gw=2.25, ptGain=0.20`) + exact directed `O_dir` binary MBR (`mbr_mult=0.65`).
- **Zero-Leakage ALL-8 LOSO & 3-Way `TrueUC_SG` Verification**:
  - **TRUE Zero-Leak ALL-8 CV = `53.060 OCF`** (`+2.881` vs live `v6.1 50.179`, `+2.363` vs `v8.1 Nested 50.697`; `ex_dSG = +41.211`, `MI = 7.1825b`, `m1 = 63.16`, `m2 = 42.96`; Strict Nested-LOFO `52.941`).
  - **Full 8/8 3-Way TRUE Neural-Unit-Permutation SwapGuard PASS**: `ColPermAbl = 26.88 (+26.02 causal)`, `E2E_SG = 11.89 (max T1 0.11%)`, **`TrueUC_SG = 11.84 (max T1 0.04%)`**, **Stage-4 Full-EM `TrueUnitPerm` ALL-8 = `12.45 (max T1 0.18%, MI -1.136b)`**.
  - **Live Kaggle Transfer**: `ΔS_2 = +2.44476 OCF` = **`91.0%`** transfer of 2-DOF 7-fold CV `+2.687`!

### D. Task 3 (`v7.1`, `prod_task3_v7_mg49_fk2.py`) — Single-Trial `session1–4` (2,748 chars, 1 trial)
- 10-view WMSE+EOCF loss-diverse ensemble (`W_V6_T3`) + `MG49(±3px, t=0.65, p=0.15)` + `ptGain(0.20)` + offline directed-OCF PAM `Spec435` cluster prototypes (`u<=15.8`).
- **Translation-Equivariant Pure-Spatial OCF Synthesizer (`fcn19_b00`, `<36k` params, zero character-ID inputs)** with **Crisp Best-of-4 paired aligned top-64 OCF gate (`margin=0.50`)**:
  - ALL-8 official `src.ocf.score` = **`25.643`** (`+0.567` vs `v5.2`, `null=13.51`, `dSG=+12.136`, wins 8/8 folds and unseen `unseen_340` `+0.569 m2`).
  - **Live Kaggle Transfer**: `ΔS_3 = +0.72570 OCF` (`128%` of CV `+0.567`).

### E. Bonus Research Code Included in `code_bundle.zip` (Unpackaged Round 10.4 & Round 11)
We also open-source our latest in-progress scripts so the community can push well past `63.04`:
- `exp_r10_t3_v10_neuroclip_unet.py`: Fusing 5-seed `Triple-NeuroCLIP` (`MG49_t05`) into Task 3 Bank (`25.434 -> 25.970 [+0.536]`) + multi-scale `UNet25Rot_v10` (`269k` params, `±6°/±10°` rotation-aware OCF loss) reaching **`26.419 (+0.776 vs live v7.1)`** official OOF OCF (`dSG = +12.924 [+0.788]`, not yet submitted!).
- `exp_r11_0_zero_retrain_high_leverage.py`: Zero-retrain Task 3 same-day `NeuroCLIP N2N` + same-day Woodbury LOO `PostGW`, and Task 2 column-purity weighted generalized Woodbury LOO-Ridge (`unit test max|H_jj^LOO| = 4.37e-8`).
- `exp_r11_1_lean_core_lovo.py` & `exp_r11_2_neuroclip_transductive_pilot.py`: Anti-bloat Lean Core pruning and `MG49`-isomorphic, RMS-locked target-day transductive self-training on `NeuroCLIP`.

---

## 3. Dataset Contents & Exact Submission Rebuild

| File | Description |
|---|---|
| `README.md` | Full methodology, CV/SwapGuard/LB ledger, and reproduction guide |
| `code_bundle.zip` | Complete scrubbed Python codebase (`138` scripts) + `results_ledger_2026_W51.md` + `LICENSE_APACHE2.txt` |
| `rebuild_submission.py` | Standalone Apache-2.0 script that rebuilds exact `63.03739` `submission.csv` + `kaggle_submission.zip` |
| `predictions_index.csv` | 30,200-row lossless manifest referencing competition `train/pictures.npz` (`kind=index`) or `own_pixels.npz` (`kind=pixels`) |
| `own_pixels.npz` | Our own synthesized Task 1 unseen glyphs & Task 3 spatial-OCF images (`uint8`, `64x64`) |

Run on Kaggle (attaching both the competition dataset and `shipeixing/siclink-v10-lb63-03739-open-solution`):
```bash
python rebuild_submission.py --out-dir /kaggle/working
```
Expected verification output:
```text
Pixel SHA-256 MATCH: b41c259ab337671394ea604a7e72ce3508b89a1e2da490625effceb06524ed61
```
