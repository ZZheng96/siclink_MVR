# 实验 90：换到预注册新组 dev0（c100）

日期：2026-12-01。目标：先让"任意 100 类面板"的生产特征抽取与历史缓存**完全一致**，再在另一个组上做**同一套读数**的对比。

## 1. 抽取器已复现（关键前置）

`panel_extract.py` 对任意 100 类面板，抽 6 配置 × 3 seed 的生产 hidden bank 与 base logits：

- 与 `data/derived/transfer_head_v1/{m1,m2}_hidden.npz` 的最大绝对误差 **2.9e-06**（corr = 1.000，18 个 bank 全部对上）；
- 与 `86_transfer_head_soup/config_logits.npz` 的 `c0 / c4 / mean6` 最大绝对误差 **4.8e-06**；
- 关键实现细节：生产模型吃的是**已经过 session normalizer（log1p + mean/scale）的特征**，**不再**叠加模型自身的 `feature_mean/feature_scale`（该 checkpoint 的这两个 buffer 是恒等）。早先自实现把两者叠加，才只有 r=0.82。
- 配置轴顺序（cache 序）：`e53_10e7, e53_25e12, e53_50e9, v5_125e7, v5_250e7, v5_50e7`；`c0 = e53_10e7`，`c4 = v5_250e7`，`mean6 = 六个配置的均值`。

## 2. 预注册新组

**dev0** = `panel_v2/panels_v1.json` 的 `dev_panels[0]`，100 类（类表 `dev0_classes.txt`），与 c0–c99 完全不重叠；该组在 panels_v1 冻结时只按 7 个干净块的基线下标分层，**没有看过 block 0**。因此可用它做 block 0 的 held 评估。

## 3. 同代码对比（base / LDA soup / 融合）

| 组 | base block0 (m1s1R4) | LDA block0 | LDA m1 dev 均值 | LDA m2 dev 均值 |
|---|---|---|---|---|
| c0–c99 | **18** | **17** | 25.3 | 16.5 |
| **dev0** | **26** | **23** | **28.3** | 17.0 |

- 两个读数、dev 与 target 上方向一致：**dev0 明显更容易**（block0 +8 / +6，m1 dev +3）。
- base+LDA 融合（β 网格）在 dev0 上没有增益（β=0 最好：block0 26；c0–c99 上 β=0.75 把 18→20）。
- 参考：c0–c99 的完整 canonical（实验 86）= 23；canonical 相对 LDA 的增量在 c0–c99 上是 +6，故 **dev0 的 canonical 估计 ~28–29**，需下一轮实测。

## 4. 结论（原理 + 比例）

**原理**：换到冻结时未看过 block 0 的另一组 100 类（dev0），在同一读数下检验"组难度"是否真实存在。

**比例**：dev0 的 block0 = **26/100**（base）/ **23/100**（LDA soup），c0–c99 为 **18 / 17**；同一代码下新组高 +6~+8，**仍未达 40**（canonical 估计 ~28–29，下轮实测）。

## 5. 复现

```powershell
# 1) 抽取（每鼠约 3-4 分钟）
.\.venv\Scripts\python.exe -B test\68_repeat_split\90_c100_panel_dev0\panel_extract.py dev0 <classes.csv>
# 2) 同代码对比
.\.venv\Scripts\python.exe -B test\68_repeat_split\90_c100_panel_dev0\panel_compare.py
.\.venv\Scripts\python.exe -B test\68_repeat_split\90_c100_panel_dev0\panel_fusion_compare.py
# 3) 抽取器对齐证据
.\.venv\Scripts\python.exe -B test\68_repeat_split\90_c100_panel_dev0\confirm_extractor.py
.\.venv\Scripts\python.exe -B test\68_repeat_split\90_c100_panel_dev0\try_preprocess_variants.py
```
