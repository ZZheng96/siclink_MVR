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


## 6. 完整 canonical（实验 86 配方）在 dev0 上实测

为让跨组比较可比，把实验 86 的完整配方（base + 18bank×12seed linear soup + m1-only linear + 6×3 MLP，冻结权重 0.375/0.5 与 10 个 variant）重实现为 panel_canonical.py，对两组跑同一份代码：

| 组 | dev（m1 s2/s3/s4 R4） | dev 均值 | **target（m1s1 R4）** |
|---|---|---:|---:|
| c0–c99 | 23 / 23 / 25 | 23.7 | **21** |
| dev0 | 37 / 21 / 27 | **28.3** | **20** |

- **实现校验**：分支配对 86 缓存 	ransfer_*_scores.npz 的相关系数 linear_all **1.0000**（acc 18=18）、linear_m1 **1.0000**（20=20）、MLP **0.9936**（27 vs 29，非确定性头）；base 与 86 ase_scores.npz 相关 0.9955–0.9963（block0 均为 18）。因此本实现比记录值低约 2 分（c0–c99 canonical 21 vs 23），但两组同代码，比较公平。
- **结论反转**：dev0 在 base/LDA 读数上领先（26/23 vs 18/17），dev 均值也更高（28.3 vs 23.7），但 **target 块反而更低（20 vs 21）**。⇒ **组间优势依赖读数，不能迁移到 canonical 的目标块；换组无法提高 4/4。**

脚本：panel_canonical.py（单组约 13 分钟，4 折 × (216+216+54) 个 head）。


## 7. 可迁移提升在 dev0 上的复核

| 实验 | 原理 | dev0 结果 | 判定 |
|---|---|---|---|
| E16 全库归一化 | 用整块 2748 候选估 CSLS/hubness 与 column 统计 | dev7 均值 18.14 → **20.14**（6/7 block 非负），held 26 → **28**；c0–c99 上仍 inert（17.88→18.00，target 18） | **组相关正增益**：只在 dev0 有效；可做成 dev 可选的规则（dev 均值提升 ≥1 才启用），但离 40 仍远 |
| E17 dev 选融合权重 | 在新组 7 个干净块上选 base+LDA 权重 | β=0 target 26；β=0.25（dev 最优）target **24** → dev 选择反而降低 held | 阴性，与实验 88 E9 的 dev-overfit 一致 |
| E2/E14 复核 | 收缩 LDA / margin head | LDA 单独 23（已测）；margin 未在 dev0 上单独重训 | 已由 base(26)/canonical(20) 覆盖，无新增 |

**比例（dev0 held = m1s1 R4）**：base **26**，LDA **23**，canonical **20**，全库归一化后 base **28**。仍未达 40。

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
