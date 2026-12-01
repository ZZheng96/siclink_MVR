# 实验 86：m1s1 固定 c1–c100 的 transfer-head 4/4

## 结果

- **当前 canonical screening 结果：23/100**（4/4 且互不重复；23 个编码全部正确；未通过多折/跨鼠稳健性验证，不接生产）
- 同口径 `csls + column` 基线：**18/100**
- HANDOFF 之前最好：**19/100**
- 本实验相对 HANDOFF：**+4**
- m1s1 R1–R3 的 Hungarian 输出仍为 **100/100/100 identity**，因此
  `4/4` 等于 R4 的单次 100 类判别正确数。
- 50 组独立数值扰动复评全部为 **23/100**，结果稳定。

**继续实验的最佳观测：25/100**。加入一个 session-aligned linear 分支（dev 权重 -0.375）后，clean m1 dev 为 `[28,24,28]`（mean 26.67/min 24），target 25/100，50 组扰动也全部为 25。**但该结果未通过稳健性验证**：

- m1 dev 的 nested leave-one-session-out 重选权重后为 `[21,20,25]`，mean 22/min 20；aligned 分支在所有折均未被选中；
- 把同一组 m1-selected 权重迁移到 m2 R4 后，m2 dev 从 `base+D` mean 14.0 降到 11.25；
- 继续叠加 m1-only MLP + ridge 到 dev mean 28.33/min 25 后，target 反而降到 19/100；
- 直接用 m1 s2-s4 + m2 s1-s4 共 7 个 clean dev block 做 maximin 联合选择（权重 m1-only=0, all-m1 MLP=0.25, aligned=-0.5）时，7 折 dev mean 19.0/min 12，但 target 只有 **18/100**。

因此 **25/100 只记为 m1-dev-selected screening 候选，不进入 canonical 结果**。详见 `exploratory/FROZEN_FOURBRANCH_RESULTS.json`、`NESTED_M1_LOO.json`、`M2_TRANSFER_VALIDATION.json`、`FROZEN_SIXBRANCH_RESULTS.json` 和 `FROZEN_SEVENFOLD_RESULTS.json`。

当前 canonical 配方由三个分支组成：

1. m2-trained 线性 transfer-head soup（主分支）；
2. m1-only 线性 transfer head（dev 选择权重 0.375）；
3. all-m1 MLP transfer head（dev 选择权重 0.5）。

clean m1 dev `s2/s3/s4 R4` 上最终为 `[28,24,25]`，mean 25.67、min 24。

## 进一步表征尝试（均阴性）

- 训练新的 all-R4 50ms 2748 类 backbone：dev ensemble `[17,13,23]`，target 11，融合最优权重为 0。
- 25+50ms raw counts 100 类 contrastive MLP：dev `[11,7,10]`，融合最优权重为 0。
- e53_50e9 全模型 fine-tune 到 100 类：dev `[17,8,14]`，融合最优权重为 0。
- glyph similarity smoothing：dev 可到 `[28,24,26]`，target 仍为 23。
- m1+m2 7 折 maximin 选权重：target 18。
- CORAL：同 session R1–R3/R4 协方差校正后，dev `[28,25,26]`，target **24/100**，无增益。


统一记录见 `exploratory/NEGATIVE_REPRESENTATION_RESULTS.json`。这说明当前数据量/表征下，继续换 head 或做浅层校准都不能得到可验证增益。

## 全量 2748 字图结果

- 全量 CSLS100 基线：**462 unique / 572 hits**，前100类只有 13 hits / 13 unique。
- 直接训练 2748 类 hidden-feature ridge transfer head，8 折交叉拟合只有 **5 hits / 5 unique**，远低于基线。
- 可部署的 c0–c99 all-row 校正：unique 可到 **523**，但 hits 崩到 **235**；保持 hits≥572 时 unique 仍为 **462**。
- 只在真实 c0–c99 行上应用校正可到 526/707，但使用了行标签选择校正行，**属于泄漏，结果作废**。
- c0-vs-rest 二分类 gate 的 8 折 AUC 均值只有 **0.482**，无法可靠识别应校正的 trial。

**结论：当前最佳 c100 方案不能直接迁移到全量 2748 gallery，也不能在保持 hits≥572 的前提下过 500 unique。** 详见 `exploratory/FULL_GALLERY_RESULTS.json`。

## 严格选择协议

- 目标：`mice1/session1/repeat4` 的固定 target ID 0–99。
- 开发集：`mice1/session2/3/4/repeat4`，共 3 个 clean block。
- **m1s1 R4 从所有 head 训练和超参选择中排除。**
- base score：
  `z(csls)+z(column)+b0*z(e53_10e7)+b4*z(v5_250e7)+bm*z(mean6)`。
- transfer head 特征：18 个生产 hidden-feature bank（6 配置 × 3 seeds）。
  - 线性分支使用 12 个初始化 seeds；
  - MLP 分支使用 3 个初始化 seeds；
  - m1-only 分支不使用 m2 数据，m2/all-m1 分支使用 m2 全部 repeats。
- 权重选择采用 clean m1 dev 上的 greedy maximin：
  先最大化最差 session 的 robust 4/4，再最大化 mean，再选更小的 `|w|`。
- 最终 Hungarian 前使用 scale-relative Gaussian tie-break：
  `eps=1e-3*std(score)`，100 次扰动后对 assignment frequency 再做 Hungarian。

## 已否定的假阳性

- 早期单次 24–26/100：dev-fold 训练含 m1s1 R4 标签，且 Hungarian 对浮点差异敏感；排除泄漏后不能复现，不计入成绩。
- 一次 cached-logit ridge 出现 90+/100：根因是把
  `(config, row, col)` 直接 `reshape(K, -1)`，混入了不同 trial 的 logits；
  正确构造应为 `transpose(row, config, col)` 后再 reshape。该结果已作废。
- 相关探索脚本/结果在 `exploratory/`，不得引用为成绩。

## 文件

- `train_transfer_heads.py`：all-m1 线性 transfer heads。
- `evaluate.py`：三分支 clean dev 选择、robust Hungarian、最终 4/4。
- `base_scores.npz`、`config_logits.npz`：固定 base readouts。
- `transfer_linear_allm1_scores.npz`：m2/all-m1 线性 branch。
- `transfer_linear_m1only_scores.npz`：m1-only 线性 branch。
- `transfer_mlp_allm1_scores.npz`：all-m1 MLP branch。
- `base_variant_soup.json`：线性主分支的 10 个 dev-selected variants。
- `RESULTS.json`：协议、权重、dev 表、指标和 SHA256。
- `predictions.npz`：最终与基线 Hungarian 编码。
- `data/derived/transfer_head_v1/*.npz`：训练所需 70MB hidden-feature cache，已 gitignore。
- 本目录的分数/预测 `*.npz` 按仓库规则 gitignore；`RESULTS.json` 记录其 SHA256。

运行：

```powershell
.\.venv\Scripts\python.exe -B test\68_repeat_split\86_transfer_head_soup\evaluate.py
```

## 边界

- m1s1 R4 已被历史探索反复查看，**不是 pristine blind test**；
  本结果只是固定公开 train 上的 screening，不是 Kaggle/Private 分数。
- 不涉及隐藏测试标签、trial index/顺序、行号 identity prior 或人工 ID 对齐。
- 生产 v5、提交包和 Kaggle 分数未变化。
