# 实验 86：m1s1 固定 c1–c100 的 transfer-head 4/4

## 结果

- **clean dev-selected 结果：21/100**（4/4 且互不重复；且全部 21 个编码正确）
- 同口径 `csls + column` 基线：**18/100**
- HANDOFF 之前最好：**19/100**
- 本实验相对 HANDOFF：**+2**
- m1s1 R1–R3 的 Hungarian 输出仍为 **100/100/100 identity**，因此
  `4/4` 等于 R4 的单次 100 类判别正确数。
- 20 组独立数值扰动复评均为 **21/100**，没有分配噪声波动。

**结论：训练侧 transfer head 只给出了小幅、真实但有限的提升（+2）。**
没有达到 HANDOFF 中设想的 30/100，也没有改变生产 v5 或 Kaggle 提交。

## 严格选择协议

- 目标：`mice1/session1/repeat4` 的固定 target ID 0–99。
- 开发集：`mice1/session2/3/4/repeat4`，共 3 个 clean block。
- **m1s1 R4 从所有 head 训练和超参选择中排除。**
- base score：
  `z(csls) + z(column) + b0*z(e53_10e7 logits) + b4*z(v5_250e7 logits) + bm*z(mean6 logits)`
- head：
  - 18 个生产 hidden-feature bank（6 配置 × 3 seeds）；
  - 每个 bank 训练一个 512→100 线性分类头；
  - 12 个 head 初始化 seeds；
  - 训练数据：m1 全部 session R1–R3、m1 s2–s4 R4、m2 全部 repeats；
  - 排除 m1s1 R4。
- 权重网格 `w = 0:0.125:2.5`。
- 在每个 base variant 上按 clean m1 s2–s4 的 mean/min robust 4/4 选 `w`；
  variant 的 dev mean 和 dev min 均在各自最大值 1.0 分以内时进入 variant soup。
- 最终 Hungarian 前使用 scale-relative Gaussian tie-break：
  `eps=1e-3 * std(score)`，100 次扰动后对 assignment frequency 做 Hungarian。

选中的 10 个 base variants 与权重清单见 `RESULTS.json`。

## 为什么不是 24–26

探索阶段曾得到 24–26/100 的单次结果，但它们不计入结论：

1. **目标泄漏**：早期 dev-fold head 训练包含了 m1s1 R4 的标签，
   导致超参数/dev 指标被目标污染。
2. **Hungarian 数值敏感**：100×100 弱信号分配在极小的浮点差异下会改变
   permutation；单次 24–26 不能被重复的扰动复评稳定复现。
3. 重新训练所有 dev heads 并排除 m1s1 R4 后，clean dev-selected 结果稳定为 21。

相关无效探索脚本和结果保留在 `exploratory/`，不得作为成绩引用。

## 文件

- `train_transfer_heads.py`：12-seed transfer heads；输出 `transfer_linear_allm1_scores.npz`。
- `evaluate.py`：clean dev 选择、variant soup、robust Hungarian、最终 4/4。
- `base_scores.npz`：m1 s1–s4 的 csls/column 100×100 分数。
- `config_logits.npz`：c0/c4/mean6 的已种子平均 logits。
- `transfer_linear_allm1_scores.npz`：dev/target head scores。
- `RESULTS.json`：最终协议、选中 variant、指标和 SHA256。
- `predictions.npz`：最终与基线 Hungarian 编码。
- `data/derived/transfer_head_v1/*.npz`：训练所需 70MB hidden-feature cache，已 gitignore。
- 本目录的分数/预测 `*.npz` 也按仓库规则 gitignore；`RESULTS.json` 记录了它们的 SHA256，避免把大缓存塞进 Git。

运行：

```powershell
.\.venv\Scripts\python.exe -B test\68_repeat_split\86_transfer_head_soup\evaluate.py
```

## 边界

- m1s1 R4 已在此前的探索中被反复查看，**不是 pristine blind test**；
  本结果只能算固定公开 train 上的 screening，不等于 Kaggle/Private 分数。
- 不涉及隐藏测试标签、trial index/顺序、行号 identity prior 或人工 ID 对齐。
- 生产 v5、提交包和 Kaggle 分数未变化。
