# 实验 95：特征提取器能不能用"全部数据"训练？

日期：2026-12-02。回答用户的意见：c100 的特征提取器没有理由只用 repeat1–3 训练，完全可以用所有掌握的数据。

## 结论先说

- **对生产（Kaggle 提交）是对的**：生产模型用全部 16 个块（每鼠 4 session × 4 repeat）训练，这一点现行 `src/final.py` 就是这么做的。
- **对 c100 这个评估指标不行**：如果提取器见过被评估的那一块（m1s1 R4），“4/4”就变成记忆测试。**保持评估有效的前提下，提取器最多用 15/16 个块**（只留被评估的那一块）。我按这个上限训了模型并实测。

## 实测（同一 recipe、同一读数、同一 100 类）

readout：3 个 seed（50 ms 单配置）的收缩 LDA soup，m1s1 R4 为目标块。

| 提取器训练块 | target（m1s1 R4） | dev（m1 s2/s3/s4 R4） |
|---|---:|---|
| 抽取基准 `repeat_bench_v1/e53_50e9`（12 块，9 epochs） | 11 | 18 / 14 / 29 |
| 我重训 12 块（7 epochs，对照） | **17** | 21 / 19 / 25 |
| 我重训 **15 块**（除 m1s1 R4，7 epochs） | **17** | 63 / 54 / 60（**样本内**，不可用于评估） |

- **12 → 15 块（+25%，含其他场次的 R4）对 held 块没有增益：17 → 17。**
- 冻结基准的 11 与我重训 12 块的 17 之差来自 recipe（epochs 9 vs 7），不是数据量。
- 15 块模型在 dev 块上变成 63/54/60——这正好说明「用全部数据」会把这些块变成记忆，失去评估意义。

## 为什么

- 提取器的容量/目标是在 2748 类上做判别，训练块从 12 增到 15 只多了 25% 的样本，且新增的是**同一批字在其他场次的其他重复**；它改善的是「对这些块的拟合」，而不是「对没见过的单 trial 的泛化」。
- 真正限制 held 块的是单 trial 信息量（实验 88/89/91/94 的证据链），不是提取器的训练预算。

## 复现

```powershell
.\.venv\Scripts\python.exe -B test\68_repeat_split\95_extractor_data_budget\train_extractor_budget.py 15of16
.\.venv\Scripts\python.exe -B test\68_repeat_split\95_extractor_data_budget\train_extractor_budget.py 12of16
.\.venv\Scripts\python.exe -B test\68_repeat_split\95_extractor_data_budget\eval_extractor_15of16.py
```
（`*_v1` 模型目录在 `data/derived/`，被 .gitignore 排除。）
