# 实验 108：mice2 同字同码——会话内标准化与判别式固定码本

## 问题

实验 106 中 mice2 在 blocks 0–15 全部参与拟合的样本内协议下：

- all16 同码 **2280/2748**，冲突丢弃 0；
- 四会话各自 4/4 同码 2714 / 2681 / 2708 / **2407**（s4 最重）；
- 失败全部是「同一字的多次 repeat 被判成不同码」，不是异字撞码。

mice1 在同一协议下已是 2748/2748。本实验只改 m2 相关的一处：在**不改变**
「单提取器 + 单一固定码本 + 每个 repeat 独立 argmax、禁止匈牙利/改码/跨 repeat
指派」的前提下，把 m2 的同字同码拉到 2748。

## 数据边界（先读）

- blocks 0–15 **同时**参与特征标准化、码本拟合和评估，是**样本内 target-guided
  诊断**；不是 held-out、不是泛化、不是盲测、不是 Kaggle 成绩。
- 实验 107 的结论不被本实验改变：单试次身份信息接近随机，104–106 的 100/100
  主要来自码本自含。本实验的 2748 属于同一类自含，只是把码本拟合得更足。
- 不读取竞赛 test NPZ，不修改生产提交。

## 方法

特征沿用 104/106 的三分支统一表示（10ms sqrt / 25ms rate / 25ms binary，逐特征
z、逐行 L2、按行分数 std 归一后拼接；m1 6030 维、m2 3510 维）。改动逐级叠加：

1. `global_z` + `proto`：104/106 原样，作为回归基线（m2 必须复现 2280）。
2. `session_z`：逐特征 mean/scale 只在**同一 session 的 4 块**上估计（无标签），
   再在全部 16 块上拟合全局码本。用于移除会话级特征偏移。
3. 码本三级：
   - `proto`：类质心余弦（原样）；
   - `lda_shrink`：`W = (Sw + λ·tr(Sw)/d·I)^-1 M^T`，`score = F W - ½diag(MW)`，
     λ 冻结网格 `[0.01, 0.03, 0.1, 0.3, 1.0]`，第二阶段补扫 `0.005–0.09`；
   - `logistic`：2748 类线性 softmax，Adam、lr 3e-3、batch 1024、seed 0，
     `score = F W + b`。训练到训练集 100% 后停止；推理仍是单次点积 + argmax。

三种码本都是「一个固定的 W（+b）」，每个 repeat 只用自己的单 trial 特征推理。

## 结果

mice2：

| 候选 | all16 同码 | c100 | 说明 |
|---|---:|---:|---|
| `global_z/proto` | 2280 | 87 | 复现实验 106，逐值相同 |
| `session_z/proto` | 2387 | 89 | 只改标准化范围 |
| `global_z/lda_lam0.01` | 2743 | 100 | 闭式白化 |
| `session_z/lda_lam0.05` | **2747** | 100 | 闭式白化 + 会话标准化 |
| `session_z/logistic` | **2748** | **100** | 判别式线性码本，训练集 100%（6 epochs） |

mice1 回归：`global_z/proto` 2748、`session_z/lda_lam0.03/0.05` 2748、
`session_z/logistic` 2748（3 epochs），c100 均 100。

mice2 的 `session_z/logistic` 逐会话均为 2748/2748/2748/2748；`session_z/lda_lam0.05`
的唯一失败是 glyph 399 在 session4 repeat2 被分到 glyph 1033，其余 2747 个字全对。

## 解释与边界

- 会话内标准化（无标签）单独就能把 m2 从 2280 抬到 2387；白化码本再抬到 2747；
  判别式线性码本收回最后一个试次。
- `logistic` 的 2748 来自**训练集 100%**（码本容量/记忆），与 104 的样本内 100/100
  同性质；它不是「特征提取器学到了字」的证据。107 的结论仍是当前的天花板判断。
- 该结果不进入生产、不产生新的 Kaggle 提交；若要检验是否是真表征，必须换到
  实验 104 的 `strict_m1s2` 或 107 的留一块协议下重评（本次未做）。

## 入口与复现

```powershell
$env:OMP_NUM_THREADS='8'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
.\.venv\Scripts\python.exe -B test\68_repeat_split\108_m2_session_aligned_codebook\test_core.py
.\.venv\Scripts\python.exe -B test\68_repeat_split\108_m2_session_aligned_codebook\run.py `
  --mouse mice2 --features global_z session_z --proto `
  --compare data\derived\m2_all_sessions_identity_v1\codes.npy
.\.venv\Scripts\python.exe -B test\68_repeat_split\108_m2_session_aligned_codebook\run_logistic.py `
  --mouse mice2 --features session_z --epochs 200 --lr 0.003 --seed 0 --tag stage3
.\.venv\Scripts\python.exe -B test\68_repeat_split\108_m2_session_aligned_codebook\audit.py
```

- 轻量结果入库：`RESULTS_mice1_check.json`、`RESULTS_mice2_stage1.json`、
  `RESULTS_mice2_stage2.json`、`RESULTS_mice2_stage2b.json`、
  `RESULTS_mice{1,2}_logistic_stage3.json`、`AUDIT.json`、`test_core.py` 输出。
- 码本、codes 与 feature 缓存在 `data/derived/session_aligned_codebook_v1/`（gitignored）。
- `audit.py` 只读重放 41 项：协议哈希、基线逐值、会话统计隔离、模型形状/有限性、
  码与指标重放、无匈牙利。
