# Panel suite v1

快速筛选完整 Task3 表征候选的 c100 面板族。目标 c0–c99 完全保留，不参与面板构造或候选选择。

## 冻结划分

- `panels_v1.json`，内部协议哈希 `6224c19d7f745eae2e18837e0f5e2fb2acf12542537649d76a2e04d55ab3e22a`
- 目标面板：`c0–c99`
- Dev：12 × 100 类 = 1200 类（`dev_panels`）
- Confirm：12 × 100 类 = 1200 类（`confirm_panels`）
- Reserve：`c2500–c2747`，248 类，本次未使用
- 面板按 7 个 clean block 上基线的真类全库名次分层，round-robin 分配；每个面板混合易/中/难类。
- 七个 clean block：m1 s2–s4 R4 + m2 s1–s4 R4；目标 m1s1 R4 不进入面板评估。

尺度阶梯：

- K=100：单个 panel
- K=300：三个 panel 合并，4 组
- K=1200：整个 dev 或 confirm pool，1 组

## 指标

每个 unit/block：

1. 在该 unit 的候选类内重新计算 CSLS100 和 column blend；
2. `class_z(csls) + class_z(column)`；
3. 精确 Hungarian + 20 次 scale-relative Gaussian jitter Hungarian；
4. `same_and_mutually_unique / K`。

固定 c100 协议中 R1–R3 为 identity，因此这里的 R4 Hungarian accuracy 就等于 `same_code_all_four` 和 `same_and_mutually_unique`。

## 基线表

当前基线：`panel_base_a_r4.npz` 的 full Task3 ensemble 预 CSLS 分数。
文件在 `siclink_research_tmp/`，不入 Git；SHA256：

```text
757de35eb2ed807e46a545be864f634f2b265013aa584401fbc22e35695a32ec
```

| Pool | K | Overall | m1 | m2 | 最差 block |
|---|---:|---:|---:|---:|---:|
| Dev | 100 | 18.37 | 22.75 | 15.08 | 12.00 |
| Dev | 300 | 9.73 | 12.86 | 7.38 | 5.33 |
| Dev | 1200 | 4.04 | 5.83 | 2.69 | 1.75 |
| Confirm | 100 | 17.37 | 21.67 | 14.15 | 13.42 |
| Confirm | 300 | 9.73 | 13.25 | 7.08 | 6.25 |
| Confirm | 1200 | 4.42 | 5.83 | 3.35 | 2.75 |

目标 sanity（m1s1 R4, c0–c99，不用于选择）：精确/robust 均为 **18/100**，与实验 86 的 `csls+column` 基线 18/100 一致。

完整数值见 `BASELINE.json`。

## 候选通过门槛

Dev：

- K=100 mean Δ ≥ +0.02（+2/100）
- paired bootstrap 95% CI 下界 > 0
- 至少 5/7 个 block 为正
- m1 和 m2 的均值都为正
- K=300 和 K=1200 的 Δ 不为负

Confirm：

- 只跑 dev gate 通过的 1–2 个候选
- 同样满足 K=100 门槛
- K=300 和 K=1200 均不为负
- 不得根据 confirm 结果重新选权重

只有 confirm 通过后才评目标 c100；只有目标诊断不崩、且完整 Task3 fixed public split 相对当前 17.459 至少 +0.30，才重训打包提交。

## 候选格式

`candidate_a` 必须是 `.npz`，键 `a`，shape `(8, 2748, 2748)`，float32：

- 行/列均按 target class ID 排序；
- 数值是 Task3 集成的 **pre-CSLS** 分数；
- block 0 = m1s1 R4（仅 target sanity，不参与选择）；
- block 1–7 = 上述 clean blocks。

Harness 会在每个 panel 内重新计算 CSLS 和 column，因此不能提交已经按全 2748 类做归一化的分数。

## 命令

```powershell
# 重新生成大缓存（约 24 秒）
.\.venv\Scripts\python.exe -B test\68_repeat_split\panel_v2\extract_base_a.py

# 基线
.\.venv\Scripts\python.exe -B test\68_repeat_split\panel_v2\panel_suite.py baseline `
  --panels test\68_repeat_split\panel_v2\panels_v1.json `
  --base-a siclink_research_tmp\panel_base_a_r4.npz `
  --out test\68_repeat_split\panel_v2\BASELINE.json --draws 20 --target-check

# 候选 paired 评估
.\.venv\Scripts\python.exe -B test\68_repeat_split\panel_v2\panel_suite.py evaluate `
  --panels test\68_repeat_split\panel_v2\panels_v1.json `
  --base-a siclink_research_tmp\panel_base_a_r4.npz `
  --candidate-a <candidate.npz> --key a `
  --out <result.json> --draws 20 --bootstrap 2000 --target-check
```

`SELF_CHECK.json` 是同分数自比较，所有 Δ=0、gate=False，用于验证 harness。

## 边界

- 这是快速 screening，不是完整 Task3 OCF 或 Kaggle 分数。
- 面板候选集是受限的；必须同时看 K=300/1200，防止只在小候选集上过拟合。
- 目标 c100 和 confirm 都不能反复调参。
- 任何候选最终仍需完整 Task3 fixed public split 和真实 Kaggle 提交确认。
