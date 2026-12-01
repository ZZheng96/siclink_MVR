# 实验 89：换一组 c100 能不能更高？

日期：2026-12-01。回答用户「这组 c100 可能比较难，换一组试试」。
结论：**不能系统性更高**——组级难度在 block 间几乎不重复（split-half r=0.15），
用 dev block 选出的「容易组」在 held block 上反而更低。40/100 在任何冻结组上都不可达。

## 1. 冻结面板在 m1s1 R4（block 0）上的成绩

用 `panel_v2/panels_v1.json` 的 24 个冻结面板（dev 12 + confirm 12，均与 c0–c99 不重叠），
同一 base 读数（CSLS100 + column + class-z + Hungarian），`panel_base_a_r4.npz` 的 block 0：

| 组 | block 0 exact/robust | 7 干净块均值 |
|---|---|---|
| **c0–c99（当前 KPI）** | **18** | 16.57 |
| 24 个冻结面板 | 12 – 26（mean **18.38**，p25 16 / p75 20） | 13.9 – 19.6 |
| 排名 | c0–c99 在 25 个组里第 16 位 | 略低于均值 |

- 组间极差 14 分，但 **block 0 成绩与 7 干净块成绩的相关只有 r=0.10**：
  某组在干净块上容易，并不预测它在 m1s1 R4 上容易。
- c0–c99 不是异常难组，只是略低于均值（第 16/25 位）。

## 2. 用 dev block 主动挑「容易组」——失败

选择规则（只用 dev，block 0 不参与）：每类在其自身行内的全库 2748 名次，7 个干净块平均，取最小的 100 类。

| 组 | block 0 robust |
|---|---|
| c0–c99 | 18 |
| 最容易的 100 类（含 c0–c99 里的类） | **15** |
| 最容易的 100 类（排除 c0–c99，全新组） | **19** |
| 最难 100 类（排除 c0–c99） | 14 |
| 随机 100 类（排除 c0–c99，5 次） | 14 / 21 / 18 / 15 / 13，mean **16.2** |

「最容易组」只有 15–19，**并不高于随机（16.2）或 c0–c99（18）**。

原因（可检验）：**类级难度在 block 之间几乎不可重复**。
- 每类平均名次的 split-half 相关（4 块 vs 3 块）= **0.150**；
- 任意两块之间名次相关均值 = **0.055**；
- top-1 命中率的 split-half 相关 = 0.175。

即「某类容易」约 85% 是 block/试次层面的运气，不是类的稳定属性。选容易类等于选噪声。

## 3. 换组能拿到什么水平

canonical 相对 base 读数的增量（c0–c99，同一 block 内实测）：m1s1R4 +5、m1s2R4 +7、m1s3R4 +7、m1s4R4 0，均值 +4.75。

因此任何新组的 canonical 大致 = 该组 base（12–26）+ 0～7 ≈ **17–33，中位 ~23**。
**40/100 在 24 个冻结组里没有任何一组可达**；最好的组（dev0 base 26）乐观估计也只有 ~30–33。

## 4. 想换组时的正确做法（未执行）

若仍要换组，只能**预先登记**一个组再跑完整管线（hidden bank + 三分支 transfer soup），
不能按 block 0 的成绩挑组（那已经是事后选择）。pre-register 的合法依据只能是 dev 块，
而 dev 块与 block 0 相关仅 0.10，所以任何登记方式都不会实质提高期望值。


## 6. 读数侧最后一次提升尝试（E15，全库归一化）

原理：测试时整块 2748 类分数矩阵都是无标签可用的，所以 CSLS/hubness 与 column 统计可以用 2748 个候选来估，
比只用 100 个候选更准，理论上应对每个组都有增益。

| 读数 | 24 冻结面板 × 7 干净块均值 | c0–c99 target |
|---|---|---|
| 候选内 CSLS+column（现行） | 17.88 | 18 |
| 全库 CSLS 后取子块 | 18.00 | 18 |
| 全库 CSLS + 候选内 column | 17.82 | 18 |
| 全库 CSLS + 全库 column | 18.19 | 18 |

全部在噪声带内，target 不变。**读数侧没有剩余增益。** 脚本 x15_full_gallery_norm.py。

## 5. 复现

```powershell
.\.venv\Scripts\python.exe -B test\68_repeat_split\89_c100_panel_switching\panel_target_scan.py
.\.venv\Scripts\python.exe -B test\68_repeat_split\89_c100_panel_switching\easy_panel_probe.py
.\.venv\Scripts\python.exe test\68_repeat_split\89_c100_panel_switching\verify_hidden_extractor.py  # 见下
```

`verify_hidden_extractor.py` 是「给任意 100 类重新抽取生产 hidden bank」的尝试：它能跑通，
但**与 `data/derived/transfer_head_v1` 的缓存只相关 0.82**（不是 1.0），说明其预处理/层选择与当年生成缓存的脚本不一致，
因此**不能用它做与 23–25 可比的跨组评估**；跨组 canonical 评估需要先复现该缓存（未完成）。
