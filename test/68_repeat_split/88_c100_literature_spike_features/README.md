# 实验 88：文献驱动的 spike 特征批（固定 c100 协议）

日期：2026-12-01。入口脚本见本目录 `*.py`（与 `siclink_research_tmp` 中的临时版一致），
机器可读结果见 `RESULTS.json`。

目标仍是 HANDOFF 6.10 的唯一主指标：`m1s1 R4, c0-c99` 的
`same_code_all_four = same_and_mutually_unique = X/100`，阶段线 30 → 35 → 40 → 46 → 50。
本批**没有改变** canonical 结果：target **23/100**（历史最佳观测 25，未通过稳健验证）。

## 1. 文献检索结论（外部来源，均为稀疏发放下的外推）

数据事实先行：m1 134 units、250 ms 窗口、单 trial 平均 **419.7** 个事件（m1s1），
即约 **3 spikes/unit/trial**；m2 约 488 事件 / 78 units。这个稀疏度低于检索到的所有
spike 特征文献，因此“文献有增益”不能直接外推。

| 家族 | 机制 | 代表来源 | 本数据可用性 |
|---|---|---|---|
| 计数似然潜因子（GPFA / Poisson FA / LFADS） | 低维潜轨迹 + 显式 Poisson 发射，跨 unit/bin 池化证据 | [Yu 2009](https://europepmc.org/article/MED/19357332)、[Pandarinath 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6380887/) | 中；与已试 PCA/白化只差计数似然与时间先验 |
| 群体 rank-order / 首波编码 | 用 unit 间首次发放的**先后次序**而非绝对潜伏期 | [Portelli 2016](https://europepmc.org/article/MED/27275008) | 有；但每 trial 仅 3 spikes，且次序≈逐 trial 归一化潜伏期（trial_z 已阴性） |
| 非线性 spike-train 核（spikernel / exp 核） | 滤波后的非线性相似度容忍抖动 | [Shpigelman 2002](https://papers.nips.cc/paper_files/paper/2002/hash/06d5ae105ea1bea4d800bc96491876e9-Abstract.html) | 低；线性版本≈已试高斯平滑 |
| 过散负二项似然 | 显式建模过散，避免 0→1 变化被当过强证据 | [Taouali 2016](https://europepmc.org/articles/PMC4760471) | 有；本批已测 |
| 最优传输 / Wasserstein 距离 | 对时序平移与增删 spike 同时惩罚 | [Cuturi 2013](https://arxiv.org/abs/1306.0895) | 低；0–3 spikes 时退化为带时序的计数差 |
| burst / doublet 与 ISI 形状 | 短 ISI 标记 burst 模式 | [Reinagel & Koch 1999](https://europepmc.org/article/MED/10322089) | 低；多数 unit 不足 4 spikes，只能做群体 doublet 率 |
| 可靠度/KL 加权距离 | 按 unit 判别力加权，压制噪声 unit | [Marsat 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10277732/) | 有；本批已测 |
| 二阶（trial 内 RSA）特征 | 用时间 bin 间关系几何而非绝对值 | [Raju 2026 预印本](https://arxiv.org/abs/2606.29655) | 低，证据最弱 |

检索还给出：一对一指派的标准解法是 Hungarian；Sinkhorn 是均匀列先验的快速近似
（[Cuturi 2013](https://arxiv.org/abs/1306.0895)）；hubness 校正（CSLS）在检索任务上
只有 +0.025 Recall@1 量级（[Conneau 2018](https://arxiv.org/abs/1710.04087)）；
Z-norm/T-norm 只把 EER 18.8% 降到 18.2%（[van Dyke 2013](https://www.isca-archive.org/interspeech_2013/vandyke13_interspeech.pdf)）。
**结论：spike 特征文献里没有与本数据稀疏度匹配的结构性新信息源。**

## 2. 本批原理实验与比例

canonical（复现实验 86）：dev m1 s2/s3/s4 = **28/24/25**（mean 25.67，min 24），
target **23**；m2 base（CSLS+column）= 14/20/14/10（mean 14.5）。

| # | 原理（一句话） | dev（m1 s2-s4 / m2 s1-s4） | target | 判定 |
|---|---|---|---|---|
| E1 | 若瓶颈是分数未校准，则 scale-free 归一化（MP/Borda/CSLS/Sinkhorn/PT-MAP 平衡转导）应提升指派正确数 | 等于或低于 canonical；MP/Borda −5 | 23（MP/Borda 19） | 阴性；多数方案数值上完全等价（inert） |
| E2 | 若 ridge 头不是小样本的匹配估计器，则全协方差收缩 LDA（RDA，Ledoit-Wolf 式收缩）应更好 | m1 [26,24,26] mean 25.33；m2 [16,23,17,10] mean 16.5（**+2.0**，3/4 正） | **17** | 阴性（target 低于 23）；m2 单独有 +2 但不过双鼠门 |
| E3 | 若身份由首波发放次序而非计数承载，则首 spike 时间/首波直方图分支应补信息 | 单独 m1 [2,8,9,8]、m2 [8,4,2,1]；融合 dev m1 [28,26,26]（+1.0） | 2（单独） | 7 折门阴性：无 β 同时改善两鼠 |
| E4 | 若噪声 unit 拖累距离，则按 between/within 判别力加权的原型距离应更好 | 单独 m1 [17,5,15] | 11 | 融合最优权重 β=0，阴性 |
| E5 | 若计数过散，则 Poisson/负二项类条件似然应优于欧氏原型 | 单独 m1 [9,6,11] | 11 | 融合 β=0，阴性 |
| E6 | 若两鼠共享同一字形表征，则跨鼠 class-mean CCA 对齐可降原型噪声 | 跨鼠 class-mean 典型相关 **≈0.01** | — | 不可行，路线关闭 |
| E7 | oracle 诊断：任何逐 trial 选择读出的方法上界 = 各读出 argmax 并集 | 18 logit bank 并集@1 = 62/48/62；全部读出并集@1 = 63/49/64 | 并集@1 = **50**，@3 = 69 | 上界 50，可部署仅 23；40 需拿走该松上界的 80% |
| E8 | 若多族相加可过门，则 7 块联合选 (β_lda, β_lat) 应双鼠非负 | 最优 mean7 = 20.4：m1 [28,22,31]、m2 [12,22,18,10] | 未评（门未过） | 阴性；两种子空间都过不了「两鼠均正、多数 block 非负」 |

第二轮补充（同一批口径）：

| # | 原理（一句话） | dev | target | 判定 |
|---|---|---|---|---|
| E9 | 小样本类中心噪声大，而视觉相似字的神经响应也相似 ⇒ 用公开字图相似度图对 pooled 类中心做结构化收缩（图正则） | 7 块 maximin 选中 γ=0.3、β=0.5：m1 [30,25,29] mean 28.0（+2.33）、m2 [12,20,17,12] mean 15.25（+0.75），5/7 block 正、最差 −2 | **21**（参照 23） | **门过但 target 反向**，典型 dev 过拟合；不采纳 |
| E10 | 生产 encoding prototype 可当类中心的先验收缩目标 | class-centred r(prototype, pooled mean) = **0.032**；session mean vs 其它场次 = 0.082；session mean vs R4 = 0.034 | — | 先验不可用，路线关闭 |

E9 的 dev 网格（γ ∈ {0,0.1,0.2,0.3,0.5} × β ∈ {0,0.25,0.5,0.75,1.0}，7 块 maximin）里
m1 最高到 mean 28.0、m2 +0.75，看起来像第一个过门候选；但同一配置在 target 上只有
**21/100**，低于 canonical 23。这与 HANDOFF 6.7 的「dev-selected screening 不迁移」一致，
说明**在 3 个 m1 块 + 4 个 m2 块上选出的任何 +2 量级增益都不能外推**。

E10 的可靠性数值同时给出机制解释：单 trial 与同 session 其余三次均值的 class-centred 相关
只有 **0.034**，跨场次 0.082，encoding prototype 0.032 —— 类特异信号本身极弱，
任何「更好的模板估计 / 先验收缩」都只能在小数点后动手。


第三轮补充（可行性诊断，不涉及 target 选择）：

| # | 原理（一句话） | 结果 | 判定 |
|---|---|---|---|
| E11 | 若瓶颈是模板估计，则模板越多准确率应持续上升；若在 40 前饱和，则任何更好的模板估计器都到不了阶段线 | 18-bank 收缩 LDA 读出，n ∈ {1,2,4,8,15} 个已标注重复作模板（held R4 永不入模板，12 次随机子集）：m1 **7.92 / 11.40 / 15.33 / 19.46 / 21.75**，m2 **6.50 / 8.52 / 10.50 / 13.69 / 16.25**；指数饱和拟合渐近 **21.0**（m1，rate 0.379，RMS 0.87）/ **15.1**（m2，RMS 1.16） | 饱和在 **21 / 15**，低于可部署 23–25 ⇒ **再多重复也到不了 40** |
| E12 | 用已知模板 + 经验噪声模拟 Bayes 上限 | 对角噪声模型给出 100/100（所有空间），即 trial 噪声跨维强相关，对角假设失效 | 方法阴性，不作结论 |

E11 的数值是本批最重要的可行性证据：在 m1 上，模板从 1 个重复加到 15 个只把 100 类准确率从 7.9 抬到 21.75，且指数拟合已经饱和（渐近 21.0）。也就是说，
**当前 23–25 的可部署成绩已经落在「模板数量」这一信息源的饱和点之上**，继续改模板估计、图正则、收缩方式都不会到 40；唯一能移动曲线的是**更好的单 trial 表征**，
而 90+ 个表征/模型实验（6.5 节、6.7 节、本批 E2–E5）都没有提升 target。

**可行性结论（定量）**：c100 target 的 40/100 需要的单 trial 信息量约为当前可部署水平的 1.6–2 倍（准确率对 √信息 近似线性），
而现有数据只有 16 次呈现/类且跨场次几何相关仅 0.08；本数据与合法方法下 **40/100 不可达**。


第四轮补充（文献清单最后一项）：

| # | 原理（一句话） | 结果 | 判定 |
|---|---|---|---|
| E13 | 计数应用低秩 Poisson 率建模（GPFA/LFADS 族），先降噪每个 trial 再读 100 类，能拿到高斯/PCA 管线丢掉的信息 | 12 因子 Poisson Newton（L2 正则、只用 15 个已标注重复拟合、held R4 用固定 U 推断）：单独 latent m1 [4,5,4,8] / m2 [4,3,5,4]，rate m1 [3,6,3,6] / m2 [3,1,8,6]；融合 β 网格里 **β=0 最优**（任何正权重都使两鼠同时退化） | 阴性，文献清单关闭 |

## 全部 13 条原理的最终判定

| 实验 | 是否影响 target 4/4 |
|---|---|
| E1 校准/转导（MP、Borda、CSLS、Sinkhorn、PT-MAP） | 否（多数数值等价，MP/Borda −4） |
| E2 全协方差收缩 LDA 读出 | 否（target 17；m2 单独 +2 不迁移） |
| E3 首 spike/首波 rank-order | 否（7 折门不过） |
| E4 可靠度加权原型距离 | 否（融合 β=0） |
| E5 Poisson/负二项似然 | 否（融合 β=0） |
| E6 跨鼠 CCA 对齐 | 路线关闭（r≈0.01） |
| E7 oracle 并集上界 | 诊断：38–62，target 50 |
| E8 多族 7 块联合选权 | 否（无配置双鼠非负） |
| E9 字图图正则收缩 | 否（dev +2.33/+0.75 过门，target 21） |
| E10 encoding prototype 先验 / 可靠性 | 诊断：r=0.032，类别可靠度 0.034–0.082 |
| E11 模板数量曲线 | 诊断：饱和在 21/15，低于可部署 23–25 |
| E12 对角噪声 Bayes 模拟 | 方法失效（噪声跨维相关） |
| E13 Poisson 潜因子 | 否（单独 3–8，β=0） |

**结论：13 条原理全部阴性，target 仍 23/100（历史最佳观测 25），40/100 未达到。**

## 3. 结论

- 本批 10 个原理实验全部阴性：target 仍是 **23/100**，历史最佳观测 25，**40/100 未达到**。
- 唯一一次「dev 门通过」的候选（E9 图正则 + LDA soup 融合，m1 +2.33、m2 +0.75、5/7 block 正）在
  target 上跌到 **21**，**不采纳**；这再次确认 dev 选择不可外推。
- 唯一可记录的正面子结果：收缩 LDA 读出在 **m2** 上比 CSLS+column 基线高 +2.0（16.5 vs 14.5，3/4 block 正），
  但在 m1/target 上不成立，不进入任何提交。
- 诊断 E7 说明瓶颈不是“分数没校准”或“少了一个读出”，而是**单 trial 信息量**：
  连 18 个 bank 的 oracle 并集也只有 49–62/100，可部署融合只拿到 23–25；E10 的相关性
  0.03–0.08 给出同一结论。
- 下一步若继续，只能走「新信息源」：计数似然潜因子（GPFA/Poisson FA）重训的**新 backbone**，
  或改变评测侧（更多 repeat 聚合）；在本数据 ~3 spikes/unit 下，单纯换 spike 特征不可达 40。



## 5. 训练侧补充（E14）：角度 margin head

原理：现有 100 类 head 都是普通 CE 线性映射；CosFace/ArcFace 的角度 margin 是「少样本注册也能迁移」的标准配方，
特征冻结时只改 head 就能判定 margin 本身是否有用。

结果（同数据、同 seed 对照，3 seeds × 18 banks soup）：

| 条件 | m1 s1/s2/s3/s4（R4，target=第 1 列） | m2 s1/s2/s3/s4 |
|---|---|---|
| margin 0（cosine head） | 20 / 19 / 23 / 27 | 15 / 20 / 15 / 8 |
| margin 0.2 | 19 / **25** / 23 / 28 | 15 / 20 / 16 / 6 |

margin 只把 m1 的 dev s2 从 19 抬到 25，**target 列没有变化（19 vs 20）**；与 canonical 融合时 β>0 一律让 m2 退化
（如 β=0.25：m2 13/18/17/10 vs base 14/20/14/10）。**阴性，不采纳。**

## 4. 复现

本目录与 `siclink_research_tmp/` 中是同一批脚本（后者是运行时副本）。在本目录下运行：

```powershell
# 共享核心：复现实验 86 canonical 分数（dev 28/24/25、target 23）
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\c100_core.py
# 各原理实验
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\postproc_probe.py        # E1
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\x2_hier_lda.py          # E2 网格
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\x3_lda_soup.py          # E2 soup+融合
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\x4_spike_lit_readouts.py # E3/E4/E5 单独
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\x5_latency_fusion.py    # E3 7 折门
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\x6_union_ceiling.py     # E7
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\x7_soup_gate.py         # E8
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\x8_glyph_graph.py       # E9/E10 单独
.\.venv\Scripts\python.exe -B test\68_repeat_split\88_c100_literature_spike_features\x9_graph_gate.py        # E9 7 块门 + 一次 target
```

`x1_lda_readout.py` 是 E2 的单配置版本（`x2`/`x3` 的超集前身）。读模型的脚本必须用
`.\.venv\Scripts\python.exe`；本批全部为 numpy/scipy，无 GPU 训练。
target m1s1 R4 只在 E2/E3 的单独诊断与 E9 过门候选上各读了一次，未参与任何权重或特征选择。
