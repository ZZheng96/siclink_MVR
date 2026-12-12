# SiClink 新对话交接

更新日期：2026-12-12。工作区：`D:/WORK/siclink`，Windows / PowerShell 5，Python：`.venv/Scripts/python.exe`。

## 新对话先读：直接攻坚 Kaggle Public OCF > 62

**验收标准**：从公开训练数据和测试神经记录独立训练、推理，本地可重复生成三任务预测，以用户反馈的实际 Public Score 为准。不再设置 45、50、55 分阶段目标。下文旧成绩和旧路线如有冲突，以本节为准；原有数据隔离和竞赛规则继续有效。

- **59.31402 是外部研究对照**。[bowen1314 公开数据](https://www.kaggle.com/datasets/bowen1314/siclink-full-solution-prediction-release)与 [Notebook](https://www.kaggle.com/code/bowen1314/siclink-rebuild-full-solution-submission)只公开了预测及重建方法。`replay_bowen.py`（`80a9488`）已核对 30,200 张图的像素摘要，未独立复现其神经解码算法。仅作研究对照，不把其测试预测当标签、训练输入或提交答案。
- **39.82554 是独立方案已确认的最高公开榜成绩**，对应 `local39`，见 `test/90_submission/kaggle_scores.json`。`partial340.json` 的 39.41026 是旧版本地代理分。后续版本没有用户反馈的榜分；不得把本地增量直接加到榜分上。

### 从当前代码继续

以下脚本及结果均在 `test/90_submission/`。最新算法提交 `84a87cf`，已推送 `origin/main`。在仓库根目录使用 CUDA 运行：

```powershell
.venv\Scripts\python.exe test/90_submission/marginal_seen.py --gray
.venv\Scripts\python.exe test/90_submission/marginal_seen.py --build
.venv\Scripts\python.exe test/90_submission/marginal_seen.py --gray --build
```

三条命令依次为 Task 2/3 灰度配对评估、默认二值全量生成、实验灰度全量生成。后两者都通过 `build_local39.generate(task1_only=True)` 重算 Task 1，不需要旧 ZIP。灰度版已生成 30,200 条，未建议提交。生成包位于 `artifacts/{contour_seen,gray_mbr}/kaggle_submission.zip`。

### 下一轮优先级

1. **先定位神经评分瓶颈**。用 `seen_improve.py` 和 `marginal_seen.py` 作独立基线，冻结双鼠多折划分，分别记录真字排名、Top-K 召回、概率校准、匹配前后识别率和最终 OCF。先量化正确字缺席与选错字各损失多少，再决定优化编码还是渲染。已看过的留出字不能当全新验证集。
2. **Task 1**：用公开字表、训练字形和作者披露的 Source Han Sans SC Regular 2.005 校准字库与字体。340 个候选中仍有 40 个身份不确定；跨会话融合不能依赖测试顺序或真实标签对齐。
3. **Task 2/3**：`contour_confirm.json` 记录中心化轮廓选字在 Task 3 的 1,596 字复测平均 +0.564，Task 2 未采用。参考输出中非二值图分别有 1,326/5,496、19,182/21,984，不代表已知作者切换规则。`gray_seen.json` 的 128 字初试中，Top-12 单尺度灰度 MBR 使 Task 2 双鼠下降、Task 3 基本持平。下一步分开对照概率校准、置信度切换、多尺度方向能量和局部配准，避免重复简单平均。
4. 仅交付有明确对照的独立候选包，由用户提交并反馈分数。长实验并行分工，及时提交并经 SSH 同步；不提交数据、预测包或无关工作区修改。

## 1. 当前目标与硬边界

- 按 `ref/siclink_research_and_solution.md` 持续改进三任务视觉重建，生产代码维护在 `src/`，评估脚本和编号实验放在 `test/`。
- 长期目标是提高真实 Kaggle 成绩；**不得把本地 OCF 当成 Kaggle 分数，也不得宣称已达到榜首**。
- 只使用公开 train 数据及合法字体/图像先验。禁止隐藏测试 GT、下标对应、人工 ID 对齐等作弊路线。
- 新实验必须先冻结协议、训练/验证隔离、选择集和通过门槛；tune 锁定后才可评 heldout。已复用的 heldout 不是 pristine 独立确认。
- final 与 oracle、recall、assignment 前后指标必须分开。oracle 使用公开 GT，只作诊断，不能进入提交。
- 多鼠、多折稳定增益才允许接入生产。单次平均 OCF 提高不能覆盖某只鼠的明确退化。
- 固定 c1–c100 一致性任务（详见 6.6）只认「同一个字四次编码相同，且 100 个字互不重复」；3/4、不分档一致率、恒定或粗分档输出一律无效。
- **当前短期主目标**：固定 `m1s1, c0–c99` 的 `same_code_all_four + same_and_mutually_unique`。实验 103 在 blocks 0–15 全部参与拟合的**样本内协议**下达到 **100/100**，数值越过 50/100；但它与此前最佳 25/100 的数据可见性不同，不能宣称 held-out、泛化或盲测目标完成。实验 107 进一步表明单试次身份信息接近随机，样本内 100/100 主要来自码本自含；在引入新信息前，该指标不代表真实解码能力。实验 108（2026-12-03）把同一指标扩到 mice2：在同样的 blocks 0–15 全拟合样本内协议下，m2 从 2280/2748 提到 **2748/2748**（c0–c99 100/100），m1 保持 2748；会话内标准化 + 收缩 LDA 得到 2747，判别式线性码本（训练集 100%）补上最后一字。它仍是码本自含，不是新信息或泛化，107 的结论不变。
- **汇报范式（强制）**：以后每条汇报只写「原理 + 比例」。比例只报 `target c100 4/4 = X/100` 以及是否达到 50/100；不要每轮展开 dev 均值、K=300/1200、全量 2748、oracle、Kaggle 差距等无关统计。只有阶段目标 30/35/40/46/50 变化，或一批原理实验全部阴性需要结论时才汇报。
- 长任务使用子 agent，主线审计其 diff、测试和结果；及时提交 Git，并通过 SSH 推送 `origin/main`。

### 实验 104：单码本的解释口径

每次推理将 sqrt10、rate25、binary25 三组特征按各自的行分数标准差缩放，拼成 6030 维向量，再用一个固定码本直接取最高分。4/4 指四次独立离散编码相同，不要求连续向量逐值相同；c0–c99 在全部 2748 字完成码冲突裁决后统计。`strict_m1s2` 仅指本次标准化和码本拟合不读块 4–7；分支来自实验 103 的全块拟合排名，不是从方法选择起完全隔离的独立盲测。

**输出口径（自 104 起固定）**：特征提取器的输出定义为离散码对应的规范向量，即 `输出 = 固定码本[argmax 分数]`。按此口径，“同字同码、异字异码”指：同一字的 4 次输出逐位相同，且 2748 个字的输出互不相同。

104 正式结果（独立重放通过）：全块拟合的同一码本在 m1s1、m1s2 均为 2748/2748 同码且 2748 个码互异（c100 均 100/100）；两会话合并的 8 次重复同样为 2748/2748 同码、2748 个共识码互异、跨会话码冲突 0。排除 m1s2 拟合后，m1s1 对照仍为 2748/2748，m1s2 仅 2/2748（0/100）。105 将同一口径扩到 m1 全部四个会话：16 次重复 2748/2748 同码、2748 个共识码互异、c100 100/100，独立重放通过。106 对 m2 做同样测试：四会话分别 2714、2681、2708、2407/2748，合并 16 次 2280/2748、c100 87/100，无共识码冲突，独立重放通过；m2 只有 78 个单元，重复稳定性明显低于 m1。以上均为样本内诊断（对应会话参与了拟合），不代表跨会话泛化；m1s2 严格留出仍只有 2/2748。

### 实验 107：全量同码的来源诊断

留一块协议（同一会话留出 1 块，用其余 3 块估计标准化参数和逐字原型，测试块不参与任何拟合）的结果：

- 单试次 top-1：m1 为 0.44–0.62%，m2 为 0.15–0.25%，随机水平 0.036%；逐个 5 ms 时间窗接近随机。
- 时间窗：100–250 ms 的 m1 为 0.755%、m2 为 0.382%，优于 0–250 ms；0–100 ms 仅 0.14%/0.12%，早期窗口基本是噪声。
- 线性岭回归（0.55%/0.18%）与 Poisson 朴素贝叶斯（0.5–0.7%/0.2%）和余弦原型同量级；PCA 降噪显著更差。
- 9 种全拟合特征配置扫描：当前 `concat10/25/25-z` 在 m1 已是最优（2748/2748），在 m2 也是最优（2280/2748）；center、shrink、粗分箱、PCA 均更差。PCA 后 m2 同码降到个位数，说明样本内同码主要来自码本自含（测试块参与原型），不是可复现的单试次信号。
- 多重复聚合上界：同会话 2+2 重复均值 top-1 为 m1 0.91%/m2 0.58%；跨会话 4 次重复均值为 m1 1.8%/m2 0.66%。即使聚合也远不足以支撑 2748 类同码。

结论：现有数据与单试次设定下，特征提取器没有可测量的提升空间；104–106 的全覆盖是样本内自含，不应作为能力或泛化证据。107 为探索性诊断，结果见 `test/68_repeat_split/107_feature_stability/`。

## 2. 当前可提交版本与真实成绩

**当前最优已提交版本：`mlp_encoding_task2_rerank_task3_soft_v5_task3seed3`。**

| 项目 | 当前事实 |
|---|---|
| 当前最优 Kaggle Public OCF | **22.03655**，用户于 2026-12-01 回报 |
| 上一版 v5 Public OCF | 21.80563 |
| 本次实际提升 | **+0.23092**（相对 +1.059%） |
| 用户报告排行榜最高分 | **58** |
| 当前距榜首 | **35.96345** |
| v3 Public OCF | 21.09590 |
| v5 相对 v3 | +0.70973 |
| 本地历史榜首快照 | 54.01486；已被用户报告的实时最高 58 取代，且快照不等于 Private 榜 |
| 当前提交包 | `test/90_submission/artifacts/mlp_encoding_task2_rerank_task3_soft_v5_task3seed3/kaggle_submission.zip` |
| ZIP SHA256 | `829df7157c7ac2803e952c981e2722c87a494f0b778c7b640a14683f497c4126` |
| content SHA256 | `9833d9fc3fa6ec19f66b5c450d4cfe9a5c5ef591364e9ebb3a46fc75268ea5be` |

真实分数和用户回报记录位于 `test/90_submission/kaggle_scores.json`。

**本次变化**：Task1/Task2 与 v5 完全相同，唯一生产改动是 `task3.seeds = [42, 202, 777]`。固定 public split 预测 Task3 heldout +0.699582、三任务等权均分 +0.233194；实际 Kaggle +0.23092，与预测只差 **−0.002274**，说明该固定协议对这次 Task3 多种子改动的迁移方向和外推幅度都给出了有效估计。

- 候选包本地校验：30,200 samples；Task1 2,720、Task2 5,496、Task3 21,984；Task1/Task2 与 v5 逐条相同，Task3 有 16,011 条改变。
- 历史 v5 配置备份：`src/final_config_v5.json`；失败可回退 v5 包。
- 当前配置：`src/final_config.json` 已改为三种子。
- **不能把这次 +0.23092 外推成后续每个 Task3 改动的固定收益；下一候选仍需固定配对和真实提交验证。**

## 3. 代码与评估入口

- `src/final.py`：完整训练、公开评估、全量重训和 Kaggle 打包；公共 `train_task` / `predict_task` 供评估复用。
- `src/final_config.json`：当前候选生产配置 `mlp_encoding_task2_rerank_task3_soft_v5_task3seed3`。Task 2 为 MLP+encoding+OOF CNN reranker；Task 3 为 MLP+encoding+softmax DCT continuous 等权 row-z 融合，训练 seeds `[42,202,777]`。历史 v5 单种子配置在 `src/final_config_v5.json`。
- `test/evaluate.py`：评估已有 `predictions.npz`，使用官方 OCF。
- `test/evaluate_final.py`：固定公开 split 下端到端训练、预测和 final/oracle OCF，显式记录 reranker 来源和 SHA256。
- `test/collect_results.py`：按任务、协议、鼠/日分组汇总 final 与 oracle，区分未评估 heldout 和历史结果；不要把跨协议最佳值拼成虚拟提交分。
- `test/results_summary.json`：当前机器可读汇总，含 `comparable_to_hidden_leaderboard=false` 和协议警告。
- `test/.cache/evaluate_final_task23_v1/`：本地公开评估模型缓存，通常不入 Git；缓存不应被误当作 v5 全量测试模型。

### 3.1 test 目录结构（2026-11-27 整理）

`test/` 顶层为 8 个按技术方向编号的实验分组（00–07）、3 个交付目录和 3 个共享脚本；历史实验目录整体移入分组，实验编号与目录名不变。

| 分组 | 内容 |
|---|---|
| `00_infra/` | 00_sanity、46_shared_preprocessing、68_repeat_split（按呈现次数拆分数据；panel_v2 快速 c100 面板族） |
| `01_task1_reconstruction/` | 01、05、10、11、14、15、20、21、33、37、56、57、59、60、61（Task1 重建/字体/检索/损失） |
| `02_task2_cross_day/` | 02、03、04、06、08、09、19、31、34、42、43、47（Task2 跨日与 reranker） |
| `03_task3_single_trial/` | 22、32、36、38、44、45、54、58、62；69 跨时段、70 字形特征探针、71 DINO 特征、73 候选召回、74 特征验证器、75 多种子、76 特征变换、77 trial_z 验证、78 确定性、79 分配噪声、80 噪声中性复评、81 维度、82 PCA 截断、83 重排器、84 重排器交叉拟合、87 完整三任务三种子验证 |
| `04_representation_structure/` | 35、50、51、52、64、65、66（对比学习、字形结构、族聚类、窗内时序） |
| `05_model_architecture/` | 07、17、24、26、27、28、40、41（DDPM、CNN、attention、layout teacher） |
| `06_fusion_transduction/` | 12、13、16、18、23、30、39、48、49、53、55（集成、转导、结构重排） |
| `07_protocol_and_scoring/` | 25、29、63、67（留日轮换、固定协议评分、逐任务候选） |
| `90_submission/`、`91_visual_report/`、`92_viewer/` | 交付物，保持顶层可见，不计入实验分组 |

- `test/.cache/` 路径不变（`shared_preprocessing_v1`、`evaluate_final_*`），避免破坏已写死的缓存路径；它是缓存区，不是实验目录。
- 移动后分组内脚本的仓库根由 `parents[2]` 改为 `parents[3]`；`90_submission`、`91_visual_report`、`92_viewer` 仍在顶层，继续使用 `parents[2]`。脚本内硬编码的 `test/<实验>` 路径已同步改写；82 个脚本全部通过 `py_compile`，`collect_results.py` 已重新生成 `results_summary.json`（320 条记录）。
- `90_submission/artifacts/*/png/` 已删除（约 12 万张可再生的提交 PNG），保留 `kaggle_submission.zip`、`submission_png.zip` 与 JSON 清单。

### 3.2 派生数据目录

`data/derived/repeat_split_v1/`（`data/*` 被 `.gitignore` 排除，仅脚本入库）：

- `mice{1,2}/session{1..4}_repeat{1..4}.npz`，共 32 个文件、约 320 MB；
- 重复序号按每字在该 session 内的**呈现时间顺序**编号，所以 `repeat k` 是每个字第 k 次被看到的单 trial 记录；
- 每个文件 2,748 个样本、每字恰好一次；schema 与官方块一致（`sample_ids, group_ptr, trial_ptr, spike_samples, unit_index, target`）外加 `repeat_index`、`source_trial_index`；
- 4 个 repeat 文件的事件数之和等于原 session 总量（全部 38,100,565 个事件），抽查事件与 `target` 逐元素一致；
- 实验 68 现位于 `test/68_repeat_split/`（已从 `00_infra` 移出）。`build.py` 是拆分工具，不是训练入口；第 4 次呈现留出实验遵循同目录 `training_protocol.md`，禁止开发时重读完整原块。

常用命令：

```powershell
.\.venv\Scripts\python.exe -B -m py_compile src\final.py test\evaluate_final.py
.\.venv\Scripts\python.exe -B test\collect_results.py
# 复用已有 checkpoint，只补训缺失 seed，并重新打包（run-name 必须是新目录）
.\.venv\Scripts\python.exe -B -m src.final --config src
inal_config.json --run-name <new_run_name> --skip-existing
.\.venv\Scripts\python.exe -B test\90_submission
erify.py test\90_submissionrtifacts\<new_run_name>\kaggle_submission.zip
```

完整评估与打包命令参数先读各自 `argparse`，不要凭记忆运行。生产改动后需回归合成/公开评估，并重新打包、校验条目和哈希；不得直接覆盖历史已提交包。

## 4. v5 固定公开评估锚点

以下为本地 OCF，不是 Kaggle 分数；heldout 已被历史实验复用。

| 任务与协议 | Tune final OCF | Heldout final OCF | Heldout oracle@32 |
|---|---:|---:|---:|
| Task 1：留字、公开验证 4 repeats 聚合（正式 test 为 20 repeats） | 16.81193 | 18.43706 | 33.01849 |
| Task 2：留 session4、4 repeats | 25.007633 | 23.824141 | 61.217716 |
| Task 3：留同字其他 trial、单 trial | 17.555726 | 16.759832 | 40.493480 |

v5 固定公开 heldout 三任务等权平均为 **19.67368**，只用于同协议回归。Task 2 的 tune 同样来自留 session4，不能解释为真正 session5 盲测。

通用 split：公开 `make_split(..., seed=42)`；Task 2/3 图片子集常用 `default_rng(123).permutation(2748)`，tune `[:256]`、heldout `[256:768]`。使用前以具体实验 `preregistration.json` 为准，不要跨任务假设相同语义。

## 5. 已知瓶颈与证据

1. **Task 3 是优先瓶颈**：单 trial heldout final OCF 16.759832，身份准确率很低，oracle@32 为 40.493480。候选召回和候选内排序都未解决，且 oracle 不是可直接获得的成绩。
2. **Task 2 跨日不稳定**：实验 34 的嵌套留日中，reranker heldout OCF 从 19.291846 降至 18.779709，覆盖后的 top1 条件准确率也下降。不要只凭 session4 成功宣称跨日有效。
3. **Task 1 是神经解码与字库/字体联合问题**：留字 final 18.43706、oracle@32 33.01849；尚不能把差距全归于字体或神经端。
4. **mice2 是反复出现的薄弱层**：所有候选必须按鼠报告；不能仅由 78 units 相对 mice1 的 134 units 推断因果，也不能事后为 mice2 搜权重。
5. **生产打包不是当前主要损失来源**：现有 OCF 使用官方 PNG 路径，分数差距主要应从信号、字形结构和排序解释。

## 6. 已否定或未通过的近期路线

- **实验 39**：Task 3 噪声加权只在单一 holdout 小幅提升，之后所有候选必须跨折复核。
- **实验 40**：日条件 CNN 读出四折平均 final OCF 比原 CNN 低 0.807139，recall 下降；不集成。
- **实验 41**：三种子 CNN 相对单种子 CNN 均值提高，但不是 v5 对照，不能据此接生产。
- **实验 42**：全库 CNN 融合提高两鼠 OCF，却使 mice2 recall@32 从 182/512 降至 174/512；不集成。
- **实验 43**：保留原 top32 的 CNN reranker 使 mice1 OCF 提高，但 mice2 下降；不集成。
- **实验 44**：Task 3 双候选像素混合，锁定 `k=2, temperature=0.5, threshold=0.5`。heldout 总 OCF 16.759832→16.819239，两鼠都微升，但 8 个鼠×日组仅 4 组正，未达至少 5 组门槛。结果在 `test/44_task3_score_mixtures/results.json`。
- **实验 45**：固定计数 dropout（每行 0.5 概率原样，否则 `Binomial(x,0.5)`）。tune 中 mice1 改善，但 mice2 recall@32 188/1024→183/1024、OCF 下降；按预注册停止，heldout 未评估。结果在 `test/45_task3_repeat_dropout/results.json`。**不要再在同一协议中事后搜索 dropout p。**

实验 22 的 repeat 均值增广已经失败，不要重复。实验 40–45 均未修改 v5 生产提交，也没有产生新的 Kaggle 成绩。

- **实验 46**：共享 NPZ 预处理缓存 `test/.cache/shared_preprocessing_v1`（8 个 train 块、25ms uint16 计数、只读）。
- **实验 47**：train 集 87,936 条单 trial 的 target-ID 拟合，两鼠各 43,968/43,968 = 100%，无泄露。
- **实验 48**：高容量无正则对照，未通过；其 `production_recipe` 开发结果（Task2 epoch5、Task3 epoch12）作为后续实验的固定比较器。
- **实验 49**：特征分位传输，未通过。
- **实验 50**：固定 DCT16 全字库 cosine 分类头。Task2 18.371881→17.860802（Δ−0.511），Task3 15.695588→15.771780（Δ+0.076），未通过。
- **实验 51**：分层 DCT-Ridge 图像先验 + 经验 Poisson + 无标签边际校准。Task2 Δ−0.667、Task3 Δ−1.582，双鼠与所有折为负，未通过。
- **实验 52**：低秩相关噪声高斯模型（log1p、类模板、C=EᵀE/(N−G)、秩 Task2=4/Task3=1、Woodbury 全字库评分、有限 repeat 预测协方差）。Task2 18.371881→16.697472（Δ−1.674），Task3 15.695588→13.368808（Δ−2.327），双鼠与所有折为负，未通过。结果在 `test/52_lowrank_gaussian/selection.json`。

**重要结论**：纯生成式/原型式全字库分类（51、52）在开发协议上系统性低于 v5 的判别式 MLP 配方约 1.5–2.3 分，且 Task3 单 trial 的 raw recall@32 只有 4.3%（v5 为 13.0%）。继续在“类模板 + 噪声模型”族内换参数不会带来大幅提升；下一步应转向判别式表征或候选生成的结构性改变，而不是再包装同一族模型。

- **实验 53**：三分辨率（10/25/50ms）判别式集成，逐行 z-score 等权融合。Task2 18.371881→19.909159（Δ+1.537278，recall@32 25.65%→34.05%），Task3 15.695588→16.439417（Δ+0.743829，recall@32 12.96%→18.63%）。双鼠与所有折均非负（Task2 +0.97/+2.10，3/3 折；Task3 +0.87/+0.61，2/2 折），25ms 视图逐位复现 48（最大差 0.0）。但 macro 未达 +3，advance=false。10ms 单视图明显更差（16.14/14.49）。
- **实验 54（探索性，未预注册）**：Task3 推理策略诊断（50ms、epoch9）。最优 `zlogits+pS` 仅 +1.119，且 mice1 −0.123、mice2 +1.691，不稳健；top32 内两两 directional 相似度均值 58.29，正确答案进入 top32 时 medoid 命中仅 4.81%。确认 argmax 错误时 OCF 均值 14.65、P90 22.60。
- **目标可行性（关键）**：Task2/3 的预测直接取自 GT 字图库，分类正确即 OCF=100。由 Task3 final 16.44 与 top1 1.76% 得 `final≈100p+14.65(1−p)`；要 40 分需 p≈30%，即 top1 再提升 17 倍。4 repeat 平均的 Task2 top1 仅 4.1%，按 SNR 平方根规律，单 trial 达 30% 需约 290 repeat，物理不可达。用户已确认继续 Task2/3 表征侧而非转向 Task1。
- **实验 55**：Sinkhorn 平衡软伪标签转导（50ms、base epoch Task2=7/Task3=9、2 轮、温度 0.05、20 次迭代、软权重 0.5、微调 2 epochs lr=3e-5）。Task2 20.346（相对 48 production +1.975，双鼠 +1.66/+2.29，3/3 折正；相对 50ms base +1.11）；Task3 16.117（+0.421，双鼠 +0.81/+0.04，仅 1/2 折正；相对 50ms base +0.26）。advance=false。
- **协议事实（重要）**：共享 cache 的 train 块 `group_ptr` 全为 1（10992 samples = 10992 trials），**没有 repeat 分组**；Task2 的 4-repeat 平均只能用 targets 分组，因此任何"无标签按 sample 分组"的转导在开发协议中无法复现 test 的 group_ptr 结构。50ms 特征维度为 mice1 670 / mice2 390（1340/780 属 25ms）。
- **Task2/3 累计最优**：Task2 20.346（+1.975，实验 55）；Task3 16.439（+0.744，实验 53 融合）。两者均未达 +3，Task3 差距最大。
- **方向决定**：用户确认 Task2/3 表征侧已穷尽后转向 **Task 1 上界诊断**（实验 56-60）。

## 6.1 Task 1 专项诊断（2026-11-26，只读，无新生产改动）

- **实验 56 字库上界**：NotoSansSC-VF size52 Regular 渲染 6763 字，全库完美检索 OCF 上界 **79.42**（51 个 heldout 行，P10 71.4 / P90 88.7）；用 GT 字图查询 + directional top1 = **80.10**（211 行），且 top1 在 211/211 行上就是 top32 内 OCF 最高的候选。**字库与检索都不是瓶颈。**
- **实验 57 连续重建**：v5 Task1 的 DCT32 回归系数 R²≈0.47（MSE 0.388 / 方差 0.733），预测系数 row-norm 仅为 GT 的 68%（18.58 vs 27.37），重建图对比度 57%（std 0.217 vs 0.378），前景 9.9% vs 20.0%。连续图 OCF 2.36、二值 OCF 11.10（heldout）；**训练字二值仅 15.19**，说明不是过拟合而是信号信息上限。尺度校准 gain=1.2 仅把二值 OCF 提到 13.15（+2.4）。
- **实验 58 结构上界**：对 211 个真实字图排除自身后，按 directional_multi 选最相似候选，**top1 错误候选 OCF = 42.67**，top500 内最优 48.31；全局平均字仅 4.20。**41.67×R²≈20，与实测 18.44 吻合**——40 分不需要 30% 分类准确率，只需要把连续重建 R² 提到约 0.9。
- **实验 59 时间分辨率**：Task1 pooled ridge 检索 OCF 10ms 16.03 < 25ms 16.79 < 50ms 16.93；**更细时间 bin 更差**，binned counts 的时间信息已饱和。
- **实验 60 多任务**：回归 + 0.1×2473 类分类共享 trunk，mice1 +0.23、mice2 −0.32（平均 −0.04），**无改善**。
- **Task1 结论**：字库、检索、时间分辨率、多任务均非杠杆；唯一杠杆是连续重建 R²，而它在 25/50ms counts + MLP/ridge 上稳定在 0.47–0.5。历史 07/17 DDPM、21 方向损失、24/26 CNN/attention、33 时序候选均未突破。

## 6.2 补充排除（实验 61-62）

- **实验 61 repeat 缩放**：Task1 检索 OCF 1→4 repeat 为 16.15→17.33→17.79→18.07，收益递减；按平方根外推到 test 的 20 repeat 仅约 +0.5。因此真实 Kaggle Task1 不会显著高于本地 18.44。
- **实验 62 Task3 连续重建**：50ms pooled ridge 预测 DCT32 后 directional 检索，macro OCF **15.43**，低于分类单视图 15.86；DCT **R²≈0.00**（−0.0008~0.0046）。单 trial 重建无法解释任何字形方差，分类已是最优利用方式。
- **实验 63 v6 固定协议配对评分**：v6 = v5 Task1 + 实验 53 三视图（10/25/50ms）等权融合 Task2/3，冻结轮次 7/5/7 与 7/12/9，整块唯一分配，无任何搜索；v5 三个 heldout 预测在同一脚本内重算并复现记录值。结果：Task1 **18.437062**（不变）、Task2 **20.964633**（v5 23.824141，Δ**−2.859508**）、Task3 **15.966224**（v5 16.759832，Δ**−0.793607**）；三任务等权平均 **18.455973**，比 v5 的 19.673678 低 **1.217705**。Task2 两鼠（23.363 / 18.566）与 Task3 八个鼠×日组全部低于 v5。**v6 不优于 v5，不接入生产、不提交 Kaggle。** 主因是 v5 的 Task2 还含三种子、编码分支与 reranker，Task3 含原型连续分支，单种子三视图融合无法补偿。结果与脚本在 `test/63_v6_fixed/`。
- **合并结论**：三任务共 15 个以上结构性方向全部排除（生成式、低秩噪声、集成、转导、结构重排、时间分辨率、多任务、连续检索、DDPM 历史、CNN/attention、对比学习、方向损失、噪声加权、dropout）。唯一稳定的正增益是集成与转导的部分叠加（Task2 +1.97、Task3 +0.74）。

## 6.3 字图视觉族与脑电共性（实验 64，探索性）

- **问题**：同族字图的脑电是否更相似，族级信息是否可用于粗到细解码。脚本与结果在 `test/64_glyph_cluster_commonality/`。
- **聚类**：2748 张公开字图用 `directional_multi` 方向场嵌入做 k-means；k=8/16/32/64/128 时两次随机初始化的 ARI 为 0.51/0.47/0.40/0.30/0.27，与 DCT16 聚类的 ARI 为 0.35/0.35/0.30/0.25/0.24。**视觉空间是连续的，不存在稳定的离散族**。
- **脑电共性（8 个 train session 全部为正）**：族内平均余弦相似度减族间为 +0.008~+0.025（k 越小效应越小），200 次标签置换下 z=+26.7~+84.2；图像 RDM 与神经 RDM 的 Spearman（RSA）为 +0.040~+0.076。跨 session 神经 RDM 相关仅 mice1 0.172 / mice2 0.145。**共性存在且统计稳健，但效应量小，且跨日几何不稳定。**
- **族级可解码性**（用 `test/63_v6_fixed` 已训练的固定 split 50ms 模型，公开 heldout 已被复用，仅探索）：Task2 k=8 族 top1/top3 = 32.3%/68.5%，k=32 = 17.8%/38.3%；Task3 k=8 = 25.3%/58.9%，k=32 = 11.3%/26.9%；两鼠几乎相同。对应 identity top1 仅 4.5%/1.2%。
- **族与 identity 候选并不重合**：top32 候选里真族占比 Task2 k=8 20.2%、k=32 7.9%，Task3 17.6%/6.1%（k=32 随机占比约 3.6%）。族先验会实际改变排序，不是重复现有分数。
- **含义**：粗族信号约为 identity 的 4~20 倍强，且 top32 尚未被真族占满，所以“族后验 + 族内 identity”是尚未测试的结构性杠杆；但聚类不稳、跨日几何相关仅约 0.15，预期增益有限，且实验 54 的结构重排只 +1.1。下一步须用开发折做配对 OCF 检验，不得用本节的固定 heldout 选择配置。
- **实验 65 两阶段配对测试**（`test/65_hierarchical_cluster_decoding/`）：开发折为 Task2 留 session1/2/3、Task3 种子 20261126/20261127；同一个 50ms 单种子模型，只改最终评分：base=logits，soft=`z(logits)+λ·z(log 族后验)`（k∈{8,16,32}、λ∈{0.25,0.5,1.0}），hard=只在 top-K 族内分配。官方 OCF（整块匈牙利后取 256 张开发图）结果：**Task2 全部 11 个臂 macro 为负**，最好 `soft_k8_λ0.25` −0.066（mouse_min −1.21）；**Task3 最好 `soft_k32_λ0.25` +0.238**（两折 +0.314/+0.163，但 mouse_min −0.271），`soft_k16_λ0.25` +0.235。hard 变体 Task2 一律 −0.78~−1.09。**advance=false：族后验无法转化为 OCF 增益。** 与实验 64 的“族可解码”不矛盾——族后验不足以在 identity 层重排，强制族约束还会丢掉正确的跨族候选。

### 原始 spike 时间戳审计（公开 train）

逐块核对两鼠各四个 session：共 87,936 个单 trial 样本、38,100,565 个事件。按 catalog 的 30,000 Hz 和 250 ms 窗口，`spike_samples` 是 trial 内 int32 采样偏移（0–7499），不是毫秒或 bin 编号。八块均覆盖全部 7,500 个偏移，且 `spike_samples % 300` 均覆盖 300 个值；因此即使 10 ms 计数也确实丢失了窗内位置。所有块的 group_ptr/trial_ptr 边界、事件数及 unit_index 范围均通过检查。未读取竞赛 test NPZ，未训练模型或测量 OCF。

### 实验 66 窗内时序配对检验（Task3，开发折）

脚本与结果在 `test/66_sub_bin_timing/`。特征：25 ms 计数（log1p）+ 每 (unit, bin) 的归一化窗内平均偏移；三臂同配方同种子：`counts`、`real`（真实偏移）、`shuffled`（在同 trial 内、同计数的 cell 之间置换偏移，逐 cell 计数与 trial 内偏移多重集完全不变）。开发折为 Task3 种子 20261126/20261127，整块匈牙利后取 256 张开发图，官方 OCF，9 epochs、hidden 512、seed 42。结果：counts 15.578 / real 15.069 / shuffled 14.927；**real − shuffled = +0.142**（折 −0.069 / +0.352，鼠 +0.145 / +0.139），远低于预注册 +2.0 门槛，且 real 比 counts 低 0.509。**窗内 spike 时序在本配方下不提供可用的身份信息，时间戳路线到此关闭**；不得再据“数据保留了精确时序”推断存在未利用增益。

### 实验 67 逐任务候选合并（沿用两次提交的 evaluate_final 口径）

脚本与结果在 `test/67_taskwise_best/`。协议完全复用 `test/evaluate_final.py`：固定 split seed42、RNG123 的 tune/heldout 划分、整块匈牙利后再取图片子集、官方 OCF；v5 模型直接复用冻结缓存，base 臂必须复现记录值。逐任务候选：

| 任务 | 臂 | tune | heldout | 相对 v5 |
|---|---|---:|---:|---:|
| Task2 | base（复现） | 25.007633 | 23.824141 | — |
| Task2 | Sinkhorn 平衡先验（T=0.05，20 次，log 域） | 25.418353 | 23.533240 | tune +0.411 / heldout **−0.291** |
| Task2 | 三视图 MLP 等权 z 融合（10/25/50） | 22.086602 | 22.800674 | tune −2.921 / heldout −1.023 |
| Task3 | base（复现） | 17.555726 | 16.759832 | — |
| Task3 | Sinkhorn 平衡先验 | 17.390773 | 16.719790 | −0.165 / −0.040 |
| Task3 | 三视图 MLP 等权 z 融合 | 17.650804 | 16.799157 | +0.095 / **+0.039** |

- **Task1 无候选**：生产输出是 `directional2` 方向场检索，该度量对线性方向场做 L2 归一化，因此 `gain` 缩放严格是恒等变换；实验 57 的 gain=1.2 增益只存在于“先二值化再算 OCF”的路径，与生产检索链无关。
- **结论**：Task2 唯一 tune 正增益的 Sinkhorn 在 heldout 反向；Task3 三视图仅 +0.039（远小于历史噪声，也小于实验 53 的 +0.74）。按 tune 选优（Task2 Sinkhorn + Task3 三视图）三任务等权 heldout 为 **19.5898**，低于 v5 的 **19.6737**；剔除 heldout 反向的 Sinkhorn、只保留 Task3 三视图为 **19.6868**（+0.0131，可忽略）。**按同一口径没有可合并的逐任务增益，v5 保持不变，不产生新提交。**
- 提交文件本身允许逐任务混合：单个 `submission.csv` 的 `sample_id` 带 `test_task1/2/3` 前缀，三任务可来自不同模型；限制不在格式，而在缺少通过配对的候选。

## 6.4 跨时段、字形特征、评分噪声与集成层（2026-11-27/28，实验 69–85）

**实验 69 跨时段（repeat_split_v1）**：三方案各用 4 折「留一重复」，每折只用三次呈现训练、预测剩下的第 k 次。三方案在**全量训练集都达到 100%**（87936/87936），但跨时段 top1 只有：25 ms **1.067%**（938）、50 ms **1.161%**（1021）、10/25/50 三视图融合 **1.591%**（1399）；只用前三次预测第四次为 **355/21984 = 1.615%**。融合最好且双鼠同向（mice1 942、mice2 457），但仍在 2% 以下。结果在 `test/03_task3_single_trial/69_cross_period/`。

**可靠性实测**：同一字两次呈现的神经模式相关只有 **ρ≈0.025**（同 session 2v2：0.025/0.031；跨 session：0.015–0.032），单 trial 与「另外三次平均模板」的相关 0.022/0.026。**同天与跨天几乎一样，说明损失主体是单 trial 噪声，不是漂移**——这否定了「用前四次重复消除漂移」的前提。R 次平均的可靠性为 Rρ/(1+(R−1)ρ)：16 次 ≈0.29，40 次 ≈0.51，160 次 ≈0.80。

**实验 70 字形特征探针**：40 维（8 全局 + 4×4 局部块 + 4×4 DCT），ridge 从 50 ms 单 trial 预测，四折留出 R²（中位）：黑白占比 **0.431/0.521**、边缘密度 **0.401/0.469**、横向方差 0.236/0.224、伸长率 0.152/0.164、对称 0.138/0.199、质心 x 0.170/0.177；分组中位 global 0.160/0.188、local 0.138/0.126、DCT 0.113/0.089；置换零分布 **−0.001~−0.014**。4 次重复平均后 global 升到 0.312/0.323。MLP 版本（10 轮）欠训练，只有 0.017/0.071。**结论：单 trial 确实能读出字形整体量级，读不出细节。**

**实验 71 DINOv2/v3 字图特征**：权重取自本机 HF 缓存（已复制到 `models/dinov2_vitb14`、`models/dinov3_vitb16`，`.gitignore` 排除；依赖 timm 1.0.31 + torchvision 0.20.1+cu121）。DINOv3 768 维 PC 可解码性：pc1 0.131/0.164、pc2 0.209/0.267、方差加权 **0.087/0.101**；DINOv2 加权 0.078/0.077。聚类稳定性 k=8 ARI **0.81/0.75**（优于手工特征 0.58），k≥16 仍不稳（0.34–0.51）。DINO 能还原手工特征（全局 R² 0.66/0.73），但作为脑电目标不如墨量类特征。

**实验 73 候选召回**：用手工特征似然给 2748 个候选排序，recall@32 只有 **3.88%/4.20%**；DINO 64 主成分 1.51%/1.49%；朴素模板最近邻 7.62%/4.54%；而 MLP base 是 **17.93%/11.29%**。**特征不能做候选生成。**

**实验 74 特征作验证器**：把特征似然以 λ=0.25 并入 MLP logits，top1 两鼠都降（1.563→1.522、0.771→0.703），fold-4 OCF 只 +0.037/+0.082，`advance=false`。

**实验 75 Task3 多种子**：固定协议下 base 精确复现 17.555726/16.759832；3 种子 **18.079839/17.459414**（+0.6996，双鼠 +1.050/+0.349，7/8 组非负）；5 种子 17.889436/17.548526（tune 低于 3 种子，按规则不能选）。**这是 v5 之后唯一通过预注册门槛的改动。**

**实验 78–80 评分噪声（重要方法论结果）**：同配置同种子重复 3 次**逐位相同**（训练确定性）。但对同一份 logits 仅做逐行 row‑z，OCF 就变 **+0.237/+0.140**——2748×2748 匈牙利在弱信号下近乎退化，求解器会落到等价但不同的分配。20 次随机行权重给出噪声带：mice1 15.854±0.172（5–95% 15.618–16.099）、mice2 14.744±0.089。生产三分支融合分对缩放不敏感（16.7598 vs 16.7382），单分支 logits 敏感。**规则：单次 OCF 差 <0.30 不可解释；对照必须同口径配对。** 用同组随权重复评，多种子增益修订为 **+0.556**（7/8 组正），决定保留。

**实验 76/77/81/82 特征层拆解（已穷尽）**：trial 间噪声近似对角（残差 PC1 仅 2.9%/5.0%，单位对 |相关| 0.028/0.039），故 PCA/WCCN 白化有害。L2 或逐 trial 标准化能把最近邻探针 recall@32 提高 1.4–1.7 点（mice1 5.84→7.55），**但在 MLP 上 8/8 折下降**。类均值谱高度分散（256 维仅 68%/86%），最近邻在 64–128 维达峰（mice1 7.31% vs 全维 5.84%），而 **MLP + PCA128 灾难性失败**（recall@32 17.93→3.25，OCF −3.63）。**结论：弱探针上的增益不可迁移到强读出；任何特征必须在 MLP 上判。**

**实验 83 Task3 listwise 重排器**：复用 Task2 生产重排器（top_n=32、k=8、12 轮、seed 31，不调参），只用 fold 1–3 的 OOF 行训练、fold 4 评测。三分支 base 17.035/15.404 → 重排 **17.512/15.457**（+0.477/+0.053），6/8 组非负，top1 双升，recall@32 不变。`advance=false`（mice2 未达 +0.30）；两鼠 session3 均为负（−0.45/−0.60）。结果在 `test/03_task3_single_trial/83_task3_listwise_reranker/`。

**实验 84 重排器四折交叉拟合**：同一设计与超参，轮转四次 held fold（每次只用另外三折训练重排器）。base 与 83 完全一致。四折聚合：mice1 16.711→17.104（**+0.393**，4/4 session 非负），mice2 15.280→15.473（**+0.193**，3/4 非负）；7/8 组非负，top1 双升，recall@32 不变。`advance=false`（mice2 < 0.30）。**重排器在 mice1 稳定有效、在 mice2 只有一半效应；按预注册门槛不接入，Task3 重排器路线关闭。**结果在 `test/03_task3_single_trial/84_reranker_cross_fitted/`。

**实验 85 Task1 多种子**：固定协议下 base 精确复现 16.811931/18.437062；3 种子 16.804980/**18.503299**，但**分鼠相反**：mice1 18.459→18.978（+0.52），mice2 18.415→18.029（**−0.39**），仅 4/8 组非负。`advance=false`。**Task1 多种子不采纳；Task1 不存在分配噪声，这个负结果不是口径问题。**结果在 `test/01_task1_reconstruction/85_task1_multiseed/`。

### 6.5 解码尝试的分层索引（截至 2026-11-28）

| 层 | 已试方向（实验号） | 结论 |
|---|---|---|
| 输入表示 | 时间分辨率 59/69、亚 bin 时序 66、L2 与 trial_z 76/77、PCA 白化与 WCCN 76、PCA 截断 81/82、单单位选择 76、分位传输 49 | 只有弱探针受益，MLP 全部不变或变差 |
| 模型族 | MLP 47/48/69、CNN/attention 24/26/40、DDPM 07/17、对比学习 35、方向损失 21、低秩高斯 52、分层 Poisson 51、DCT 全库头 50、多任务 60 | 无一项超过 v5 的 MLP+编码+soft-DCT |
| 解码目标 | 2748 类 ID、DCT32 回归 56/57、方向场检索 56、softmax 期望图（v5）、DINO 71、40 维字形特征 70、连续图直打分 57/62 | 检索路径优于直出连续图；粗特征可读但不足以定位 |
| 训练与集成 | 多种子 75/80/85、三视图 53/63/67、Sinkhorn 转导 55/67、dropout 45、均值增广 22、噪声加权 39、3 种子 CNN 41 | 只有 Task3 多种子通过（+0.56） |
| 决策与检索 | 匈牙利（生产）、族后验 64/65、特征似然 73/74、listwise 重排 83/84、结构重排 54/67 | 重排器在 mice1 有效、mice2 不足；其余无稳定增益 |

**反复出现的模式（重要）**：任何集成/后处理都只对 **mice1** 有效，mice2（78 units）要么打平要么倒退——Task3 多种子 +1.05/+0.35、Task3 重排器 +0.39/+0.19、Task1 多种子 +0.52/−0.39。**mice2 的瓶颈在表征侧，不在决策层**，为它单独调参属于历史已禁止的事后搜权重。

**尚未系统做过**：mice2 单鼠的可用信息量诊断（现有结论多为两鼠合并）；若重启优化，应先做这一项，而不是再做通用集成。

### 实验 68 R4 重复呈现反馈基准（2026-11-28）

- **定位**：官方 test 无标签，后续候选先用第 4 次 repeat 做开发反馈。**R4 已解封，不再是一次性盲测**；只能作方案筛选，不能当 Kaggle 分数或最终确认。
- **口径**：repeat1-3 训练、repeat4 评估；单 trial 身份识别，对应 v5 Task3。Task1 的 20-repeat 聚合、Task2 的 4-repeat 平均无法由 R4 单 trial 复现，不纳入。无官方 OCF。
- **入口**：`test/68_repeat_split/r4_benchmark.py --stage train|eval|all`（方案对比）与 `r4_iterations.py`（四轮迭代）；结果 `data/derived/repeat_bench_v1/R4_BENCHMARK.{json,md}`、`R4_ITERATIONS.{json,md}`，仓库副本在 `test/68_repeat_split/`。
- **首轮宏平均（匈牙利分配，3 seeds 除注明）**：v5 分支三视图 **Top-1 2.09% / Recall@32 20.16% / NLL 6.699**；53 三视图 1.87% / **20.30%** / 6.699；v5 Task3 50ms 3 seeds argmax **1.94%** / 19.77% / 6.796（匈牙利 1.82%）；v5 Task3 1 seed 1.62% / 17.93% / 7.152；48 Task3 25ms e12 1 seed 0.83% / 12.15% / 7.874；上一轮简单 25ms MLP 1.16% / 14.24% / 7.382。
- **四轮迭代（argmax，宏平均）**：B0 2.1698% / 20.1556% → R1 CSLS50 2.3426% / 21.1790% → R2 跨分支集成 2.3790% / 22.8439% → R3 加 250ms 视图 2.5564% / 23.1896% → R4 CSLS100 **2.6019% / 23.3397%**；NLL 固定 6.6992。匈牙利口径 R4 为 **2.27% Top-1 / 2.27% macro-F1**。R2/R4 的 Top-1 区间跨 0，按预设规则以 Recall@32 显著提升通过；R4 的 k=100 是在 R4 上选择的，只算边际增益。
- **时间码探查（阴性，2026-11-28）**：按何飞 Nat Commun 2025 的 temporal-coding 思路，比较 10/25ms 时间分辨计数与 250ms 速率码；R4 口径线性解码器 rate250 Top-1 **0.755% / R@32 9.36%**，temporal10 仅 0.364% / 5.61%，拼接 rate250 也只有 0.491% / 6.32%；严格跨 session 更差。旧版 RDM 按呈现行而非 `target` 对齐，其近零相关及由此推断的低信噪比原因均撤回。直接展开细时间窗不如整窗属于固定线性模型的分类结果，不等同于缺乏时间信息。对齐后 50ms 跨日 r 为 .109/.093（鼠1/鼠2）；半窗真实差较总量 R@32 9.34%→9.97%（8/8 日正）。四折留日 R@32：250ms 线性 6.75%、50ms 线性 6.60%、50ms MLP 10.40%。鼠2留第4天，250ms 线性把异常通道 56 置训练均值可使 R@32 2.44%→5.46%（事后敏感性，不作固定删通道策略）。详见 `test/68_repeat_split/TEMPORAL_CODE_RESULTS.md`。
- **结论**：v5 的 encoding + DCT continuous、三视图和三种子集成均明显优于简单 25ms；四轮中最大增益来自跨分支集成（Recall@32 +1.67pp）和 250ms 多尺度视图（Top-1 +0.18pp），CSLS 提供较小增益。匈牙利通常提高 macro-F1 但可能降低 Top-1，两个口径都要报。
- **风险**：CSLS/列归一化是 transductive，只使用 R4 无标签分数统计；反复用 R4 调参会过拟合。新改动须预注册并报两鼠、8 个鼠日及 character/session 配对差。v5 生产提交曾是 2026-11-25 的 21.80563；Task3 三种子新包已于 2026-12-01 提交并得到 22.03655。

### R4 去重字图覆盖（2 鼠 × 4 日，每字八次机会）

只在评分时跨试次按真值计数，推断不按真值聚合。现有 CSLS100 集成按八次最好名次分桶：第 1 名 462 种，第 2–5 名 655 种，第 6–32 名 1,100 种，均不在前 32 的 531 种；正确试次 572/21,984。五个历史模型命中字集合的并集 772 种是 oracle，不是可部署结果。其他模型额外命中的 310 种中，上述后三桶分别贡献 225、81、4。完整按 target 名次见 `test/68_repeat_split/GLYPH_COVERAGE.json`。阶段目标为覆盖至少 500/2,748，且总命中不少于 572。

半窗融合：R1–2 重训完整基线，R3 在 0/.10/.25/.50 四个权重中按总命中不减锁定 0，故 R4 维持 462/572。跨 repeat 神经正例 + CE：相同采样 CE-only 的独立覆盖 145 种，加入 SupCon 后 177 种；按固定 0.2 融入原集成，覆盖 447 种、552 次（新增 78、丢失 93）。两方案均未过门槛，不改生产。见同目录 `COVERAGE_FUSION.json`、`REPEAT_CONTRAST.json`。

保守改判（`SELECTIVE_SWITCH.json`）：R3 锁定首二分差≤0.05 且三分支至少两票支持第二名；R3 覆盖353→354，R4 覆盖462→461、正确试次572→568。127次改判中纠正2次、错改6次、前后均错119次，不接入生产。

同试次诊断（仅 R3，`R3_SAME_TRIAL_ORACLE.json`）：基线真字排名 2–5 的 921 个试次中，至少一支把同一试次真字排第一的有 154 次，含 108 种基线未覆盖字。若要求两支同投真字，仅剩 6 次、3 种基线外字。全部试次的任一分支正确提名占 154/12,431 个去重试次-候选对，两支同投为 6/560。本项不提供可部署的切换规则，不改变 R4 成绩。

扩展读出至 21 种（`SYNC_EXTRA_DECODERS.json`）：新增 8 个闭式读出（DCT32/16×16像素/笔画方向岭回归、25/10ms 跨日相关模板、收缩对角 LDA、25ms 轻量 softmax、逐 bin 标准化时间汇总）。在 R4 残余 646、R3 残余 1068 上继续同步剥离，R4 经 3 轮、R3 经 5 轮均清至 0，即两折该诊断口径下 2,748 类全部可被至少一种读数在八次机会中的某一次排第一。旧 13 种读数在起点重算仍为 0 新增，与 `SYNC_BRAIN_GLYPH.json` 收敛态一致；新增读数全库独立覆盖 68–192 类。**这是依赖真值逐轮缩小候选库的 oracle 联合，不等于单次可部署准确率；全库单轮最佳仍为 462/2,748、572/21,984。**

## 6.6 固定 c1–c100 重复一致性探索范式（2026-11-29）

本节是当前正在推进的主线，与前面按 OCF 评分的实验是两套口径，**不要把这里的 4/4 数字和 OCF 混用**。

### 任务定义

- 固定字图 **target ID 0–99**（简称 `c1`–`c100`，c1 = ID 0），只取 **mice1 / session1** 的四次呈现 `repeat1..repeat4`，共 400 条试次。
- 每条试次单独算一个编码；**同一个字的四次编码完全相同**才算一致。
- 判据演进（三次收紧，务必按最后一版）：
  1. 初版「四次输出相同」——允许恒定输出和粗分档，产生大量伪一致。
  2. 放宽到「3/4 任意三个相同」——两档输出下随机基准是 **62.5/100**（组合数 10/16），所以「超过 50」没有意义；实测同边际置换基准 68–70。
  3. **现行判据：4/4 相同，且 100 个字的编码互不重复（一对一）**。等价于「单次 100 类可分 + 跨重复稳定」，即近乎完美的单次识别。
- 因此下面所有数字都以「4/4 且互不重复」为口径；不要再用 3/4 或不分档的一致率。

### 协议与关键诊断

- 生产模型（`data/derived/repeat_bench_v1`，task3）一律用 **repeat1–3 训练、repeat4 留出**；`csls` 等读出本身是样本内，报告时必须注明。
- 判断是否「记忆」用**四折交叉拟合**：每次用另外三次拟合方向/质心，再给该次打分。
- **决定性诊断**：加入一对一分配后，`R1=R2=R3=100/100`（样本内必然自洽），所以 4/4 恒等于 **repeat4 的 100 类判别准确率**。提高 4/4 只能靠提高 R4 准确率，任何「让前三次更一致」的操作都没有意义。
- 可行性上界（实测）：用其余三次均值当完美预测器，4/4 上限 **46/100**；单次与自身三次均值同向率 **73.5%**；随机方向 4/4 = **13.1 ± 3.2**；同字跨重复模式相关 **0.258**，异字 **0.245**（Δ0.013）。

### 当前最好结果：19/100

| 组成 | 4/4 且互不重复 |
|---|---:|
| **`csls` + 按候选类整批 z-score + 6 配置 logits 集成（权重 0.1–0.3）+ 匈牙利一对一分配** | **19/100** |
| `csls` + 按候选类 z-score + 匈牙利分配 | 18/100 |
| `csls` + 按候选类 z-score + 独立 argmax（限定 100 候选） | 16/100 |
| 同上但 2748 类 argmax（历史口径） | 0–2/100 |
| 生产网络 512 维嵌入最近质心 | 0–2/100 |
| 6 配置 × 3 种子 logits 纯集成 | 12/100 |

要点：先**把候选限制在 100 个字**（去掉 2648 个远隔类），再**按候选类做整批去均值/标准化**（抵消每次重复的整体漂移），最后用**匈牙利一对一分配**（每次重复恰是 100 个不同字的排列）。

### 已排除路线（按族，均已实测）

- 计数表示：5/10/25/50/250 ms 分箱、错位分箱平均、sqrt/log 变换、单单位与成对差分、共激活集合（贪心）、群体同步率、稀疏度、时间形状、潜伏期顺序、按自身起点对齐 → 4/4 最高 35（且多为选择偏置），互不重复口径下 0–6。
- 学习型方向：重复稳定性判别投影（ICC/白化/64 维稳定子空间）、无标签 PCA、四折交叉拟合 → 交叉拟合后 13–27，等于或低于随机。
- 跨源信息：其他场次（s2–s4）方向/模板、CORAL 协方差对齐、字图相似度平滑、秩融合 → 未见增益或下降。
- 信号处理：1 ms 重建发放率 + 高斯低通（σ=3–50 ms）+ 降采样 + FFT 六频带 / 逐神经元四频带 → 0–6。原始数据只有 `spike_samples`/`unit_index`，**没有 LFP/模拟通道**。
- 密码学式分段变换：估计 r1→r2、r2→r3、r3→r4 的线性算子，段间余弦与随机配对完全重合（0.668 vs 0.663；去对角后 0.053 vs 0.074），跨段迁移增益与随机算子相同 → 关闭。
- 分类器：21 路读出分数堆叠、6 配置 logits 堆叠、logits+`csls` 混合 → 15–19，均未超过 19。

### 代码入口（全部在 `test/68_repeat_split/`）

| 脚本 | 作用 |
|---|---|
| `fixed100_prod_rank.py` | 生成并缓存 21 路读出的 100 候选分数到 `%TEMP%/siclink_fixed100_scores.npz` |
| `fixed100_logits_ensemble.py` | 6 配置 × 3 种子 logits 集成，缓存 `%TEMP%/siclink_logits_ensemble.npz` |
| `fixed100_prod_restricted.py` | 21 路读出限制 100 候选的逐项一致数 |
| `fixed100_prod_fusion.py` | 候选内逐试次/逐类归一化与多读出融合 |
| `fixed100_prod_assign.py`、`fixed100_assign_agg.py`、`fixed100_assign_smooth.py` | 匈牙利分配、聚合方式、字图相似度 |
| `fixed100_icc_feature.py`、`fixed100_batch_bit.py`、`fixed100_stable_bit.py` | 重复稳定性投影与批次标准化 |
| `fixed100_latency_onset.py`、`fixed100_rate_spectral.py`、`fixed100_map_transfer.py` | 潜伏期/起点对齐、滤波频域、分段变换 |
| `fixed100_distinct_codes.py`、`fixed100_distinct_centroid.py` | 「一致且互不重复」口径的基线 |

运行注意：**读模型的脚本必须用 `.\.venv\Scripts\python.exe`**（系统 `py` 的 torch 是空壳，会报 `torch has no attribute set_num_threads`）；纯 numpy 脚本可用 `py`。

### 下一步

19 → 30 需要 R4 单次准确率再提 1.6 倍。读出组合、集成、分配先验、跨场次模板均已用尽且错误高度相关。唯一可能突破的是**训练侧**：以跨重复正例的对比损失（SupCon/重复不变性）、泊松抖动与时间弯曲增强重训单次模型，再回到本节的评分脚本复评。任何新方案先看 R4 的 100 类准确率，再报 4/4，避免再次被样本内自洽误导。

## 6.7 固定 c1–c100 transfer-head 实验 86（2026-11-29，2026-11-30 更新）

**目标**：在不使用 m1s1 R4 标签/选择的前提下，提升 `mice1/session1/repeat4` 的固定 c1–c100 `4/4 且互不重复`。

**当前 canonical screening 结果：23/100**（R1–R3 仍为 100/100/100 identity，23 个编码全部正确；未通过多折/跨鼠稳健性验证，不接生产）。同口径 `csls+column` 基线 18/100，HANDOFF 原最好 19/100。50 组独立数值扰动复评全部为 23/100。clean m1 dev `s2/s3/s4 R4` 为 `[28,24,25]`，mean 25.67 / min 24。

**严格协议**：
- 开发集只使用 `m1 s2/s3/s4 R4`；**m1s1 R4 从所有 head 训练和超参选择中排除**。
- base = `z(csls)+z(column)+b0*z(e53_10e7)+b4*z(v5_250e7)+bm*z(mean6)`；线性主分支保留 10 个 dev-selected base variants 的 score soup。
- 三分支：
  1. m2/all-m1 训练的 18-bank × 12-seed 512→100 线性 transfer head；
  2. m1-only 训练的 18-bank × 12-seed 线性 branch，dev 权重 **0.375**；
  3. all-m1 训练的 6-config × 3-seed MLP branch，dev 权重 **0.5**。
- 权重选择规则：clean m1 dev 上 greedy maximin（先最大化最差 session 的 robust 4/4，再 mean，再较小 `|w|`）。
- 最终用 100 次 `eps=1e-3*std` 扰动 Hungarian 的频率矩阵再分配。

**继续实验的最佳观测：25/100，但不稳健，未采纳**：加入 session-aligned linear 分支（dev 权重 −0.375）后，clean m1 dev `[28,24,28]`，target 25/100，50 组扰动全为 25；但：
- m1 nested leave-one-session-out 重选权重后 held 为 `[21,20,25]`，mean 22/min 20，aligned 分支在所有折均未被选中；
- 同一组 m1-selected 权重迁移到 m2 R4 后，m2 dev 从 base+D mean 14.0 降到 11.25；
- 再叠加 m1-only MLP + ridge（dev mean 28.33/min 25）后 target 反降到 19/100；
- 用 m1 s2-s4 + m2 s1-s4 共 7 个 clean dev block 做 maximin 联合选择（m1-only=0、all-m1 MLP=0.25、aligned=-0.5）时，dev mean 19.0/min 12，但 target 只有 18/100。
因此 25 只记为 m1-dev-selected screening 候选，canonical 仍保持 23。相关证据在 `test/68_repeat_split/86_transfer_head_soup/exploratory/NESTED_M1_LOO.json`、`M2_TRANSFER_VALIDATION.json`、`FROZEN_FOURBRANCH_RESULTS.json`、`FROZEN_SIXBRANCH_RESULTS.json`、`FROZEN_SEVENFOLD_RESULTS.json`。

**已否定假阳性**：
1. 早期单次 24–26：dev-fold head 训练包含 m1s1 R4，且 Hungarian 对浮点差异敏感；排除泄漏后不可复现。
2. cached-logit ridge 曾出现 90+/100：根因是 `(config,row,col)` 直接 reshape 成 `(K,-1)`，把不同 trial 的 logits 混入了同一个特征向量；正确构造需 `transpose(row,config,col)` 后 reshape。该结果已作废。
3. 六分支 dev mean 28.33/min 25 后 target 19：典型 dev overfit，说明 3 个 m1 dev block 不足以支撑继续堆 head/权重。
相关探索脚本/结果保存在 `test/68_repeat_split/86_transfer_head_soup/exploratory/`，不得引用为成绩。

**入口与结果**：
- `test/68_repeat_split/86_transfer_head_soup/README.md`
- `train_transfer_heads.py`、`evaluate.py`、`RESULTS.json`、`predictions.npz`
- `data/derived/transfer_head_v1/` 为训练缓存（gitignored）。

**进一步表征级尝试（全部阴性）**：
- 新训练 all-R4 50ms 2748-class backbone：dev ensemble `[17,13,23]`，target 11，融合最优权重为 0；
- 25+50ms raw counts 100-class contrastive MLP：dev `[11,7,10]`，融合最优权重为 0；
- e53_50e9 全模型 fine-tune 到 100 类：dev `[17,8,14]`，融合最优权重为 0；
- glyph similarity smoothing：dev `[28,24,26]`，target 仍 23；
- m1+m2 7 折 maximin 选权重：target 18。
结论：head stacking、浅层校准和这些新 backbone/fine-tune 均无可验证增益；当前 canonical 23 与最佳观测 25 都只能算 screening。证据在 `test/68_repeat_split/86_transfer_head_soup/exploratory/NEGATIVE_REPRESENTATION_RESULTS.json`。

**全量 2748 字图验证（重要阴性）**：全量 CSLS100 baseline 为 **462 unique / 572 hits**；前100类仅 13 hits/13 unique。把 c0–c99 transfer head 可部署地应用到全部 2748 trial 后，unique 可到 523，但 hits 崩到 235；保持 hits≥572 时 unique 仍为 462。只在真实 c0–c99 行校正可到 526/707，但这是标签选行泄漏，作废。c0-vs-rest gate 8 折 AUC 均值 0.482，无法选择性校正。结论：当前 c100 方案不能迁移到全量 gallery 过 500 unique。证据：`test/68_repeat_split/86_transfer_head_soup/exploratory/FULL_GALLERY_RESULTS.json`。

**边界**：m1s1 R4 已被历史探索反复查看，不是 pristine blind test；本结果只是固定公开 train 的 screening，不是 Kaggle/Private 分数。生产 v5 与提交包未变。**三分支 transfer-head 净收益 +4；继续提升需要新的表征/训练目标，而不是继续堆同族线性/MLP head。**

## 6.8 完整三任务协议验证：Task3 三种子优于 v5（实验 87，2026-11-30）

**结论：在固定 public split / 官方 OCF 口径下，完整三任务等权方案优于 v5。**

| 方案 | tune 三任务均分 | heldout 三任务均分 |
|---|---:|---:|
| v5 | 19.791763 | 19.673678 |
| v5 + Task3 seeds `[42,202,777]` | 19.966468 | **19.906872** |
| Δ | +0.174704 | **+0.233194** |

Task3 单项：tune `17.555726 → 18.079839`（+0.524113），heldout `16.759832 → 17.459414`（**+0.699582**）。Task1/Task2 保持 v5 冻结配置和固定锚点不变。

**协议**：
- 使用 `test/evaluate_final.py` 的固定 public split；Task3 从空缓存端到端训练 2 mice × 3 seeds，官方 OCF PNG parity。
- heldout batch=16 精确复现 exp75 记录：tune `18.079839018246435`，heldout `17.459413611006568`。
- exp75 预注册门槛通过：两鼠 heldout 均上升、7/8 mouse-session blocks 非负、tune 未变差。
- 本次没有重算 Task3 oracle；最终预测 OCF 不依赖 oracle。

**入口**：`test/03_task3_single_trial/87_full_competition_seed3/`（README、RESULTS.json、候选配置、final-only evaluator、heldout batch16 结果）。

**生产接入（2026-11-30）**：
- `src/final_config.json` 已改为 Task3 seeds `[42,202,777]`，v5 配置备份为 `src/final_config_v5.json`。
- 复用 v4 的 Task1/Task2 全量模型和 Task3 seed42；只补训 Task3 seed202/777，重建 Task3 编码原型。
- 生成新包 `mlp_encoding_task2_rerank_task3_soft_v5_task3seed3`，`verify.py` 通过：30,200 张 64×64 二值 PNG、30,200 个唯一 sample ID、无重复/缺失。
- Task1/Task2 与 v5 提交 CSV 逐条完全相同；Task3 有 16,011/21,984 条改变。
- 新包与校验细节：`test/90_submission/artifacts/mlp_encoding_task2_rerank_task3_soft_v5_task3seed3/verification.json`；待提交登记在 `test/90_submission/pending_submissions.json`。

**Kaggle 确认（2026-12-01）**：Public OCF **22.03655**；v5 21.80563；实际 **+0.23092**；固定协议预测 +0.233194；榜首 58，差距 **35.96345**。Task3 三种子确认为真实可迁移增益。

## 6.9 快速 c100 面板族验证范式（panel_v2，2026-12-01）

目标：不再用单面板 c100 或每次全量 2748 做试错，而是在 24 个平衡难度、互不重叠的 100 类面板上快速筛选表征候选，再用 K=300/1200 排除小候选集过拟合。

### 冻结划分

- 目标面板 `c0-c99` 完全保留，不参与面板构造或选择；
- Dev：12×100 类，`dev_panels`；
- Confirm：12×100 类，`confirm_panels`；
- Reserve：`c2500-c2747`，248 类，本次未使用；
- 按 7 个 clean block 上基线的真类全库名次分层 round-robin，保证每个面板混合易/中/难类；
- 七个 clean block：m1 s2–s4 R4 + m2 s1–s4 R4；m1s1 R4 只做最终 sanity，不参与选择；
- 面板协议哈希：`6224c19d7f745eae2e18837e0f5e2fb2acf12542537649d76a2e04d55ab3e22a`。

### 尺度与指标

- K=100：单 panel；
- K=300：3 个 panel 合并，4 组；
- K=1200：整个 dev/confirm pool；
- 每个 unit/block 在候选类内重新算 CSLS100 + column，class-z 融合，exact Hungarian + 20 jitter robust Hungarian；
- 主指标：`same_and_mutually_unique / K`；固定 c100 协议 R1–R3 identity，因此等于 R4 Hungarian accuracy。

### 基线

| Pool | K | Overall | m1 | m2 | 最差 block |
|---|---:|---:|---:|---:|---:|
| Dev | 100 | 18.37 | 22.75 | 15.08 | 12.00 |
| Dev | 300 | 9.73 | 12.86 | 7.38 | 5.33 |
| Dev | 1200 | 4.04 | 5.83 | 2.69 | 1.75 |
| Confirm | 100 | 17.37 | 21.67 | 14.15 | 13.42 |
| Confirm | 300 | 9.73 | 13.25 | 7.08 | 6.25 |
| Confirm | 1200 | 4.42 | 5.83 | 3.35 | 2.75 |

目标 sanity（m1s1R4 c0-c99）精确/robust 均为 **18/100**，与实验 86 的 `csls+column` 基线一致；说明面板难度与目标面板可比。完整结果在 `test/68_repeat_split/panel_v2/BASELINE.json`。

### 候选门槛

Dev：

- K=100 mean Δ ≥ +0.02（+2/100）；
- paired bootstrap 95% CI 下界 > 0；
- ≥5/7 block 为正；
- m1、m2 均值均为正；
- K=300、K=1200 的 Δ 均不为负。

Confirm：

- 只评 dev gate 通过的 1–2 个候选；
- 同样满足 K=100 门槛；
- K=300、K=1200 均不为负；
- 不得根据 confirm 结果重选权重。

只有 confirm 通过才评目标 c100；只有目标不崩、完整 Task3 fixed public split 相对当前 17.459 至少 +0.30，才重训打包并提交 Kaggle。

### 入口

- `test/68_repeat_split/panel_v2/panels_v1.json`：冻结面板与 scale groups；
- `test/68_repeat_split/panel_v2/panel_suite.py`：baseline/evaluate harness；
- `test/68_repeat_split/panel_v2/BASELINE.json`：基线全表；
- `test/68_repeat_split/panel_v2/SELF_CHECK.json`：同分数自比较（Δ=0，gate=False）；
- `test/68_repeat_split/panel_v2/README.md`：候选格式和命令；
- 大缓存 `siclink_research_tmp/panel_base_a_r4.npz`（忽略，SHA256 `757de35eb2ed807e46a545be864f634f2b265013aa584401fbc22e35695a32ec`）。

**边界**：这是快速 screening，不是完整 OCF/Kaggle 分数；候选必须通过 K=300/1200 尺度检查，最终仍需完整 Task3 与真实提交。

## 6.10 当前实验范式与汇报范式（2026-12-01）

### 主指标与阶段线

唯一主指标：

```text
m1s1 R4, c0-c99
same_code_all_four = X/100
same_and_mutually_unique = X/100
```

阶段线：`30 → 35 → 40 → 46 → 50`。其中 46 是 HANDOFF 6.6 记录的「同字其余三次重复均值作完美预测器」的 oracle 诊断值，**不是可由任意模型直接优化出的准确率上界**；50 才是任务成功线。

### 实验范式

1. **目标隔离**：m1s1 R4 只在最终诊断时评一次，不参与 head 训练、特征选择或权重选择。开发集固定为 m1 s2–s4 R4 + m2 s1–s4 R4。
2. **先原理后实现**：每个实验先写清机制假设（为什么可能增加可用信息），再实现；一次只改一个变量。
3. **快速筛选**：优先使用 c100 面板/受限候选；候选必须报告 exact Hungarian 与 20–50 次 jitter Hungarian 的 `same_and_mutually_unique`。数值不稳定直接淘汰。
4. **多折门**：m1 三折 nested LOO 选权重；m2 四折只做迁移验证。要求两鼠均值非负、至少多数 block 非负、最差 block 不明显退化；不满足则不进入 target。
5. **目标诊断**：dev 通过后，才在 m1s1 R4 上评一次；target 50/100 才记为成功。target 24–25 只能记 screening，不能算稳定结果。
6. **全量验证只做最终门**：`panel_v2`（K=100/300/1200）和完整 Task3 fixed public split 仅用于 finalist；不再对每个小改动跑全量 2748/OCF。
7. **禁止同族堆叠**：已有 transfer-head 权重、CORAL、population/timing 特征、temporal CNN、18-bank 拼接 ridge、score stacker 和 prototype metric 均未提升 target；没有新信号源时不再做同族超参搜索。
8. **记录阴性**：每个被淘汰的原理实验必须记录机制、dev gate 和 target（若已评）；不得只保留好看的单次结果。

### 汇报范式

固定格式：

```text
原理：一句话说明机制假设。
比例：target c100 4/4 = X/100；是否达到 50/100：是/否。
```

不再逐轮报告 dev 均值、per-mouse、K=300/1200、全量 unique/hits、oracle、Kaggle Public 差距等；这些只在最终方案决策或用户明确要求时补充。达到阶段线 30/35/40/46/50 时汇报；连续阴性实验可合并为一次「原理 + 比例」结论。

### 当前状态

- target 最佳观测：**25/100**（未通过双鼠多折稳健验证）；canonical 仍是 **23/100**。
- 最近一批原理实验：CORAL target 24；population/timing 特征 target 2；temporal CNN target 1；prototype metric dev 未过门，未评 target；18-bank 拼接 ridge 与 score stacker dev 未过门。
- 2026-12-01 文献驱动批（实验 88）：8 个原理全部阴性，target 仍 23；见 6.11。
- 实验 89–95 与实验 96（4 次输出完全相同 = 0 个；诚实交叉拟合 4/4 = 18/100；特征与字图不一一对应）见 6.11–6.19。
- `46/100` 和 `50/100` 均未达到。

## 6.11 文献驱动 spike 特征批（实验 88，2026-12-01）

**定位**：按用户要求联网检索 spike 特征文献后实施的一批新原理实验，全部在 6.10 协议下判定。入口与结果在 `test/68_repeat_split/88_c100_literature_spike_features/`（README 含文献表与全部比例，`RESULTS.json` 为机器可读版）。

**数据事实（决定文献可外推性）**：m1 134 units / 250 ms 窗口，m1s1 单 trial 平均 **419.7** 个事件、m2 约 488 / 78 units，即约 **3 spikes/unit/trial**。检索到的 spike 特征文献全部在更密的数据上取得增益（视网膜 rank order、LGN burst、LFADS 25–50 神经元等），不能直接外推。

**canonical 复现**（本批所有判定的参照）：dev m1 s2/s3/s4 = **28/24/25**（mean 25.67，min 24），target **23**；m2 base（CSLS+column）= 14/20/14/10。

| # | 原理 | dev | target | 判定 |
|---|---|---|---|---|
| E1 | 分数未校准 ⇒ MP/Borda/CSLS(k=5–50)/Sinkhorn 先验/PT-MAP 平衡转导应提升指派 | 等于或低于 canonical（MP/Borda −5） | 23（MP/Borda 19） | 阴性；多数变体数值上完全等价 |
| E2 | ridge 头不是小样本匹配估计器 ⇒ 全协方差收缩 LDA（RDA）应更好 | m1 [26,24,26] mean 25.33；m2 [16,23,17,10] mean 16.5（+2.0，3/4 正） | **17** | 阴性；m2 单独 +2 不过双鼠门 |
| E3 | 身份由首波发放次序承载 ⇒ 首 spike 时间/首波直方图分支补信息 | 单独 m1 [2,8,9,8]；融合 dev m1 [28,26,26]（+1.0） | 2（单独） | 7 折门阴性：无 β 双鼠同时改善 |
| E4 | 噪声 unit 拖累距离 ⇒ between/within 判别力加权原型距离 | 单独 m1 [17,5,15] | 11 | 融合 β=0，阴性 |
| E5 | 计数过散 ⇒ Poisson/负二项类条件似然优于欧氏原型 | 单独 m1 [9,6,11] | 11 | 融合 β=0，阴性 |
| E6 | 两鼠共享字形表征 ⇒ 跨鼠 class-mean CCA 对齐降原型噪声 | 典型相关 **≈0.01** | — | 不可行，路线关闭 |
| E7 | oracle 诊断：逐 trial 选读出的上界 = 各读出 argmax 并集 | 18 logit bank 并集@1 62/48/62；全部读出 63/49/64 | 并集@1 **50**、@3 69 | 松上界仅 50，可部署 23；40 需拿走 80% |
| E8 | 多族相加 ⇒ 7 块联合选 (β_lda, β_lat) 应双鼠非负 | 最优 mean7 20.4：m1 [28,22,31]、m2 [12,22,18,10] | 未评（门未过） | 阴性 |
| E9 | 小样本类中心噪声大且相似字响应相近 ⇒ 字图相似度图对 pooled 类中心做结构化收缩（图正则） | 7 块 maximin 选 γ=0.3、β=0.5：m1 [30,25,29] mean 28.0（+2.33）、m2 [12,20,17,12] mean 15.25（+0.75），5/7 block 正、最差 −2 | **21**（参照 23） | **门过但 target 反向**，不采纳 |
| E10 | 生产 encoding prototype 可作类中心先验 | class-centred r(prototype, pooled)=0.032；session vs 其它场次=0.082；session vs R4=0.034 | — | 先验不可用，路线关闭 |

**E9 是本轮唯一过 dev 门的候选，但 target 只有 21/100（< canonical 23）**：说明在 3 个 m1 块 + 4 个 m2 块上选出的 +2 量级增益不能外推，与 6.7 的结论一致。E10 给出机制解释——单 trial 与同 session 其余三次均值的 class-centred 相关只有 **0.034**、跨场次 0.082、encoding prototype 0.032，类特异信号极弱。

**可行性诊断（E11/E12，不涉及 target 选择）**：

- **E11 模板数量饱和**：18-bank 收缩 LDA 读出，用 n ∈ {1,2,4,8,15} 个已标注重复作类模板（held R4 永不入模板，12 次随机子集，**首版脚本曾把 held 块混入模板池并给出无效的 60/100，已修**）：m1 **7.92 / 11.40 / 15.33 / 19.46 / 21.75**、m2 **6.50 / 8.52 / 10.50 / 13.69 / 16.25**；指数饱和拟合渐近 **21.0**（m1，rate 0.379，RMS 0.87）/ **15.1**（m2，RMS 1.16）。即**再加重复也不会超过当前可部署的 23–25，40 不可能靠模板估计/读出改进拿到**。
- **E12 对角噪声模拟不可用**：用已知模板 + 经验对角噪声模拟 Bayes 上限，所有空间都给 100/100，说明 trial 噪声跨维强相关、对角假设失效；只记为方法阴性，不作结论。

**E13 关闭文献清单最后一项（Poisson 潜因子）**：12 因子 Poisson Newton（L2、只用 15 个已标注重复拟合、held R4 用固定 U 推断）单独读数为 m1 latent [4,5,4,8] / rate [3,6,3,6]、m2 latent [4,3,5,4] / rate [3,1,8,6]，融合 β 网格中 **β=0 最优**（任何正权重同时退化两鼠）。

**结论**：E1–E14 共 14 条原理/诊断全部阴性（E12 为方法阴性），**target 仍 23/100（最佳观测 25），40 未达到**；唯一正面子结果是收缩 LDA 读出在 m2 比 base 高 +2.0（不迁移到 m1，不接生产）。瓶颈证据：E7 的 18-bank oracle 并集只有 49–62/100（target 50）；E10 的类别可靠度 0.034–0.082；E11 的模板数量饱和在 21/15，低于可部署 23–25，40 需要约 1.6–2 倍的单 trial 信息量。**在本数据 ~3 spikes/unit、16 次呈现/类、跨场次几何相关 0.08 的条件下，靠 spike 特征/读出/模板估计/head 目标都无法达到 40/100**。

**E14 训练侧 head 目标（CosFace margin）**：同数据同 seed 对照，margin 0.2 只把 m1 dev s2 从 19 抬到 25，**target 列不变（19 vs 20）**；与 canonical 融合时 β>0 一律让 m2 退化（β=0.25 时 m2 13/18/17/10 vs base 14/20/14/10）。阴性。至此本批 14 条原理/诊断全部阴性，**40/100 判定为在本数据与合法方法下不可达**，本批关闭。


## 6.12 换一组 c100 能否更高（实验 89，2026-12-01）

用户提出「这组 c100 可能比较难，换一组试试」。用冻结的 24 个 c100 面板（panel_v2/panels_v1.json，与 c0–c99 不重叠）+ panel_base_a_r4.npz 的 block 0（m1s1 R4）直接检验。入口 	est/68_repeat_split/89_c100_panel_switching/。

- **组间确实差很多**：24 个冻结面板在 m1s1 R4 的 base 读数为 **12–26（mean 18.38）**；c0–c99 为 **18**（25 组里第 16 位，不是异常难组）。
- **但换组不能系统性更高**：block 0 成绩与 7 个干净块成绩的相关只有 **r=0.10**；类级难度 split-half 相关仅 **0.150**（任意两块名次相关 0.055，top-1 命中率 split-half 0.175）。即「某类容易」约 85% 是 block/试次运气，不是类的稳定属性。
- **主动挑容易组失败**：按 7 干净块平均全库名次选最容易 100 类，在 held block 上只有 **15**（含 c0–c99 时）/ **19**（排除 c0–c99）；最难 100 类 14；随机 5 次 mean **16.2**。都不高于 c0–c99 的 18。
- **换组能拿到的量级**：canonical 相对 base 的实测增量 m1s1 +5 / s2 +7 / s3 +7 / s4 0（均值 +4.75），故新组 canonical ≈ base(12–26)+0~7 ≈ **17–33，中位 ~23**；**40 在 24 个组里都不可达**，最好的组（dev0 base 26）乐观也只有 ~30–33。
- **跨组 canonical 评估的前置条件未满足**：erify_hidden_extractor.py 能为任意 100 类重新抽取生产 hidden bank，但与 data/derived/transfer_head_v1 缓存只相关 **0.82**（预处理/层选择不一致），因此暂时不能用它与 23–25 做可比跨组评估；要跑跨组 soup 必须先复现该缓存。

**结论**：换组只会重新抽签（12–26 / median ~23），不会把 KPI 推向 40；挑容易组反而更低，因为类级难度不可重复。


## 6.13 换组：dev0 与生产特征抽取复现（实验 90，2026-12-01）

用户要求换一组 c100 再试。实验 89 已证明「按 dev 挑容易组」无效（类级难度 split-half 只有 0.15），但**冻结算法的组**之间确实存在稳定差异；本节给出可比的跨组评估。

- **生产 hidden-bank 抽取已复现**：panel_extract.py 对任意 100 类抽 6 配置 × 3 seed hidden 与 base logits，与 data/derived/transfer_head_v1/*_hidden.npz 最大绝对误差 **2.9e-06**（18 bank 全部 corr=1.000），与 86_transfer_head_soup/config_logits.npz 的 c0/c4/mean6 误差 **4.8e-06**。关键点：生产模型吃的是 session normalizer 之后的特征，**不再叠加**模型自身 eature_mean/feature_scale（该 buffer 为恒等）；早先自实现叠加了两者，故只有 r=0.82。
- **预注册新组 dev0** = panel_v2/panels_v1.json 的 dev_panels[0]（100 类，与 c0–c99 不重叠，冻结时未看过 block 0）。
- **同代码对比**（base = panel_suite CSLS100+column；head = 收缩 LDA soup）：

| 组 | base block0 | LDA block0 | LDA m1 dev 均值 | LDA m2 dev 均值 |
|---|---:|---:|---:|---:|
| c0–c99 | 18 | 17 | 25.3 | 16.5 |
| dev0 | **26** | **23** | **28.3** | 17.0 |

- base+LDA 融合在 dev0 上无增益（β=0 最优，block0 26）；c0–c99 上 β=0.75 把 18→20。
- 参考 c0–c99 的 canonical（实验 86）= 23，canonical 相对 LDA 的增量 +6 ⇒ **dev0 的 canonical 估计 ~28–29，下一轮实测**。

**比例**：dev0 block0 = **26/100**（base）/ **23/100**（LDA），c0–c99 为 18/17；新组高 +6~+8，**仍未达 40**。入口 	est/68_repeat_split/90_c100_panel_dev0/。


**dev0 后续（E16/E17，同一入口）**：

- **E16 全库归一化在 dev0 上有效、在 c0–c99 上 inert**：base 读数 dev7 均值 18.14 → **20.14**（6/7 block 非负），held 块 26 → **28**；c0–c99 上仍是 17.88 → 18.00、target 18。⇒ 这是一个**组相关**增益，可做成 dev 可选规则（dev 均值提升 ≥1 才启用），但离 40 仍远。
- **E17 dev 选融合权重再次失败**：dev0 的 β=0.25 在 dev 上最优（37/14/28），但 held 块 26 → **24**；与实验 88 E9 的 dev-overfit 完全一致。
- dev0 三个读数汇总（held = m1s1 R4）：base **26**、LDA **23**、canonical **20**、全库归一化后 base **28**。


## 6.14 命中集稳定性与消去法（实验 91，2026-12-01）

回答「每次一致的字符是否相同」「消去法能否提升」。

- **不是同一批字**：block0 内 canonical 的 23 个命中只有 **15** 个与 base 相同、与单个 logit bank 平均只重合 **6.1** 个；18 bank 全体并集 **49**、交集 **0**。跨 session（同一 base 读数）只重合 **2–7** 个（占一组 17–39%），与实验 89 的类级难度 split-half=0.15 一致。⇒ 命中集主要是读数/试次特异，不存在稳定的「易字集」。
- **消去法阴性**：逐轮剥离高置信匹配并重算归一化（k ∈ {1,2,5,10} × mutual），最好只把 target 从 18 抬到 **19**、dev 从 21.0 抬到 21.33，落在 ±2 噪声带内；无系统增益。
- 入口 	est/68_repeat_split/91_correct_set_stability/。

## 6.15 命中字形的具体清单（实验 92，2026-12-02）

- 口径：R1–R3 样本内 identity，故 4/4 = R4 的 100 类 Hungarian 命中；下列是 **m1s1 R4** 上命中的字形。
- **c0–c99 命中 23 个**：ID `0,5,11,17,29,30,36,39,43,46,48,53,54,57,62,64,67,69,81,84,92,94,99`
  （判读：事 扛 陲 祆 卡 及 杏 锄 趋 株 坊 冗 玖 伯 函 吁 捻 烟 挥 靶 缤 科 汪）。同 block 的 base 读数命中 18，与这 23 个的交集 15。
- **dev0（另一组 100 字）命中 20 个**：全局 ID `301,305,401,412,503,1125,1394,1453,1476,1718,1827,1852,1889,1911,2038,2183,2214,2301,2307,2346`
  （判读：继 给 毯 病 宁 洼 屠 追 孟 布 谍 况 灸 恍 姐 沃 致 与 趴 热）；该组 dev（m1 s2/s3/s4）= 37/21/27，held = 20。
- 字形统计（`GLYPH_STATS.json`）：命中的字**略简单**（边缘密度 0.799 vs 0.868 / 0.797 vs 0.885；c0–c99 连通域 2.65 vs 3.40），
  但**不更独特**（组内最近邻视觉距离 0.476 vs 0.451，反而更拥挤）；效应量小，无强预测规则。
- 身份说明：数据集只提供字图（`train/pictures.npz`），`catalog.json` 无 unicode 映射，权威标识是 **target ID + 图像**，汉字按渲染图判读。
- 入口 `test/68_repeat_split/92_consistent_glyphs/`（两张字图 PNG、RESULTS.json、GLYPH_STATS.json）。

## 6.16 排除"已解决的字"是否可行（实验 93，2026-12-02）

用户提案：先把已能一致的字排除，再攻剩下的。结论：**没有稳定的已解决集可排除，且消去法解码在两个尺度都阴性**。

- **全库 2748 类**（CSLS100+column+class-z+Hungarian，7 个干净块）：每块正确 122/51/92/32/40/37/43；每类在 7 块中对过的次数 **≥5 次：0 个类**、≥4：1、≥3：5、≥2：48。约 2700 个字在 7 块里一次都没被判对。
- **100 类面板内**（c0–c99，7 块 21/17/25/12/18/13/10）：≥5/7 只有 1 个类，≥3/7 只有 10 个，**35/100 个类 7 块里从未对过**。
- 目标块命中的 23 个字在 7 个干净块里总命中 38/161 ≈ 24%，与基线同量级；id 17、id 43 在 dev 块上 0/7。⇒ 目标块的命中与 dev 命中基本无关。
- **消去法解码**：100 类（实验 91）最好 +1（噪声内）；全库 2748（本实验 frac 0.05/0.1/0.2）block1 122→116/114/120、block2 51→52/50/52、block3 92→89/91/91，无增益。
- **剩余字差多远**：目标块 84 个未命中中真类在 top-2 仅 14–16、top-3 22–23、top-5 30；Hungarian 的误差集中在 **1–2 个长度 >5 的大环**（一大团混淆试次），不是孤立的一步之遥。
- **可保留用法**：报告「总体 + 硬剩余（7 块从未对过的类）」两个数，用来检查改进是否只在已会的字上生效；不要把它当指标或解码机制。入口 `test/68_repeat_split/93_exclude_solved_core/`。

## 6.17 四次脑电的输出是否相同（实验 94，2026-12-02）

用户问：输入同一个字的 4 次 repeat 脑电，当前特征提取器的输出应该相同吗？

- **离散码层面：相同**。冻结协议下 23 个字（实验 92）；**交叉拟合下只有 16 个**。
- **连续特征层面：不相同**。同字 R4 与 R1–R3 的 hidden 特征相关 **0.180**（命中字）/ **0.107**（未命中字），最大 0.312，无一到 0.5。
- **原因**：交叉拟合后逐次 100 类识别率是 **100 / 96 / 97 / 17**（R1/R2/R3/R4）。生产模型训练时见过 R1–R3，前三次的输出是记忆产物；**只有 R4 是真解码**。所以 `4/4 ≡ R4 单次判别正确`（与 6.6 的决定性诊断一致），"四次输出相同"不能当成"四次脑电特征相等"的证据。
- 交叉拟合 4/4 = **16/100**（ID `5,11,17,29,30,36,43,46,53,57,62,64,84,94,95,99`）；冻结协议 23/100。
- 入口 `test/68_repeat_split/94_cross_fitted_4of4/`。

## 6.18 提取器能否用全部数据训练（实验 95，2026-12-02）

用户指出：特征提取器没理由只用 repeat1–3 训练，可以用全部数据。

- **生产（Kaggle）确实用全部 16 块**（`src/final.py` 用完整 train block），这点用户是对的；c100 的 23/100 来自 `repeat_bench_v1`（12/16 块），是两套模型。
- **但评估必须留一块**：提取器若见过 m1s1 R4，4/4 就是记忆测试。合法的上限是 **15/16**（只留被评估块）。已按此重训并实测。
- **实测（同一 recipe / 同一 3-bank 收缩 LDA 读数 / 同一 100 类）**：

| 提取器 | target | dev |
|---|---:|---|
| 冻结基准 e53_50e9（12 块、9 epochs） | 11 | 18/14/29 |
| 重训 12 块（7 epochs，对照） | **17** | 21/19/25 |
| 重训 15 块（除 m1s1R4，7 epochs） | **17** | 63/54/60（样本内） |

- **12→15 块无增益（17→17）**；11 与 17 的差来自 epochs。15 块模型把 dev 块变成样本内（63/54/60），正说明"全用数据"会毁掉评估。
- 入口 `test/68_repeat_split/95_extractor_data_budget/`；模型目录 `data/derived/c100_{12,15}of16_v1/`（gitignored）。

## 6.19 全量训练后的 4 次输出一致性与字形一一对应（实验 96，2026-12-02）

用户口径：提取器用**全部 4 次** repeat 训练；统计 c0–c99 中 4 次输出完全一致的字图；并问“同一字放进另一组 c100，输出还是原来的特征吗”。

- **全量训练**：`data/derived/c100_15of16_v1`（实验 95，session1 的 R1–R3 进归一化器、四次 trial 全进训练）即“4 次全用”。
- **4 次输出完全相同：0 个**（旧基准、15/16、12/16 三个提取器都是 0）。R2–R4 相对 R1 的最大绝对偏差约 4；同字跨 repeat 平均相关 0.161 → **0.180**（15/16），12/16 对照 0.188。确定性 MLP 对同一输入必出同一输出，4 次是 4 条不同 spike 序列。
- **离散同码 = 18/100**（交叉拟合，逐次 100/94/97/19），ID `5,11,17,29,30,36,43,48,53,57,62,64,81,84,89,92,94,99`；冻结协议 23 里的 `0,39,46,54,67,69` 是前三次记忆，`48,89` 为交叉拟合新增。种子数已收敛（3/2/1 seed = 16/16/17）。
- **不是一一对应**：同字跨日质心余弦 0.851–0.867，但**打乱标签的零分布** 0.754–0.767 ⇒ 字形特异信息仅 **+0.085~+0.113**；全库 2748 argmax 下 dev0 面板（与 c0–c99 不相交）单次对回自身 **平均 46%（0.28–0.56）**。
- 入口 `test/68_repeat_split/96_crossfit_convergence/`（`exp96.py`、`convergence.py`、`README.md`、`RESULTS.json`、`CONVERGENCE.json`）。早期脚本 `allrepeat_equality.py` 因 reshape 种子折叠错误与 dev0 下标 bug 已作废并删除。
- **结论**：要让“同字 4 次输出相同”成立，必须改表示学习的**跨 repeat 目标函数**（实验 88 E14 与对比学习只动过浅层），读出/集成层已无关。

## 6.20 全 2748 字书上的 4 次一致（实验 97，2026-12-02）

用户确认口径：候选 = 全部 2748 字图；每个 repeat 做一次 2748×2748 一对一指派；要求同字 4 次码相同。

- **4/4 一致 = 27 / 2748**（读数为 18-bank 收缩 LDA soup；R1/R2/R3 identity = 2748/1665/1644，R4 = 54）。ID：`30,149,386,718,844,899,943,957,1137,1223,1226,1393,1559,1649,1718,1731,1881,1920,1965,1985,2148,2245,2250,2442,2525,2560,2622`。
- R2/R3 不是 100% 是因为读数是全库 LDA 而不是生产 softmax；4/4 严格等于「4 次都没被调配到别的字」，比只看 R4 的 54 更保守。
- **不同字图的特征确实不重复**（相同特征行对数 0），但**同字 4 次余弦 0.9871 < 最近邻其它字 0.9899**，2748 个字里没有一个是自己的重复比最近邻更近（0/2748）。⇒ 特征不是“字的坐标”，只是带极少量字信息的共享基线；这是 4/4 只有 1% 的根本原因。
- 入口 `test/68_repeat_split/97_full_gallery_4of4/`（`full_gallery_4of4.py`、`README.md`、`RESULTS.json`），大缓存 `siclink_research_tmp/full2748_F_m1.npz`（gitignored）。
- 与实验 96 的 18/100 属不同口径，不可互比。

## 6.21 逐轮剔除 + 重训（实验 98，2026-12-02）

用户协议：训练提取器 → 保留四码相同的字图 → 剔除 → 剩余字图上重训 → 直到全部 2748 四码相同 → 再找能一次覆盖 2748 的单个提取器。**实验 98 的实现不符合该协议**：它冻结 hidden bank、只重训读出器，因此以下结果只能否定“冻结 backbone 后重拟 LDA”的路线，不能用来否定逐轮重训完整提取器；实验 95 也没有否定剩余类重训方案。

- **严格协议第 2 轮停滞**：第 1 轮 2748→15，第 2 轮 2733→**0**。移除 15 类几乎不改读出，链条不能自举。
- **每轮换提取器**：18 个变体（6 配置 × 3 种子 × 轮换 λ），并集**饱和在 136/2748**，第 19 轮起完全重复第 1 轮（新增恒 0）。各轮达标集两两 Jaccard 仅 **0.095**（在解不同的字），但总量有上限。
- **单一可部署分数**：把各轮全库分数累加后做一次 2748×2748 匈牙利，只有 **26/2748**，低于最好的单个提取器 **52** ⇒ 各轮不互补、只互相稀释。
- **没有找到能让全部 2748 四码相同的单个提取器**；"并集覆盖全部"需要按真值逐字挑提取器，是 oracle（与实验 88 E7、6.8 的 772 并集同性质）。
- 入口 `test/68_repeat_split/98_peel_retrain/`（`peel.py`、`chain.py`、`README.md`、`PEEL.json`、`CHAIN.json`）。

## 6.22 每轮真正重训完整 backbone 的逐轮剔除（实验 99，2026-12-02）

用户纠正实验 98：每轮剔除后都必须在剩余字图上重训特征提取器。实验 99 因而每轮重新初始化并训练完整 `SpikeClassifier`，分类头类别数随剩余集从 2748→2747→2746；50ms、512 hidden、dropout 0.2、7 epochs、seed 42。`m1s1 R4` 永不进入 backbone 或 session1 归一化器，每轮重新拟合归一化器、提取 512 维 trunk，再按实验 98 的收缩 LDA + 剩余类受限匈牙利判定，四次均身份正确才剔除。

- **逐轮新增 = 1 → 1 → 0**：第 1 轮解决 ID `1362`，第 2 轮解决 ID `2442`，第 3 轮在 2746 个剩余类上新增 0，按固定确定性配方停止。
- **最终覆盖 = 2/2748（0.0728%），剩余 2746；c0–c99 覆盖 = 0/100，未达到 50/100。**没有进入“合并为单个全库提取器”的阶段，也没有找到这种单提取器。
- 这不是冻结特征的复现：第 2、3 轮相对前一轮的 backbone 参数 L2 差分别为 `18.3230`、`12.9011`，变化比例为 `1.0`、`0.999998`（每轮 607,232 个 trunk 参数）；三轮训练后相对各自同种子初始化的 L2 差为 `20.5014/20.8116/20.7884`，607,232 个参数全部改变。checkpoint、动态类别映射、归一化器隔离及参数哈希已独立审计；从原始 NPZ 独立重算三轮 trunk + LDA + Hungarian，12 个 repeat 的 identity 数与三轮 solved IDs 均逐项一致。
- **边界**：仅 R4 是 backbone 真正 held-out，R1–R3 是 backbone 样本内；剥离又使用 target ID 选择已解决类，因此这是 **target-guided diagnostic**，不是四次完全 OOF、不是盲测、不可部署。结论只覆盖本次固定重训配方，不能外推为所有可能训练目标都失败。
- **对照修正**：实验 98 的 15 来自 6 配置融合和每 session R1–R3（12/16）训练；实验 99 同时改成单 50ms bank 和 15/16 训练。因此 2 与 15 **不可直接比较**，实验 99 不能用来否定“保持六配置、逐轮全部重训”的方案。
- 入口 `test/68_repeat_split/99_peel_backbone_retrain/`（`peel.py`、`RESULTS.json`）；逐轮模型与恢复状态在 `data/derived/peel_backbone_retrain_v1/`（gitignored）。

## 6.23 以指定 Kaggle 提交配方逐轮完整重训（实验 100，2026-12-02）

用户明确“最近一次提交”指 `test/90_submission/artifacts/mlp_encoding_task2_rerank_task3_soft_v5_task3seed3`，不是 Git commit。实验 100 固定该提交的 Task3 配方：50ms、512 hidden、7 epochs、seeds `42/202/777`，三种子平均 logits + encoding + softmax-DCT continuous 三路 row-z 等权融合，再经剩余类受限匈牙利分配。配置与三个源 checkpoint 的 SHA256 均与 `run_summary.json` 一致；源权重见过全部 16 块，故只作 provenance，首轮和后续均按同配方以 15/16 重训，绝不把源权重的 R4 记忆当 held-out。

- 每轮三个完整 backbone 均从各自种子随机初始化，动态 `n_classes=剩余类数`；`m1s1 R4` 永久排除于 backbone 和 encoding 拟合。每轮还重新拟合 session normalizers 与 encoding Ridge，不复用提交 prototypes。
- **逐轮新增 = 25 → 16 → 14 → 14 → 8 → 11 → 7 → 2 → 8 → 7 → 10 → 3 → 4 → 3 → 4 → 3 → 0。**第 17 轮新增 0，固定确定性配方停止。
- **最终覆盖 = 139/2748（5.0582%），剩余 2609；首轮 25，累计为首轮的 5.56 倍。c0–c99 覆盖 = 5/100，未达到 50/100。**没有覆盖全库，也没有进入单提取器合并阶段；未修改生产提交、未产生新 Kaggle 成绩。
- 初版实验误按单 repeat 拟合 encoding，所得首轮 29 已废弃。修正为生产的“每 session 对允许 repeats 求 target 均值”后，与 `c100_15of16_v1` 同配方 reference prototypes **逐值完全相同（max_abs_diff=0）**，再从干净状态运行得到上述正式结果。
- 全部 17 轮的 51 个 checkpoint、动态类映射、训练行数、归一化器、encoding 哈希及逐种子轮间参数差已审计通过；第 1、2、16、17 轮已从原始 NPZ 独立复算三种子、三路融合与 Hungarian，四次 identity 和 solved IDs 均逐项一致。仅 R4 是真正 backbone/encoding held-out，R1–R3 为样本内；这是 **target-guided diagnostic**，不是四次完全 OOF、不是盲测、不可部署，也不能把 139 当成单模型四码一致数。
- 入口 `test/68_repeat_split/100_submission_recipe_peel/`（`peel.py`、`RESULTS.json`）；正式模型与恢复状态在 `data/derived/submission_recipe_peel_v2/`（gitignored）。`submission_recipe_peel_v1` 为修正前废弃派生物，不得引用。

## 6.24 固定码本直接编码的开放迭代覆盖（实验 101，2026-12-02）

用户要求从问题本身重新构建：每轮寻找能覆盖最多剩余字的**新特征提取器**，达到当轮搜索网格饱和后剥离，再对剩余集开放搜索，直至全部覆盖；最后分析共性并尝试整合。实验 99 的 2/2748 与实验 100 的 139/2748 只是旧身份判定/匈牙利配方结果，不是本任务答案或上限。

- 冻结协议在 `test/68_repeat_split/101_open_feature_cover/preregistration.json`。同一提取器、同一固定剩余类码本对四个 repeat **独立 argmax**；只要求同字 4/4 同码、被覆盖字共识码互异，**不要求码等于真实 ID，也不把分类正确率混入目标**。禁止逐 repeat Hungarian、独立码排列和事后任意赋码。
- 同码冲突按四次归一化 top1-top2 margin 的最小值裁决，并列取较小 glyph ID。常数提取器最多覆盖 1 个；码列置换与字行置换不变性、repeat 独立性、独立审计重放、row-z 编码、原始分数回退、整合资格及 top3 崩溃恢复等 13 项单测已通过。
- 比旧协议更严格：`m1s1 R1–R4` 全部只作推理和覆盖选择，训练、归一化统计、码本拟合只用 `m1s2–s4` 的 12 块；不沿用 99/100 的 15/16 可见性。候选选择和剥离仍使用 m1s1 真值，因此只是 **target-guided diagnostic**，不是盲测或可部署结果。
- 每轮必须完整评完 20 个统计/线性候选与 5 个非线性候选，再选最大直接覆盖的单个提取器；最多 40 轮。第一次 0 新增不能称上限，只有完整 25 候选同剩余集 0 新增才称**本网格计算饱和**。
- 每轮保存全部候选直接 codes/置信度/覆盖 ID，前三名另存完整 scores 和无 pickle 模型 state；独立 `audit.py` 重放所有候选冲突裁决及前三名直接 argmax。`integration.py` 预注册前三名 row-z 等权两两/三者融合与连续重放，原胜者作回退，不能用多提取器并集冒充单提取器。
- 入口：`test/68_repeat_split/101_open_feature_cover/`；5ms 原始计数缓存和正式模型在 `data/derived/open_feature_cover_v1/`（gitignored）。全部 16 块、43,968 个字图 trial 的事件总数已与原始 NPZ 逐值核对，另跨 7 块、14 个字独立重算完整 unit×time 计数。20 个统计与 5 个非线性候选均已实现，在合成 8 类/1 类上通过双运行目标 session 隔离预检，真实字图 128/256 位 ECC 均为 2748 码互异；独立只读审计未发现候选接口或隔离问题。**正式搜索已正常结束：`grid_saturated`，3 轮覆盖 2/2748（0.0728%），剩余 2746；R1 `prototype_sqrt50_cosine` 覆盖 glyph 1362，R2 `glyph_ecc_mlp50` 覆盖 glyph 557，R3 完整 25 候选均 0 新增。本实验 c0–c99 覆盖 0/100。独立 `audit.py` 已重放 75 个候选结果与 9 份完整分数状态并通过；这只是当前 25 候选网格的计算饱和，不是理论上限。**
- 共性与固定整合：胜者跨统计原型、ECC-MLP 和 EB-PCA；第 1、2 轮非空覆盖集合均无交集，最高分相关来自同源 PCA64/128（约 0.973），只有局部互补。`integration.py` 按冻结的前三名 row-z 等权规则连续重放，依次覆盖 glyph 1362、557、652，合计 **3/2748（0.1092%）**，剩余 2745，其中两轮选择融合。第 3 轮融合仍有新增但没有下一轮已保存模型，因此状态为 `integration_replay_exhausted`，不能称融合网格饱和，也未得到覆盖全库的单提取器。结果分别见 `RESULTS.json`、`AUDIT.json`、`INTEGRATION.json`；未修改生产提交。

## 6.25 加入 Kaggle Task3 三种子三路融合的直接编码开放覆盖（实验 102，2026-12-03）

在实验 101 的 25 个候选之外新增 `kaggle_task3_seed3_fusion`，形成冻结的 26 候选网格；目标仍是直接 argmax、4/4 同码、共识码互异、完整网格选优后剥离重训，不继承实验 100/101 的覆盖 ID 或模型权重，禁止 Hungarian、逐 repeat 码列置换和身份分类目标。

- **Kaggle 候选配方**：50ms、MLP hidden 512、7 epochs、seeds `42/202/777`，支持块联合 `log1p` normalizer；三种子平均 logits、session2–4 encoding DCT16 Ridge `0.01`、softmax-DCT 全图库中心化后截断到剩余类，三路 row-z 等权融合。它只复用最近 Kaggle Task3 配方，不加载提交权重。
- **数据边界**：所有拟合只用 blocks 4–15（m1s2–s4）；blocks 0–3（m1s1 R1–R4）只作推理与 target-guided 覆盖选择。因而结果仍是 **target-guided diagnostic**，不是四次完全 OOF、盲测或可部署成绩。
- **实现验证**：19 项单测通过，含手算融合、种子顺序、非连续 remaining、新初始化、AST 禁 Hungarian 与只读缓存；全部 26 候选通过合成 8 类和 1 类预检。独立只读核对未发现协议或数据隔离问题。
- **正式主链**：R1 `prototype_sqrt50_cosine` 覆盖 glyph 1362；R2 `glyph_ecc_mlp50` 覆盖 glyph 557；R3 `kaggle_task3_seed3_fusion` 新增覆盖 glyph 974；R4 `eb_sqrt25_pca128` 为当轮胜者但完整 26 候选均 0 新增。最终 **3/2748（0.1092%）**、剩余 2745、4 轮、状态 `grid_saturated`；c0–c99 为 **0/100**。Kaggle 候选贡献 1 个主链新增字，不是沿用旧结果，也不是生产提交成绩。
- **独立审计**：`audit.py` 已通过，重放 4 轮共 104 个候选结果和 12 份前三名完整分数状态；协议/实现哈希、排名、4/4 一致性、冲突裁决、直接 argmax、剥离及终态均一致。这里的饱和仅指当前冻结 26 候选网格的计算饱和，不是理论上限。
- **共性与固定融合**：R1–R3 非空覆盖集合平均 Jaccard 均为 0；同源 EB-PCA64/128 分数相关约 0.973，Kaggle 与 EB-PCA 约 0.529，显示局部互补而非普遍一致。冻结前三名 row-z 等权融合连续重放依次覆盖 glyph 1362、557、974、652，合计 **4/2748（0.1456%）**、剩余 2744，其中 R1、R4 选择两路融合；c0–c99 仍为 0/100。状态为 `integration_replay_exhausted`，不能称融合网格饱和，也不能把多提取器融合冒充单提取器。
- **与实验 101 对照**：主链由 2/2748 增至 3/2748，固定融合由 3/2748 增至 4/2748；实验 100 的 139/2748 使用不同目标、数据可见性和 Hungarian，不能直接比较。入口 `test/68_repeat_split/102_kaggle_direct_cover/`，轻量结果见 `RESULTS.json`、`AUDIT.json`、`INTEGRATION.json`；正式模型与日志在 `data/derived/kaggle_direct_cover_v1/`（gitignored）。未修改生产提交，未产生新 Kaggle 成绩。

## 6.26 16 块全量拟合的直接编码开放覆盖（实验 103，2026-12-03）

用户指出目标 session 的 R1–R4 可以参与拟合，刻意避开没有意义；因此另开实验 103，不修改冻结的实验 102 或其结果。

- **数据边界**：blocks 0–15（m1s1–s4 全部四次 repeat）均参与预处理、提取器和码本拟合；blocks 0–3 同时作为 m1s1 R1–R4 的四次推理输入。候选选择与剥离仍使用 target ID，且拟合/推理输入重叠，所以这是**样本内 target-guided diagnostic**，不是 held-out、泛化、盲测或可部署成绩。
- **保持不变的规则**：完整 26 候选逐轮重训与选优、每 repeat 独立直接 argmax、4/4 同码、共识码互异、同码置信度裁决、逐轮剥离、前三名保存与固定 row-z 等权融合均与实验 102 相同；禁止 Hungarian 和逐 repeat 码列置换。
- **实现修正**：`SUPPORT_BLOCKS=0–15`；EB-PCA 与统计 Ridge 改为四个 session 的类均值；Kaggle 联合 normalizer、分类训练和 encoding Ridge 均使用全部 16 块。22 项核心回归通过，全部 26 候选在合成 8 类和 1 类上均通过 all16-fit/interface/direct-code 预检，无跳过或失败候选。
- **正式主链**：run `20261203T091607+0800-aebaa6f8`，`prototype_sqrt10_cosine` 连续两轮获胜，第一轮 2742/2748，第二轮覆盖剩余 6 字；总计 **2748/2748，2 轮，剩余 0**，c0–c99 为 **100/100**。首轮其余前三名为 `prototype_rate25_cosine`（2658）与 `prototype_binary25_cosine`（2576）。
- **固定融合**：首轮 `prototype_sqrt10_cosine + prototype_rate25_cosine + prototype_binary25_cosine` 三路 row-z 等权融合覆盖 **2748/2748**，比主链首轮多 6 字，融合链 1 轮结束。融合不是单提取器成绩。
- **独立审计**：`AUDIT.json` 为 `passed=true`，2 轮、52 个候选结果、6 份完整分数/模型状态均重放一致，冻结哈希、26 候选完整性、选优、4/4 同码、码互异、剥离和最终状态全部通过。
- **如何解读**：102 的 3/2748 使用目标 session 隔离，103 的 2748/2748 使用评估输入参与拟合；两者只差数据可见性就产生巨大差值，说明该直接覆盖指标对样本内信息极敏感。103 不能作为识别率、泛化或提交收益证据。
- 入口 `test/68_repeat_split/103_full_data_direct_cover/`，轻量结果见 `RESULTS.json`、`AUDIT.json`、`INTEGRATION.json`；独立工作目录为 `data/derived/full_data_direct_cover_v1/`（gitignored），只读复用实验 101 的 5ms 计数缓存。

## 6.27 m2 同字同码：会话内标准化与判别式固定码本（实验 108，2026-12-03）

用户口径：目标是同字同码、异字异码；m1 已做到，m2 还差一点。实验 108 在**与 104/105 相同的样本内协议**（blocks 0–15 全部参与拟合与评估、target-guided）下补齐 m2，不修改冻结的 104–107。

- **m2 基线**：106 的 all16 同码 2280/2748，四会话 2714/2681/2708/2407，冲突 0；失败全是同字跨 repeat 码不一致，s4 最重。
- **改动 1（无标签）**：逐特征 mean/scale 改为在每个 session 的 4 块内估计（`session_z`），码本仍全局。m2 proto 2280→2387（c100 87→89）；m1 proto 2747。
- **改动 2（闭式码本）**：收缩 LDA 码本 `W=(Sw+λ·tr(Sw)/d·I)^-1 M^T`、`score=F·W-½diag(MW)`；m2 `session_z/lda_lam0.05` 达到 **2747/2748**、c100 100，唯一失败是 glyph 399 在 session4 repeat2 被分到 glyph 1033；m1 同配置 2748。
- **改动 3（判别式码本）**：2748 类单层线性 softmax（`score=F·W+b`，Adam lr 3e-3、batch 1024、seed 0），样本内训练到训练集 100%（m2 6 epochs、m1 3 epochs）；m2 **2748/2748**、c100 100，四会话均 2748；m1 同样 2748。
- **m1 回归**：`global_z/proto` 2748、`session_z/lda` 2748、`session_z/logistic` 2748，c100 均 100；基线 codes 与 104/106 存档逐值一致（m2 2280、m1 2748）。
- **审计**：`audit.py` 只读重放 41 项通过（协议哈希、基线逐值、会话统计隔离、模型形状/有限性、码与指标、无匈牙利）；`test_core.py` 4 项通过。
- **边界**：blocks 0–15 同时参与拟合与评估，是样本内诊断；logistic 的 2748 来自训练集 100%，与 104 的 100/100 同属码本自含，不是表征、泛化或盲测证据，107 的天花板结论不变。未修改生产提交，未产生 Kaggle 成绩。入口 `test/68_repeat_split/108_m2_session_aligned_codebook/`。

## 6.28 时间窗重扫与晚窗同码检查（实验 109，2026-12-03）

实验 107 的「100–250 ms 更好」来自未落盘脚本，且当时 `diagnose.py` 的标准化把留出块也算进 mean/scale。109 用「mean/scale 与原型只看 3 个拟合块」的诚实留一块协议重扫 8 个窗口（窗内按 unit 求和的 sqrt 计数，固定 5 ms 基础计数）。

- **结果**：m1 整窗 0.639% → **50–250 ms 0.846%**、75–250 0.837%、100–250 0.794%；m2 整窗 0.328% → **50–250 0.407%**、75–250 0.409%、100–250 0.334%。50–250 与 75–250 在两鼠 8 个 session 上全部非负，通过预注册门槛；100–250 只对 m1 有效（m2 s4 反向），不通过。
- **晚窗不能刷同码**：50–250 ms 三分支 + 会话标准化 + 收缩 LDA 的样本内同码为 m2 2741 / m1 2747，低于整窗的 2747 / 2748。诚实 top-1 变好与样本内同码不是同一件事。
- **结论**：50–250 是一个可复现但很小的诚实增益（相对 +32% / +24%），绝对量级仍 0.4–0.85%，不能支撑 2748 类同码；107 的天花板结论不变。入口 `test/68_repeat_split/109_time_window/`。

## 6.29 Task3 normalizer 配对与 108 判别码本实验提交（2026-12-03）

- **实验 110A（未采纳）**：复用 Task3 三种子模型，只把每块推理 normalizer 换成公开验证 trial 的无标签统计。原模型在 OCF batch=128 下 tune/heldout 均以 1e-9 容差精确重放；batch=16 的最初差异也与历史 `heldout_batch16.json` 逐值一致，不是预测变化。candidate−baseline 的 tune OCF 为 m1 **+0.02950** / m2 **+0.03287**，heldout 为 m1 **+0.16088** / m2 **−0.09413**，因 m2 heldout 退化而 `screen_pass=false`，不接生产。源 22 个模型文件哈希不变，独立从配对 NPZ 重算 OCF 通过。入口 `test/68_repeat_split/110_108_production_transfer/`。110B 的生产 MLP 多折迁移未执行，不作结论。
- **用户指定 Kaggle 实测包**：`test/90_submission/codebook108_v6.py` 使用实验 108 达到样本内 100/100 的 **session_z logistic 判别码本**，不是最近质心包。Task1 逐字节复用 v5；Task2 在官方 `group_ptr` 的 4 repeats 原始 5ms 计数上求均值、当前无标签测试块估计分支统计；Task3 单 trial 使用对应公开训练 session 统计。两臂仅用 logistic 分数和每块 Hungarian 唯一分配，不混用 MLP/encoding，不读取隐藏 GT 或做人工 ID 对齐。
- **最终产物**：`test/90_submission/artifacts/codebook108_logistic_v6/kaggle_submission.zip`，SHA256 `9a069d961e16513a06325628d56862a77a30faa6fc100478e4503834e1b605a7`，6,979,546 bytes。官方 verify 通过 30,200 个二进制 PNG；10 块均为 2748 类唯一分配；独立逐图审计确认 Task1 2720 张与 v5 完全一致、Task2/3 27480 张均等于 assigned 类别字图。轻量 `verification.json` 入库，ZIP/NPZ/PNG 保持忽略。
- **Kaggle 实测（2026-12-03 用户回报）**：Public OCF **17.63581**，比最佳 22.03655 低 **4.40074**，比 v5 21.80563 低 **4.16982**。all16=2748/2748、c100=100/100 的样本内码本结果没有迁移到隐藏测试；该路线正式否定，不再以样本内同码率指导提交。

## 6.30 30 分目标审计与结构实验（2026-12-04）

- **目标算术**：三任务等权，从 22.03655 到 30 需要三任务分数合计 **+23.89035**。固定公开协议下，即使只把 Task3 从三种子 heldout 17.459414 提高到 oracle@32 40.493480、其他任务不变，外推也只有 **29.714575**；因此 30 分必须包含 Task1 或 Task2 的大幅增益，不能再把 Task3 的零碎提升当作主路线。
- **Task1 专项结论**：实验 56–61、85 的原始结果复核后，字体/字库、检索、时间 bin、多任务、repeat 外推和多种子均无通过双鼠门槛的可用增益；连续 DCT32 重建 R² 约 **0.4712**，而 Task1 单独补足 30 分需从本地 18.437062 增至约 42.327412，按实验 58 的经验关系对应 R² 约 1.02，定量上不成立。Task1 不再作为冲 30 的主增分路线，保持 v5。
- **合法边界**：`ref/siclink_research_and_solution.md` 明确规定 Task3 禁止借助同刺激的其他测试 trial。跨 session 聚合同字测试 trial 即使不用标签和 sample_id，也不作为合法候选；相关研究臂在运行前取消。
- **实验 111（已完成，未通过）**：Task2“四次分别推断再融合 logits”相对 counts 先平均，tune mice1 OCF **+2.576743**、mice2 **−1.424043**，macro **+0.576350**；mice2 raw top1 同时下降 0.015625，违反双鼠冻结门，candidate heldout 未评，不支持四折或生产。公开 train 的四 repeat 是独立行，revision 2 在 candidate 指标前改用 target 仅恢复公开评估的 repeat 组；隐藏测试仍应使用官方 group_ptr。6 个合成测试通过，baseline tune 25.007632684652084 零误差重放。
- **实验 112（精确诊断完成，未达全量门）**：官方 OCF 实测有方向性，不能用对称复制；逐对又含 60 次形变，全 2748×2748 矩阵计算成本很高。revision 3 在任何 screen/candidate 指标前插入固定 top32 候选、top8 后验、T=1 的精确有向 OCF 诊断，实际计算全部 131,072 字对。reranker 后、Hungarian 前逐行决策的 tune OCF 增量：mice1 **+0.937162**、mice2 **+0.030447**、macro **+0.483804**，低于全矩阵续算门 +1.0。按冻结规则不恢复全矩阵、不评 heldout、不接生产；这不是“全量候选已证明阴性”，而是精确诊断未提供足够大增益依据。16 个合成测试通过，生产 Hungarian baseline 仍零误差重放。
- **本轮 30 分结论**：111 与 112 均未达到推进标准，Task1 又被定量排除，Task3 即使达到不可部署的 oracle@32 也不足以单独到 30；因此本轮没有得到合法、可验证的 30+ 方案，不训练多折、不制作新提交包。最佳真实成绩和提交包仍严格保持 **22.03655** 的 Task3 三种子版本。后续若继续，必须引入新的可用神经信息或显著不同的跨日表征，而不是组合本轮小增益或继续后处理扫参。

- **外部第二意见（2026-12-04，DeepSeek）**：初次建议检查 Task2 repeat 秩1/协方差结构；主线反馈生产已做 counts 均值、实验 52 低秩相关噪声生成评分 Task2 Δ−1.674 且双鼠全折负、跨日 CCA/Procrustes 已否定后，外部模型认为“收缩白化 + 判别 MLP”只是同源协方差换评分头，无法合理支撑单项≥3，最终明确结论为“没有足够依据继续”。未据其初稿启动重复实验，也未保存任何 API 凭证。

## 6.31 公众号线索与增益不变 Poisson（2026-12-05）

- **线索**：SiClink 官方公众号（https://mp.weixin.qq.com/s/oKZk1IMIIRn3KMHir9vIJA）转述 Simon Makumi 公开方案从约 35.7 提到约 39.4，改动为增益不变似然、多尺度字形特征、可靠性权重、渲染参数，流程是“候选字符识别 + 全局一一匹配”。这是转述，**不是本仓库复现的分数**；公众号未附代码链接，Kaggle 网页反爬、GitHub 全局搜索和公开 API 均未定位到原始 notebook。
- **实验 113（已完成，未通过）**：**Task1**：v5 重建图逐块从独立 top1 改为在 6763 字库上全局 Hungarian 一一分配（每块 275 行），虽消除 905 个重复预测，但 heldout macro OCF 仅 **+0.045426**，mice1 **+0.295392** / mice2 **−0.204541**，`advance_gate_passed=false`。注意：这是 275 行对 6763 候选的弱一一约束，**不能外推为 Task2/3 满块 2748×2748 分配无效**；后者的全局分配已在生产 `predict_task` 内执行（`assignment_scope=production full validation block before picture subsetting`）。入口 `test/01_task1_reconstruction/113_unique_glyph_assignment/`。
- **实验 114（已完成，未通过）**：在实验 51 完全相同的经验后验、DCT16 先验、无标签边际校准、折分、开发字子集、OCF 与 Hungarian 上，只把普通 Poisson `x·log r − R·Σr` 换成 profile-gain Poisson `x·log r − (Σx)·log(Σr)`；基线逐块零误差重放（10/10 mouse-fold）。Task2 macro **−0.240582**（m1 −0.367425 / m2 −0.113740，2/3 折负），Task3 macro **+0.159542**（m1 +0.161675 / m2 +0.157408，2/2 折正）。两任务均未达 +3 门限，`advance=false`；入口 `test/04_representation_structure/114_gain_invariant_poisson/`。
- **解释**：profile-gain Poisson 在 Task3 是方向一致的小正增益，但量级只有 0.16，不能解释 35.7→39.4；Task2 反而退化。若公众号数字可靠，主要来源更可能在字形多尺度匹配、可靠性权重、候选生成或与现有 MLP 不同的基础模型，而不在这一个似然公式。不得把小增益与 113 拼成虚拟路线。
- **数学备注**：高斯 profile-gain 只等价于平方 cosine，故本实验选择计数分布下的 Poisson 形式；这与实验 51 的普通 Poisson 是两个不同似然。

## 7. 建议的下一项可证伪工作

**当前工作重点（2026-12-03）**：实验 103 在目标 session 也参与拟合的样本内协议下，固定 c100 target 达到 **100/100**；这是用户指定数据边界下的直接覆盖诊断，不与此前 canonical 23/100、最佳观测 25/100 混作同一口径，也不构成 held-out 或泛化证据。实验 88 的文献驱动 spike 特征批（校准、收缩 LDA 读出、latency/rank、加权原型、Poisson/NB、跨鼠对齐）全部阴性，见 6.11；E7 的 oracle 并集诊断显示瓶颈是单 trial 信息量而非读出数量。Task3 三种子生产包仍是最佳已提交版本（Public OCF 22.03655，v5 21.80563，+0.23092）；`codebook108_logistic_v6` 已实测仅 17.63581，见 6.29，不再作为候选。

**已完成的系统性排除（2026-11-26）**：实验 48-60 与历史 21/26/35/39/40-45 覆盖了高容量、正则、分位传输、DCT 全字库头、分层 Poisson、低秩相关噪声、多分辨率集成、转导、结构推理、时间分辨率、多任务、方向损失、CNN/attention、对比学习。三任务的最终瓶颈一致指向**神经信号单次呈现的信息量**：Task3 单 trial top1 1.76%，Task1 连续重建 R²≈0.47。综合 40 分在当前数据与合法方法下不可达。

**2026-12-05 更新**：公众号线索拆出的两个可隔离改动已分别证伪——全局 Hungarian 仅 +0.045426（113），profile-gain Poisson Task2 −0.240582 / Task3 +0.159542（114，见 6.31）。若继续该线索，下一项应指向“多尺度字形匹配 + 可靠性权重 + 渲染参数”的组合，而不是再改似然；但实验 50/51/56/58/70–74 已覆盖大量字形与候选评分变体，启动前必须先证明新组合与这些阴性路线有实质差异。

**唯一仍有真实收益的行动**：把已通过双鼠多折稳定性检验的部分增益接入生产，用真实 Kaggle 提交验证：
1. Task2：实验 55（50ms + Sinkhorn 转导，相对 48 production +1.975，双鼠 +1.66/+2.29，3/3 折正）。
2. Task3：实验 53（三视图融合，+0.744，双鼠 +0.87/+0.61，2/2 折正）。
3. Task1：保持 v5（或仅加固定 gain=1.2 的系数校准，二值 OCF +2.4，但检索后增益未验证）。
接入前必须在固定公开 heldout（session4 / seed42）与 v5 完整配方做 paired 对比，再全量重训、打包、提交；失败可回退 v5 包（SHA256 见第 2 节）。

**修正（实验 63）**：上述 2 的三视图融合已按该要求做过固定协议 paired 对比，Task2/3 均低于完整 v5（−2.86 / −0.79），所以“直接接入生产”不再成立。1 尚未做过同样的 paired 对比；其 +1.975 也是相对实验 48 开发配方，而不是相对含编码分支与 reranker 的 v5。

**修正（实验 67）**：1 已按 `evaluate_final` 口径在完整 v5 上补齐配对：Task2 Sinkhorn tune +0.411 / heldout **−0.291**，Task2 三视图 heldout −1.02，Task3 Sinkhorn heldout −0.040，Task3 三视图 heldout **+0.039**。按 tune 选优的三任务均分 19.5898，低于 v5 的 19.6737；只保留 Task3 三视图为 19.6868（+0.013，噪声）。**当前没有可合并的逐任务增益**，第 7 节的 1、2 两条不再构成待办。详见 `test/07_protocol_and_scoring/67_taskwise_best/`。

**2026-11-28 状态**：特征层已系统性关闭（实验 76/77/81/82），候选生成、排序验证器、Task3 重排器与 Task1 多种子均未达门槛（73/74/84/85），唯一通过预注册的是 Task3 三种子（75/80）。40 分的算术仍成立：Task3 需 top1≈30%（约 290 次重复），Task1 需重建 R²≈0.9（约 350 次重复），均超出赛题数据。集成层也没有可采纳的新候选；任何新想法必须先对照 0.30 的 OCF 噪声带，并在 MLP 而非弱探针上判定。**唯一尚未系统做过的方向是 mice2 单鼠的信息量诊断（见 6.5），但它更可能解释差异而非带来 +0.3 以上的增益。** Task3 三种子已采纳并在 2026-12-01 获得 Kaggle Public OCF 22.03655（v5 21.80563）。

## 8. Git 与当前运行状态

- 最新（2026-12-03）：`920a117` 实验 108 把 m2 的样本内同码从 2280/2748 提到 **2748/2748**（c0–c99 100/100；会话内标准化 + 收缩 LDA 为 2747，判别式线性码本为 2748；m1 保持 2748；审计 41 项、单测 4 项通过）；实验 109 用诚实留一块重扫时间窗，50–250 ms 相对整窗 +32%/+24%，但绝对量级仍 0.4–0.85%，且晚窗样本内同码更低。详见 6.27/6.28；未修改生产提交，未产生 Kaggle 成绩。

- 最新（2026-12-03）：`acd4dc3` 冻结实验 103，blocks 0–15 全部拟合、0–3 同时四次推理；22 项核心回归与全候选合成预检通过。正式样本内诊断主链 **2748/2748**（2 轮）、固定融合 **2748/2748**（1 轮），c0–c99 均为 **100/100**；独立审计 52 个候选结果通过。已入库轻量 `RESULTS.json`、`AUDIT.json`、`INTEGRATION.json`；详见 6.26，不能解释为 held-out、泛化或盲测成绩。

- 最新（2026-12-03）：`49a1774` 冻结并实现实验 102 的 26 候选网格，加入 Kaggle Task3 三种子三路融合；19 项测试及全候选合成预检通过。正式搜索、独立审计与固定融合均已完成：主链 **3/2748**、剩余 2745、第 4 轮完整网格 0 新增后计算饱和；融合重放 **4/2748**、剩余 2744、状态 `integration_replay_exhausted`。本次收尾入库轻量 `RESULTS.json`、`AUDIT.json`、`INTEGRATION.json` 与本交接；详见 6.25，不能解释为理论上限、盲测成绩或全覆盖。
- 最新（2026-12-02）：`a30af8e` 冻结实验 101 协议，`463db82` 实现完整 25 候选网格，`309716a` 强化崩溃恢复测试；新增整合资格回归后共 13 项测试通过。正式搜索、独立审计与固定融合均已完成：主链覆盖 **2/2748**、剩余 2746，融合重放覆盖 **3/2748**、剩余 2745；详见 6.24，不能解释为理论上限或全覆盖。
- 最新（2026-12-01）：`c30fda5` 记录 c100 实验/汇报范式与阶段线；`5a3728c` 新增冻结 c100 panel_v2 与快速 harness/基线；`a0464e1` 记录 Task3 三种子候选包的 Kaggle Public OCF **22.03655** 与榜首 58；`4d00934` HANDOFF 候选包状态；`9661895` 修正生产打包命令并记录模型 manifest；`f90a4e9` 生成 Task3 三种子候选生产包；`8174ad9` 清理空日志；`23814b0` 完整三任务协议验证 Task3 三种子优于 v5；`c424ebc` 记录全量 2748 阴性。本地 `main` 领先 `origin/main`（具体提交数见 `git status`；按用户要求未推送）。候选包 ZIP SHA256 `829df7157c7ac2803e952c981e2722c87a494f0b778c7b640a14683f497c4126`，content SHA256 `9833d9fc3fa6ec19f66b5c450d4cfe9a5c5ef591364e9ebb3a46fc75268ea5be`，已提交并确认 22.03655。
- 近期（2026-11-29）：`ab00586` 实验 86 clean transfer-head 记录、**`17cbbc7` 6 配置集成 + 堆叠**、`5cda176` 一对一分配先验、`330d7e7` 滤波/频域、`48ad852` 限定 100 候选、`033aae5` 分段变换、`a312450` 互不重复口径、`b909ce7` 3/4 与置换对照、`eda0a37` 交叉拟合上限、`f86eb67` 稳定性特征族、`7bef354` 分档对照、`aa224e0` 时序特征、`f294934` 噪声白化计数。
- 更早（2026-11-28）：`fc4b13e` HANDOFF 记录 85 号结果；`8d62d85` 实验 85 Task1 多种子未通过；`f89135d` Task1 多种子预注册；`736a41e` HANDOFF 补记 84；`38fbeef` 实验 84 四折交叉拟合；`8b6bd68` HANDOFF 更新 69–83 + 84 预注册；`94d8434` Task3 重排器未采纳；`4311f3b` 重排器预注册；`78e846d` 实验 82 否定 PCA 截断；`7a0b218` 实验 81 维度；`b6b6933` 实验 80 噪声中性复评；`99dee7c` 实验 79 分配噪声带；`1e3891e` 实验 78 确定性与缩放敏感性；`64a7f0d` 实验 77 否定 trial_z；`9f85322` 实验 76 特征有效性；`7704d05` 实验 75 采纳三种子；`18204b8` 实验 74 否定验证器；`2751065` 实验 73 候选召回；`c5d8190` 本地 DINO 权重 + ignore；`1549018` 实验 71 DINO 特征；`3e3fa12` 实验 70 字形特征探针；`4f9953e` 实验 69 跨时段。
- 更早：`7fc8587`（test 分组整理）、`f49f61c`、`41431b3`、`202eb41`（实验 66）、`107efb3`（实验 67）；实验 63 `1918cee`、62 `b77b11a`、61 `7f61925`、60 `2f5676a`、59 `ecae7fb`、58 `a85b915`、57 `4be8f17`、56 `a57df61`、55 `bb65d8d`/`dbd6c11`、54 `7a1e4bf`、53 `f1baae7`/`a591bcc`。
- 运行环境新增：timm 1.0.31、torchvision 0.20.1+cu121（torch 仍 2.5.1+cu121）；DINO 权重本地副本在 `models/`（约 657 MB，已被 `.gitignore` 排除）。
- 本交接文档创建前工作树干净，实验 44、45 的后台 agent 均已结束。没有待处理的模型训练或自动 Kaggle 提交。
- 新对话开始后先运行 `git status --short`、`git log -3 --oneline`，并检查是否有新增后台任务；以磁盘实际状态为准。
- 大模型 checkpoint、预测 NPZ、缓存通常被 `.gitignore` 排除；轻量 preregistration、selection、results、manifest、training_summary 等按白名单入库。不要为提交而打包大型缓存。
