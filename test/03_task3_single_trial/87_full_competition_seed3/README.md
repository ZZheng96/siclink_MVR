# 实验 87：完整三任务协议验证 Task3 三种子

## 结论

在固定 public split 上，完整三任务等权方案 **优于 v5**：

| 方案 | tune 三任务均分 | heldout 三任务均分 |
|---|---:|---:|
| v5 | 19.791763 | 19.673678 |
| v5 + Task3 seeds [42,202,777] | 19.966468 | 19.906872 |
| Δ | +0.174704 | +0.233194 |

Task3 单项：

- tune：`17.555726` → `18.079839`（+0.524113）
- heldout：`16.759832` → `17.459414`（+0.699582）

## 协议

- 使用 `test/evaluate_final.py` 的固定 public split 和官方 OCF PNG parity。
- Task3 从空缓存端到端训练：2 mice × 3 seeds，v5 其余配置不变。
- Task1/Task2 保持 v5 冻结锚点。
- Task3 tune 与 heldout 均与 exp75 记录精确一致（batch=16）。
- exp75 预注册门槛通过：两鼠 heldout 均上升，7/8 mouse-session blocks 非负，tune 未超差。

## 边界

- heldout 已被历史实验复用，**不是 pristine confirmation**。
- 这是公开 train 的固定 public split OCF，不是 Kaggle/Private 分数。
- `src/final_config.json` 和生产提交包尚未改为三种子；本次只做验证。
## Kaggle 确认（2026-12-01）

候选包提交后 Public OCF = **22.03655**。

- v5 = 21.80563，实际提升 **+0.23092**；
- 固定 public split 预测 +0.23319，实际/预测差 **−0.00227**，基本完整迁移；
- 用户报告的排行榜最高分为 **58**，当前距榜首 **35.96345**。

这确认了 Task3 三种子平均是真实可迁移增益，但距榜单顶部仍很远。
