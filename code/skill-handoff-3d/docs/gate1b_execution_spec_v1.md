# Gate 1B 执行规格（工程实现口径）v1

状态：**已冻结，仅用于 CPU 规格固化与纯 CPU 预检**。Gate 1B 实验仍暂停，`gate1b_started=false`。本文件不改写父协议 `docs/gate1_4_protocol_v1.md`，也不改写 Gate 1 执行规格 `docs/gate1_execution_spec_v1.md`。

机器可读冻结配置：`configs/gate1b_frozen_spec.json`。

## 0. 阶段边界

本阶段只允许：

- 规格固化
- 纯 CPU 实现
- `--cpu-precheck`
- GPU 路径代码准备（不得实际启动 GPU）

禁止：

- 启动 Gate 1B 4 链 GPU 小批
- 触碰 GPU / 模拟器 GPU 任务 / 刷新 `hold_gpu3` / 调用 `run_on_gpu3.sh`
- 改写冻结探测器、`model_ens3.pt`、v1/v2/v3 离线报告、287 条原始链

真实 GPU 工程小批输出目录：`outputs/gate1b_4chain_gpu/`（不得覆盖 `outputs/gate1b_4chain_cpu_prep/`）。

候选分支展开必须从链初始 `reset_state` 起完整重放子任务 `0..subtask_index-1`，再重放候选前缀；候选观测的静态/夹爪 RGB SHA256 必须与封存链**硬对齐**。FLOWER 在每个子任务起点 `model.reset()`，并用 `seed_chunk(0, chain_id, subtask, chunk)` 重建动作块；CPU 预检要求重建自洽，与封存 GPU 命令的逐位匹配在授权 GPU 批次上硬断言。

## 1. 候选规则 A（冻结）

```json
{
  "tau_low": 0.35,
  "tau_high": 0.98,
  "W": 2,
  "eps_tcp_m": 0.020,
  "eps_vis_l1_sum": 0.040,
  "min_t_stall": 30,
  "cooldown_boundaries": 6,
  "max_candidates_per_subtask": 2
}
```

触发只能使用在线公开特征：

- `detector_score`
- `t_phys`
- TCP 位移
- 静态网格变化
- 夹爪网格变化
- 当前在线 handoff 边界

Oracle / `oracle_steps` / `oracle_last` / `oracle_*` 只能用于离线标签、覆盖统计和审计，不得参与候选生成、排序、选择或分支动作决策。

不确定区间：`tau_low <= score < tau_high`。

停滞：`t_phys >= min_t_stall` 且连续 `W` 个边界均满足 TCP / 视觉阈值。

普通候选受冷却期约束。基线 handoff 边界若分数落在不确定区间，则作为 forced handoff 发射并重置冷却；forced handoff **不能**突破因果总上限。

## 2. 因果上限 `hard_cap_2_causal`

- 按在线时间顺序扫描候选。
- 最多保留两个候选。
- 达到两个后，后续候选永久丢弃。
- 不得扫描完整子任务后回溯保留末尾 forced handoff。
- 不允许 forced handoff 突破总上限。
- 每个子任务最终候选数满足 `0 <= count <= 2`。

日志必须记录：

- `candidate_emitted`
- `candidate_kept`
- `dropped_by_causal_cap`
- `drop_reason`

离线复核基准（规则 A，`include_after_first_failure`，见 v3）：

- Union 事件 874
- forced handoff 382
- Natural / Directed / Overlap / Union 满足容斥：`N + D - O = U`
- 规则 B 仅作离线对照，不得覆盖 A 的冻结配置

## 3. 离线七臂缓存 vs 在线闭环预算

两层必须分开实现。

### 3.1 离线机制缓存

对 `hard_cap_2_causal` 保留的每个候选快照分别生成完整七臂缓存：

1. `direct_continue`
2. `direct_handoff`
3. `direct_repair`
4. `shared_peek_prefix`
5. `peek_continue`
6. `peek_handoff`
7. `peek_repair`

约束：

- 每个候选独立展开一次七臂。
- 同一子任务第二个候选也是独立快照。
- 不展开候选之间的嵌套树。
- 离线七臂缓存不消耗在线 Peek / Repair 预算。
- 每个分支拥有独立的环境状态、FLOWER 状态、动作块缓存、检测器历史和预算计数。
- 禁止多个线程共享同一个 detector 实例或共享 `self.rows`。

诊断臂 `peek_and_stay` 只用于复位敏感性诊断，不计入主七臂，不改变主验收门槛，不得与 `peek_return` 结果混合汇总。

### 3.2 在线闭环预算

每个子任务：

- `max_peek_per_subtask = 1`
- `max_repair_per_subtask = 1`
- Peek 后禁止再次 Peek
- 同一在线分支内，候选到达时只允许使用剩余预算对应的动作集合
- 不同反事实分支之间不得共享预算消耗

4 链工程小批必须记录每个候选进入分支时的 `peek_used_before` 与 `repair_used_before`（本阶段仅做字段与 CPU 契约，不启动 GPU 小批）。

## 4. 首败后候选

缓存阶段采用 `include_after_first_failure`。

- 不得使用 Oracle 判断是否采集
- 所有候选按在线规则进入缓存

离线结果必须包含：

- `baseline_prefix_valid_before_subtask`
- `first_failure_subtask`
- `candidate_after_first_failure`
- `post_failure_candidate_count`

报告主口径：全量纳入。另提供排除首败后候选的敏感性统计。

## 5. 共享 Peek 前缀

固定 10 个物理步：

- 5 步到达 apex
- 5 步返回
- 全程锁定夹爪
- 不调用 `detector.step()`
- 第 5 步采集 `I_peek`
- 第 10 步采集 `I_return`
- `I_peek` 只进入 Informed 隔离通道
- Blind 分支必须屏蔽 `I_peek` 及其全部衍生量
- Blind 与 Informed 共享同一物理探视轨迹和 `I_return`
- 记录接触、物体漂移、复位误差、探视步数和观测哈希

探视后续臂从共享前缀结束后的完全相同物理状态继续，禁止嵌套 Peek。

## 6. Repair

使用分支本地状态：

- 从候选快照复制 detector 历史（不共享全局 detector，不重置为空）
- 重置当前动作块缓存
- 保持当前语言指令
- 4 个物理步安全微回退，夹爪锁定，**不**调用 detector
- 最多 30 个物理步恢复预算，按 10 步块推进；**每个完整 10 步恢复块在边界调用一次 detector**
- 受当前子任务 360 步上限约束
- 若 detector 接口要求时间戳连续：使用独立 `t_det`，保留真实 `t_phys`；禁止伪造物理时间戳

## 7. 双时钟

- `t_phys`：真实环境物理步数
- `t_det`：已送入 detector 的检测边界时钟

约束：

- 普通 10 步动作块：`t_phys += 10`，边界调用 detector，`t_det += 10`
- Peek 10 步：只增加 `t_phys`，不调用 detector，`t_det` 不变
- Repair：分别记录 4 步回退与最多 30 步恢复
- 当 `0 < 360 - t_phys < 10`：执行剩余物理步至 `t_phys == 360`，不调用 detector，`t_det` 不变，记录 `tail_physical_steps` 与 `truncated_by_360=true`，不得伪装成完整 10 步 detector 边界
- `t_phys == 360` 时直接返回完成状态，不执行额外动作
- 尾步覆盖点：`t_cand ∈ {340, 350, 360}`，覆盖七臂与诊断臂
- 每条 detector 记录同时保存 `t_phys`、`t_det`、`detector_row_index`
- 不得用 `t_det` 冒充真实物理时间
- 不得从未来分支读取 detector 行
- 每条分支必须通过时钟单调性与 360 步上限检查

现有 `OnlineSpatialTemporalDetector.step` 要求公开特征字段 `t` 从 10 起按 +10 连续推进。Gate 1B 将该字段映射为 `t_det`，并另行记录 `t_phys`。若实现无法满足该语义，CPU 预检必须报告接口冲突并停止，不得静默改写模型输入含义。

## 8. 停止条件

主口径：`local_two_stage`

- `direct_continue` / `direct_repair`：跑完当前子任务；若以交接结束且不是最后一个子任务，再运行紧邻下一个子任务
- `direct_handoff` / `peek_handoff`：直接切换到下一个子任务并运行该子任务
- 最后一个子任务交接后不再运行后续任务；两种 handoff 均不得虚构下一子任务
- 终止记录必须包含 `ran_next_subtask` 与完整 `termination_reason`
- 每个子任务遵守 360 步上限
- 记录终止原因、是否触发下一子任务、是否被 360 步截断、实际物理步数

`full_chain_to_end` 仅保留为 CPU 预检可构造的第二种模式，用于接口验证与成本测量设计，不作为 4 链主验收口径。

## 9. CPU 预检交付

`--cpu-precheck` 必须覆盖候选确定性、Oracle 零影响、因果上限、七臂结构、Blind 零泄漏、双时钟、线程隔离、哈希与冻结物完整性等检查，并写出独立报告，至少包含：

- `gate1_started=false`
- `gate1a_started=false`
- `gate1b_started=false`
- `gpu_touched=false`
- `simulator_gpu_touched=false`
- `cpu_only=true`
- `git_revision` / `git_dirty`
- 冻结配置哈希、模型哈希、输入链清单哈希
- 测试数量与通过数量
- 双时钟 / 线程隔离 / Blind 零泄漏核验结果
