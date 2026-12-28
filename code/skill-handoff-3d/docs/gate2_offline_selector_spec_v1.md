# Gate 2 离线受信息限制选择器冻结规格 v1

**状态：`frozen_for_train287_offline_analysis`**

- 本文件固定 Train 287 离线选择器的研究问题、支持集、基线、折分和统计口径。
- 本轮仅授权独立的纯 CPU Zero-Fit Stage 1 真实接口审计。该阶段不得拟合、调参、生成 OOF 性能结果或启动 Gate 2。
- 本文件不授权正式 OOF、Gate-Dev、Locked-Test、GPU、模拟器、在线闭环或新采集。后续阶段须在 Stage 1 复核后单独放行。
- 数据基础：M1 归档 `outputs/gate1b_m1_analysis/`（代码 `0456749`、归档 `5bd618f`）及勘误 `docs/gate1b_m1_analysis_errata_v1.md`。
- 上位协议：`docs/gate1_4_protocol_v1.md` 与 `docs/gate1b_execution_spec_v1.md`。本规格服从上位协议，不修改上述文件。
- 原草案中“Blind 和 Informed 的元决策头都不读取 `I_return` 视觉”与冻结执行规格第 5 节冲突，本版将其降为**待授权补充分析**，不再作为主方案。

## A. 研究问题与结论边界

### A.1 预先登记的问题

| 优先级 | 编号 | 问题 | 动作集 | 信息集 |
|---|---|---|---|---|
| 主要问题 | Q1 | 探视前公开历史是否支持学习型 No-Peek 在 Direct 三臂中优于两条预先固定的无泄漏基线？ | `direct_continue` / `direct_handoff` / `direct_repair` | 候选时刻之前的公开历史，加当前任务与预算字段（B.8） |
| 关键次要问题 | Q2 | 在相同 Peek 物理轨迹、相同回位过程及共享 `I_return` 观测下，加入顶点视觉 `I_peek` 是否改善局部选臂结果？ | `peek_continue` / `peek_handoff` / `peek_repair` | Blind 与 Informed 共用 `I_return`；仅 Informed 增加 `I_peek` |
| 后续问题 | Q3 | 计入真实步数后，含 Peek 的策略是否有局部净收益潜力？ | 六臂或“是否 Peek”加臂选择 | 依具体设计而定 |

Q1 是首要确认性问题，Q2 是预先登记的关键次要问题。Q3 与选择性 Peek 门控不纳入本轮。

### A.2 结论边界

- 所有估计都来自 Train 287 开发集上的按链交叉拟合，**不是新的独立测试证据**，不能代替 Gate-Dev 或 Locked-Test。
- 每个缓存候选是独立的单点反事实。结果是局部决策结果，**不能拼接成整链成功率**，也不能代替真实在线闭环。
- Q2 只能回答“在本实现的 Peek 物理过程和本缓存覆盖下，顶点视觉对选臂的增量作用”，不能外推到其他探视动作或部署延迟。

## B. 决策时刻、字段路径与输入白名单

### B.0 决策时刻

- No-Peek 在候选时刻 `t0` 决策。
- Blind 与 Informed 在共享 Peek 前缀结束、物理时间 `t0+10` 决策。
- 只使用已经保存、可按字段名核验的量。不重新提取特征，不读取模型权重做推理。
- `chain.*` 表示 `outputs/gate1a_287/chains/{chain_id}.json`。`atom.*` 表示 `outputs/gate1b_{natural_100|directed_187}/candidates/{key}.json`。
- Peek/Return 观测文件位于对应群体的 `peek_obs/`：`{key}_return.npz` 同时保存 Peek 与 Return 的网格、token 均值和 `robot_obs`。读取器必须按字段名分配，禁止整文件无筛选读入。

### B.1 实际字段路径与语义

| 字段 | 实际路径 | 语义 | 主方案用途 |
|---|---|---|---|
| `tcp_return_error_mm` | `atom.expansion.arms.shared_peek_prefix` 根节点 | 回位位置误差 | 仅审计/诊断，不进入主模型 |
| `tcp_return_orn_error_rad` | 同上根节点 | 回位姿态误差 | 仅审计/诊断 |
| `grasp_retained` | 同上根节点 | 夹爪逻辑标签前后是否一致 | 仅审计/诊断 |
| `I_return_robot_obs` | `shared_peek_prefix.I_return.robot_obs`；NPZ 键名 `I_return_robot_obs` | 回位后的 15 维公开本体 | Blind 与 Informed 共用 |
| `I_peek_robot_obs` | `shared_peek_prefix.I_peek.robot_obs`；NPZ 键名 `I_peek_robot_obs` | 顶点本体 | **不进入**主 Blind/Informed 比较 |
| `I_peek.ee_pos` | `shared_peek_prefix.I_peek.ee_pos` | 顶点末端位置 | **不进入**主比较 |
| `I_return.ee_pos` | `shared_peek_prefix.I_return.ee_pos` | 回位末端位置 | 不作为单独特征；与 `I_return_robot_obs[:3]` 重复 |
| `I_peek_static_grid` / `I_peek_gripper_grid` / `I_peek_valid_token_mean` | 保存的 Peek 观测，位于 `{key}_return.npz` | 由 RGB 计算的网格；token 均值只接收 RGB 与语言指令 | 仅 Informed |
| `I_return_static_grid` / `I_return_gripper_grid` / `I_return_valid_token_mean` | 保存的 Return 观测，位于同一 `{key}_return.npz` | 回位视觉 | Blind 与 Informed 共用 |
| `contact_changed` / `max_block_drift_mm` / `max_block_orn_drift_rad` | `shared_peek_prefix` 根节点 | 接触与物块漂移 | 仅审计/诊断 |

补充语义：

- `I_peek_static_grid` 与 `I_peek_gripper_grid` 由 RGB 图像计算。
- `I_peek_valid_token_mean` 的编码路径只接收 RGB 和语言指令，不接收 `robot_obs` 或 `ee_pos`。`I_return_valid_token_mean` 采用同一编码约束。
- `{key}_stay.npz` 与 Peek-and-Stay 记录不进入主选择器数据。
- NPZ 读取必须 `allow_pickle=False`，并在任何转换前断言 key、原始 float64、形状和有限性。

### B.2 探视前公开历史

主方案固定使用最近 `L=3` 个块：当前块、前一块、前两块。所有历史特征必须满足 `t_phys <= t0`。每个块允许：

- `detector_score`
- `detector_first_trigger`
- `t_phys`
- `t_det`
- `tcp_pos`
- `tcp_orn`
- `delta_tcp_pos_prev_m`
- `delta_tcp_orn_prev_rad`
- `gripper_cmd_last`
- `static_grid_l1_start`
- `static_grid_l1_prev`
- `gripper_grid_l1_start`
- `gripper_grid_l1_prev`

允许增加严格由当前及历史公开块计算的前缀摘要：

- `detector_score` 的 first、max、mean、std
- 相对当前时刻的 argmax 位置
- `detector_score >= 0.5` 的块数
- `detector_score >= 0.88` 的块数
- 当前时刻之前是否已经触发
- TCP 位移的 mean、max、sum
- 视觉网格 L1 的 mean、max

**历史摘要边界定义（写死）：**

1. 标准差使用总体标准差：`ddof=0`。
2. `argmax` 出现并列时，取最早的历史块位置。
3. “当前时刻之前是否已经触发”定义为：存在历史块满足 `t_phys < t0` 且 `detector_score` 达到对应触发条件。严格使用 `< t0`，不包含当前候选块。
4. 以下差分字段只在存在前一块时参与聚合（只使用块索引 `j >= 1` 的非空值）：
   - `delta_tcp_pos_prev_m`
   - `delta_tcp_orn_prev_rad`
   - `static_grid_l1_prev`
   - `gripper_grid_l1_prev`
   若聚合集合为空，禁止用零值伪装，必须沿用 B.5 合法缺失值处理和 `is_present` 规则。
5. 所有前缀摘要只读取当前候选时刻之前的公开块，不读取未来块、不读取未来子任务、不读取 Oracle、分支结果、失败标签或成本标签；`L=3` 历史窗口仍严格满足 `t_phys <= t0`。

**不可使用：**

- 历史 RGB
- 历史视觉网格原始张量
- 历史 token
- 历史 FLOWER 隐状态
- t0 时未保存的完整 `robot_obs`
- 未来块和未来子任务字段
- `command_bits`（首轮不解码）

### B.3 当前任务与预算字段

允许：

- 当前任务的公开名称（按 B.4 编码；首轮不单独编码语言字符串）
- `subtask_index`
- `is_last_subtask`（是否最后一个子任务）
- `t_phys`
- `remaining = 360 - t_phys`
- 已完成先序任务的公开统计摘要：**首轮不使用**

**后续任务名称可见性规则（写死）：** 上位协议没有证明在线部署时后续任务名称可见。因此主方案**不得**使用后续任务名称，只允许 `is_last_subtask`。

No-Peek 使用 B.2 探视前公开历史加 B.3 当前任务与预算字段，在三个 Direct 动作中选择。No-Peek、Blind、Informed 三组共享同一组公开基础字段（见 B.8）。这不改变 Q2 的信息差：Blind 与 Informed 仍共享全部基础字段和 `I_return`，两者只差 `I_peek` 视觉。No-Peek 的动作掩码只使用公开预算。

### B.4 任务编码

固定采用：

- 训练折内拟合当前任务名 one-hot
- `handle_unknown="ignore"`
- 未见任务编码为全零
- 另加不依赖训练折的粗任务族编码

任务族由当前任务名按第一个下划线前的前缀得到，与已归档 M1 分析器 `task_family(name) = name.split("_", 1)[0]` 一致。映射写死如下；运行时不得调整。未出现在下表中的名称编码为全零任务族向量。

| 任务名 | 任务族 |
|---|---|
| `rotate_blue_block_left` / `rotate_blue_block_right` / `rotate_pink_block_left` / `rotate_pink_block_right` / `rotate_red_block_left` / `rotate_red_block_right` | `rotate` |
| `push_blue_block_left` / `push_blue_block_right` / `push_pink_block_left` / `push_pink_block_right` / `push_red_block_left` / `push_red_block_right` / `push_into_drawer` | `push` |
| `lift_blue_block_drawer` / `lift_blue_block_slider` / `lift_blue_block_table` / `lift_pink_block_drawer` / `lift_pink_block_slider` / `lift_pink_block_table` / `lift_red_block_drawer` / `lift_red_block_slider` / `lift_red_block_table` | `lift` |
| `place_in_drawer` / `place_in_slider` | `place` |
| `move_slider_left` / `move_slider_right` | `move` |
| `open_drawer` | `open` |
| `close_drawer` | `close` |
| `turn_on_lightbulb` / `turn_off_lightbulb` / `turn_on_led` / `turn_off_led` | `turn` |
| `stack_block` | `stack` |
| `unstack_block` | `unstack` |

任务族 one-hot 的类别顺序按上表族名的字典序固定：`close`, `lift`, `move`, `open`, `place`, `push`, `rotate`, `stack`, `turn`, `unstack`。

### B.5 缺失值

禁止用零值伪装没有保存的字段。未保存字段不得进入模型。

对规格明确允许进入模型的合法可空字段，例如首块没有上一块差分：

1. 用训练折非空值拟合标准化统计量；
2. 标准化后的缺失值填 `0.0`；
3. 同时加入显式 `is_present` 指示位。

该规则只适用于合法缺失，不适用于审计字段或禁止字段。

### B.6 主比较禁止进入双方模型的字段

双方主模型都不得使用：

- `I_peek_robot_obs`
- `I_peek.ee_pos`
- `tcp_return_error_mm`
- `tcp_return_orn_error_rad`
- `grasp_retained`
- `contact_changed`
- `max_block_drift_mm`
- `max_block_orn_drift_rad`
- 任意 Oracle 字段
- 任意分支结果字段
- 任意事后失败字段

双方都使用 `I_return_robot_obs` 作为共享返回本体字段。

### B.7 离线标签与审计元数据

- 标签和评分：全部 Oracle 字段、各臂分支结果、成本字段、事后失败字段。它们可在训练折作为训练目标，并在动作确定后用于折外评分；禁止进入决策输入。
- 审计元数据：`chain_id`、路径、群体标记、哈希、墙钟等。不进入模型。
- 禁止把整段原子、整段封存链、`detector_rows` 或 `blind`/`informed` 嵌套记录未经白名单映射后整体输入。

### B.8 三组输入白名单汇总（首轮）

| 输入 | No-Peek | Blind | Informed |
|---|:-:|:-:|:-:|
| 当前任务名称（B.4 任务名 one-hot + 固定任务族编码） | ✓ | ✓ | ✓ |
| `subtask_index` | ✓ | ✓ | ✓ |
| `is_last_subtask` | ✓ | ✓ | ✓ |
| `t_phys` | ✓ | ✓ | ✓ |
| `remaining = 360 - t_phys` | ✓ | ✓ | ✓ |
| 候选时刻之前的公开历史块特征（B.2，`L=3`，`t_phys <= t0`）及其前缀摘要 | ✓ | ✓ | ✓ |
| `I_return_static_grid` | — | ✓ | ✓ |
| `I_return_gripper_grid` | — | ✓ | ✓ |
| `I_return_valid_token_mean` | — | ✓ | ✓ |
| `I_return_robot_obs` | — | ✓ | ✓ |
| `I_peek_static_grid` | — | — | ✓ |
| `I_peek_gripper_grid` | — | — | ✓ |
| `I_peek_valid_token_mean` | — | — | ✓ |

- 合法可空字段对应的 `is_present` 指示位（B.5）随所属字段一起进入。共享遮蔽模型另有固定的 `peek_visible` 指示位（D.2）。
- 三组一律禁止：后续任务名称、`I_peek_robot_obs`、`I_peek.ee_pos`、`I_return.ee_pos`（与 `I_return_robot_obs[:3]` 重复，不单独使用）、`tcp_return_error_mm`、`tcp_return_orn_error_rad`、`grasp_retained`、`contact_changed`、`max_block_drift_mm`、`max_block_orn_drift_rad`、全部 Oracle 字段、分支结果、失败标签、成本标签、历史 RGB、历史视觉网格原始张量、历史 token、历史 FLOWER 隐状态、`command_bits`、已完成先序任务摘要（首轮不使用），以及 B.7 中的全部审计元数据。
- 不在本表中的字段一律不得进入模型。

## C. 主信息对照

### C.1 主方案（与冻结协议一致）

| 组 | 信息 | 动作集 |
|---|---|---|
| No-Peek | 公开基础字段：B.2 探视前公开历史 + B.3 当前任务与预算字段 | `direct_continue` / `direct_handoff` / `direct_repair` |
| Blind | 同一组公开基础字段 + 共享 Peek 完成后的 `I_return` 视觉 + `I_return_robot_obs` | `peek_continue` / `peek_handoff` / `peek_repair` |
| Informed | Blind 的全部输入 + 顶点视觉 `I_peek` | 同上 Peek 三臂 |

主比较表述为：

> 在相同的 Peek 物理轨迹、相同的回位过程和共享 `I_return` 观测下，顶点视觉 `I_peek` 是否带来额外的可实现局部选臂收益。

双方主模型都使用 `I_return`。只有 Informed 增加 `I_peek`。下游 FLOWER 仍使用协议规定的回位观测。

### C.2 待授权补充分析

原草案“Blind 和 Informed 的元决策头都不读取 `I_return` 视觉”降为待授权补充分析，记为 S0。S0 不自动加入首轮必跑矩阵，也不能代替 C.1。

另一项联合对照 S2（同时比较 `I_peek` 与 `I_return` 都开放/都屏蔽）首轮不加入。

### C.3 机制设计

- 主机制：一个共享模型。训练采用第 D 节的确定性成对遮蔽复制；推理时 Informed 开放 `I_peek`，Blind 将变换后的 `I_peek` 视觉块置零。
- 补充设计（独立 Blind）：独立训练、预算和容量相近的 Blind 模型，**纳入首轮纯 CPU 离线实现矩阵**，作为协议要求的补充对照。
  - 独立 Blind 不是 C.1 的主比较；C.1 的主比较仍然是共享模型下的 Blind 与 Informed。
  - 独立 Blind 使用与主比较相同的数据支持集、链级折分、训练折预处理、指标和报告规则，不改变主比较的输入白名单。
  - 独立 Blind 不授权 S0/S2 扩展、成本敏感选择器、Selective-Peek、GPU、模拟器或在线闭环；后续如需在线验证，必须另行签字。
- 上位协议中的随机遮蔽训练不作为首轮主方法。

## D. 视觉预处理与遮蔽时序

所有标准化、PCA 和维度选择只使用训练折。PCA 不得使用验证折或全体数据拟合。

### D.1 固定预处理

`I_return`：

- `I_return_static_grid` 与 `I_return_gripper_grid` 各自按特征块，在训练折拟合 `StandardScaler`
- `I_return_valid_token_mean` 在训练折拟合独立的 `StandardScaler + PCA(n_components=32, svd_solver="full", random_state=0)`

`I_peek`：

- `I_peek_static_grid` 与 `I_peek_gripper_grid` 各自按特征块，在训练折拟合 `StandardScaler`
- `I_peek_valid_token_mean` 在训练折拟合独立的 `StandardScaler + PCA(n_components=32, svd_solver="full", random_state=0)`

若训练折无法满足固定的 32 维设置，必须 fail closed 并记录原因。不得根据折内样本数自动改变组件数。

每个视觉块使用预先固定的块缩放：

```text
scaled_block = standardized_block / sqrt(block_dimension)
```

其中 `block_dimension` 是该块进入模型时的维度：两个网格块分别为展平后的 `8*8*3=192` 与 `4*4*3=48`；token 块为 PCA 后的 32。

**非视觉特征块与二值列预处理表（写死，不引入新特征，每个字段只归入唯一块，禁止同一字段出现两种缩放方式）：**

| 块名称 | 包含字段 | 预处理与缩放 |
|---|---|---|
| `history_continuous` | B.2 中最近 `L=3` 个块的连续公开历史字段：`detector_score`、`t_det`、历史块 `t_phys`（仅前一块/前两块，当前块 `t_phys` 归入 `budget_continuous` 避免重复）、`tcp_pos`、`tcp_orn`、`delta_tcp_pos_prev_m`、`delta_tcp_orn_prev_rad`、`gripper_cmd_last`、`static_grid_l1_start`、`static_grid_l1_prev`、`gripper_grid_l1_start`、`gripper_grid_l1_prev` | 训练折拟合 `StandardScaler`，再按该块进入模型时的维度执行 `standardized_block / sqrt(block_dimension)`；合法可空字段按 B.5 处理 |
| `prefix_summary_continuous` | B.2 允许的连续前缀摘要：`detector_score` 的 `first`、`max`、`mean`、`std`；TCP 位移的 `mean`、`max`、`sum`；视觉网格 L1 的 `mean`、`max` | 训练折拟合 `StandardScaler`，再按块维度执行平方根块缩放；空集合差分摘要按 B.5 处理 |
| `prefix_summary_counts_continuous` | B.2 允许的离散计数与位置摘要：相对当前时刻的 `argmax` 位置、`detector_score >= 0.5` 的块数、`detector_score >= 0.88` 的块数 | 统一作为连续计数块处理：训练折拟合 `StandardScaler`，再按块维度执行平方根块缩放 |
| `budget_continuous` | 当前候选时刻的 `t_phys`、`remaining = 360 - t_phys`，以及离散序号列 `subtask_index`（明确归入本块统一处理） | 训练折拟合 `StandardScaler`，再按块维度（3 维）执行平方根块缩放 |
| `return_robot_obs_continuous` | `I_return_robot_obs`（15 维，仅 Blind 与 Informed） | 作为独立连续数值块，在训练折拟合独立的 `StandardScaler`，再按进入模型时的维度（15）执行平方根块缩放 |
| `binary_and_onehot`（不缩放） | 任务名 one-hot、任务族 one-hot、`is_last_subtask`、`detector_first_trigger`、其他明确为布尔值的阈值触发指示（含“当前时刻之前是否已经触发”）、合法缺失对应的 `is_present`、`peek_visible` | **不做** `StandardScaler`，**不做**平方根块缩放，原样以 `0.0/1.0` 进入模型 |

### D.2 变换顺序

遮蔽顺序固定为：

```text
raw feature
→ training-fold StandardScaler
→ training-fold PCA where applicable
→ block scaling
→ I_peek mask
```

Blind 的 `I_peek` 视觉块必须在上述变换之后全部置为 `0.0`，并加入固定的 `peek_visible` 指示位。Informed 推理时 `peek_visible=1` 且不遮蔽。

### D.3 确定性成对样本复制

共享模型训练采用确定性成对样本复制，不使用随机遮蔽采样作为主训练方法。

- 每个训练样本保留一份 `peek_visible=1` 的原始样本
- 再复制一份 `peek_visible=0` 的 `I_peek` 全遮蔽样本
- 两份样本权重均为 `0.5`

### D.4 零泄漏变异检查

固定拟合参数后必须进行零泄漏变异检查。在 `peek_visible=0` 时，将原始 `I_peek` 替换为：

- 全零
- 固定随机高斯扰动

Blind 的变换后输入、预测概率和动作选择都必须逐位保持不变。任何差异都 fail closed。

## E. 首轮模型矩阵

首轮只做纯 CPU 离线设计。本文件写入矩阵，但不实现、不拟合。

### E.1 主模型

每个动作一个 L2 正则逻辑回归。候选正则强度：

```text
C ∈ {0.001, 0.01, 0.1, 1.0}
```

固定设置：

- 求解器：`sklearn.linear_model.LogisticRegression`，`penalty="l2"`，`solver="lbfgs"`
- `max_iter=2000`
- `tol=1e-4`
- `fit_intercept=True`
- `random_state=0`（`lbfgs` 本身确定；写入该值以便记录）
- 非收敛：捕获并记录 `ConvergenceWarning`，该次拟合仍须检查参数有限性
- 非有限参数或非有限预测：回退为训练折经验先验，并记录

每个动作头的训练目标是该动作的 `local_joint_ok`。选参排序见 F.2 逻辑回归规则。

### E.2 补充模型

浅层 `HistGradientBoostingClassifier`，不替代主模型。固定候选网格：

```text
max_depth ∈ {2, 3}
max_iter = 100
learning_rate ∈ {0.05, 0.1}
min_samples_leaf = 20
l2_regularization ∈ {1.0, 10.0}
random_state ∈ {0, 1, 2}
```

选参排序见 F.2 HGB 规则。首轮不增加其他模型族。

### E.3 回退与选臂

- 某动作训练折只有一个标签类别时，跳过拟合并输出训练折常数概率
- 缺失标签从该动作的训练数据中剔除并记录数量
- 非收敛必须记录警告
- 参数或预测出现 NaN/Inf 时回退为训练折经验先验
- 非法动作掩码的动作得分为负无穷
- 平局固定使用 `handoff > continue > repair`
- 首轮不使用成本预测器
- 首轮固定 `lambda=0`
- 真实步数成本只并列报告，不进入主动作选择

动作选择只依赖拟合模型输出和合法动作掩码。折外分支结果和成本只能在动作确定后用于评分。

## F. 链级交叉验证

固定使用唯一 `chain_id` 分组，共 287 条链。

- 外层 5 折
- 训练折内使用 4 折链级内层交叉验证选参
- 折号采用 F.1 写死的确定性分层哈希轮转（取代简单的哈希取模）
- 同一链的所有候选、兄弟分支和群体引用必须在同一折
- Natural 与 Directed 重叠的 26 条链只保留一份物理样本
- Union 去重样本用于训练折
- Natural 为主解释群体
- Directed 非重叠单列为富集诊断群体

Natural 与 Directed 非重叠没有链重叠，但共享 Union 训练折。必须把这一点与 Natural 和完整 Directed 的 26 条物理重叠链区分开。不计算 Natural 与 Directed 之间的差值区间。

### F.1 分层哈希轮转折分（写死）

**分层来源**：只读 `configs/gate1_train_287.json` 中的 `sets.natural_ids` 与 `sets.directed_ids`，不读取任何标签、分支结果或候选数。三层固定为：

| 层 | 定义 | 链数 |
|---|---|---:|
| `natural_only` | `natural_ids − directed_ids` | 74 |
| `overlap` | `natural_ids ∩ directed_ids` | 26 |
| `directed_only` | `directed_ids − natural_ids` | 187 |

三层互不相交，并集为 `union_ids`（287 条）。零候选链照常参与折分，确保链清单完整。

**外层 5 折算法**：

```text
OUTER_SALT = "gate2-offline-v1:"
for stratum in (natural_only, overlap, directed_only):
    keyed = [(sha256((OUTER_SALT + chain_id).encode("utf-8")).hexdigest(), chain_id)
             for chain_id in stratum]
    keyed.sort()                       # 先按小写十六进制哈希字符串升序，再按 chain_id 升序（仅防御性）
    for position, (_, chain_id) in enumerate(keyed):   # position 从 0 开始，在层内计数
        outer_fold[chain_id] = position % 5
合并三层结果
```

由层内轮转直接决定的每折链数（实现必须断言与下表一致，否则 fail closed）：

| 外层折 | `natural_only` | `overlap` | `directed_only` | 合计 |
|---:|---:|---:|---:|---:|
| 0 | 15 | 6 | 38 | 59 |
| 1 | 15 | 5 | 38 | 58 |
| 2 | 15 | 5 | 37 | 57 |
| 3 | 15 | 5 | 37 | 57 |
| 4 | 14 | 5 | 37 | 56 |

实现还须记录每折的候选行数（主支持集与敏感性支持集分别记录）、Natural 行数和 Directed 非重叠行数。这些行数随哈希结果而定，本规格不预设。

**内层 4 折算法**：对每个外层折 `k`，只对外层训练链 `T_k = {chain_id : outer_fold[chain_id] != k}` 执行：

```text
INNER_SALT = "gate2-offline-v1-inner:"
for stratum in (natural_only, overlap, directed_only):
    subset = [chain_id for chain_id in stratum if chain_id in T_k]
    keyed = [(sha256((INNER_SALT + chain_id).encode("utf-8")).hexdigest(), chain_id)
             for chain_id in subset]
    keyed.sort()
    for position, (_, chain_id) in enumerate(keyed):
        inner_fold[k][chain_id] = position % 4
合并三层结果
```

- 内层折号只由 `T_k` 的链 ID、层成员关系和固定盐决定，不读取外层验证折 `k` 的任何信息（链、标签、特征或候选数）。
- 每个外层折都要记录各内层折的链数，以及三层各自的链数。

所有以下内容只能在训练折拟合：

- 标准化
- PCA
- 任务名编码器
- 特征选择
- 模型参数
- 超参数
- 校准
- 训练折选定固定臂

折外数据只能在动作确定后用于评分。

### F.2 内层选参与平局规则

内层选参目标固定为候选等权 log-loss：把 4 个内层验证折的预测合并，按候选行等权计算该动作头的平均 log-loss。每个动作头独立选参。

**确定性 log-loss 计算与舍入规则（写死）：**

1. 所有预测概率先转换为 `float64`。
2. 对二分类概率执行裁剪：

```text
p_clip = clip(p, 1e-15, 1 - 1e-15)
```

3. 使用 `float64` 计算：

```text
loss = -mean(y * log(p_clip) + (1 - y) * log(1 - p_clip))
```

4. 共享遮蔽模型分别计算 `peek_visible=1` 和 `peek_visible=0` 的 `loss`，再使用等权平均：

```text
0.5 * loss_visible_1 + 0.5 * loss_visible_0
```

5. 排序时不得依赖未定义的语言默认舍入，固定使用：

```text
loss_key = Decimal(str(float(loss))).quantize(
    Decimal("0.000000000001"),
    rounding=ROUND_HALF_EVEN,
)
```

6. 每次选参必须同时记录原始 `float64` `loss` 与 12 位小数后的 `loss_key`。先按 `loss_key` 升序排序，`loss_key` 相同才进入所属模型族的平局规则。

**逻辑回归（E.1）排序规则**：

```text
1. loss_key 升序
2. C 升序（较小的 C 表示更强正则）
```

**HGB（E.2）排序规则**（HGB 没有 `C`，不能套用“更小 C”）：

```text
1. loss_key 升序
2. max_depth 升序
3. learning_rate 升序
4. l2_regularization 降序
5. random_state 升序
```

`max_iter=100` 和 `min_samples_leaf=20` 是固定值，不参与排序。共享遮蔽模型使用上面的等权目标计算 `loss` 和 `loss_key`，再按所属模型族的规则排序。


### F.3 零候选链

6 条零候选链保留在链清单中报告。它们不进入候选等权分母。链等权只覆盖评价支持集中至少有一行的链，并报告覆盖链数和零候选链数量。

## G. 支持集、预算掩码与冻结基线

首轮主支持集固定为 871 个六臂公共可执行候选（Q1 与 Q2 主分析均使用该集合）：

- Natural 282
- Directed 非重叠 589

874 行作为 No-Peek 敏感性支持集。有效 Peek 支持为 872 行，两个 `t=360` 候选因没有执行 Peek 而排除，单独报告 `peek_infeasible_excluded_n=2`。动作可用性只能由公开预算决定。

固定为：

- `t=360` 两个候选只开放 `direct_handoff`
- 无 Peek 的 `peek_handoff` 不作为有效 Peek 动作
- `t=350` 按公开预算遮蔽 `peek_continue` 和 `peek_repair`
- 原 M1 中 t=350 的失败记录保留，不回写、不删除
- 不得使用 Oracle 或分支结果决定动作掩码
- 不得把同一子任务的多个候选串成一条新轨迹

### G.1 Q1 无泄漏基线

Q1 必须与以下两条基线分别作候选配对比较，基线动作只由对应候选的公开信息或外层训练折标签决定。两条基线均不得读取 Oracle 字段、折外结果或未来任务信息。

1. **冻结检测器累计触发基线（`tau_final=0.88`）**
   - 若 `t_phys == 360`，选择 `direct_handoff`。
   - 其他时刻，若 `triggered_before_t0` 为真，或当前候选块的 `detector_score >= 0.88`，选择 `direct_handoff`。
   - 其余情况选择 `direct_continue`。此基线不选择 `direct_repair`，也不读取 `cur_ok`、Oracle 或分支结果。
   - `triggered_before_t0` 严格沿用 B.2 的定义，只汇总 `t_phys < t0` 的历史块。

2. **外层训练折内固定臂基线（In-Fold Fixed-Arm）**
   - 对每个外层折，分别在该折训练候选上评估三个 Direct 固定臂诱导策略的候选加权 `local_joint_ok` 均值。主支持集 871 行中三个臂均合法。
   - 在敏感性支持集 874 行中，若候选时刻为 `t_phys == 360`，三个诱导策略统一回退到唯一合法的 `direct_handoff`。不得把不可执行臂的空标签当失败。
   - 均值先转换为 `Decimal(str(float(mean)))`，量化到 `0.000000000001` 并使用 `ROUND_HALF_EVEN`。按量化值降序选择，平局顺序固定为 `handoff > continue > repair`。
   - 每折选择出的固定臂原样用于该折验证候选。验证标签不得参与臂选择或平局处理。

基线本身不增加训练折之外的信息。Stage 1 只核对其可执行掩码和公开输入来源，不计算真实标签均值或基线性能。

## H. 评价边界

首轮主要指标为 `local_joint_ok`。

并列报告：

- `cur_ok_at_handoff`
- `next_event_unconditional`
- 条件于实际进入下一任务的指标
- 单臂 `cost_arm_total_steps`
- 决策翻转率
- Informed 与 Blind 的不一致配对数

候选等权为主指标。链等权必须并列报告，作为敏感性分析。

固定 OOF 动作后使用按链聚类 bootstrap：

- `B=10000`
- `seed=0`
- 按链重采样
- 零分母重抽记为无效
- 区间明确标记为条件于已拟合 OOF 模型
- 不把该区间描述为包含全部训练不确定性

**确认性比较与错误率控制：**

- 所有确认性效应按候选等权 `local_joint_ok` 差值定义；链等权差值为敏感性结果。Q1 比较学习型 No-Peek 与 G.1 的两条基线，定义 `Delta_det` 与 `Delta_fixed`。
- Q1 的零假设为 `Delta_det <= 0` 或 `Delta_fixed <= 0`。使用 intersection-union test，只有两项单侧检验都在 `alpha=0.025` 水平拒绝，才判定 Q1 达到确认性证据。该复合 Q1 检验整体水平不超过 0.025。
- Q2 定义为同一候选上的 `Informed - Blind` 配对 `local_joint_ok` 差值，单侧检验水平为 `alpha=0.025`。Q1 与 Q2 两个顶层确认性问题采用 Bonferroni 分配，整体单侧 FWER 不超过 0.05。
- 对 Q1、Q2 的效应均报告双侧 95% 链级 percentile bootstrap 区间；区间须明确标为条件于已拟合 OOF 模型。确认性方向检验另报告单侧 p 值或等价的单侧 97.5% 下界。
- 每次 bootstrap 以链为单位有放回抽样，并将所抽链的全部候选行带入该次统计量。候选等权估计按抽样后候选行比率计算；链等权敏感性先在每条被抽链内求均值，再对抽样链等权平均。动态分母指标按各次重抽样实际有效分母计算，分母为零的重抽样标为无效并报告数量，不填补数值。
- 不设未论证的最小有意义效应阈值或自动停止阈值。点估计和区间按 `gate1_4_protocol_v1.md` 第 I 节的三态解释，不把统计显著性单独表述为在线部署收益。

同时报告：

- 五折结果
- 每折样本数
- 三个随机种子结果：逻辑回归使用 `lbfgs`，结果确定，不随种子变化；对补充 HGB，按 F.2 的 24 组网格完成选参，并额外对选出的非种子结构参数分别固定 `random_state ∈ {0, 1, 2}`，并列报告内层 log-loss 和折外结果，作为非确认性种子敏感性诊断。若 F.2 选出的配置已使用其中一个种子，重复结果仍保留并注明
- Natural 主结果
- Directed 非重叠富集诊断结果
- 零候选链数量及覆盖链数

成本口径：使用单臂 `cost_arm_total_steps`。已计入 Peek 臂的 10 步不得再扣一次。采集账本总步数和墙钟不是部署成本。

首轮不加入：

- 非零成本权重
- 成本预测器
- Selective-Peek 门控
- S2 全视觉联合对照
- GPU 在线闭环
- Locked-Test

基线并列报告六个固定单臂，以及每个训练折选定的固定臂。学习型 No-Peek 只回答 Q1。No-Peek 与 Peek 组的比较属于 Q3，不能当作 Q2 证据。

## I. 继续标准

三态含义沿用 `gate1_4_protocol_v1.md`。点估计不占优或区间跨零不能单独证明无效。全知事后上界不触发 Proceed。离线结果不能代替真实在线闭环。本规格不新设通过阈值。

## J. 冻结决定与执行边界

本版将下列事项固定为首轮 Train 287 方案：

1. Q1 为主要确认性问题，Q2 为关键次要问题。
2. No-Peek、Blind、Informed 的字段白名单按 B.8，Q2 的 Blind 与 Informed 共享 `I_return`，仅 Informed 增加 `I_peek`。
3. 任务族映射按 B.4 固定表，使用 M1 的名称前缀规则。
4. 外层和内层折分按 F.1 的分层哈希轮转及链数断言。
5. log-loss 数值处理及模型平局规则按 F.2。
6. 主要支持集为 Union-871，Natural-282 与 Directed 非重叠-589 分层报告；874/872 支持按 G 节报告。
7. 首轮不使用已完成先序任务摘要，固定 `lambda=0`。
8. 独立 Blind 与 HGB 24 网格/三种子结果只列为非确认性附录，不替代 C.1 主比较。
9. Q1 两基线和 Q2 配对差的检验与 bootstrap 口径按 G.1 与 H 节。
10. 本版不设置最小效应或自动停止门槛。正式 OOF 和任何在线验证须分别获准。

### J.1 与待签字草案的变更记录

| 主题 | 本冻结版本 |
|---|---|
| 主次问题 | Q1 `Direct-3` 为主要问题；Q2 固定 Peek 轨迹上的 `Informed - Blind` 为关键次要问题 |
| 支持集 | Union-871 为主；Natural-282、Directed 非重叠-589 分层；874 No-Peek 与 872 有效 Peek 为敏感性 |
| 对照基线 | 新增 `tau_final=0.88` 累计触发基线和外层训练折内固定臂基线 |
| 折分 | 延用冻结 5 折 59/58/57/57/56 及 F.1 的分层轮转 |
| 统计 | 链级配对 percentile bootstrap `B=10000, seed=0`；Q1 IUT `alpha=0.025`，Q2 `alpha=0.025` |
| HGB 与独立 Blind | 作为非确认性附录，不改变确认性问题或支持集 |
| 授权 | 仅 Zero-Fit Stage 1；正式 OOF、Gate-Dev、Locked-Test、GPU、模拟器和在线闭环未获本文件授权 |

**当前停机点**：`gate2_stage1_zero_fit_awaiting_review`。本版不启动 Gate 2 正式拟合，`gate2_started=false`。
