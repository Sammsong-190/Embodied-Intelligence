# Gate 2 离线受信息限制选择器规格（草案 v1）

**状态：`draft_unapproved`**

- 本文件只是草案。训练、调参、交叉拟合、PCA、温度校准、任何模型拟合、新特征提取和 GPU 实验都**未获授权**。
- 文档完成不代表下一阶段可以执行。实现需要双方复核本草案后另行授权。
- 文中“推荐”表示草案作者的建议，“待确认”表示需要共同决定的事项。两者都不是冻结协议。本草案不创建任何名称含 frozen 的配置。
- 数据基础：M1 归档 `outputs/gate1b_m1_analysis/`（代码 `0456749`、归档 `5bd618f`）及勘误 `docs/gate1b_m1_analysis_errata_v1.md`。
- 上位协议：`docs/gate1_4_protocol_v1.md`（信息集与因果实验、Gate 2–4 矩阵、三态标准）和 `docs/gate1b_execution_spec_v1.md`（第 5 节共享 Peek 前缀）。本草案与上位协议冲突的地方都单独标出（见 C.2）。

## A. 研究问题与结论边界

### A.1 三个问题

| 编号 | 问题 | 动作集 | 信息集 |
|---|---|---|---|
| Q1 | 探视前的公开历史，能否支持学习型 No-Peek 在 Direct 三臂中有效选臂？ | direct_continue / direct_handoff / direct_repair | 探视前公开历史（B.1、B.2） |
| Q2 | 在相同的 Peek 物理过程下，新增视觉输入能否改善受信息限制的选臂？ | peek_continue / peek_handoff / peek_repair | Blind 与 Informed 的信息差（C 节） |
| Q3 | 计入真实步数后，含 Peek 的策略是否有局部净收益潜力？ | 六臂，或“是否 Peek”加上臂选择 | 依具体设计而定 |

Q3 的“选择性 Peek 门控”（先决定是否 Peek，再选臂）列为**后续候选范围**，不自动加入必跑矩阵。若获准，需要另写门控的信息集和成本口径。

### A.2 结论边界

- 所有估计都来自 Train 287 开发集上的按链交叉拟合，**不是新的独立测试证据**，不能代替 Gate-Dev 或 Locked-Test。
- 每个缓存候选是独立的单点反事实。结果是局部决策结果，**不能拼接成整链成功率**，也不能代替真实在线闭环（上位协议规定：策略改变访问状态时必须真实在线重跑）。
- Q2 只能回答“在本实现的 Peek 物理过程和本缓存覆盖下，新视觉输入对选臂的增量作用”，不能外推到其他探视动作或部署延迟。

## B. 输入白名单与决策时刻

### B.0 决策时刻与可见组别

- **决策时刻**：候选 `(chain_id, subtask_index, t_phys = t0)`。No-Peek 的决策在 t0 做出。Blind 和 Informed 的决策在共享 Peek 前缀结束、物理时间 t0+10 时做出。
- **组别**：
  - N = 学习型 No-Peek；
  - B = Blind；
  - I = Informed；
  - L = 仅作离线标签或评分；
  - A = 仅作审计元数据。
- 只盘点已存在的字段，不重新提取特征。字段路径用 `chain.*` 表示 Gate 1A 封存链 `outputs/gate1a_287/chains/{chain_id}.json`，用 `atom.*` 表示候选原子 `outputs/gate1b_{natural_100|directed_187}/candidates/{key}.json`。

### B.1 探视前公开历史（严格截止当前候选）

截止规则：

- 当前子任务只能使用 `t_phys <= t0` 的块；
- 更早的子任务可以使用其全部公开字段；
- 当前子任务 t0 之后的块和之后的子任务一律不可见。

| 来源 | 字段 | 形状/类型 | 语义 | 组别 |
|---|---|---|---|---|
| `chain.subtasks[k].blocks[j]` | `detector_score` | float | 冻结 detector_v2 在块末的分数 | N B I |
| 同上 | `detector_first_trigger` | bool | 该块是否首次触发 | N B I |
| 同上 | `t_phys`, `t_det` | int | 物理时钟和检测时钟 | N B I |
| 同上 | `tcp_pos`, `tcp_orn` | float[3], float[3] | 块末 TCP 位姿 | N B I |
| 同上 | `delta_tcp_pos_prev_m`, `delta_tcp_orn_prev_rad` | float 或 None | 与上一块的位姿变化；首块为 None | N B I |
| 同上 | `gripper_cmd_last` | float | 块末夹爪命令 | N B I |
| 同上 | `command_bits` | uint32[10,7]（附 `command_bits_dtype` 和 `_shape`） | 块内 10 步动作命令的位表示 | N B I（是否解码使用待确认） |
| 同上 | `static_grid_l1_start/prev`, `gripper_grid_l1_start/prev` | float 或 None | 历史视图网格相对起点和上一块的 L1 变化（标量） | N B I |
| `chain.subtasks[k]`（k < 当前子任务） | `name`, `lang`, `handoff.t`, `handoff.score`, `t_det`, `t_phys` | str / int / float | 已完成子任务的指令及其 detector 交接时刻和分数 | N B I |
| `atom.candidate` | `score`, `reason`, `uncertain`, `stall`, `forced_handoff`, `boundary_index`, `t_det` | 标量 | 候选规则 A 在 t0 的公开输出 | N B I |
| `atom.candidate` | `candidate_kept`, `dropped_by_causal_cap`, `drop_reason` | 标量 | 因果上限的处理结果 | 待确认是否完全因果；暂列 A |

**不可用（明确标注）**：

- 历史时刻的原始 RGB 图像；
- 历史 8×8×3 和 4×4×3 网格本体（只有 L1 标量）；
- 历史 `valid_token_mean`、FLOWER token 或隐状态；
- t0 时完整的 15 维 `robot_obs`（封存块只有 TCP 位姿和夹爪命令）。

本草案不提议重新采集或补提取这些字段。

### B.2 当前指令、本体、时间与预算

| 来源 | 字段 | 语义 | 组别 |
|---|---|---|---|
| `chain.subtasks[si]` | `name`, `lang` | 当前子任务的指令 | N B I |
| `chain.subtasks[si].blocks[t_phys==t0]` | `tcp_pos`, `tcp_orn`, `gripper_cmd_last` | t0 时的本体状态（有限子集） | N B I |
| 派生量 | `t0`, `remaining = 360 − t0`, `subtask_index` | 时间与剩余预算 | N B I |
| `chain.sequence` | 后续子任务名称、是否为最后一个子任务 | 指令序列 | **待确认**：在线部署时是否能提前知道后续指令。推荐只开放“是否最后一个子任务”。 |

### B.3 Peek 之后共享的公开本体信息

| 来源 | 字段 | 形状 | 语义 | 组别 |
|---|---|---|---|---|
| `atom.expansion.arms.shared_peek_prefix.I_return` | `robot_obs`, `ee_pos` | float[15], float[3] | 回到控制位后的本体状态 | B I |
| 同上 | `tcp_return_error_mm`, `tcp_return_orn_error_rad` | float | 回位误差，可由本体状态推出 | B I（待确认） |
| `.../shared_peek_prefix.I_peek` | `robot_obs`, `ee_pos` | float[15], float[3] | 顶点处的本体状态 | **推荐只给 I**：采集器把它归入 `I_peek_derivatives`，Blind 记录将其屏蔽。待确认。 |
| `.../shared_peek_prefix` | `contact_changed`, `max_block_drift_mm`, `max_block_orn_drift_rad` | bool / float | 来自仿真器接触和物体状态，属于特权信息 | L / A，**不进入决策** |
| 同上 | `grasp_retained` | bool | 夹爪逻辑标签前后是否一致 | 待确认来源是否完全公开；暂列 A |

### B.4 I_peek 视觉及其衍生量

| 来源 | 字段 | 形状 | 语义 | 组别 |
|---|---|---|---|---|
| `{key}_return.npz` | `I_peek_static_grid` | float64[8,8,3] | 顶点静态相机的空间 RGB 均值网格（`spatial_rgb_features.compute_static_grid`） | I |
| 同上 | `I_peek_gripper_grid` | float64[4,4,3] | 顶点腕部相机网格 | I |
| 同上 | `I_peek_valid_token_mean` | float64[1024] | FLOWER 观测编码器 valid token 的均值（在顶点用当前指令编码） | I |
| 同上 | `I_peek_robot_obs` | float64[15] | 见 B.3（本体，但按衍生量屏蔽） | I（待确认） |
| `.../shared_peek_prefix.I_peek`、`.informed.I_peek_derivatives` | 与 NPZ 相同的字段，外加 `rgb_*_sha256` 和 `static_prefix` | — | 记录副本；哈希只作审计 | 数值同上；哈希为 A |
| `{key}_I_peek_{static,gripper}.png` | 像素 | — | 原图；本草案不提议重新编码 | 不使用（A） |

### B.5 I_return 视觉及其衍生量

| 来源 | 字段 | 形状 | 语义 | 组别 |
|---|---|---|---|---|
| `{key}_return.npz` | `I_return_static_grid`, `I_return_gripper_grid`, `I_return_valid_token_mean` | 同 B.4 | 回位后的视觉；也是下游 FLOWER 的执行观测 | **主比较：元决策头 B 和 I 都不读**；补充对照见 C.3 |

### B.6 读取规则

- `*_return.npz` 中同时存有 `I_peek_*` 和 `I_return_*`。读取器必须**按字段名**分配组别，不能整文件读入。
- `*_stay.npz` 只是 Peek-and-Stay 诊断文件，**不进入主选择器数据**。
- NPZ 读取器必须用 `allow_pickle=False`，并在任何转换之前断言 key 齐全、原始 dtype 为 float64、形状正确、值有限，配负例测试（见勘误第 3 节）。

### B.7 离线标签与审计元数据（禁止进入决策输入）

- **标签和评分（L）**：
  - 所有 Oracle 字段（`oracle_*`、`oracle_steps`、`oracle_last`、`completed_by_oracle`、`oracle_any`、`true_completed_prefix_*`）；
  - 各臂的分支结果（`cur_*`、`next_*`、`local_joint_ok`）；
  - 成本字段 `cost_*` 和 `compute_*`；
  - `first_failure_subtask`、`candidate_after_first_failure`、`post_failure_candidate_count`、`failure_mode`、`ff_stratum`。
- **审计元数据（A）**：`chain_id`、文件路径、`natural/directed_candidate_index`、谱系、群体标记（`in_*`）、各类哈希、`feature_id`、`*_wall_seconds`、`rollout_seconds`、`step_rate`、`worker_*`、`boot`、`category`。
- **禁止整体输入**：整段原子、整段封存链、`detector_rows`（计数）以及 `blind`/`informed` 嵌套记录，都不得未经筛选进入模型。所有输入必须逐字段经白名单映射。

## C. 推荐的最小信息对照（待共同确认）

### C.1 推荐的主方案

| 组 | 信息 | 动作集 |
|---|---|---|
| No-Peek | B.1 + B.2 | Direct 三臂 |
| Blind | B.1 + B.2 + B.3 中标为 B 的本体字段 | Peek 三臂 |
| Informed | Blind 的全部信息 + B.4 | Peek 三臂 |

- 主比较中，Blind 和 Informed 的**元决策头都不读 I_return 视觉**。
- 两组的下游 FLOWER 仍共享协议规定的回位观测和固定低层控制，物理轨迹与缓存分支完全相同。
- 这一方案针对的是**顶点视觉输入的增量作用**。

### C.2 与上位协议的差异（必须共同确认）

`gate1b_execution_spec_v1.md` 第 5 节规定“Blind 与 Informed 共享同一物理探视轨迹和 `I_return`”。采集器的 `blind` 记录中 `I_return` 包含视觉网格和 `valid_token_mean`。

C.1 推荐让元决策头不读 I_return 视觉。这一点与采集时的 Blind 定义不同，需要明确确认以下二选一：

- 把它作为主方案；
- 或者保留协议原口径作为主方案，把 C.1 降为补充。

### C.3 补充对照（待确认，不自动加入必做）

| 对照 | 元决策头的信息 | 回答的问题 |
|---|---|---|
| S1 | B 和 I 都开放 I_return 视觉 | 已经有回位视觉时，顶点视觉的额外作用（与协议原口径一致） |
| S2 | 同时开放 I_peek 和 I_return，对比两者都屏蔽 | 全部新增视觉输入的联合价值；须单独说明，不能与 C.1 混用 |

### C.4 机制设计

- **主机制设计**（沿用上位协议）：一个共享模型，训练时随机遮蔽视觉输入；推理时分别开放（Informed）或屏蔽（Blind）。
- **补充设计**：独立训练、校准，且预算和容量相近的 Blind 模型。
- 这两项是原协议已有的设计。C.3 的新增对照不自动升级为本轮或下一轮的必做项。

### C.5 泄漏检查要求

- 特征白名单是组别检查的唯一依据。
- 新图像及其派生缓存、拼接特征、归一化统计量（均值、方差）和预处理路径，都要纳入泄漏检查。
- Blind 推理时任何 I_peek 派生量都必须是常数遮蔽值；读取器需要提供逐字段的零泄漏断言和变异测试：改变 I_peek 的值时，Blind 输出必须逐位不变。

## D. 链级交叉验证与训练边界（待冻结）

### D.1 推荐的分组方案

- 以唯一 `chain_id` 为分组单位，共 287 条链，其中 281 条有候选。
- 折号由 `sha256("gate2-offline-v1:" + chain_id)` 决定：按哈希排序后轮流分配到 K 折，并按群体（Natural 非重叠 74 / 重叠 26 / Directed 非重叠 187）分层轮转。K 推荐为 5，待确认。
- 同一条链的全部候选、全部兄弟分支、所有重复的群体引用必须在同一折。
- Natural 与 Directed 重叠的 26 条链只保留一份物理样本，即 Natural 原子；Directed 引用不重复计入。

### D.2 报告与训练群体

- Natural 是主要报告群体；Directed 非重叠单独列出。
- **候选设计**：在折内用 Union 训练，再分别报告折外的 Natural 和 Directed 非重叠结果。
- **可选**：只用 Natural 训练的敏感性分析。
- 不计算 Natural 与 Directed 之间的差值区间，因为两者共享链，且不是独立样本。

### D.3 训练边界

- 所有数据驱动的步骤都只能用训练折：预处理统计量、特征筛选、模型选择、超参数、校准、阈值，以及“最优固定臂”的选取。
- 需要调参时，在训练折内部再做一次链级拆分（推荐内层 4 折，按同样的哈希规则）。
- Oracle、分支结果、成本和事后审计标签：
  - 获准拟合时，可以作为训练折的**训练目标**；
  - 动作确定**之后**，可以作为折外**评分**信息；
  - 禁止进入决策输入，也禁止参与验证样本的动作选择。

### D.4 零候选链

- 6 条零候选链（Natural 4、Directed 非重叠 2）保留在链清单中，作为“规则 A 未发出候选”的统计角色报告。
- 它们不进入候选等权分母，也不计为局部成功或失败。
- 链等权指标只覆盖在评价支持集中至少有一行的链，并报告覆盖链数。

## E. 动作支持集与预算

### E.1 支持集

- **推荐的主公共支持集**：871 行（Natural 282，Directed 非重叠 589）。这是 M1 中六臂都可执行的公共子集，排除了三个预算边界候选：Directed t=360 的两个和 Natural t=350 的一个。
- **敏感性方案**：完整 874 行。合法动作只能由公开的时间、预算和已知动作规则决定，禁止根据分支成功标签决定动作是否可用。

### E.2 预算边界

| 情形 | 事实（M1 已记录，不改） | 选择器如何处理（待确认） |
|---|---|---|
| t=360（Directed 索引 180、243） | 无法执行 Peek；Direct Continue/Repair 没有预算；direct_handoff 可执行 | Peek 三臂全部遮蔽；无 Peek 的 peek_handoff **不算有效 Peek 动作**。推荐在 874 行敏感性中只允许 direct_handoff。 |
| t=350（Natural `a34fb5fb…_s2_t350`） | Peek 本身可执行；之后当前任务没有续行预算；Peek Continue/Repair 按预算耗尽记为失败，Repair 被阻断 | 二选一待确认：(a) 用公开规则 `remaining − 10 == 0` 遮蔽 peek_continue/peek_repair；(b) 保留为合法动作并沿用 M1 记录的失败结果 |
| Repair 实际预算截断 | 沿用冻结规则（固定退避加最多 30 步恢复，以 360 为限） | 不改 |

不得把同一子任务的多个缓存候选串联起来，声称得到了遵守在线 Peek/Repair 预算的闭环轨迹。每个候选都是独立的单点反事实。

## F. 模型与评价方案（只写设计；本轮不实现、不拟合、不比较）

### F.1 CPU 上可行的小模型候选

| 编号 | 模型 | 训练目标 | 容量约束 |
|---|---|---|---|
| F1（推荐主） | 每个臂一个 L2 正则逻辑回归 | 该臂的 `local_joint_ok`（只用 True/False 行，None 排除并报告排除数） | 线性；正则强度 C ∈ {0.01, 0.1, 1}，有限网格 |
| F2（补充） | 浅层梯度提升树 | 同 F1 | 深度 ≤ 3，树数 ≤ 200，学习率 ∈ {0.05, 0.1} |
| F3（可选，成本） | 每个臂的线性回归或训练折均值 | 该臂的 `cost_arm_total_steps` | 线性或常数 |

- 1024 维 `valid_token_mean` 相对约 870 行样本维度很高。可以考虑折内降维，但 PCA 本轮**不授权**，是否使用待确认。
- 随机种子 {0, 1, 2}，报告种子之间的差异。

### F.2 遮蔽方式（共享模型）

- 训练时以概率 p 把全部 I_peek 字段替换为常数遮蔽值，并输入遮蔽指示位（p 推荐 0.5，待确认）。
- Blind 推理时全遮蔽，Informed 推理时全开放。

### F.3 选臂规则

- **主规则**：在合法动作掩码内，选预测成功率最高的臂。
- **效用规则（待确认）**：见 G.3。
- **平局**：先比预测成本低者，再按固定顺序 handoff > continue > repair。待确认。
- 动作选择**只依赖拟合模型的输出和合法动作掩码**。折外的实际分支结果和成本只能在动作确定后用于评分。

### F.4 基线与比较职责

- **固定单臂**：六个固定臂都报告。
- **“训练折选定固定臂”基线**：在每个训练折中选出训练集表现最好的固定臂，用到对应的验证折。
- **学习型 No-Peek**：回答 Q1，与 Direct 固定臂比较。
- **共享遮蔽模型的 Informed 对 Blind**：回答 Q2 的主机制问题。两者容量和训练预算相同，差别只在推理时的遮蔽。
- **独立 Blind 对共享 Informed**：补充，检验遮蔽训练是否削弱了 Blind。要求参数量和训练轮数相近，并报告实际差异。
- No-Peek 与 Peek 组的动作集和决策时刻都不同，它们之间的比较属于 Q3，不能当作 Q2 的证据。

## G. 指标、成本与不确定性

### G.1 指标

- **主要成功指标（候选）**：`local_joint_ok`。
- **补充指标**：
  - `cur_ok_at_handoff`（当前任务正确交接）；
  - `next_event_unconditional`（无条件下一任务事件）；
  - “以实际进入下一任务为条件”的指标，单独标注为条件指标。
- **候选等权**：支持集内所有行等权。**链等权**：先算每条链内的均值，再在有行的链之间平均。主次关系待确认。
- “最后一个子任务”与“两段任务”分层报告，作为诊断。

### G.2 真实成本

- 使用单臂的 `cost_arm_total_steps`，包含该臂自己的 Peek（10 步）、退避、恢复、普通续行和下一任务步数。
- 采集账本的总步数（`ledger.env_steps_total`）和采集墙钟都不是部署成本。
- 已计入 Peek 臂的 10 步不得再扣一次。

### G.3 效用（若采用，待确认）

`U = 1[local_joint_ok] − λ · cost_arm_total_steps / 360`

- 单位：成功按 1 计，成本按“占单个子任务 360 步上限的比例”计。
- 候选权重网格 λ ∈ {0, 0.1, 0.25, 0.5}。网格和主要工作点都待确认，顾问举的例子不自动冻结。
- 模型的预测误差（对数损失、Brier、校准曲线）与效用评价分开报告。

### G.4 配对与不确定性

- 所有方法都在相同的支持集上用链级配对评价。
- **主区间**：固定 OOF 预测和动作后，做链聚类配对 bootstrap（B=2000，seed 0，按多重度加权，零分母重抽记为无效）。这个区间**条件于已拟合的模型**，不包含训练过程的不确定性。
- **可选**：每次重抽后重新拟合（嵌套 bootstrap 或重复交叉拟合）来覆盖训练不确定性。成本较高，是否做待确认。
- **限制**：
  - 多重比较：列出全部比较，只指定一个主比较，其余作描述；
  - 报告各折之间的差异；
  - 样本量：Natural 只有 96 条有候选的链和 282 行，区间会较宽；Directed 非重叠是富集分布，不能代替自然分布的效力估计。

## H. 继续标准与停止点

三态含义沿用 `gate1_4_protocol_v1.md`：

- **Proceed**：自然分布上的可实现收益显示出达到预设最小效应的潜力，效力和投入可承受，且扰动成本没有吞噬收益。
- **Inconclusive**：不确定性较大，需要补充开发诊断或收缩主张。
- **Retract/Pivot**：有充分证据表明在合理成本范围内收益上界仍低于最小效应，或净收益持续为负。

补充限定：

- 点估计不占优或区间跨零，不能单独证明“无效”。
- Informed 超过 Blind 的局部结果，仍需说明适用范围（本 Peek 实现、本缓存）和成本。
- 全知事后上界不触发 Proceed。
- 按 Oracle 翻转、接触或任务族筛选后的结果只作诊断，不用来分离物理贡献与视觉贡献。
- 离线结果不能代替真实在线闭环。

### H.1 待共同确认事项（不临时创造通过阈值）

1. 主比较采用 C.1（元决策头不读 I_return 视觉）还是协议原口径（S1）。见 C.2。
2. I_peek 顶点处的 `robot_obs`/`ee_pos` 是否归为视觉衍生量，只给 Informed。
3. `tcp_return_error_*`、`grasp_retained`、`candidate_kept`/`dropped_by_causal_cap` 是否属于公开信息。
4. 后续子任务指令是否可见。
5. `command_bits` 是否解码使用。
6. 折数 K、分层方式和哈希盐。
7. Union 训练还是只用 Natural 训练作为主设计。
8. 871 行主支持集，以及 t=350 的处理方式（E.2 的 a 或 b）。
9. 模型族、超参数网格、遮蔽概率 p、是否允许折内降维。
10. 主要成功指标，以及候选等权与链等权的主次。
11. 是否采用效用规则、λ 网格和主要工作点。
12. 最小有意义效应、统计目标（双侧 α、效力目标）和主区间类型。
13. 后续算力范围：CPU 拟合的预算上限，以及是否需要在线闭环和 GPU。

**停止点**：`m1_errata_complete_selector_spec_draft_awaiting_review`。`gate2_started=false`，既有阶段标志不变。双方复核本草案后，再另行授权实现。
