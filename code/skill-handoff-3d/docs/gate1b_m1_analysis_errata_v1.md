# Gate 1B M1 分析勘误 v1

适用对象：`docs/gate1b_m1_analysis_spec_v1.md`（sha256 `818956522aef85aa4cb30e4d611b6b9e37b294916e508ca04453ebebc79a828f`）与 `outputs/gate1b_m1_analysis/` 归档（代码提交 `0456749`，归档提交 `5bd618f`，分析源摘要 `f75ff1a2c04dc08d83d07ef7b1fd83c12aa096d140c8bd0c2909ee2f53e041f8`）。

本勘误只追加记录，不修改原规格、原分析源码、原测试和原 13 个输出文件，也不重跑主分析器。补充校验记录见 `outputs/gate1b_m1_review/`。

## 1. 修订内容与证据边界

### 1.1 修订内容

M1 首次本地试跑时，分析器对 Peek NPZ 的部分 dtype 预期与采集器实际写出的类型不符。随后分析器的 NPZ 校验和规格第 10 节第 3 条都改为与实际 float64 数据一致。这一条款是在看到首次试跑结果后修订的，**不能描述为一开始就预先冻结**。

### 1.2 可直接验证的事实

| 事实 | 证据 |
|---|---|
| 规格和分析器在 git 中只有一个版本，就是首次提交 `0456749`（2026-12-19 09:55:52 UTC）。仓库里不存在修订前的提交版本。 | `git log -- docs/gate1b_m1_analysis_spec_v1.md scripts/analyze_gate1b_m1.py` |
| `0456749` 的规格第 299 行写明“dtypes (float64 for every field, matching the collector's `np.asarray` of record lists)”。 | `git show 0456749:code/skill-handoff-3d/docs/gate1b_m1_analysis_spec_v1.md` |
| `0456749` 的分析器第 301–306 行对 Return NPZ 的四类字段（两个网格、`robot_obs`、`valid_token_mean`）都要求 float64；Stay 路径第 349 行把比较类型设为 float64。 | `git show 0456749:code/skill-handoff-3d/scripts/analyze_gate1b_m1.py` |
| 采集器 `_save_peek_npz` 用 `np.asarray(v)` 保存 Python 列表，所以磁盘上是 float64。网格和 token 均值在打包前先转成 float32 再 `.tolist()`，因此数值可以用 float32 表示，但存储类型是 float64。 | `scripts/gate1b_real_loop.py` 第 908–917、943–951、1029–1034、1089–1098 行 |
| 归档中 872 个 Return NPZ 和 60 个 Stay NPZ 的检查已完成：`npz_checked=932`、`png_checked=3488`、`vtm_present=1744`、`vtm_missing=0`，校验通过。 | `outputs/gate1b_m1_analysis/validation.json` 中的 `peek_npz_png_vs_records` |
| 60 个 Stay NPZ 在任何类型转换之前，原始 dtype 都是 float64，形状符合要求。 | `outputs/gate1b_m1_review/stay_npz_schema_audit.json`（本轮） |
| 本机 `/tmp/m1_dry/` 仍留有最后一次提交前试跑的输出。它的 manifest 记录：源摘要 `f75ff1a2…`（与提交版本相同）、HEAD `3999095`（提交前）、开始时间 09:54:27 UTC、B=200。它的 `validation.json` 与归档版本逐字节相同（sha256 `8f409eaea8a1…`）。 | `/tmp/m1_dry/analysis_manifest.json`（sha256 `a065ef5402f5505fb7c8f65cc6e54f5a0c1f1b030527903303d8ffbc31ce3658`）。该目录未归档，随时可能被清理，只能作为辅助证据。 |

最后一行只能证明**提交版本源码**在提交前已用 B=200 跑通，不能证明首次失败试跑的内容。

### 1.3 执行者说明（无留存文件佐证）

以下内容来自执行者在上一轮对话中的说明，没有对应的留存文件，不能当作可核验证据。

- 首次本地试跑用 B=200，输出到 `/tmp/m1_dry`。失败的检查是 `peek_npz_png_vs_records` 和 `no_fatal_issues`。致命问题共 5232 条，即 872 个有效 Peek × 每个 Return NPZ 6 个数组，全部是 `npz_dtype`；同一批数组与记录的数值比对没有报错。
- 原校验预期把部分字段写成了非 float64 类型。执行者回忆：两个网格和 `valid_token_mean` 写的是 float32，`robot_obs` 写的是 float64。这个逐字段内容无法核验，只作说明，不作证据。
- 修改顺序：
  1. 改 NPZ dtype 预期（Return 与 Stay 两处）和规格第 299 行；
  2. 第二次试跑通过；
  3. 只改报告渲染：Markdown 增加 Directed 非重叠群体、成本分解小节和 GPU 证据说明；
  4. 第三次试跑，即 `/tmp/m1_dry` 现存输出；
  5. 提交 `0456749`；
  6. 正式运行，B=2000。

### 1.4 缺失的证据

- 首次失败试跑的 `validation_failed.json`：输出目录在第二次试跑前用 `rm -rf` 清空后复用，文件已不存在。
- 第二次试跑的输出：已被第三次覆盖。
- 修订前的本地源码和规格版本：没有提交，也没有备份。
- 首次、第二次试跑和各次修改的准确时间戳。

本勘误不补造上述失败报告、时间戳或逐字段原始预期。

## 2. 影响范围

### 2.1 修订涉及的内容

只涉及 NPZ 数据模式校验，即规格第 10 节第 3 条和分析器 `check_peek_files` 中的 dtype 预期。

### 2.2 结果定义等未变的证据与可验证范围

- **当前版本的代码结构**（可验证）：
  - dtype 表只在 `check_peek_files` 内使用；
  - 该函数的返回值只汇入 `obs_totals`，再只用于 `peek_npz_png_vs_records` 这一项校验（`analyze_gate1b_m1.py` 第 788–790、993–995 行）；
  - `m1_outcomes.py` 和 `m1_stats.py` 都不读取 NPZ（没有 `np.load`）。

  因此在当前版本中，dtype 条款不进入结果、群体、分母、成本、预算边界或 bootstrap 的计算。
- **当前归档的设置**（可验证）：
  - 群体计数 874/591/283/78/669、分母 874/872/872/871、预算边界判定，都和规格预先声明的数值一致，并由 `validation.json` 中对应检查确认；
  - bootstrap 设置 B=2000、seed 0，记录在 `fixed_arm_summary.json` 和 `analysis_manifest.json`。
- **数值正确性**：双顾问已独立重算当前归档的主要结果并达成一致。这验证的是当前归档数值，不代表恢复了缺失的早期版本。
- **限制**：修订前的本地版本没有保存，所以“首次试跑与提交版本之间只改了 dtype 和报告渲染”只能依据第 1.3 节的执行者说明，无法逐行比对。

## 3. Stay 校验缺口

原分析器（`0456749`，`analyze_gate1b_m1.py` 第 340–353 行）对 Stay NPZ 只做了以下检查：key 存在时，先 `astype(float64)` 再与记录比较数值，再检查是否有限。它缺少以下断言：

- **原始 dtype**：没有断言。以 float32 存储、数值相同的文件会被接受。
- **形状**：没有显式断言。只有在记录字段存在时，才会因数值比对不等而间接发现。
- **必要 key 完整性**：key 缺失时直接跳过，不报错。
- **pickle**：读取时没有显式写 `allow_pickle=False`，只依赖 numpy 默认值。

Return NPZ 路径有 dtype 和形状断言，但当记录字段为 None 且 key 缺失时，只有 `valid_token_mean` 会被计入缺失，其他字段同样直接跳过。归档数据中这种情况出现 0 次。

本轮补验结果（`outputs/gate1b_m1_review/stay_npz_schema_audit.json`）：

- 范围：60 个 Stay 候选，从原资产索引 `peek_and_stay_selected == true` 识别，路径取自各候选记录中的 `peek_and_stay.peek_obs_files.npz`；
- 读取方式：用 `allow_pickle=False` 读取，在任何转换之前检查 key、原始 dtype、形状、有限性，并与 Stay 记录比对；
- 结果：60/60 通过，没有异常，也没有多余 key。

这关闭了“本批 60 份数据是否符合模式”的疑问，但**源码层面的通用校验缺口仍然存在**。本轮保留原分析源码不变。后续读取器规格应补齐上述断言，并配负例测试：缺 key、float32 存储、形状错误、非有限值、object/pickle 数组。

## 4. 解释范围

- M1 是开发侧、单点、局部的反事实缓存分析，不是整链成功率，也不是自主策略结果。
- Natural 的局部联合 Handoff 收益（Peek−Direct +0.032，CI [−0.003, 0.069]）区间跨零，仍有不确定性。
- Continue 和 Repair 的局部联合收益尚未确立。
- 固定臂 Peek−Direct 反映的是整套干预的差异（抬起、回位、时间推进、预算消耗、重新观察、动作缓存重置），不是视觉信息的价值。
- 全知事后上界只说明存在可恢复空间，不能触发 Proceed。
- 本次封存和勘误不授权 Gate 2 或 M2。`gate2_started=false`。
