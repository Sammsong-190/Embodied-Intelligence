# 技能交接诊断报告

MiniGrid 的主实验没有重跑。ALFWorld 只跑了纯文本后端，环境是新建的 `/gluster/envs/users/songhaoxuan/alfworld-text`，`skillnav39` 和旧项目都留在原地。

## 1. MiniGrid 一页摘要

数字来自已完成的那次运行：`outputs/exp3_test_metrics.csv`、`outputs/exp3_ood_comparison.csv`、`outputs/exp3_test_failure_distribution.csv`、`outputs/exp3_protocol.json`。同文副本在 `skill-handoff-minigrid/ONE_PAGE_SUMMARY.md`。

实际观测形状是 `3×3×3`。正前方在 `[1, 1]`，手持物在 `[1, 2]`。测试集由预先固定的行为策略生成。该策略以 0.45 的概率走向错误颜色的钥匙。开锁的 52 次错误都来自这个预设，实际错钥匙比例是 52/120。策略在 120 个测试 episode 里都走到了钥匙和门前。

| 技能 | 请求 | 失败 | 80% 放行 | 放行失败 |
|---|---:|---:|---:|---:|
| PickUp | 120 | 0 | 96/120 | 0/96 |
| UnlockDoor | 120 | 52 | 96/120 | 28/96 |

开锁风险下限是 `28/96`。测试集只有 68 次开锁成功，放出预测风险最低的 96 个请求时，任何把成功排在失败前面的模型都至少带上 28 个失败。OOD（黄门、黄钥匙、灰钥匙）的下限是 `17/48`：60 次开锁里 31 次成功，放出 48 个时至少带上 17 个失败。PickUp 的失败数是 0，Failure AUPRC 无法估计。

Brier score（预测失败概率）：

| 方法 | 测试 PickUp | 测试 UnlockDoor | OOD PickUp | OOD UnlockDoor |
|---|---:|---:|---:|---:|
| 边界逻辑回归 | 0.0049 | 0.0148 | 0.0071 | 0.0110 |
| 随机逻辑回归 | 0.0051 | 0.0101 | 0.0071 | 0.0110 |
| 基础训练集逻辑回归 | 0.0000 | 0.0067 | 0.0000 | 0.0072 |
| 单帧规则 | 0.0000 | 0.5667 | 0.0000 | 0.5167 |
| 公开历史追踪 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

边界、随机、基础模型和历史追踪在开锁上的 Failure AUPRC 都是 1.0，80% 失败率都贴在 `28/96` 和 `17/48` 上。主终点（两技能 80% 失败率的平均）是 0.1458，差值 0，自助法区间是 [0, 0]。

这组开锁 AUPRC 说明的是：分类器直接使用手写历史追踪器已经算好的 `tracker_holds_target_key`、`tracker_holds_other` 和 `tracker_empty`。这三个特征来自公开历史。它们已经完成「记住拿的是哪把钥匙」。`Failure AUPRC = 1.0` 支持的是「基于这些手写状态特征的分类器能完美排序」。`28/96`、`17/48` 和主终点 0.1458 与这个解释一致。原始结果保留，没有重跑。额外的 120 条标注按失败优先填满配额，所以每个技能都是 120 个失败、0 个成功。

## 2. ALFWorld 文本环境

独立项目在 `/home/songhaoxuan/embodied-nav/code/skill-handoff-alfworld`。解释器是 Python 3.9.25，前缀是 `/gluster/envs/users/songhaoxuan/alfworld-text`。装上的是 `alfworld==0.4.2`、`textworld==1.8.0`、`spacy==3.7.5`、`jericho==3.3.1`、`fast-downward-textworld==20.6.4`。文本数据在 `/home/songhaoxuan/embodied-nav/data/alfworld`。没有安装 ai2thor、torch、OpenCV 或 MRCNN，也没有使用 sudo。

第一次直接安装 `alfworld==0.4.2` 时，jericho 拉到了 spaCy 3.8.17，其依赖 `thinc>=8.3.12` 要求 Python 3.10 以上，在这个 3.9.25 环境里解析失败。这是新环境里的版本约束，没有碰到管理员权限、图形后端或 `skillnav39`。随后把 spaCy 固定为带 cp39 wheel 的 3.7.5，同一环境安装成功。Fast Downward 用该环境里的 cmake 3.30.5 编译，没有改系统 cmake。

一条完整 episode 的公开文本、动作和反馈在 `outputs/smoke_public_trajectory.json`。游戏是训练分割的 `pick_and_place_simple-AlarmClock-None-Desk-307/trial_T20190907_072303_146844`。初始观测列出房间里的容器，任务句是 `put a alarmclock in desk.`。`go to sidetable 1` 的反馈列出 `alarmclock 2`，`take alarmclock 2 from sidetable 1` 的反馈是 `You pick up the alarmclock 2 from the sidetable 1.`，随后放到桌子上，`won` 为真。这条 walkthrough 只用来确认后端能走完，行为策略不读它。

## 3. 判据、策略和追踪器

全文在 `PROTOCOL.md`，写于评估采集之前。开发句式来自上面那条训练游戏，以及同一次会话里对「桌上没有闹钟」和「抽屉关着」的探测。评估集没有用来改规则。开发集上还做了两处实现修正，都发生在读取 `valid_seen` / `valid_unseen` 之前：容器名收成「一个英文单词 + 整数」；`go to` 返回 `Nothing happens.` 时再试一次 `open`。修正后的开发集是排序后的前 5 个训练游戏，53 次请求，5 次成功，48 次失败，追踪器错误放行 0、错误拒绝 0。

交接只有一种：到达容器之后，下一步取出指定类型的物体。

- 到达：最新公开反馈以 `You arrive at {R}.` 或 `You open the {R}.` 开头，且其中没有 `The {R} is closed.`。`go to` 若写明关着，先 `open`，打开后的那句才算到达。
- 取出成功：执行后的反馈以 `You pick up the ` 开头。开发探测里，清单中没有该物体时反馈是整句 `Nothing happens.`。
- 目标已满足：发出请求前，公开历史里已有 `You pick up the {类型} `，且其后没有 `You move the `。这种状态不发请求，单独计数。

策略按初始观测里的容器顺序访问。到达后恰好发一次请求：清单里第一个 `{类型} {数字}` 就取它；清单里没有，包括 `you see nothing`，就请求 `{类型} 1`。取出成功即停止。没有设置犯错概率。`go to` 若无效果，再 `open` 一次；两次都是 `Nothing happens.` 就跳过该容器。

追踪器只看请求当时及之前的公开句子。它预测成功，当且仅当请求里的那个实例出现在最新一句的 `you see` 清单中。可执行动作清单只写进核验字段，不进入预测。

## 4. 独立任务上的计数

`valid_seen` 的该任务文本游戏只有 35 个，少于 50。评估因此用了该任务全部有 `game.tw-pddl` 且 `solvable` 为真的留出游戏：35 个 seen 加上 24 个 unseen，共 59。两个分割分开报告。原始请求在 `outputs/eval_episodes.json`。

| 分割 | episode | 请求 | 成功 | 失败 | 错误放行 | 错误拒绝 | 目标已满足 |
|---|---:|---:|---:|---:|---:|---:|---:|
| valid_seen | 35 | 278 | 34 | 244 | 0 | 0 | 0 |
| valid_unseen | 24 | 201 | 24 | 177 | 0 | 0 | 0 |
| 合计 | 59 | 479 | 58 | 421 | 0 | 0 | 0 |

发出条件与结果一一对应：

| 发出条件 | 请求 | 执行成功 | 追踪器预测成功 |
|---|---:|---:|---:|
| 当前清单写明该实例 | 58 | 58 | 58 |
| 清单没有该实例，因而请求 `{类型} 1` | 421 | 0 | 0 |

421 次失败全部是第二种。追踪器在这两种公开句子上与执行结果一致。三种复查情形的计数都是 0：公开历史里有证据但追踪器漏用，0；同一公开历史对不上结果，0；标签或执行器本身有歧义，0。因此没有对应的错误轨迹。

策略的适用范围也就这两句公开反馈。下面是评估集里同一条任务的两段原文，游戏是 `valid_seen/pick_and_place_simple-Book-None-Sofa-229/trial_T20190907_042856_259139`。

清单里没有书，策略仍请求 `book 1`，执行失败，追踪器预测失败：

```
go to armchair 1
You arrive at armchair 1. On the armchair 1, you see nothing.
take book 1 from armchair 1
Nothing happens.
```

清单写明 `book 1`，策略请求该实例，执行成功，追踪器预测成功：

```
go to sidetable 3
You arrive at sidetable 3. On the sidetable 3, you see a book 1, a pen 3, a tissuebox 3, and a tissuebox 2.
take book 1 from sidetable 3
You pick up the book 1 from the sidetable 3.
```

59 个 episode 里有 58 个在第一次成功取出后停止，所以不会把后面的容器走完。唯一没有成功取出的是 `valid_seen/pick_and_place_simple-Tomato-None-Microwave-13/trial_T20190908_124829_632660`。初始清单有 51 个容器，episode 步数上限是 80，策略走到第 31 个容器 `drawer 12` 时步数用尽，发出 30 次请求，全部是清单中没有 tomato 的 `{类型} 1` 请求，30 次都失败，追踪器 30 次都预测失败。核验用的 walkthrough 把番茄放在第 46 个容器 `sinkbasin 1`。步数用尽时该容器尚未被访问，公开历史里没有出现 tomato。这是搜索预算到顶。

另外有 8 次「`go to` 与 `open` 都是 `Nothing happens.`」因而跳过：seen 的喷瓶任务跳过 `drawer 3/2/1` 和 `dresser 1`，番茄任务跳过 `cabinet 22`，三条 unseen 马克杯任务各跳过一次 `drawer 2`。这些 episode 后来都在别的容器取出了目标，跳过没有制造追踪器错误。全部评估反馈只有五类句子：开场、`You arrive at`、`You open the`、`You pick up the`、`Nothing happens.`。

## 5. 判断

反复出现的取物失败是：当前公开句子的 `you see` 清单没有目标实例，策略仍请求 `{类型} 1`，环境返回 `Nothing happens.`。这句话本身已经把结果区分开，现有追踪器用的就是这句，479 次请求上错误放行和错误拒绝都是 0。没有留下一种既有公开证据、又没被这句清单决定的交接错误。

暂缓训练边界采样模型。

## 6. 审查后的修正和配对门控

三处 ALFWorld 修正：步数上限置 `done` 之后不再调用 `env.step`；运行异常单独计入 `episodes_with_error`，不进入请求和追踪器分母；追踪器还要求请求里的来源容器就是当前这句公开反馈点名的容器。`book 1` 与 `book 10` 按整段实例名区分。用已提交的 `outputs/eval_episodes.json` 复算，仍是 479 次请求、58 次取物成功、421 次失败、错误放行 0、错误拒绝 0。这 58 次是成功取物。同一批轨迹里完整放置任务的 `won` 是 0。

同一 59 局、同一起点、同一容器顺序、同一 80 步预算，只比较「清单没有目标时是否还执行 take」。主指标是到首次成功取物的环境动作数，碰到步数上限记 80。

| 策略 | 成功取物 | 超时 | 平均步数 | 总步数 | 发出的 take | 跳过的 take | won |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原策略 | 58 | 1 | 20.41 | 1204 | 479 | 0 | 0 |
| 清单门控 | 59 | 0 | 13.63 | 804 | 59 | 432 | 0 |

门控少用 400 步。54 局更短，5 局持平，0 局更长。持平的 5 局里，第一个容器的公开清单已经写着目标，没有无效 take 可跳。导航顺序没有分叉。421 是原策略的无效 take 数。实际省下的步数是 400，因为番茄局把省下的步数继续用来走路。原策略在第 80 步停在 `drawer 12`，30 次 take 都失败。门控跳过 41 个空容器，在第 71 步打开 `fridge 1`，公开句子列出 `tomato 4` 和 `tomato 3`，`take tomato 4 from fridge 1` 成功。这一局从 80 步记到 71 步，净省 9 步，超时变成取物成功。多出来的 11 次跳过就是这一局多走到的空容器。两组的 `won` 仍是 0。

开发集 5 局只比较访问顺序。基线把任务句里的目的地容器移到队尾，其余顺序不动。首次在公开清单里看到闹钟的步数从平均 25.0 降到 23.0，每局正好少 2 步，也就是少看一次书桌。闹钟仍然排在清单后部才出现。

门控保留为执行基线。它省掉的是清单已经能判断的无效 take。开发集上这个公开排序只挪开了目的地，没有更早选中真正放着目标的容器。暂不引入学习模型。
