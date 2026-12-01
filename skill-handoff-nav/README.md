# Skill Handoff Nav

这个项目研究一个导航技能在表面上完成后，下一个技能是否已经具备执行条件。

第一个实验只验证技能交接现象。它使用 AI2-THOR 的规则标签，不训练模型。

## 研究目标

任务链是 `LocateTarget -> ApproachTarget`。

只判断当前技能是否完成，可能会在下一个技能还不能执行时就提前切换。这个状态记为错误技能交接（premature handoff）。同时检查下一个技能的就绪条件，可以避免这种提前切换。

## 技能定义

`LocateTarget`：在场景里寻找目标物体。目标物体进入当前视野后，这个技能表面完成。

`ApproachTarget`：接近目标物体。只有目标同时可见、可交互，并且距离不大于 1.0 米时，这个技能才算 ready。

## 两种规则基线

Completion-Only：目标可见就认为下一个技能 ready。这是只判断当前技能是否完成的基线。

Handoff-Aware：目标可见、可交互，并且距离不大于 1.0 米，才认为下一个技能 ready。否则继续停留在当前技能，不提前切换。

Handoff-Aware 使用的规则和 `next_skill_ready` 的标注规则相同。因此它的 false advance rate 按定义应为 0。本实验要测量的是 Completion-Only 会提前切换多少次，而不是训练一个新的判断器。

## 数据如何生成

数据来自 AI2-THOR 的 10 个 iTHOR 场景：`FloorPlan1` 到 `FloorPlan5`，以及 `FloorPlan201` 到 `FloorPlan205`。随机种子是 42。每个场景至少采样 60 个位姿。

目标类别按这个顺序优先选择：Chair、Sofa、Bed、Toilet、Television、Mug、Book。场景里没有这些类别时，再从该场景的非结构物体类别里选择。

可达位置来自 `GetReachablePositions`。朝向尝试 0、90、180、270 度，相机俯仰尝试 -30、0、30 度。采样同时覆盖目标附近、中距离和远距离位姿，避免数据集里只有已经站在目标旁边的状态。

模拟器的可见距离设为 15 米，接近就绪阈值仍是 1.0 米。默认可见距离大约 1.5 米，目标一旦可见就已经很近，无法观察“看得见但还不能接近”的交接错误。

每个状态保存 RGB PNG 和以米为单位的 float32 深度图。深度文件是 `.npy`，文件名包含 `episode_id`。

## 标签

`current_skill_complete = 1`：目标 `visible` 为真。

`next_skill_ready = 1`：目标可见、可交互，并且距离不大于 1.0 米。这是 ready。

`next_skill_ready = 0`：上述条件没有同时满足。这是 not ready。

`premature_handoff = 1`：当前技能已经表面完成，但下一个技能还没有 ready。

`failure_type` 按下面的优先级取第一个成立的原因：

1. `ready`
2. `target_not_visible`
3. `target_visible_but_too_far`
4. `target_visible_but_not_interactable`
5. `target_visible_but_not_ready`

false advance 指预测 `next_skill_ready = 1`，但真实标签是 0。

## 当前实验的范围

当前实验只使用 AI2-THOR。

CloudRendering 需要系统里的 Vulkan loader，以及和当前 NVIDIA 驱动匹配的 GPU ICD。只有 CPU 软件光栅器时，这个 Unity 构建会拒绝设备并退出。

当前实验不使用真实机器人。

当前实验不使用 Matterport3D。

当前实验不使用 R2R。

当前实验不训练大型模型。

## 后续实验

后续实验将训练视觉 Handoff Verifier，用 RGB 和深度图判断下一个技能是否 ready，而不读取模拟器元数据。

后续实验将加入 ProcTHOR，测试这个判断能否跨场景泛化。

## 运行

```bash
cd /home/songhaoxuan/embodied-nav/skill-handoff-nav
bash run_first_experiment.sh
```

脚本使用 `/gluster/envs/users/songhaoxuan/skillnav39/bin/python`。
