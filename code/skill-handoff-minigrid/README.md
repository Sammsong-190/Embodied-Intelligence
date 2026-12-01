# MiniGrid 技能交接

在 `skillnav39`（Python 3.9、NumPy 1.24.4）里比较 NavigateTo 之后的 PickUp 和 UnlockDoor。观测是 CPU 上的结构化格子，不启动显示器，也不使用 AI2-THOR。

复现：

```bash
cd /home/songhaoxuan/embodied-nav/code/skill-handoff-minigrid
bash run_experiments.sh
```

安装只通过 `skillnav39/bin/python -m pip`，并使用 `constraints-preinstall.txt` 锁住已有的 NumPy、scikit-learn 和 ai2thor。协议写在 `outputs/exp3_protocol.json`，分类器拟合之前生成。
