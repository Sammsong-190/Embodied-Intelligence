# Reproduce

Remote user `songhaoxuan`, interpreter below. Vulkan variables are cleared only inside this process.

```bash
cd /home/songhaoxuan/embodied-nav/code/skill-handoff-minigrid
bash run_experiments.sh
```

Executable: `/gluster/envs/users/songhaoxuan/skillnav39/bin/python3.9`
Version: `3.9.25`

The script runs the headless reset/step check, the native audit, the masked same-frame pair, and the boundary comparison.
Protocol file `outputs/exp3_protocol.json` is written before any classifier is fit.
