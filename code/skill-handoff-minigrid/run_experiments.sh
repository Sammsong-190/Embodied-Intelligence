#!/usr/bin/env bash
# Headless MiniGrid skill-handoff run. Vulkan variables are cleared in this process only.
set -euo pipefail
cd /home/songhaoxuan/embodied-nav/code/skill-handoff-minigrid
unset PYTHONPATH
unset VK_ICD_FILENAMES
unset VK_DRIVER_FILES
unset VK_LAYER_PATH
unset NODEVICE_SELECT
unset SKILLNAV_VULKAN_LIBDIR
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu
export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PYTHONPATH=/home/songhaoxuan/embodied-nav/code/skill-handoff-minigrid/src
PY=/gluster/envs/users/songhaoxuan/skillnav39/bin/python
exec "$PY" -m skill_handoff_minigrid.run_all
