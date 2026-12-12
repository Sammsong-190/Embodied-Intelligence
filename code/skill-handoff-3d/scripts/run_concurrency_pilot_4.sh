#!/usr/bin/env bash
# 1x8, then 2x4, then 4x4. Invoked by scripts/run_on_gpu2.sh.
set +e
ROOT=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d
cd "${ROOT}"
PY=/home/songhaoxuan/envs/flower_calvin/bin/python
"${PY}" -u scripts/pilot_mesa_concurrency_4.py --gpu
exit $?
