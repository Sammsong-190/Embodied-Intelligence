#!/usr/bin/env bash
# 100-chain Train-Calib collection at 4x4. Invoked by scripts/run_on_gpu2.sh.
set +e
ROOT=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d
cd "${ROOT}"
PY=/home/songhaoxuan/envs/flower_calvin/bin/python
"${PY}" -u scripts/collect_train_calib_100.py --gpu
exit $?
