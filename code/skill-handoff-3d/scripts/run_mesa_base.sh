#!/usr/bin/env bash
# Sequential Mesa base checks. Invoked by scripts/run_on_gpu2.sh so the holder
# stays down until both finishes, then that script restores it.
set +e
ROOT=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d
cd "${ROOT}"
PY=/home/songhaoxuan/envs/flower_calvin/bin/python
"${PY}" -u scripts/smoke_flower_calvin.py --mesa-ref24
ref24=$?
"${PY}" -u scripts/audit_mesa_replay_4.py
replay4=$?
echo "mesa_base_exit ref24=${ref24} replay4=${replay4}"
if [[ "${ref24}" -ne 0 || "${replay4}" -ne 0 ]]; then
  exit 1
fi
exit 0
