#!/usr/bin/env bash
# Gate 3 alone, with no holder on entry. Never release or reserve any memory.
set -euo pipefail
ROOT=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
source "$ROOT/env_local_gpu2.sh"  # shared paths only, no device selection
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export SKILL3D_GPU_INDEX=3 SKILL3D_GPU_UUID=GPU-942a66be-30dd-0550-04cc-821da746d285 SKILL3D_GPU_PCI=00000000:5A:00.0
py="$FLOWER_CONDA_PREFIX/bin/python"
arm=${1:-}
case "$arm" in
  --preflight|align_tau088|smoke_lr|arm1_lr|arm2_hgb|arm3_direct2_lr|arm4_tau0.65) ;;
  *) echo 'expected a Gate 3 protocol arm or --preflight' >&2; exit 2 ;;
esac
mkdir -p logs
exec 9>>logs/gpu3.lock
flock -n 9 || { echo "GPU 3 lock in use" >&2; exit 1; }
gpu() {
  nvidia-smi --id=3 --query-gpu=uuid,pci.bus_id,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ' '
}
no_holder() {
  if tmux has-session -t =hold_gpu3 2>/dev/null; then return 1; fi
  if ps -u "$(id -u)" -o comm=,args= | awk '$1 ~ /python/ && /hold_gpu[.]py|hold_gpu3/ {h=1} END {exit !h}'; then return 1; fi
}
no_holder || { echo "holder present, refusing" >&2; exit 1; }
before=$(gpu)
IFS=, read -r uuid pci used free util <<<"$before"
[[ "$uuid" == "$SKILL3D_GPU_UUID" && "$pci" == "$SKILL3D_GPU_PCI" && "$free" =~ ^[0-9]+$ && "$free" -ge 8192 ]] || {
  echo "GPU 3 identity/free memory check failed: $before" >&2; exit 1;
}
echo "$(date -Is) shared_gpu3 arm=$arm no_holder=true before=$before"
if [[ "$arm" == --preflight ]]; then exit 0; fi
rev=$(git rev-parse HEAD)
out="outputs/gate3_fold0_closedloop/runs/$arm"
mkdir -p "$out"
evidence="$out/wrapper.json"
if [[ -e "$evidence" ]]; then echo 'existing execution evidence, refusing overwrite' >&2; exit 1; fi
finish() {
  status=$?
  trap - EXIT
  export CUDA_VISIBLE_DEVICES=""
  after=$(gpu || true)
  holder_after=false
  if ! no_holder; then holder_after=true; fi
  if [[ "$after" != "$SKILL3D_GPU_UUID,$SKILL3D_GPU_PCI,"* || "$holder_after" != false ]]; then status=1; fi
  printf '{"arm":"%s","git_revision":"%s","exit":%d,"gpu_before":"%s","gpu_after":"%s","holder_before":false,"holder_after":%s,"restore":"not_applicable_no_takeover"}\n' \
    "$arm" "$rev" "$status" "$before" "$after" "$holder_after" > "$evidence.tmp"
  mv "$evidence.tmp" "$evidence"
  echo "$(date -Is) shared_gpu3 exit=$status after=$after holder_after=$holder_after no_takeover=true"
  exit "$status"
}
trap finish EXIT
export CUDA_VISIBLE_DEVICES="$SKILL3D_GPU_UUID" GATE3_SHARED_LOCK_FD=9
# Select by UUID so an ordinal remap cannot target a different physical device.
"$py" -u scripts/gate3_fold0_closedloop.py --gpu-arm "$arm" --workers 4 --dump-snapshots
