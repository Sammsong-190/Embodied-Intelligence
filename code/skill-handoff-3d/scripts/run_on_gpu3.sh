#!/usr/bin/env bash
# Run one command on physical GPU 3, then restore our own holder.
# Must be started from a tmux session other than hold_gpu3.
set -euo pipefail

ROOT=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d
# shellcheck disable=SC1091
# Reuse environment setup only. Device selection below follows the GPU 3 migration.
source "${ROOT}/env_local_gpu2.sh"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
EXPECTED_UUID=GPU-942a66be-30dd-0550-04cc-821da746d285
EXPECTED_PCI=00000000:5A:00.0
LOCK_FILE="${ROOT}/logs/gpu3.lock"
LOG="${ROOT}/logs/run_on_gpu3.log"
HOLD_LOG="${ROOT}/logs/hold_gpu3.log"
PYTHON="${FLOWER_CONDA_PREFIX}/bin/python"
HOLD_SCRIPT="${ROOT}/scripts/hold_gpu.py"

mkdir -p "${ROOT}/logs" "${ROOT}/outputs/audits"
exec 9>"${LOCK_FILE}"
flock -n 9 || { echo "GPU 3 lock is already held: ${LOCK_FILE}" >&2; exit 1; }

TOOK_OVER=0
CLEANED=0
EXPERIMENT_PID=""
HOLDER_PID=""
HOLDER_START=""
DRY_RUN="${SKILL3D_DRY_RUN:-0}"

log() {
  printf '%s %s\n' "$(date -Is)" "$*" | tee -a "${LOG}"
}

gpu_csv() {
  nvidia-smi --id=3 --query-gpu=uuid,pci.bus_id,memory.used,memory.free,utilization.gpu \
    --format=csv,noheader,nounits
}

is_our_holder() {
  local pid="$1" cmd
  [[ -n "${pid}" && -r "/proc/${pid}/cmdline" && -r "/proc/${pid}/environ" ]] || return 1
  # ps truncates at COLUMNS, which hides hold_gpu.py in an 80-column tmux pane.
  cmd=$(tr '\0' ' ' < "/proc/${pid}/cmdline")
  case "${cmd}" in
    *hold_gpu*.py*|*hold_gpu3*)
      if tr '\0' '\n' < "/proc/${pid}/environ" | grep -qx 'CUDA_VISIBLE_DEVICES=3'; then
        printf '%s\n' "${pid}"
        return 0
      fi
      ;;
  esac
  return 1
}

our_holder_pid() {
  tmux has-session -t hold_gpu3 2>/dev/null || return 1
  local pane pid found
  while read -r pane; do
    [[ -n "${pane}" ]] || continue
    if found=$(is_our_holder "${pane}"); then
      printf '%s\n' "${found}"
      return 0
    fi
    while read -r pid; do
      if found=$(is_our_holder "${pid}"); then
        printf '%s\n' "${found}"
        return 0
      fi
    done < <(ps -o pid= --ppid "${pane}" 2>/dev/null || true)
  done < <(tmux list-panes -t hold_gpu3 -F '#{pane_pid}')
  return 1
}

verify_gpu_identity() {
  local line uuid pci
  line=$(gpu_csv | tr -d ' ')
  uuid=${line%%,*}
  pci=$(echo "${line}" | awk -F, '{print $2}')
  if [[ "${uuid}" != "${EXPECTED_UUID}" || "${pci}" != "${EXPECTED_PCI}" ]]; then
    log "GPU 3 identity mismatch uuid=${uuid} pci=${pci}"
    return 1
  fi
  log "GPU 3 uuid=${uuid} pci=${pci}"
}

restore_holder() {
  if [[ "${TOOK_OVER}" != 1 ]]; then
    log "skip_restore reason=not_owner"
    return 0
  fi
  if [[ -n "${EXPERIMENT_PID}" ]] && kill -0 "${EXPERIMENT_PID}" 2>/dev/null; then
    log "skip_restore reason=experiment_still_running pid=${EXPERIMENT_PID}"
    return 0
  fi
  if our_holder_pid >/dev/null 2>&1; then
    log "skip_restore reason=holder_already_present pid=$(our_holder_pid)"
    return 0
  fi
  local free_mib mib
  if [[ -n "${SKILL3D_DRY_FREE_MIB:-}" ]]; then
    free_mib="${SKILL3D_DRY_FREE_MIB}"
  else
    free_mib=$(gpu_csv | awk -F',' '{gsub(/ /,"",$4); print $4}')
  fi
  mib=$("${PYTHON}" "${HOLD_SCRIPT}" --restore-mib "${free_mib}")
  log "restore_calculation free_mib=${free_mib} restore_mib=${mib}"
  if [[ "${mib}" -le 0 ]]; then
    log "skip_restore reason=non_positive restore_mib=${mib}"
    return 0
  fi
  if ! verify_gpu_identity; then
    log "skip_restore reason=gpu_unavailable"
    return 0
  fi
  if [[ "${DRY_RUN}" == 1 || "${SKILL3D_DRY_RUN:-0}" == 1 ]]; then
    log "would_restore_mib=${mib}"
    return 0
  fi
  # The old session often survives after its python child exits. Reuse it so
  # the card is re-occupied immediately instead of skipping the restore.
  local hold_cmd
  hold_cmd="exec env CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE_ORDER=PCI_BUS_ID ${PYTHON} ${HOLD_SCRIPT} ${mib} >> ${HOLD_LOG} 2>&1"
  if tmux has-session -t hold_gpu3 2>/dev/null; then
    tmux new-window -d -t hold_gpu3 -n holder "${hold_cmd}" 9>&-
  else
    tmux new-session -d -s hold_gpu3 "${hold_cmd}" 9>&-
  fi
  local restored="" deadline=$((SECONDS + 20))
  while (( SECONDS <= deadline )); do
    restored=$(our_holder_pid || true)
    if [[ -n "${restored}" ]]; then
      break
    fi
    sleep 1
  done
  local cmdline="missing"
  if [[ -n "${restored}" && -r "/proc/${restored}/cmdline" ]]; then
    cmdline=$(tr '\0' ' ' < "/proc/${restored}/cmdline")
  fi
  log "restored_holder pid=${restored:-missing} mib=${mib} cmdline=${cmdline}"
}

log_restore_evidence() {
  local status="$1"
  local pid="" cmdline="missing" gpu="" apps=""
  pid=$(our_holder_pid || true)
  if [[ -n "${pid}" && -r "/proc/${pid}/cmdline" ]]; then
    cmdline=$(tr '\0' ' ' < "/proc/${pid}/cmdline")
  fi
  gpu=$(gpu_csv | tr -d ' ' || true)
  apps=$(nvidia-smi --id=3 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr '\n' ';' || true)
  log "restore_verify exit=${status} holder_pid=${pid:-missing} cmdline=${cmdline} gpu=${gpu} apps=${apps}"
}

finish() {
  local status="${1:-$?}"
  if [[ "${CLEANED}" == 1 ]]; then
    exit "${status}"
  fi
  CLEANED=1
  if [[ -n "${EXPERIMENT_PID}" ]] && kill -0 "${EXPERIMENT_PID}" 2>/dev/null; then
    kill -TERM "${EXPERIMENT_PID}" 2>/dev/null || true
    wait "${EXPERIMENT_PID}" 2>/dev/null || true
    EXPERIMENT_PID=""
  fi
  restore_holder || true
  log_restore_evidence "${status}"
  exit "${status}"
}

trap 'finish $?' EXIT
trap 'finish 130' INT
trap 'finish 143' TERM

refuse_hold_session() {
  local session
  session=$(tmux display-message -p '#S' 2>/dev/null || true)
  if [[ "${session}" == "hold_gpu3" ]]; then
    log "refusing to run inside the hold_gpu3 tmux session"
    exit 1
  fi
}

takeover_holder() {
  verify_gpu_identity
  HOLDER_PID=$(our_holder_pid)
  HOLDER_START=$(ps -o lstart= -p "${HOLDER_PID}" | sed 's/^ *//')
  local cmd
  cmd=$(tr '\0' ' ' < "/proc/${HOLDER_PID}/cmdline")
  log "verified_holder pid=${HOLDER_PID} start=${HOLDER_START} cmdline=${cmd}"
  local before used
  before=$(gpu_csv | awk -F',' '{gsub(/ /,"",$3); print $3}')
  log "memory_before_release used_mib=${before}"
  kill -TERM "${HOLDER_PID}"
  local deadline=$((SECONDS + 90))
  while kill -0 "${HOLDER_PID}" 2>/dev/null; do
    if (( SECONDS > deadline )); then
      log "holder pid ${HOLDER_PID} did not exit"
      exit 1
    fi
    sleep 1
  done
  TOOK_OVER=1
  deadline=$((SECONDS + 90))
  while (( SECONDS <= deadline )); do
    used=$(gpu_csv | awk -F',' '{gsub(/ /,"",$3); print $3}')
    if (( before - used >= 18000 )); then
      local free apps
      free=$(gpu_csv | awk -F',' '{gsub(/ /,"",$4); print $4}')
      apps=$(nvidia-smi --id=3 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr '\n' ';')
      log "holder_released used_mib=${used} free_mib=${free} background_apps=${apps}"
      return 0
    fi
    sleep 1
  done
  log "holder exited but its memory was not released"
  exit 1
}

drill_exit() {
  local expect="$1"
  local took="$2"
  local free="${3:-}"
  set +e
  (
    # A parenthesized subshell does not run the parent's EXIT trap.
    trap 'finish $?' EXIT
    TOOK_OVER="${took}"
    EXPERIMENT_PID=""
    DRY_RUN=1
    SKILL3D_DRY_RUN=1
    if [[ -n "${free}" ]]; then
      SKILL3D_DRY_FREE_MIB="${free}"
    fi
    our_holder_pid() { return 1; }
    exit "${expect}"
  )
  local status=$?
  set -e
  if [[ "${status}" != "${expect}" ]]; then
    log "dry_run expected exit ${expect}, got ${status}"
    exit 1
  fi
  log "dry_run preserved_exit=${expect}"
}

dry_run() {
  local real_pid real_start marker
  real_pid=$(our_holder_pid)
  real_start=$(ps -o lstart= -p "${real_pid}" | sed 's/^ *//')
  marker="dry_run_marker_$$"
  log "${marker} real_holder pid=${real_pid} start=${real_start}"
  drill_exit 17 0
  drill_exit 23 1 30000
  if ! awk -v marker="${marker}" 'found && /would_restore_mib=20480/ {ok=1} $0 ~ marker {found=1} END {exit !ok}' "${LOG}"; then
    log "dry_run missing would_restore_mib=20480"
    exit 1
  fi
  drill_exit 9 1 1000
  if ! awk -v marker="${marker}" 'found && /skip_restore reason=non_positive/ {ok=1} $0 ~ marker {found=1} END {exit !ok}' "${LOG}"; then
    log "dry_run missing non_positive skip"
    exit 1
  fi
  local after_pid after_start
  after_pid=$(our_holder_pid)
  after_start=$(ps -o lstart= -p "${after_pid}" | sed 's/^ *//')
  if [[ "${after_pid}" != "${real_pid}" || "${after_start}" != "${real_start}" ]]; then
    log "dry_run changed the real holder"
    exit 1
  fi
  log "dry_run holder_unchanged pid=${after_pid}"
  # The successful drill must not fall through into the EXIT trap's second exit.
  CLEANED=1
  trap - EXIT INT TERM
  exit 0
}

if [[ "${1:-}" == "--dry-run" ]]; then
  refuse_hold_session
  dry_run
fi

refuse_hold_session
if [[ "$#" -lt 1 ]]; then
  echo "usage: run_on_gpu3.sh command..." >&2
  exit 1
fi
takeover_holder
export CUDA_VISIBLE_DEVICES=3
export SKILL3D_GPU_INDEX=3
export SKILL3D_GPU_UUID="${EXPECTED_UUID}"
export SKILL3D_GPU_PCI="${EXPECTED_PCI}"
log "starting_experiment cuda_visible_devices=${CUDA_VISIBLE_DEVICES} cmd=$*"
"$@" &
EXPERIMENT_PID=$!
set +e
wait "${EXPERIMENT_PID}"
status=$?
set -e
EXPERIMENT_PID=""
log "experiment_exit=${status}"
exit "${status}"
