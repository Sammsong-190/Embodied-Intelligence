#!/usr/bin/env bash
# Frozen local environment for code/skill-handoff-3d.
# Source this file before any conda, pip, Hugging Face, or CALVIN command.
# Do not use sudo. Do not read or write /gluster/envs/users/songhaoxuan.
# Physical GPU policy: only GPU 2, and only after hold_gpu2 is stopped.
# Inside that process the visible device is cuda:0.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "source this file: source ${BASH_SOURCE[0]}" >&2
  exit 1
fi

export CONDA_PKGS_DIRS=/home/songhaoxuan/.conda_pkgs
export CONDA_ENVS_DIRS=/home/songhaoxuan/envs
export CONDARC=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/condarc.local
export PIP_CACHE_DIR=/home/songhaoxuan/.cache/pip
export HF_HOME=/home/songhaoxuan/.cache/huggingface
export HUGGINGFACE_HUB_CACHE=/home/songhaoxuan/.cache/huggingface/hub
export TRANSFORMERS_CACHE=/home/songhaoxuan/.cache/huggingface/transformers
export TORCH_HOME=/home/songhaoxuan/.cache/torch
export TMPDIR=/home/songhaoxuan/.tmp
export TEMP=/home/songhaoxuan/.tmp
export TMP=/home/songhaoxuan/.tmp
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0
# Weights are already on local disk. These must be set before transformers
# or huggingface_hub is imported. This file does not stop hold_gpu2.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_MODULES_CACHE=/home/songhaoxuan/.cache/huggingface/modules
export WANDB_MODE=offline
export WANDB_DIR=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/logs/wandb
export PYTHONNOUSERSITE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CONDA_PLUGINS_AUTO_ACCEPT_TOS=true

export FLOWER_CONDA_PREFIX=/home/songhaoxuan/envs/flower_calvin
export FLOWER_CALVIN_ROOT=/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin
export CALVIN_ENV_ROOT="${FLOWER_CALVIN_ROOT}/calvin_env"
export CALVIN_ROOT="${FLOWER_CALVIN_ROOT}/calvin"
export SKILL_HANDOFF_3D_ROOT=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d
export CALVIN_DATA_ROOT=/home/songhaoxuan/embodied-nav/data/calvin
export CALVIN_DEBUG_ROOT=/home/songhaoxuan/embodied-nav/data/calvin/calvin_debug_dataset
export PYTHONPATH="${SKILL_HANDOFF_3D_ROOT}/src:${FLOWER_CALVIN_ROOT}:${CALVIN_ENV_ROOT}:${CALVIN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# ~/.condarc still lists the gluster prefixes, and conda merges $CONDARC with it.
# Conda commands therefore run with HOME pointed at this sandbox so the gluster
# condarc is not on the search path. The real home directory is unchanged for git.
export SKILL3D_CONDA_HOME=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/.conda_home

mkdir -p \
  "${CONDA_PKGS_DIRS}" \
  "${CONDA_ENVS_DIRS}" \
  "${PIP_CACHE_DIR}" \
  "${HF_HOME}" \
  "${TORCH_HOME}" \
  "${TMPDIR}" \
  "${CALVIN_DATA_ROOT}" \
  "${SKILL_HANDOFF_3D_ROOT}/logs" \
  "${SKILL_HANDOFF_3D_ROOT}/outputs" \
  "${SKILL3D_CONDA_HOME}/.config" \
  "${SKILL3D_CONDA_HOME}/.conda" \
  "${HF_MODULES_CACHE}" \
  "${WANDB_DIR}"
cp -f "${CONDARC}" "${SKILL3D_CONDA_HOME}/.condarc"

# Drop gluster entries from PATH. Leaving them makes every command lookup stat
# /gluster/envs/users/songhaoxuan, which is forbidden and currently EACCES.
_skill3d_path=""
IFS=':' read -r -a _skill3d_parts <<< "${PATH}"
for _skill3d_part in "${_skill3d_parts[@]}"; do
  [[ -z "${_skill3d_part}" ]] && continue
  [[ "${_skill3d_part}" == /gluster/* ]] && continue
  case ":${_skill3d_path}:" in
    *":${_skill3d_part}:"*) continue ;;
  esac
  _skill3d_path="${_skill3d_path:+${_skill3d_path}:}${_skill3d_part}"
done
export PATH="${_skill3d_path}"
unset _skill3d_path _skill3d_parts _skill3d_part

skill3d_conda() {
  env \
    HOME="${SKILL3D_CONDA_HOME}" \
    XDG_CONFIG_HOME="${SKILL3D_CONDA_HOME}/.config" \
    CONDARC="${CONDARC}" \
    CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS}" \
    CONDA_ENVS_DIRS="${CONDA_ENVS_DIRS}" \
    TMPDIR="${TMPDIR}" \
    TEMP="${TEMP}" \
    TMP="${TMP}" \
    PYTHONNOUSERSITE=1 \
    CONDA_PLUGINS_AUTO_ACCEPT_TOS=true \
    PATH="${PATH}" \
    /opt/miniconda3/bin/conda "$@"
}

# This file never selects a GPU. Script 1 stays on CPU with CUDA hidden.
# Script 2 runs in its own tmux session, stops only the verified hold_gpu2
# python child, exports CUDA_VISIBLE_DEVICES=2, and re-occupies after it exits.
