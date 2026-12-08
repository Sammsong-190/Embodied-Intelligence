#!/usr/bin/env bash
# CPU-only network trace of processor construction, FLOWER load, and one forward.
# Does not stop hold_gpu2 and does not select a GPU.
set -euo pipefail

ROOT=/home/songhaoxuan/embodied-nav/code/skill-handoff-3d
# shellcheck disable=SC1091
source "${ROOT}/env_local_gpu2.sh"
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=offline
export HF_MODULES_CACHE=/home/songhaoxuan/.cache/huggingface/modules
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

LOG="${ROOT}/logs/weight_load_network.strace"
SUMMARY="${ROOT}/outputs/audits/weight_load_strace.json"
mkdir -p "${ROOT}/logs" "${ROOT}/outputs/audits" "${HF_MODULES_CACHE}"

"${FLOWER_CONDA_PREFIX}/bin/python" -c 'import os,sys; sys.exit(0 if os.environ.get("CUDA_VISIBLE_DEVICES")=="" else 1)'
strace -f -e trace=network -o "${LOG}" \
  "${FLOWER_CONDA_PREFIX}/bin/python" "${ROOT}/scripts/audit_weight_load.py"

"${FLOWER_CONDA_PREFIX}/bin/python" - "${LOG}" "${SUMMARY}" << 'PY'
import json
import re
import sys

log_path, summary_path = sys.argv[1], sys.argv[2]
connects = []
pattern = re.compile(r"connect\((.*sa_family=AF_INET6?.*)")
for line in open(log_path, "r", errors="replace"):
    if "sa_family=AF_INET" not in line or "connect(" not in line:
        continue
    match = pattern.search(line)
    if match is None:
        continue
    text = match.group(0)
    external = "127." not in text and "inet_addr(\"0.0.0.0\")" not in text and "::1" not in text
    connects.append({"call": text[:400], "external": external})
summary = {
    "strace_log": log_path,
    "ipv4_ipv6_connect_attempts": len(connects),
    "external_ipv4_ipv6_connect_attempts": sum(item["external"] for item in connects),
    "connects": connects,
}
with open(summary_path, "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)
    handle.write("\n")
print(json.dumps({k: summary[k] for k in summary if k != "connects"}, indent=2))
if summary["external_ipv4_ipv6_connect_attempts"] != 0:
    raise SystemExit(1)
PY
