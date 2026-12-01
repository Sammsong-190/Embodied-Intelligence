#!/usr/bin/env bash
# First skill-handoff experiment: dataset generation and rule baselines.
set -euo pipefail

cd /home/songhaoxuan/embodied-nav/skill-handoff-nav

PYTHON_BIN=/gluster/envs/users/songhaoxuan/skillnav39/bin/python
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu
export PYTHONUNBUFFERED=1

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Expected interpreter is missing: ${PYTHON_BIN}" >&2
  exit 1
fi

"${PYTHON_BIN}" - <<'PY'
import sys
print("python:", sys.version)
print("executable:", sys.executable)
if not sys.version.startswith("3.9"):
    raise SystemExit("skillnav39 must be Python 3.9")
if not sys.executable.startswith("/gluster/envs/users/songhaoxuan/skillnav39/"):
    raise SystemExit("refusing to run outside skillnav39")
PY

mkdir -p outputs/dataset/rgb outputs/dataset/depth outputs/metrics outputs/figures

# Cleared PYTHONPATH above. Running from src puts only this project on sys.path.
(
  cd /home/songhaoxuan/embodied-nav/skill-handoff-nav/src
  "${PYTHON_BIN}" -m skill_handoff_nav.generate_handoff_dataset
  "${PYTHON_BIN}" -m skill_handoff_nav.evaluate_rule_baselines
)

echo "results:"
echo "  outputs/dataset/handoff_states.jsonl"
echo "  outputs/metrics/first_experiment_metrics.json"
echo "  outputs/metrics/first_experiment_metrics.csv"
echo "  outputs/figures/"

"${PYTHON_BIN}" - <<'PY'
import json
from pathlib import Path

metrics = json.loads(Path("outputs/metrics/first_experiment_metrics.json").read_text(encoding="utf-8"))
print("sample_count:", metrics["sample_count"])
print("current_skill_complete_count:", metrics["current_skill_complete_count"])
print("next_skill_ready_count:", metrics["next_skill_ready_count"])
print("premature_handoff_count:", metrics["premature_handoff_count"])
print("premature_handoff_rate:", metrics["premature_handoff_rate"])
print("completion_only_accuracy:", metrics["completion_only_accuracy"])
print("completion_only_false_advance_rate:", metrics["completion_only_false_advance_rate"])
print("handoff_aware_accuracy:", metrics["handoff_aware_accuracy"])
print("handoff_aware_false_advance_rate:", metrics["handoff_aware_false_advance_rate"])
print("false_advance_rate_by_scene:")
for scene, row in metrics["metrics_by_scene"].items():
    print(
        f"  {scene}: completion_only={row['completion_only_false_advance_rate']:.4f} "
        f"handoff_aware={row['handoff_aware_false_advance_rate']:.4f}"
    )
print("failure_type_counts:")
for name, count in metrics["failure_type_counts"].items():
    print(f"  {name}: {count}")
print("output_dir: /home/songhaoxuan/embodied-nav/skill-handoff-nav/outputs")
PY
