#!/usr/bin/env bash
# Start training as soon as all 60 new development chains have durable markers.
set -euo pipefail
cd /home/songhaoxuan/embodied-nav/code/skill-handoff-3d
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/home/songhaoxuan/envs/flower_calvin/bin/python
OUT=outputs/calib_100_199
exec 8>logs/spatial_completion.lock
flock -n 8
if [[ ! -e "$OUT/detector/lock.json" ]]; then
    "$PY" -u - <<'PY'
import json
import time
from pathlib import Path

root = Path('outputs/calib_100_199')
ids = json.loads((root / 'cpu_precheck.json').read_text())['chain_ids'][:60]
assert len(set(ids)) == 60
last = None
while True:
    ready = sum((root / 'chains' / cid / 'COMPLETE').is_file() for cid in ids)
    if ready != last:
        print(time.strftime('%FT%T%z'), 'development extension ready', ready, '/ 60')
        last = ready
    if ready == 60:
        break
    if (root / 'collection_summary.json').exists():
        raise RuntimeError('collector finished with missing development chains')
    time.sleep(30)
PY
    "$PY" -u scripts/train_spatial_completion.py train
fi
while [[ ! -f "$OUT/collection_summary.json" ]]; do
    sleep 30
done
if [[ ! -f "$OUT/detector/evaluation.json" ]]; then
    "$PY" -u scripts/train_spatial_completion.py evaluate
fi
