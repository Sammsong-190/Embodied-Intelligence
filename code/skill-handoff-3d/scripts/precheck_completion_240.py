#!/usr/bin/env python3
"""CPU-only deployment contract tests, without independent acceptance payloads."""
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
import torch
from smoke_flower_calvin import _holder_pids
from train_completion_240 import source_hashes, _write, now


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_available():
        raise RuntimeError('deployment CPU precheck requires CUDA_VISIBLE_DEVICES empty')
    before = list(_holder_pids())
    start = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern='test*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = list(_holder_pids())
    report = dict(passed=result.wasSuccessful() and before == after, tests_run=result.testsRun,
                  failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), cuda_available=torch.cuda.is_available(),
                  holders_before=before, holders_after=after, holder_unchanged=before == after,
                  source_sha256=source_hashes(), elapsed_seconds=time.perf_counter()-start,
                  independent_acceptance_payloads_read=False, sealed_160_199_touched=False,
                  reserve_360_412_touched=False, gate1_started=False, completed_at_utc=now())
    _write(ROOT/'outputs/calib_200_299/deployment_cpu_precheck.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
