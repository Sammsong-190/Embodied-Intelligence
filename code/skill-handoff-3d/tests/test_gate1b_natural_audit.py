#!/usr/bin/env python3
"""Pure-CPU tests for Natural 100 audit / truncated-sequence impact scan."""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
AUDIT = ROOT / "scripts/audit_gate1b_natural_100.py"


def _load():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    scripts = str(ROOT / "scripts")
    src = str(ROOT / "src")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    if src not in sys.path:
        sys.path.insert(0, src)
    spec = importlib.util.spec_from_file_location("audit_gate1b_natural_100", AUDIT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["audit_gate1b_natural_100"] = mod
    spec.loader.exec_module(mod)
    return mod


class Natural100AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = _load()

    def test_self_test_and_no_cuda(self):
        self.assertEqual(self.audit.self_test(), 0)
        import torch
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        self.assertFalse(torch.cuda.is_initialized())

    def test_affected_predicate(self):
        sealed = {"subtasks": [0, 1, 2, 3], "sequence": [0, 1, 2, 3, 4]}
        self.assertTrue(self.audit.is_affected(sealed, 3))
        self.assertFalse(self.audit.is_affected(sealed, 2))
        sealed2 = {"subtasks": [0, 1, 2, 3, 4], "sequence": [0, 1, 2, 3, 4]}
        self.assertFalse(self.audit.is_affected(sealed2, 4))


if __name__ == "__main__":
    raise SystemExit(unittest.main())
