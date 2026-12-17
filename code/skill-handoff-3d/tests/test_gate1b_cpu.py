#!/usr/bin/env python3
"""Pure CPU unit tests for Gate 1B frozen prep (no GPU, no simulator)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
SCRIPT = ROOT / "scripts/gate1b_engineering_batch.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("gate1b_engineering_batch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["gate1b_engineering_batch"] = module
    spec.loader.exec_module(module)
    return module


class Gate1BCPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module()
        cls.spec = cls.mod.load_frozen_spec()

    def test_all_precheck_units(self):
        for name, fn in self.mod.PRECHECK_TESTS:
            with self.subTest(name=name):
                fn(self.spec)


if __name__ == "__main__":
    raise SystemExit(unittest.main())
