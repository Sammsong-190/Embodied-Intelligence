#!/usr/bin/env python3
"""Unit tests for Gate 1B real-loop helpers (no Mesa / no FLOWER load)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
SCRIPT = ROOT / "scripts/gate1b_real_loop.py"
ENG = ROOT / "scripts/gate1b_engineering_batch.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Gate1BRealLoopUnit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = _load(SCRIPT, "gate1b_real_loop")
        cls.eng = _load(ENG, "gate1b_engineering_batch")

    def test_handoff_both_arms(self):
        mid_d = self.loop.terminate_local_two_stage("direct_handoff", 1, 5, True, 40, False)
        mid_p = self.loop.terminate_local_two_stage("peek_handoff", 1, 5, True, 50, False)
        last_d = self.loop.terminate_local_two_stage("direct_handoff", 4, 5, True, 40, False)
        last_p = self.loop.terminate_local_two_stage("peek_handoff", 4, 5, True, 50, False)
        self.assertTrue(mid_d["ran_next_subtask"])
        self.assertTrue(mid_p["ran_next_subtask"])
        self.assertFalse(last_d["ran_next_subtask"])
        self.assertFalse(last_p["ran_next_subtask"])
        self.assertEqual(mid_d["termination_reason"], "switched_to_next_subtask")
        self.assertEqual(last_p["termination_reason"], "last_subtask_handoff_stop")

    def test_blind_construction_strip(self):
        peek = {"x": 1}
        deriv = {"y": 2}
        blind = self.loop.blind_package(peek, {"r": 3}, deriv)
        informed = self.loop.informed_package(peek, {"r": 3}, deriv)
        peek["x"] = 99
        self.assertIsNone(blind["I_peek"])
        self.assertIsNone(blind["I_peek_derivatives"])
        self.assertIsNotNone(informed["I_peek"])
        self.assertEqual(blind["I_return"], {"r": 3})

    def test_oracle_guard(self):
        def ok(row):
            return row["score"]

        self.assertEqual(self.loop.assert_oracle_not_read_online(ok, {"score": 1.2, "oracle_last": True}), 1.2)
        with self.assertRaises(RuntimeError):
            self.loop.assert_oracle_not_read_online(lambda r: r.get("oracle_last"), {"score": 0.1, "oracle_last": True})

    def test_tail_and_eng_handoff(self):
        spec = self.eng.load_frozen_spec()
        self.eng.test_16_handoff_stop_conditions(spec)
        self.eng.test_17_tail_physical_steps(spec)

    def test_seven_arms_constant(self):
        self.assertEqual(list(self.eng.SEVEN_ARMS), [
            "direct_continue", "direct_handoff", "direct_repair",
            "shared_peek_prefix", "peek_continue", "peek_handoff", "peek_repair",
        ])
        self.assertEqual(self.eng.DIAGNOSTIC_ARM, "peek_and_stay")


if __name__ == "__main__":
    raise SystemExit(unittest.main())
