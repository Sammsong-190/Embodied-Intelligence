#!/usr/bin/env python3
"""Unit tests for Gate 1B real-loop helpers and GPU-entry gates (no Mesa / no FLOWER load)."""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
SCRIPT = ROOT / "scripts/gate1b_real_loop.py"
ENG = ROOT / "scripts/gate1b_engineering_batch.py"
PREP = ROOT / "scripts/gate1b_4chain_gpu_prep.py"
BATCH = ROOT / "scripts/gate1b_4chain_gpu_batch.py"


def _load(path: Path, name: str):
    # Keep unit tests on CPU; never initialize CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    # Ensure scripts/ is importable for sibling imports inside modules.
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    spec.loader.exec_module(mod)
    return mod


class Gate1BRealLoopUnit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = _load(SCRIPT, "gate1b_real_loop")
        cls.eng = _load(ENG, "gate1b_engineering_batch")
        cls.prep = _load(PREP, "gate1b_4chain_gpu_prep")
        cls.batch = _load(BATCH, "gate1b_4chain_gpu_batch")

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

    def test_gpu_refuses_without_confirm(self):
        code = self.prep.refuse_gpu("refusing --gpu without --confirm-gpu3-4chain")
        self.assertEqual(code, 2)
        with self.assertRaises(self.prep.GpuAuthError):
            self.prep.authorize_gpu_entry(confirm=False)

    def test_gpu_refuses_wrong_card(self):
        env = {
            "CUDA_VISIBLE_DEVICES": "0",
            "SKILL3D_GPU_INDEX": "0",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            with self.assertRaises(self.prep.GpuAuthError) as ctx:
                self.prep.check_gpu3_env_or_raise()
            self.assertIn("CUDA_VISIBLE_DEVICES", str(ctx.exception))

    def test_gpu_refuses_code_dirty(self):
        assets = {
            "cfg": {"status": {"gate1_started": False, "gate1b_started": False}},
            "four": [],
            "sealed": {},
            "train": {},
            "hashes": {},
            "frozen": {},
        }
        with mock.patch("smoke_flower_calvin.code_dirty", return_value=("deadbeef", [" M code/skill-handoff-3d/scripts/x.py"])):
            with self.assertRaises(self.prep.GpuAuthError) as ctx:
                self.prep.check_preflight_or_raise(assets)
            self.assertIn("code_dirty", str(ctx.exception))

    def test_sealed_mismatch_aborts_hard(self):
        bad = [
            {"match": True, "t_phys": 10, "rebuilt_sha256": "a", "sealed_sha256": "a"},
            {"match": False, "t_phys": 20, "rebuilt_sha256": "b", "sealed_sha256": "c"},
        ]
        with self.assertRaises(RuntimeError) as ctx:
            self.loop.hard_assert_sealed_command_match(bad, context="unit")
        self.assertIn("sealed_command_match failed", str(ctx.exception))

        # verify_sealed_match_on_gpu must not proceed past a flower mismatch.
        class BoomSession:
            pass

        class BoomPolicy:
            pass

        class BoomDetector:
            pass

        with mock.patch.object(
            self.loop,
            "rebuild_flower_along_replay",
            return_value={
                "comparisons": bad,
                "all_matched": False,
                "raw": {"rgb": {"rgb_static": __import__("numpy").zeros((2, 2, 3), dtype="uint8"),
                                  "rgb_gripper": __import__("numpy").zeros((2, 2, 3), dtype="uint8")}},
            },
        ):
            with self.assertRaises(RuntimeError) as ctx2:
                self.loop.verify_sealed_match_on_gpu(
                    BoomSession(), BoomPolicy(), BoomDetector(), official=None,
                    sealed={
                        "chain_id": "x",
                        "subtasks": [{"blocks": [{"t_phys": 20, "rgb_static_sha256": "z",
                                                   "rgb_gripper_sha256": "z", "detector_score": 0.1}]}],
                    },
                    subtask_index=0,
                    t_cand=20,
                )
            self.assertIn("sealed_command_match failed", str(ctx2.exception))

    def test_seven_arm_stub_scheduler_complete(self):
        cand = {"t_phys": 40, "t_det": 40, "subtask_index": 1}
        out = self.batch.expand_seven_arms_stub(cand, n_subtasks=5)
        self.assertEqual(out["primary_arm_count"], 7)
        self.assertEqual(out["diagnostic_arm"], "peek_and_stay")
        self.assertEqual(out["stop_mode"], "local_two_stage")
        for arm in self.eng.SEVEN_ARMS:
            self.assertIn(arm, out["arms"])
            rec = out["arms"][arm]
            self.assertIn("termination", rec)
            self.assertIn("t_phys", rec)
            self.assertFalse(rec["decision_used_oracle"])
        stay = out["arms"]["peek_and_stay"]
        self.assertTrue(stay["diagnostic_only"])
        self.assertEqual(stay["physical_steps"], 5)
        # handoff arms must expose local_two_stage switch semantics
        self.assertTrue(out["arms"]["direct_handoff"]["termination"]["ran_next_subtask"])
        self.assertTrue(out["arms"]["peek_handoff"]["termination"]["ran_next_subtask"])
        # 360 tail path: force near-limit candidate
        near = self.batch.expand_seven_arms_stub({"t_phys": 355, "subtask_index": 0}, n_subtasks=5)
        cont = near["arms"]["direct_continue"]
        self.assertTrue(cont["truncated_by_360"] or cont["tail_physical_steps"] >= 0)
        self.assertIn("termination", cont)


if __name__ == "__main__":
    raise SystemExit(unittest.main())
