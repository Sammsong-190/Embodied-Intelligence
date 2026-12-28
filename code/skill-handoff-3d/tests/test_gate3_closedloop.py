"""CPU tests for Gate 3 closed-loop arbitration. No simulator."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from gate3_closedloop.contract import DIRECT_ARMS, ArmPrediction, BoundaryObservation
from gate3_closedloop.fsm import BoundaryArbiterFSM
from gate3_closedloop.isolation import assert_train_eval_disjoint, load_fold_plan
from gate3_closedloop import oracle_guard
from gate3_closedloop.scorers import DetectorThresholdScorer


def block(t, score):
    first = t == 10
    return {
        "detector_score": float(score),
        "detector_first_trigger": bool(score >= 0.88 and first),
        "t_phys": t,
        "t_det": t,
        "tcp_pos": [0.1, 0.2, 0.3],
        "tcp_orn": [0.0, 0.1, 0.2],
        "delta_tcp_pos_prev_m": None if first else [0.0, 0.0, 0.0],
        "delta_tcp_orn_prev_rad": None if first else [0.0, 0.0, 0.0],
        "gripper_cmd_last": 1.0,
        "static_grid_l1_start": 0.0,
        "static_grid_l1_prev": None if first else 0.0,
        "gripper_grid_l1_start": 0.0,
        "gripper_grid_l1_prev": None if first else 0.0,
    }


def make_obs(score, t=40, remaining=None, stalled=False, subtask=1):
    remaining = (360 - t) if remaining is None else remaining
    blocks = [block(10, 0.1)]
    if t > 10:
        blocks.append(block(t, score))
        blocks[0] = block(10, 0.1)
    else:
        blocks = [block(10, score)]
    record = {
        "task_name": "lift_red_block_table",
        "subtask_index": subtask,
        "is_last_subtask": subtask == 4,
        "t_phys": t if t >= 10 else 10,
        "prefix_blocks": blocks if t >= 10 else [block(10, score)],
    }
    return BoundaryObservation(
        task_name="lift_red_block_table",
        subtask_idx=subtask,
        is_last_subtask=subtask == 4,
        t_phys=t,
        remaining_steps=remaining,
        detector_score=float(score),
        is_stalled=stalled,
        trigger_reason="test",
        interventions_used=0,
        repairs_used=0,
        prefix_blocks=record["prefix_blocks"],
        feature_record=record,
    )


class FixedScorer:
    def __init__(self, arm, repair_ok=True):
        self.arm = arm
        self.repair_ok = repair_ok
        self.calls = 0

    def score_arms(self, obs):
        self.calls += 1
        p = {name: 0.0 for name in DIRECT_ARMS}
        p[self.arm] = 1.0
        if not self.repair_ok:
            p["direct_repair"] = 0.0
        return ArmPrediction(p_joint=p, metadata={"test": True})


class TestFSM(unittest.TestCase):
    def test_low_score_continue_does_not_spend_budget(self):
        fsm = BoundaryArbiterFSM(FixedScorer("direct_continue"))
        decision = fsm.decide(make_obs(0.50, t=40))
        self.assertEqual(decision.kind, "continue")
        self.assertEqual(fsm.interventions_used, 0)
        self.assertEqual(fsm.query_cooldown_left, 6)

    def test_high_score_preempts_low_cooldown(self):
        fsm = BoundaryArbiterFSM(FixedScorer("direct_continue"))
        fsm.decide(make_obs(0.50, t=40))
        self.assertEqual(fsm.query_cooldown_left, 6)
        fsm.scorer = FixedScorer("direct_handoff")
        decision = fsm.decide(make_obs(0.90, t=50))
        self.assertEqual(decision.kind, "handoff")
        self.assertEqual(decision.priority, "P2")
        self.assertTrue(decision.queried)

    def test_tau_high_unconditional_handoff(self):
        scorer = FixedScorer("direct_continue")
        fsm = BoundaryArbiterFSM(scorer)
        decision = fsm.decide(make_obs(0.98, t=40))
        self.assertEqual(decision.kind, "handoff")
        self.assertEqual(decision.priority, "P0")
        self.assertEqual(scorer.calls, 0)

    def test_suppress_window_not_hijacked_by_default_088(self):
        fsm = BoundaryArbiterFSM(FixedScorer("direct_continue"))
        first = fsm.decide(make_obs(0.90, t=40))
        self.assertEqual(first.reason, "suppress_088")
        self.assertEqual(fsm.interventions_used, 1)
        held = fsm.decide(make_obs(0.91, t=50))
        self.assertEqual(held.kind, "continue")
        self.assertEqual(held.reason, "suppress_hold")
        self.assertFalse(held.queried)

    def test_rearm_after_dip_requeries(self):
        scorer = FixedScorer("direct_continue")
        fsm = BoundaryArbiterFSM(scorer)
        fsm.decide(make_obs(0.90, t=40))
        dip = fsm.decide(make_obs(0.50, t=50))
        self.assertEqual(dip.reason, "suppress_hold")
        self.assertTrue(fsm.has_dipped)
        again = fsm.decide(make_obs(0.91, t=60))
        self.assertTrue(again.queried)
        self.assertEqual(again.priority, "P2")

    def test_suppress_exhaust_and_full_budget_returns_to_088(self):
        fsm = BoundaryArbiterFSM(FixedScorer("direct_continue"))
        fsm.decide(make_obs(0.90, t=40))
        t = 50
        while fsm.interventions_used < 2:
            decision = fsm.decide(make_obs(0.91, t=t))
            t += 10
            self.assertLess(t, 200)
        self.assertEqual(decision.reason, "suppress_088")
        held = None
        while held is None or held.kind != "handoff":
            held = fsm.decide(make_obs(0.91, t=t))
            t += 10
            self.assertLess(t, 280)
        self.assertTrue(held.returned_to_default_088)
        self.assertEqual(fsm.interventions_used, 2)

    def test_repair_masked_by_budget_and_remaining(self):
        fsm = BoundaryArbiterFSM(FixedScorer("direct_repair"))
        fsm.repairs_used = 1
        decision = fsm.decide(make_obs(0.50, t=40))
        self.assertNotEqual(decision.arm, "direct_repair")
        fsm = BoundaryArbiterFSM(FixedScorer("direct_repair"))
        decision = fsm.decide(make_obs(0.50, t=340, remaining=20))
        self.assertNotEqual(decision.kind, "repair")

    def test_repair_finish_clears_cooldown(self):
        fsm = BoundaryArbiterFSM(FixedScorer("direct_repair"))
        decision = fsm.decide(make_obs(0.50, t=40))
        self.assertEqual(decision.kind, "repair")
        fsm.on_repair_finished(False)
        self.assertEqual(fsm.query_cooldown_left, 6)
        self.assertTrue(fsm.trigger_armed)

    def test_last_subtask_index_recorded(self):
        obs = make_obs(0.99, t=40, subtask=4)
        self.assertTrue(obs.is_last_subtask)
        fsm = BoundaryArbiterFSM(DetectorThresholdScorer(0.88))
        decision = fsm.decide(obs)
        self.assertEqual(decision.kind, "handoff")
        self.assertEqual(obs.subtask_idx, 4)

    def test_online_oracle_read_raises(self):
        oracle_guard._EVAL = False
        with self.assertRaises(RuntimeError):
            oracle_guard._check("oracle.get_task_info")
        with oracle_guard.eval_only_oracle_context():
            oracle_guard._check("oracle.get_task_info")

    def test_step_cap_times_out(self):
        fsm = BoundaryArbiterFSM(FixedScorer("direct_continue"))
        decision = fsm.decide(make_obs(0.2, t=360))
        self.assertEqual(decision.kind, "timeout")


class TestIsolationAndParity(unittest.TestCase):
    def test_fold0_is_official_and_disjoint(self):
        plan = load_fold_plan()
        self.assertEqual(len(plan["fold0"]), 59)
        assert_train_eval_disjoint(plan["train_chains"], plan["fold0"])
        self.assertEqual(len(plan["natural_fold0"]), 21)
        self.assertEqual(len(plan["directed_nonoverlap_fold0"]), 38)

    def test_offline_to_online_parity(self):
        if os.environ.get("GATE3_SKIP_PARITY") == "1":
            self.skipTest("parity fitted separately")
        from gate3_closedloop.models import fit_fold0_family, parity_against_archive, save_bundle
        plan = load_fold_plan()
        lr = fit_fold0_family("lr", plan)
        save_bundle(lr, "fold0_no_peek_lr")
        lr_rep = parity_against_archive(lr, plan)
        self.assertTrue(lr_rep["passed"], lr_rep)
        self.assertLess(lr_rep["max_abs_diff"], 1e-6)
        self.assertEqual(set(lr.train_chains) & set(plan["fold0"]), set())
        hgb = fit_fold0_family("hgb", plan)
        save_bundle(hgb, "fold0_no_peek_hgb")
        hgb_rep = parity_against_archive(hgb, plan)
        self.assertTrue(hgb_rep["passed"], hgb_rep)
        self.assertEqual(hgb_rep["action_mismatch"], 0)


if __name__ == "__main__":
    unittest.main()
