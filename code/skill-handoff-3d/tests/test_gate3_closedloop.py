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

    def test_online_oracle_read_raises_and_eval_context_restores(self):
        with self.assertRaises(RuntimeError):
            oracle_guard._check("oracle.get_task_info")
        with oracle_guard.eval_only_oracle_context():
            oracle_guard._check("oracle.get_task_info")
        with self.assertRaises(RuntimeError):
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
        import tempfile
        from gate3_closedloop.models import fit_fold0_family, parity_against_archive, save_bundle
        plan = load_fold_plan()
        lr = fit_fold0_family("lr", plan)
        with tempfile.TemporaryDirectory(prefix="gate3_test_models_") as tmpdir:
            save_bundle(lr, "fold0_no_peek_lr", directory=tmpdir)
        lr_rep = parity_against_archive(lr, plan)
        self.assertTrue(lr_rep["passed"], lr_rep)
        self.assertLess(lr_rep["max_abs_diff"], 1e-6)
        self.assertEqual(set(lr.train_chains) & set(plan["fold0"]), set())
        hgb = fit_fold0_family("hgb", plan)
        with tempfile.TemporaryDirectory(prefix="gate3_test_models_") as tmpdir:
            save_bundle(hgb, "fold0_no_peek_hgb", directory=tmpdir)
        hgb_rep = parity_against_archive(hgb, plan)
        self.assertTrue(hgb_rep["passed"], hgb_rep)
        self.assertEqual(hgb_rep["action_mismatch"], 0)


class TestDeferredWorker(unittest.TestCase):
    class FakeEnv:
        def __init__(self):
            self.steps = 0
            self.cid = 0

        def get_info(self):
            return {"step": self.steps}

        def get_obs(self):
            return {"rgb_obs": {"rgb_static": np.zeros((200, 200, 3), np.uint8),
                                "rgb_gripper": np.zeros((84, 84, 3), np.uint8)}}

        def reset(self, **kwargs):
            self.steps = 0

        def step(self, command):
            self.steps += 1
            return self.get_obs(), 0.0, False, {}

    class FakeTasks:
        def __init__(self):
            self.calls = []

        def get_task_info(self, start, current):
            self.calls.append(("all", start, current))
            return set()

        def get_task_info_for_set(self, start, current, tasks):
            self.calls.append(("set", start, current, tasks))
            return bool(current["step"] >= 1)

    class FakeWorker:
        def __init__(self):
            self._handle = self.legacy_handle
            self._header = self.legacy_header
            self.events = []

        @staticmethod
        def command_from_bits(bits):
            return np.asarray([np.frombuffer(int(x).to_bytes(4, "little"), dtype=np.float32)[0] for x in bits], dtype=np.float32)

        @staticmethod
        def command_sha256(command):
            import hashlib
            return hashlib.sha256(np.asarray(command, dtype=np.float32).tobytes()).hexdigest()

        @staticmethod
        def _images(rgb_obs):
            return b"staticgripper", {"rgb_static": "a", "rgb_gripper": "b"}, {}, [200, 200, 3], [84, 84, 3], 120000

        @staticmethod
        def _public_and_privileged(state):
            return {"lang_text": state.get("lang_text"), "robot_obs_b64": "public"}, {"scene_obs_b64": "secret"}

        @staticmethod
        def _apply_physics(env, actual):
            env.steps += 1

        @staticmethod
        def _sync_buttons(_env):
            return None

        def legacy_header(self, state, include_images, rgb_obs=None, command=None):
            # Like bullet_worker, this touches physics and private state while
            # assembling the complete response. Gate 3 must never filter early.
            response = {"ok": True, "physics": {"engine": {}}, "logic": {},
                        "oracle": False, "events": {}, "privileged": {"secret": 1},
                        "robot_b64": "secret", "scene_b64": "secret", "include_images": include_images,
                        "backend": "mesa_surfaceless_egl", "effective": {}, "other_clients": [],
                        "cuda_visible_devices": "", "plugins": [], "gl": {}, "fixed_links": [],
                        "scales": {}, "float32_entry": True, "link_identity": {}, "lp_num_threads": "4",
                        "cid": 0, "pid": 1, "static_shape": [200, 200, 3],
                        "gripper_shape": [84, 84, 3], "static_nbytes": 120000,
                        "rgb_sha256": {}, "rgb_stats": {}, "image_path": {}}
            if command is not None:
                response["command"] = {"bits": np.asarray(command, dtype=np.float32).view(np.uint32).tolist(),
                                       "sha256": self.command_sha256(command), "dtype": "float32"}
            payload = b""
            if include_images:
                payload = b"staticgripper"
                response.update(static_nbytes=120000, static_shape=[200, 200, 3], gripper_shape=[84, 84, 3],
                                public_obs={"lang_text": state.get("lang_text")})
            return response, payload

        def legacy_handle(self, state, cmd):
            op = cmd["op"]
            if op == "boot":
                # Reproduce header['physics'] boot dependency after environment setup.
                state["env"] = TestDeferredWorker.FakeEnv()
                state["tasks"] = TestDeferredWorker.FakeTasks()
                full, payload = self.legacy_header(state, True, self.get_obs(state)["rgb_obs"])
                full["warm_starting_factor"] = full["physics"]["engine"].get("warmStartingFactor")
                full["robot_b64"] = "secret"
                full["scene_b64"] = "secret"
                return full, payload
            return {"ok": True}, b""

        @staticmethod
        def get_obs(state):
            return state["env"].get_obs()

    def setUp(self):
        from gate3_closedloop import deferred_worker
        self.adapter = deferred_worker
        self.worker = self.FakeWorker()
        self.adapter.install(self.worker, oracle_guard)
        self.guard = oracle_guard.OracleGuard(TestDeferredWorker.FakeTasks())
        self.state = {"env": None, "tasks": None, "effective": None,
                      "task": None, "lang_text": None, "start_info": None}

    def test_full_lifecycle_keeps_truth_child_local_until_finish(self):
        boot, _ = self.worker._handle(self.state, {"op": "boot"})
        self.assertTrue(boot["deferred_evaluation"])
        self.assertNotIn("physics", boot)
        self.assertNotIn("scene_b64", boot)
        reset, _ = self.worker._handle(self.state, {"op": "reset", "robot_b64": "", "scene_b64": ""})
        self.assertTrue(reset["ok"])
        begin, _ = self.worker._handle(self.state, {"op": "begin_task", "task": "task", "lang_text": "do task"})
        self.assertEqual(begin["public_obs"]["lang_text"], "do task")
        observe, payload = self.worker._handle(self.state, {"op": "observe", "include_images": True})
        self.assertTrue(observe["deferred_evaluation"])
        self.assertNotIn("oracle", observe)
        self.assertEqual(payload, b"staticgripper")
        bits = np.asarray([0.1, 0.2, 0.3, 0, 0, 0, 1], dtype=np.float32).view(np.uint32).tolist()
        step, _ = self.worker._handle(self.state, {"op": "step", "bits": bits, "include_images": True})
        self.assertIn("command", step)
        self.assertNotIn("events", step)
        self.assertEqual(self.state["tasks"]._OracleGuard__payload.calls, [])
        finish, _ = self.worker._handle(self.state, {"op": "finish_subtask", "steps": 1, "stop": "handoff"})
        self.assertEqual(finish["oracle_steps"], [True])
        self.assertEqual(len(self.state["tasks"]._OracleGuard__payload.calls), 1)
        with self.assertRaises(RuntimeError):
            self.worker._handle(self.state, {"op": "finish_subtask", "steps": 1, "stop": "handoff"})

    def test_rejects_step_before_begin_and_bad_finish(self):
        self.worker._handle(self.state, {"op": "boot"})
        bits = np.zeros(7, dtype=np.float32).view(np.uint32).tolist()
        with self.assertRaises(RuntimeError):
            self.worker._handle(self.state, {"op": "step", "bits": bits})
        self.worker._handle(self.state, {"op": "begin_task", "task": "task"})
        with self.assertRaises(RuntimeError):
            self.worker._handle(self.state, {"op": "finish_subtask", "steps": 0, "stop": "handoff"})

    def test_oracle_context_restores_after_exception_and_blocks_other_thread(self):
        from threading import Thread
        result = []
        thread = Thread(target=lambda: result.append(self._thread_oracle_blocked()))
        with self.assertRaises(ValueError):
            with oracle_guard.eval_only_oracle_context():
                thread.start()
                thread.join()
                raise ValueError("test")
        self.assertEqual(result, [True])
        with self.assertRaises(RuntimeError):
            oracle_guard._check("get_task_info")

    @staticmethod
    def _thread_oracle_blocked():
        try:
            oracle_guard._check("get_task_info")
        except RuntimeError:
            return True
        raise AssertionError("thread inherited Oracle permission")


if __name__ == "__main__":
    unittest.main()
