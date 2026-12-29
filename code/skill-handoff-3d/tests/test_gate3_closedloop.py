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


class TestDeployment(unittest.TestCase):
    def test_scalar_first_crossings_do_not_enter_cooldown(self):
        for tau in (.65, .88):
            fsm = BoundaryArbiterFSM(DetectorThresholdScorer(tau))
            for t, score in ((10, .4), (20, tau - .001)):
                d = fsm.decide(make_obs(score, t=t))
                self.assertEqual((d.kind, d.queried, d.query_cooldown_left), ("continue", False, 0))
            self.assertEqual(fsm.decide(make_obs(tau, t=30)).kind, "handoff")
            self.assertEqual(fsm.decide(make_obs(tau, t=360)).kind, "handoff")
            self.assertEqual(fsm.decide(make_obs(tau - .01, t=360)).kind, "timeout")

    def test_six_full_blocks_and_forced_handoff(self):
        fsm = BoundaryArbiterFSM(FixedScorer("direct_continue"))
        for start in (40, 110):
            self.assertEqual(fsm.decide(make_obs(.90, t=start)).reason, "suppress_088")
            for k in range(1, 7):
                dec = fsm.decide(make_obs(.90, t=start + 10*k))
                self.assertEqual((dec.kind, dec.suppress_088_left, dec.queried), ("continue", 6-k, False))
        d = fsm.decide(make_obs(.88, t=180))
        self.assertTrue(d.returned_to_default_088)
        self.assertEqual((d.kind, d.interventions_used), ("handoff", 2))
        self.assertEqual(fsm.decide(make_obs(.98, t=360)).kind, "handoff")

    def test_repair_cache_seed_clock_and_legal_boundary(self):
        from types import SimpleNamespace
        from threading import Lock
        from gate3_closedloop.runtime import reset_after_retreat
        from gate1b_real_loop import REPAIR_RETREAT_STEPS, REPAIR_DELTA_XYZ, REPAIR_RECOVER_BUDGET
        self.assertEqual((REPAIR_RETREAT_STEPS, REPAIR_RECOVER_BUDGET, REPAIR_DELTA_XYZ), (4, 30, (0., 0., .01)))
        fsm = BoundaryArbiterFSM(FixedScorer("direct_repair"))
        self.assertNotIn("direct_repair", fsm.legal_arms(make_obs(.80, remaining=33)))
        self.assertIn("direct_repair", fsm.legal_arms(make_obs(.80, remaining=34)))
        lock = Lock()
        model = SimpleNamespace(pred_action_seq="stale", rollout_step_counter=9,
                                reset=lambda: self.assertTrue(lock.locked()))
        detector = SimpleNamespace(triggered=True, rows=[1, 2, 3, 4])
        detector.rearm_trigger = lambda: setattr(detector, "triggered", False)
        slot = SimpleNamespace(chunk_idx=4)
        discarded = reset_after_retreat(SimpleNamespace(model=model, lock=lock), slot, detector, 40)
        self.assertEqual((discarded, slot.chunk_idx, model.pred_action_seq, model.rollout_step_counter),
                         (4, 5, None, 0))
        self.assertFalse(detector.triggered)
        fsm.on_repair_finished(False)
        for k in range(6):
            self.assertFalse(fsm.decide(make_obs(.5, t=84+10*k)).queried)
        self.assertTrue(fsm.decide(make_obs(.5, t=144)).queried)

    def test_budget_correction_is_confined_to_separate_block(self):
        import gate2_offline_selector as g2
        from gate3_closedloop.features import online_matrix
        recs = [g2.synthetic_boundary_record(t, "nopeek", seed=t) for t in (30, 40, 70)]
        pipe = g2.FeaturePipeline("nopeek").fit(recs)
        original = pipe.transform([recs[1]], 1)
        np.testing.assert_array_equal(online_matrix(pipe, recs[1], 40), original)
        corrected = online_matrix(pipe, recs[1], 44)
        layout = next(b for b in pipe.layout if b["block"] == "budget_continuous")
        target = np.array([[44., 316., recs[1]["subtask_index"]]])
        wanted = pipe.scalers["budget_continuous"].transform(target, np.zeros_like(target, dtype=bool))
        original[:, layout["start"]:layout["end"]] = wanted / np.sqrt(3)
        np.testing.assert_array_equal(corrected, original)
        with self.assertRaises(RuntimeError):
            online_matrix(pipe, recs[1], 48)

    def test_attribution_separates_missed_rescue_and_lost_completion(self):
        from gate3_closedloop.attribution import attribute_chain
        rows = [dict(index=3, handoff={"t": 50}, oracle_at_handoff=True, completed_ok_final=True),
                dict(index=4, handoff=None, t_phys=360, deferred_high_score=True,
                     oracle_at_final_step=False, repair_events=[{"oracle_at_trigger": False}])]
        a = attribute_chain(rows)
        self.assertEqual(a["counts"], dict(premature_handoff=0, deferred_timeout=1,
                         post_handoff_next_fail=1, repair_hurt_cur=0))
        self.assertFalse(a["chain_tail_subtask_4"][0]["post_handoff_next_fail"])
        rows[1]["repair_events"][0]["oracle_at_trigger"] = True
        self.assertEqual(attribute_chain(rows)["counts"]["repair_hurt_cur"], 1)

    def test_factorized_contract_and_tail(self):
        x = {k: .5 for k in DIRECT_ARMS}
        pred = ArmPrediction({k: .25 for k in DIRECT_ARMS}, x, x)
        pred.validate()
        pred.p_joint[DIRECT_ARMS[0]] = .55
        with self.assertRaises(RuntimeError):
            pred.validate()
        obs = make_obs(.9, subtask=4)
        obs.lang_next = "unexpected"
        with self.assertRaises(RuntimeError):
            obs.assert_no_oracle()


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
            self.sent = []

        def _send(self, response, payload):
            self.sent.append((response, payload))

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
        shutdown, payload = self.worker._handle(self.state, {"op": "shutdown"})
        self.assertEqual(payload, b"")
        self.assertEqual(self.adapter._filter_for_ipc(shutdown), {"ok": True})

    def test_main_shutdown_is_clean_exit(self):
        import io
        worker = self.FakeWorker()
        source = io.BytesIO(b'{"op":"shutdown"}\n{"op":"invalid"}\n')
        self.assertEqual(self.adapter.serve(worker, source), 0)
        self.assertEqual(worker.sent, [({"ok": True}, b"")])
        self.assertTrue(source.readline())  # must stop on shutdown, not EOF

    def test_main_protocol_exception_exits_nonzero(self):
        import io
        worker = self.FakeWorker()
        source = io.BytesIO(b'{"op":"invalid"}\n')
        self.assertEqual(self.adapter.serve(worker, source), 1)
        self.assertEqual(len(worker.sent), 1)
        self.assertFalse(worker.sent[0][0]["ok"])
        self.assertIn("unsupported operation", worker.sent[0][0]["error"])

    def test_parent_does_not_import_simulator(self):
        import subprocess
        code = ("import sys, os; before = os.getenv('CUDA_VISIBLE_DEVICES'); "
                "from gate3_closedloop.deferred_worker import PUBLIC_FIELDS; "
                "assert 'bullet_worker' not in sys.modules and 'pybullet' not in sys.modules; "
                "assert os.getenv('CUDA_VISIBLE_DEVICES') == before; print('parent OK')")
        text = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT / "scripts",
                                       timeout=20, text=True)
        self.assertEqual(text.strip(), "parent OK")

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


class TestThresholdAudit(unittest.TestCase):
    @staticmethod
    def archive():
        import json
        from gate3_closedloop.isolation import smoke_ids
        cid = smoke_ids(load_fold_plan())[0]
        return json.loads((ROOT / "outputs/gate1a_287/chains" / (cid + ".json")).read_text())

    def test_first_crossing_and_timeout(self):
        from gate3_closedloop.threshold_audit import audit_threshold
        rec = self.archive()
        self.assertEqual(audit_threshold(rec, .88)["steps"], 580)
        sub = rec["subtasks"][-1]
        self.assertIsNone(sub["handoff"])
        self.assertEqual(sub["t_phys"], 360)
        sub["blocks"][-1].update(detector_score=.88, detector_first_trigger=True)
        with self.assertRaises(RuntimeError):
            audit_threshold(rec, .88)

    def test_wrong_trigger_and_handoff(self):
        from gate3_closedloop.threshold_audit import audit_threshold
        for field in ("t", "score"):
            rec = self.archive()
            rec["subtasks"][0]["handoff"][field] = 0
            with self.assertRaises(RuntimeError):
                audit_threshold(rec, .88)
        rec = self.archive()
        rec["subtasks"][0]["blocks"][0].update(detector_score=.99, detector_first_trigger=True)
        with self.assertRaises(RuntimeError):
            audit_threshold(rec, .88)

    def test_early_stop_and_nonfinite_rejected(self):
        from gate3_closedloop.threshold_audit import audit_threshold
        rec = self.archive()
        rec["subtasks"][0]["blocks"][0]["detector_score"] = float("nan")
        with self.assertRaises(RuntimeError):
            audit_threshold(rec, .88)
        rec = self.archive()
        rec["subtasks"] = rec["subtasks"][:1]
        sub = rec["subtasks"][0]
        sub["blocks"][-1]["oracle_last"] = sub["oracle_at_handoff"] = False
        rec.update(env_steps=sub["t_phys"], true_completed_prefix_at_handoff=0)
        with self.assertRaises(RuntimeError):
            audit_threshold(rec, .88)


class TestCommonPrefix(unittest.TestCase):
    def setUp(self):
        import copy
        self.ref = TestThresholdAudit.archive()
        for s in self.ref["subtasks"]:
            s["initial"] = {"rgb": "same", "feature_sha256": "same"}
            for b in s["blocks"]:
                b["sample"] = {"seed": "same"}
        self.other = copy.deepcopy(self.ref)
        for s in self.other["subtasks"]:
            s["decisions"] = [
                dict(t_phys=b["t_phys"], score=b["detector_score"], queried=True,
                     kind="handoff" if b["detector_score"] >= .88 else
                     ("timeout" if b["t_phys"] == 360 else "continue"))
                for b in s["blocks"]]

    def test_queries_are_not_policy_differences(self):
        from gate3_closedloop.threshold_audit import compare_prefix
        result = compare_prefix(self.other, self.ref)
        self.assertTrue(result["full"])
        self.assertEqual(result["blocks"], 58)

    def test_include_first_decision_difference(self):
        from gate3_closedloop.threshold_audit import compare_prefix
        s = self.other["subtasks"][0]
        s["decisions"][1]["kind"] = "repair"
        s["blocks"][2]["rgb_static_sha256"] = "unrelated-after-repair"
        self.assertEqual(compare_prefix(self.other, self.ref)["blocks"], 2)
        with self.assertRaises(RuntimeError):
            compare_prefix(self.other, self.ref, strict=True)
        s["blocks"][1]["sample"]["seed"] = "unexpected"
        with self.assertRaises(RuntimeError):
            compare_prefix(self.other, self.ref)

    def test_trace_and_first_pose_drift(self):
        from gate3_closedloop.threshold_audit import compare_prefix
        s = self.other["subtasks"][0]
        s["initial"]["rgb"] = "wrong"
        with self.assertRaises(RuntimeError):
            compare_prefix(self.other, self.ref)
        s["initial"]["rgb"] = "same"
        s["blocks"][0]["tcp_pos"][0] += 2.e-6
        with self.assertRaises(RuntimeError):
            compare_prefix(self.other, self.ref)

    def test_lr_repeat_live_and_json_preserves_arm_order_and_exact_scores(self):
        import json
        from gate3_closedloop.threshold_audit import compare_repeat
        for s in self.other["subtasks"]:
            s["repair_events"] = []
            for d in s["decisions"]:
                d["legal_arms"] = ("direct_handoff", "direct_continue")
        disk = json.loads(json.dumps(self.other))
        self.assertTrue(compare_repeat(self.other, disk)["passed"])
        dec = self.other["subtasks"][0]["decisions"][0]
        dec["legal_arms"] = tuple(reversed(dec["legal_arms"]))
        with self.assertRaisesRegex(RuntimeError, "decisions"):
            compare_repeat(self.other, disk)
        dec["legal_arms"] = tuple(reversed(dec["legal_arms"]))
        dec["score"] += 1.e-12
        with self.assertRaisesRegex(RuntimeError, "decisions"):
            compare_repeat(self.other, disk)

    def test_smoke_distinct_from_matrix(self):
        import gate3_fold0_closedloop as g
        from gate3_closedloop.isolation import smoke_ids
        plan = load_fold_plan()
        with self.assertRaises(RuntimeError):
            g.validate_prerequisites(g.REFERENCE, plan["fold0"], plan, "test")
        with self.assertRaises(RuntimeError):
            g.validate_prerequisites(g.BASELINE, smoke_ids(plan), plan, "test")
        self.assertEqual(g.ORDER[:4], ["reference_1a_2", "align_197_tau088", "smoke_lr", "baseline_197_tau088"])


if __name__ == "__main__":
    unittest.main()
