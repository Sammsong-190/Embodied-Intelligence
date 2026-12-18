#!/usr/bin/env python3
"""Unit tests for Gate 1B real-loop helpers and GPU-entry gates (no GPU init)."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
SCRIPT = ROOT / "scripts/gate1b_real_loop.py"
ENG = ROOT / "scripts/gate1b_engineering_batch.py"
PREP = ROOT / "scripts/gate1b_4chain_gpu_prep.py"
BATCH = ROOT / "scripts/gate1b_4chain_gpu_batch.py"
NAT = ROOT / "scripts/gate1b_natural_100.py"
FROZEN_MODEL = ROOT / "outputs/calib_200_299/detector_v2/model_ens3.pt"


def _load(path: Path, name: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    spec.loader.exec_module(mod)
    return mod


def _assert_no_cuda():
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert torch.cuda.is_initialized() is False


class Gate1BRealLoopUnit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = _load(SCRIPT, "gate1b_real_loop")
        cls.eng = _load(ENG, "gate1b_engineering_batch")
        cls.prep = _load(PREP, "gate1b_4chain_gpu_prep")
        cls.batch = _load(BATCH, "gate1b_4chain_gpu_batch")
        cls.nat = _load(NAT, "gate1b_natural_100")

    def test_handoff_both_arms(self):
        _assert_no_cuda()
        mid_d = self.loop.terminate_local_two_stage("direct_handoff", 1, 5, True, 40, False)
        mid_p = self.loop.terminate_local_two_stage("peek_handoff", 1, 5, True, 50, False)
        last_d = self.loop.terminate_local_two_stage("direct_handoff", 4, 5, True, 40, False)
        last_p = self.loop.terminate_local_two_stage("peek_handoff", 4, 5, True, 50, False)
        self.assertTrue(mid_d["ran_next_subtask"])
        self.assertTrue(mid_p["ran_next_subtask"])
        self.assertFalse(last_d["ran_next_subtask"])
        self.assertFalse(last_p["ran_next_subtask"])

    def test_blind_construction_strip(self):
        peek = {"x": 1}
        deriv = {"y": 2}
        blind = self.loop.blind_package(peek, {"r": 3}, deriv)
        informed = self.loop.informed_package(peek, {"r": 3}, deriv)
        peek["x"] = 99
        self.assertIsNone(blind["I_peek"])
        self.assertIsNone(blind["I_peek_derivatives"])
        self.assertIsNotNone(informed["I_peek"])

    def test_oracle_guard(self):
        self.assertEqual(self.loop.assert_oracle_not_read_online(lambda r: r["score"], {"score": 1.2, "oracle_last": True}), 1.2)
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
        with self.assertRaises(self.prep.GpuAuthError):
            self.prep.authorize_gpu_entry(confirm=False)

    def test_gpu_refuses_wrong_card(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "SKILL3D_GPU_INDEX": "0"}, clear=False):
            with self.assertRaises(self.prep.GpuAuthError):
                self.prep.check_gpu3_env_or_raise()

    def test_gpu_refuses_code_dirty(self):
        assets = {"cfg": {"status": {"gate1_started": False, "gate1b_started": False}}}
        with mock.patch("smoke_flower_calvin.code_dirty", return_value=("deadbeef", [" M code/skill-handoff-3d/scripts/x.py"])):
            with self.assertRaises(self.prep.GpuAuthError) as ctx:
                self.prep.check_preflight_or_raise(assets)
            self.assertIn("code_dirty", str(ctx.exception))

    def test_preflight_allows_head_advance_same_digest(self):
        """Only cpu_precheck.json commit advancing HEAD must still pass when digest matches."""
        _assert_no_cuda()
        digest = self.prep.compute_source_digest()
        pre = {
            "passed": True,
            "code_dirty": False,
            "source_digest_sha256": digest["source_digest_sha256"],
            "source_files_sha256": digest["source_files_sha256"],
            "git_revision": "old_sha_should_not_matter",
        }
        assets = {
            "cfg": {"status": {"gate1_started": False, "gate1b_started": False, "gate1a_started": False}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cpu_precheck.json"
            path.write_text(json.dumps(pre), encoding="utf-8")
            with mock.patch.object(self.prep, "CPU_PRECHECK", path):
                with mock.patch("smoke_flower_calvin.code_dirty", return_value=("new_head_sha", [])):
                    with mock.patch.object(self.prep, "sha256_file", side_effect=lambda p: {
                        self.prep.FROZEN_MODEL: "29083830d1e4e7abb490592bc1b7828685a00294da4ba812caea0cf07ff224bb",
                    }.get(p, self.prep.sha256_file.__wrapped__(p) if hasattr(self.prep.sha256_file, "__wrapped__") else hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).is_file() else "x")):
                        # Simpler: patch frozen model check only via compute already matching;
                        # still need manifest walk — mock CHAIN_MANIFEST empty.
                        with mock.patch.object(self.prep, "CHAIN_MANIFEST", Path(tmp) / "man.json"):
                            (Path(tmp) / "man.json").write_text(json.dumps({"chains": []}), encoding="utf-8")
                            with mock.patch.object(
                                self.prep, "sha256_file",
                                side_effect=lambda p: (
                                    "29083830d1e4e7abb490592bc1b7828685a00294da4ba812caea0cf07ff224bb"
                                    if Path(p) == self.prep.FROZEN_MODEL
                                    else hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                ),
                            ):
                                out = self.prep.check_preflight_or_raise(assets)
                                self.assertEqual(out["source_digest_sha256"], digest["source_digest_sha256"])

    def test_preflight_rejects_source_byte_change(self):
        digest = self.prep.compute_source_digest()
        # Flip one file hash in the recorded digest.
        files = dict(digest["source_files_sha256"])
        first = next(iter(files))
        files[first] = "0" * 64
        material = "\n".join(f"{k}={files[k]}" for k in sorted(files)) + "\n"
        bad_digest = hashlib.sha256(material.encode()).hexdigest()
        pre = {
            "passed": True,
            "code_dirty": False,
            "source_digest_sha256": bad_digest,
            "source_files_sha256": files,
        }
        assets = {"cfg": {"status": {"gate1_started": False, "gate1b_started": False}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cpu_precheck.json"
            path.write_text(json.dumps(pre), encoding="utf-8")
            with mock.patch.object(self.prep, "CPU_PRECHECK", path):
                with mock.patch("smoke_flower_calvin.code_dirty", return_value=("abc", [])):
                    with self.assertRaises(self.prep.GpuAuthError) as ctx:
                        self.prep.check_preflight_or_raise(assets)
                    self.assertIn("source_digest_sha256 mismatch", str(ctx.exception))

    def test_sealed_mismatch_aborts_hard(self):
        bad = [
            {"match": True, "t_phys": 10},
            {"match": False, "t_phys": 20, "rebuilt_sha256": "b", "sealed_sha256": "c"},
        ]
        with self.assertRaises(RuntimeError):
            self.loop.hard_assert_sealed_command_match(bad, context="unit")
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
            with self.assertRaises(RuntimeError):
                self.loop.verify_sealed_match_on_gpu(
                    object(), object(), object(), official=None,
                    sealed={"chain_id": "x", "subtasks": [{"blocks": [
                        {"t_phys": 20, "rgb_static_sha256": "z", "rgb_gripper_sha256": "z", "detector_score": 0.1}
                    ]}]},
                    subtask_index=0, t_cand=20,
                )

    def test_seven_arm_stub_scheduler_complete(self):
        cand = {"t_phys": 40, "t_det": 40, "subtask_index": 1}
        out = self.batch.expand_seven_arms_stub(cand, n_subtasks=5)
        self.assertEqual(out["primary_arm_count"], 7)
        for arm in self.eng.SEVEN_ARMS:
            self.assertIn(arm, out["arms"])
        self.assertTrue(out["arms"]["direct_handoff"]["termination"]["ran_next_subtask"])
        self.assertTrue(out["arms"]["peek_handoff"]["termination"]["ran_next_subtask"])
        near = self.batch.expand_seven_arms_stub({"t_phys": 355, "subtask_index": 0}, n_subtasks=5)
        self.assertIn("termination", near["arms"]["direct_continue"])

    def test_shared_detector_fork_isolation(self):
        _assert_no_cuda()
        bundle = self.loop.SharedDetectorBundle(FROZEN_MODEL, device="cpu", forward_lock=threading.Lock())
        a = bundle.make_branch()
        b = bundle.make_branch()
        # Synthetic public rows via inject
        row = {
            "t": 10, "lang_text": "pick",
            "score": 0.1,
        }
        # Need a real public feature row — load one from calib features
        sample = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(sample.read_text())["rows"]
        from skill_handoff_3d.spatial_temporal_net import PUBLIC_WHITELIST
        public0 = {k: copy.deepcopy(rows[0][k]) for k in PUBLIC_WHITELIST}
        public0["t"] = 10
        public0["lang_text"] = rows[0]["lang_text"]
        pred_a = a.step_public(public0, 10)
        self.assertEqual(len(a.public_rows), 1)
        self.assertEqual(len(b.public_rows), 0)
        b2 = a.fork()
        self.assertEqual(len(b2.public_rows), 1)
        self.assertAlmostEqual(pred_a["score"], float(pred_a["score"]))
        # Mutating fork must not affect parent
        public1 = {k: copy.deepcopy(rows[1][k]) for k in PUBLIC_WHITELIST}
        public1["t"] = 20
        public1["lang_text"] = public0["lang_text"]
        b2.step_public(public1, 20)
        self.assertEqual(len(a.public_rows), 1)
        self.assertEqual(len(b2.public_rows), 2)

    def test_policy_state_restore_under_lock(self):
        _assert_no_cuda()
        import torch

        class FakeModel:
            multistep = 10
            act_window_size = 10
            action_dim = 7
            rollout_step_counter = 0
            pred_action_seq = None

            def reset(self):
                self.rollout_step_counter = 0
                self.pred_action_seq = None

            def encode_observations(self, batch):
                return {"features": torch.zeros(1, 4, 8)}

            def sample_actions(self, noise, features, inference=True):
                self.pred_action_seq = noise
                self.rollout_step_counter = 0
                return noise

        lock = threading.Lock()
        policy = self.loop.FlowerPolicy(FakeModel(), device="cpu", forward_lock=lock)
        s1 = self.loop.BranchPolicyState("c1"); s1.begin(0)
        s2 = self.loop.BranchPolicyState("c2"); s2.begin(0)
        obs = object()
        results = []

        def worker(state, tag):
            for _ in range(5):
                with mock.patch("skill_handoff_3d.flower_split.observation_batch", return_value={}):
                    with mock.patch(
                        "skill_handoff_3d.flower_split.valid_token_mean",
                        return_value=torch.zeros(8),
                    ):
                        with mock.patch("smoke_flower_calvin.seed_chunk", return_value={
                            "torch_seed": 123 + state.chunk_idx, "material": "m",
                        }):
                            feat, actions, chunk = policy.encode_then_sample(
                                state, obs, {"lang_text": "x"}, sample=True,
                            )
                results.append((tag, state.chunk_idx, chunk["action_chunk_sha256"]))

        t1 = threading.Thread(target=worker, args=(s1, "a"))
        t2 = threading.Thread(target=worker, args=(s2, "b"))
        t1.start(); t2.start(); t1.join(); t2.join()
        self.assertEqual(s1.chunk_idx, 5)
        self.assertEqual(s2.chunk_idx, 5)
        self.assertEqual(len(results), 10)

    def test_ledger_no_double_count(self):
        ledger = {
            "env_steps_normal": 10,
            "env_steps_peek": 10,
            "env_steps_repair_retreat": 4,
            "env_steps_repair_recovery": 30,
            "env_steps_total": 54,
            "flower_inferences": 0,
            "detector_inferences": 0,
        }
        self.batch._assert_ledger(ledger)
        ledger["env_steps_total"] = 53
        with self.assertRaises(RuntimeError):
            self.batch._assert_ledger(ledger)

    def test_multi_candidate_sealed_gate_aborts_before_expand(self):
        _assert_no_cuda()
        expand_calls = {"n": 0}

        def fake_expand(*a, **k):
            expand_calls["n"] += 1
            return {}

        assets = {
            "four": [{"chain_id": "c0", "role": "x"}],
            "sealed": {"c0": {"chain_id": "c0", "subtasks": []}},
            "train": {"c0": {}},
            "frozen": {"candidate_rule": self.eng.load_frozen_spec()["candidate_rule"]},
        }
        with mock.patch.object(self.batch, "list_rule_a_candidates", return_value=[
            {"subtask_index": 1, "t_phys": 20},
            {"subtask_index": 1, "t_phys": 40},
        ]):
            with mock.patch("smoke_flower_calvin._official_state", return_value=("r", "s")):
                calls = {"n": 0}

                def verify_side(*a, **k):
                    calls["n"] += 1
                    if calls["n"] == 2:
                        raise RuntimeError("forced sealed mismatch on candidate 2")
                    return {"comparisons": [{"match": True}], "raw": {}}

                with mock.patch.object(self.batch, "verify_sealed_match_on_gpu", side_effect=verify_side):
                    with mock.patch.object(self.batch, "verify_sealed_match_detector_on_session", return_value={
                        "detector_score": 0.1, "sealed_detector_score": 0.1,
                    }):
                        with mock.patch("skill_handoff_3d.worker_session.WorkerSession") as WS:
                            inst = mock.MagicMock()
                            inst.boot = {"cuda_visible_devices": "", "scales": {"max_rel_pos": 1, "magic_pos": 1}}
                            WS.return_value = inst
                            with mock.patch("pilot_mesa_concurrency_2._assert_boot"):
                                before = self.batch._EXPAND_CALLS
                                with self.assertRaises(RuntimeError):
                                    self.batch.run_sealed_match_gate(
                                        assets, policy=mock.MagicMock(device="cpu"),
                                        official=None, flower_lock=threading.Lock(),
                                        detector_bundle=self.loop.SharedDetectorBundle(
                                            FROZEN_MODEL, device="cpu", forward_lock=threading.Lock()
                                        ),
                                    )
                                self.assertEqual(self.batch._EXPAND_CALLS, before)
                                self.assertEqual(expand_calls["n"], 0)

    def test_prefix_ctx_inject_and_first_det_boundary(self):
        """Real CPU detector: inject t_cand=20 prefix (2 rows) then next step must be t=30."""
        _assert_no_cuda()
        bundle = self.loop.SharedDetectorBundle(FROZEN_MODEL, device="cpu", forward_lock=threading.Lock())
        sample = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(sample.read_text())["rows"]
        from skill_handoff_3d.spatial_temporal_net import PUBLIC_WHITELIST
        prefix_rows = []
        for i, t in enumerate((10, 20)):
            public = {k: copy.deepcopy(rows[i][k]) for k in PUBLIC_WHITELIST}
            public["t"] = t
            public["lang_text"] = rows[0]["lang_text"]
            prefix_rows.append(public)
        det = bundle.make_branch()
        det.inject_prefix(prefix_rows, triggered=False)
        self.assertEqual(len(det.public_rows), 2)
        nxt = {k: copy.deepcopy(rows[2][k]) for k in PUBLIC_WHITELIST}
        nxt["t"] = 30
        nxt["lang_text"] = prefix_rows[0]["lang_text"]
        pred = det.step_public(nxt, 30)
        self.assertEqual(pred["t_det"], 30)
        self.assertEqual(len(det.public_rows), 3)

    def test_expand_stub_covers_repair_next_and_tail(self):
        out = self.batch.expand_seven_arms_stub({"t_phys": 40, "subtask_index": 1}, n_subtasks=5)
        self.assertIn("termination", out["arms"]["direct_repair"])
        self.assertEqual(out["arms"]["direct_repair"]["repair_used_after"], 1)
        self.assertTrue(out["arms"]["direct_handoff"]["termination"]["ran_next_subtask"])

    def test_forced_handoff_rearm_real_step_public_fires(self):
        """Real BranchDetector.step_public: rearm keeps rows prefix and allows score>=tau fire."""
        _assert_no_cuda()
        import torch
        from skill_handoff_3d.spatial_temporal_net import PUBLIC_WHITELIST

        bundle = self.loop.SharedDetectorBundle(FROZEN_MODEL, device="cpu", forward_lock=threading.Lock())
        sample = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(sample.read_text())["rows"]
        prefix = []
        for i, t in enumerate((10, 20)):
            public = {k: copy.deepcopy(rows[i][k]) for k in PUBLIC_WHITELIST}
            public["t"] = t
            public["lang_text"] = rows[0]["lang_text"]
            prefix.append(public)
        nxt = {k: copy.deepcopy(rows[2][k]) for k in PUBLIC_WHITELIST}
        nxt["t"] = 30
        nxt["lang_text"] = prefix[0]["lang_text"]

        locked = bundle.make_branch()
        locked.inject_prefix(prefix, triggered=True)
        rearmed = bundle.make_branch()
        rearmed.inject_prefix(prefix, triggered=True)
        rearmed.rearm_trigger()
        self.assertEqual(len(rearmed.public_rows), 2)
        self.assertFalse(rearmed.triggered)

        real_sigmoid = torch.sigmoid

        def high_sigmoid(x):
            return real_sigmoid(torch.ones_like(x) * 5.0)

        with mock.patch.object(torch, "sigmoid", side_effect=high_sigmoid):
            locked_pred = locked.step_public(nxt, 30)
            fired = rearmed.step_public(copy.deepcopy(nxt), 30)
        self.assertGreaterEqual(locked_pred["score"], 0.88)
        self.assertFalse(locked_pred["first_trigger"])
        self.assertGreaterEqual(fired["score"], 0.88)
        self.assertTrue(fired["first_trigger"])
        self.assertEqual(len(rearmed.public_rows), 3)
        self.assertEqual([r["t"] for r in rearmed.public_rows], [10, 20, 30])

        # prepare_branch_detector rearm contract
        prefix_ctx = {"detector_prefix_rows": prefix, "triggered": True}
        det, did = self.batch.prepare_branch_detector(bundle, prefix_ctx, "direct_continue")
        self.assertTrue(did)
        self.assertFalse(det.triggered)
        det_h, did_h = self.batch.prepare_branch_detector(bundle, prefix_ctx, "direct_handoff")
        self.assertFalse(did_h)
        self.assertTrue(det_h.triggered)

    def test_continuation_record_keeps_blocks(self):
        cont = {
            "blocks": [
                {"t_phys": 30, "t_det": 30, "detector_score": 0.9, "detector_first_trigger": True, "oracle_last": False},
            ],
            "handoff": {"t": 30, "score": 0.9},
            "t_phys": 30,
            "t_det": 30,
            "env_steps": 10,
            "truncated_by_360": False,
            "first_detector_t_det": 30,
            "decision_used_oracle": False,
            "nested_peek": False,
        }
        rec = self.batch._continuation_record(cont)
        self.assertIn("blocks", rec)
        self.assertEqual(len(rec["blocks"]), 1)
        self.assertIn("oracle_last", rec["blocks"][0])
        self.assertEqual(rec["oracle_at_handoff"], False)
        self.assertEqual(rec["handoff"]["t"], 30)

    def test_after_first_failure_offline_fields(self):
        _assert_no_cuda()
        sealed = json.loads(next((ROOT / "outputs/gate1a_287/chains").glob("*.json")).read_text())
        params = self.eng.load_frozen_spec()["candidate_rule"]
        cands = self.batch.list_rule_a_candidates(sealed, params)
        self.assertTrue(cands)
        for key in (
            "baseline_prefix_valid_before_subtask",
            "first_failure_subtask",
            "candidate_after_first_failure",
            "post_failure_candidate_count",
        ):
            self.assertIn(key, cands[0])
        self.assertTrue(cands[0].get("offline_after_first_failure_label_only"))
        # Labels must not be consulted by emit_and_keep (oracle-invariant already covered elsewhere).

    def test_natural_100_worklist_and_resume(self):
        _assert_no_cuda()
        work = self.nat.load_natural_worklist()
        self.assertEqual(len(work["natural_ids"]), 100)
        self.assertEqual(len(work["candidates"]), 283)
        self.assertTrue(work["auto_start_directed_forbidden"])
        self.assertGreater(work["directed_nonoverlap_count"], 0)
        selected = [c for c in work["candidates"] if c["peek_and_stay_selected"]]
        self.assertEqual(len(selected), 30)
        self.assertEqual(len({c["chain_id"] for c in selected}), 30)
        self.assertEqual(work["peek_and_stay_distinct_chains"], 30)
        self.assertEqual(len(work["peek_and_stay_subset_sha256"]), 64)
        # Resume skips existing atom files
        c0 = work["candidates"][0]
        atom = self.nat.candidate_atom_path(c0["chain_id"], c0["subtask_index"], c0["t_phys"])
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / atom.name
            fake.write_text("{}")
            with mock.patch.object(self.nat, "CAND_OUT", Path(tmp)):
                pending = []
                for cand in work["candidates"][:3]:
                    a = self.nat.candidate_atom_path(cand["chain_id"], cand["subtask_index"], cand["t_phys"])
                    if a.is_file():
                        continue
                    pending.append(cand)
                self.assertEqual(len(pending), 2)
        self.assertNotIn("auto_run_directed", work)

    def _fake_raw(self, oracle=False):
        robot = np.zeros(15, dtype=np.float64)
        robot_bytes = robot.tobytes()
        return {
            "rgb": {
                "rgb_static": np.zeros((200, 200, 3), dtype=np.uint8),
                "rgb_gripper": np.zeros((84, 84, 3), dtype=np.uint8),
            },
            "physics": {
                "ee_pos": [0.0, 0.0, 0.4],
                "ee_orn": [0.0, 0.0, 0.0, 1.0],
                "blocks": {
                    "block_red": {"pos": [0.1, 0.1, 0.0], "orn": [0.0, 0.0, 0.0, 1.0]},
                    "block_blue": {"pos": [0.2, 0.1, 0.0], "orn": [0.0, 0.0, 0.0, 1.0]},
                    "block_pink": {"pos": [0.3, 0.1, 0.0], "orn": [0.0, 0.0, 0.0, 1.0]},
                },
            },
            "logic": {"gripper": "open"},
            "contacts": [],
            "oracle": bool(oracle),
            "public_obs": {
                "robot_obs_shape": [15],
                "robot_obs_sha256": hashlib.sha256(robot_bytes).hexdigest(),
                "robot_obs_b64": __import__("base64").b64encode(robot_bytes).decode(),
            },
        }

    def test_repair_continuous_previous_feat_and_chunk_monotonic(self):
        """One continuous repair loop: previous_feat from +30 at +40; chunk_idx never rewinds."""
        _assert_no_cuda()
        import numpy as np

        class FakeSession:
            def __init__(self, outer):
                self.outer = outer
                self.steps = 0

            def observe(self, _inc):
                return self.outer._fake_raw()

            def step(self, cmd, **kw):
                self.steps += 1
                return self.outer._fake_raw()

        class FakePolicy:
            def __init__(self):
                self.resets = 0
                self.samples = 0
                self.feats = []

            def reset_branch(self, state):
                self.resets += 1

            def preprocess(self, raw, official):
                return {"ok": True}

            def encode_then_sample(self, state, obs, goal, sample):
                feat = np.full(32, float(state.chunk_idx + 1), dtype=np.float32)
                self.feats.append(feat.copy())
                actions = None
                if sample:
                    actions = np.zeros((10, 7), dtype=np.float32)
                    state.chunk_idx += 1
                    self.samples += 1
                return feat, actions, {"chunk_idx": state.chunk_idx}

        class FakeDetector:
            def __init__(self):
                self.n = 0
                self.rows = []

            def step_public(self, feature, t_phys):
                self.n += 1
                self.rows.append({"t_phys": t_phys})
                return {"score": 0.1, "first_trigger": False}

        session = FakeSession(self)
        policy = FakePolicy()
        detector = FakeDetector()
        state = self.loop.BranchPolicyState("cid")
        state.chunk_idx = 5  # already past next_chunk_idx+1 style
        feat0 = np.zeros(32, dtype=np.float32)
        prev0 = np.full(32, 99.0, dtype=np.float32)
        prefix = {
            "policy_state": state,
            "feat0": feat0,
            "robot0": np.zeros(15),
            "initial_grids": (np.zeros(192, np.float32), np.zeros(48, np.float32)),
            "previous_feat": prev0,
            "previous_grids": (np.zeros(192, np.float32), np.zeros(48, np.float32)),
            "next_actions": np.zeros((10, 7), dtype=np.float32),
            "next_chunk_idx": 4,
        }
        clock = self.loop.DualClock(t_phys=40, t_det=40)
        # Need boundary_feature / grids / robot_from_raw / env_command to work — patch them.
        with mock.patch.object(self.batch, "rgb_sha256_from_raw", return_value="a" * 64):
            with mock.patch("gate1a_287.boundary_feature", return_value={"t": 0, "lang_text": "x", **{}}):
                # boundary_feature must return PUBLIC_WHITELIST-compatible — detector is Fake so OK any dict
                with mock.patch("gate1a_287.grids", return_value=(np.zeros(192, np.float32), np.zeros(48, np.float32))):
                    with mock.patch("gate1a_287.robot_from_raw", return_value=np.zeros(15)):
                        with mock.patch("skill_handoff_3d.env_action.env_command", side_effect=lambda a: np.asarray(a, dtype=np.float64)):
                            with mock.patch("skill_handoff_3d.env_action.command_bits", return_value=[0] * 7):
                                # Patch detector.step_public path uses FakeDetector already
                                # But boundary_feature return must be dict accepted by FakeDetector
                                out = self.batch.run_autonomous_from_prefix(
                                    session, policy, detector, official=None, lang="lift",
                                    subtask_idx=0, clock=clock, prefix_ctx=prefix,
                                    stop_on_handoff=True,
                                    repair_recovery_budget=30,
                                    reset_action_cache=True,
                                )
        self.assertEqual(policy.resets, 1)
        self.assertEqual(out["model_resets"], 1)
        self.assertGreaterEqual(len(out["blocks"]), 4)  # +10,+20,+30,+40 at least if budget allows
        # First 30 steps repair, rest normal
        self.assertEqual(out["env_steps_repair_recovery"], 30)
        self.assertGreater(out["env_steps_normal"], 0)
        self.assertEqual(out["env_steps"], out["env_steps_repair_recovery"] + out["env_steps_normal"])
        # chunk_idx monotonic: start 5, entrance sample -> 6, then +1 per sampled block
        self.assertEqual(out["chunk_idx_start"], 5)
        self.assertGreater(out["chunk_idx_end"], out["chunk_idx_start"])
        # Block at t_det=80 (40+40) should use previous_feat from prior block, not t_cand snap-back (99)
        audit = {a["t_det"]: a for a in out["previous_feat_audit"]}
        self.assertIn(80, audit)
        # previous at first block (t=50) is still prev0 (sha of 99s)
        first_sha = audit[50]["previous_feat_sha256"]
        fourth_sha = audit[80]["previous_feat_audit"] if False else audit[80]["previous_feat_sha256"]
        self.assertNotEqual(fourth_sha, first_sha)
        self.assertTrue(all(b.get("oracle_any") is not None and "oracle_steps" in b for b in out["blocks"]))

    def test_include_peek_and_stay_flag_and_diagnostic_ledger_shape(self):
        _assert_no_cuda()
        # Structural: expand_seven_arms_stub always has diag; real flag tested via signature + ledger helpers.
        self.assertTrue(callable(self.batch.expand_candidate_real))
        import inspect
        sig = inspect.signature(self.batch.expand_candidate_real)
        self.assertIn("include_peek_and_stay", sig.parameters)
        led = self.batch._empty_ledger()
        diag = self.batch._empty_ledger()
        cont_repair = {
            "env_step_bucket": "mixed_repair_continue",
            "env_steps_repair_recovery": 30,
            "env_steps_normal": 20,
            "env_steps": 50,
            "flower_inferences": 5,
            "detector_inferences": 5,
        }
        self.batch._add_ledger(led, cont_repair)
        self.assertEqual(led["env_steps_repair_recovery"], 30)
        self.assertEqual(led["env_steps_normal"], 20)
        cont_norm = {
            "env_step_bucket": "normal",
            "env_steps": 10,
            "env_steps_normal": 10,
            "env_steps_repair_recovery": 0,
            "flower_inferences": 1,
            "detector_inferences": 1,
        }
        self.batch._add_ledger(diag, cont_norm)
        self.assertEqual(diag["env_steps_normal"], 10)
        self.assertEqual(led["env_steps_normal"], 20)  # diagnostic isolated

    def test_peek_public_pack_and_blind_strip(self):
        _assert_no_cuda()
        raw = self._fake_raw()
        pack = self.loop.public_observation_pack(raw, extract_valid_token_mean=False)
        self.assertEqual(np.asarray(pack["static_grid"]).shape, (8, 8, 3))
        self.assertEqual(np.asarray(pack["gripper_grid"]).shape, (4, 4, 3))
        self.assertIsNone(pack["valid_token_mean"])
        informed = self.loop.informed_package(pack, {"ret": 1}, {"static_grid": pack["static_grid"]})
        blind = self.loop.blind_package(pack, {"ret": 1}, {"static_grid": pack["static_grid"]})
        self.assertIsNotNone(informed["I_peek"])
        self.assertIsNone(blind["I_peek"])
        self.assertIsNone(blind["I_peek_derivatives"])

    def test_tail_rem_uses_sequential_actions(self):
        _assert_no_cuda()
        import numpy as np

        executed = []

        class FakeSession:
            def step(self, cmd, **kw):
                executed.append(np.asarray(cmd, dtype=np.float64).copy())
                return {
                    "oracle": False,
                    "rgb": {"rgb_static": np.zeros((200, 200, 3), np.uint8), "rgb_gripper": np.zeros((84, 84, 3), np.uint8)},
                    "physics": {"ee_pos": [0, 0, 0], "ee_orn": [0, 0, 0, 1], "blocks": {}},
                    "logic": {},
                    "contacts": [],
                    "public_obs": {
                        "robot_obs_shape": [15],
                        "robot_obs_sha256": "0" * 64,
                        "robot_obs_b64": __import__("base64").b64encode(np.zeros(15, dtype=np.float64).tobytes()).decode(),
                    },
                }

        class FakePolicy:
            def preprocess(self, raw, official):
                return {}

            def encode_then_sample(self, *a, **k):
                raise AssertionError("tail must not encode")

        class FakeDet:
            def step_public(self, *a, **k):
                raise AssertionError("tail must not detect")

        actions = np.arange(70, dtype=np.float32).reshape(10, 7)
        state = self.loop.BranchPolicyState("c")
        clock = self.loop.DualClock(t_phys=355, t_det=350)
        with mock.patch("skill_handoff_3d.env_action.env_command", side_effect=lambda a: np.asarray(a, dtype=np.float64)):
            with mock.patch("skill_handoff_3d.env_action.command_bits", return_value=[0] * 7):
                out = self.batch._run_autonomous_loop(
                    FakeSession(), FakePolicy(), FakeDet(), None, "lang", 0, clock,
                    state=state, feat0=np.zeros(8), robot0=np.zeros(15),
                    initial_grids=(np.zeros(192), np.zeros(48)),
                    previous_feat=np.zeros(8), previous_grids=(np.zeros(192), np.zeros(48)),
                    actions=actions, stop_on_handoff=True, max_physical_steps=None,
                    env_step_bucket="normal", entrance_flower_inferences=0,
                )
        self.assertEqual(len(executed), 5)  # rem = 5
        for i in range(5):
            np.testing.assert_allclose(executed[i], actions[i])
        self.assertTrue(out["truncated_by_360"])

    def test_repair_skips_encode_when_at_limit(self):
        _assert_no_cuda()
        clock = self.loop.DualClock(t_phys=360, t_det=350)
        self.assertTrue(clock.at_limit())
        state = self.loop.BranchPolicyState("c")
        state.chunk_idx = 35
        prefix = {
            "policy_state": state,
            "feat0": np.zeros(8),
            "robot0": np.zeros(15),
            "initial_grids": (np.zeros(192), np.zeros(48)),
            "previous_feat": np.zeros(8),
            "previous_grids": (np.zeros(192), np.zeros(48)),
            "next_actions": np.zeros((10, 7)),
            "next_chunk_idx": 35,
        }

        class BoomPolicy:
            def reset_branch(self, *a, **k):
                raise AssertionError("must not reset at limit")

            def preprocess(self, *a, **k):
                raise AssertionError("must not preprocess at limit")

            def encode_then_sample(self, *a, **k):
                raise AssertionError("must not encode at limit")

        out = self.batch.run_autonomous_from_prefix(
            session=None, policy=BoomPolicy(), detector=None, official=None, lang="x",
            subtask_idx=2, clock=clock, prefix_ctx=prefix, reset_action_cache=True,
        )
        self.assertTrue(out["skipped_at_limit"])
        self.assertEqual(out["flower_inferences"], 0)
        self.assertEqual(out["chunk_idx_end"], 35)

    def test_terminate_truncated_chain_runs_next_sequence_task(self):
        """A: sealed prefix last (sub_i=3) with sequence len=5 must still hand off to next."""
        _assert_no_cuda()
        term = self.loop.terminate_local_two_stage("direct_continue", 3, 5, True, 100, False)
        self.assertTrue(term["ran_next_subtask"])
        self.assertEqual(term["termination_reason"], "handoff_then_next_subtask")
        src = (ROOT / "scripts/gate1b_4chain_gpu_batch.py").read_text()
        self.assertIn('n_sub = len(sealed["sequence"])', src)
        self.assertNotIn('n_sub = len(sealed["subtasks"])', src)

    def test_terminate_true_last_sequence_task_stops(self):
        """B: sub_i=4 on sequence len=5 is the real last skill."""
        _assert_no_cuda()
        term = self.loop.terminate_local_two_stage("direct_handoff", 4, 5, True, 100, False)
        self.assertFalse(term["ran_next_subtask"])
        self.assertEqual(term["termination_reason"], "last_subtask_handoff_stop")

    def test_sequence_task_spec_and_truncated_next_subtask(self):
        """C: truncated chain handoff resolves task4 via sequence + annotations, not sealed subtasks."""
        _assert_no_cuda()
        sealed = {
            "chain_id": "trunc",
            "sequence": ["task0", "task1", "task2", "task3", "task4"],
            "subtasks": [
                {"index": 0, "name": "task0", "lang": "l0"},
                {"index": 1, "name": "task1", "lang": "l1"},
                {"index": 2, "name": "task2", "lang": "l2"},
                {"index": 3, "name": "task3", "lang": "l3"},
            ],
        }
        annotations = {f"task{i}": [f"lang-{i}"] for i in range(5)}
        self.assertTrue(self.batch.is_truncated_sequence_last_executed(sealed, 3))
        spec = self.batch.sequence_task_spec(sealed, annotations, 4)
        self.assertEqual(spec, {"index": 4, "name": "task4", "lang": "lang-4"})

        began = []

        class FakeSession:
            def begin_task(self, name, lang):
                began.append((name, lang))

        class FakePolicy:
            pass

        class FakeBundle:
            def make_branch(self):
                return object()

        ledger = self.batch._empty_ledger()
        term = {"ran_next_subtask": True}
        with mock.patch.object(self.batch, "run_autonomous_fresh_subtask") as run_fresh:
            run_fresh.return_value = {
                "blocks": [{"t_phys": 10, "t_det": 10, "detector_score": 0.1, "oracle_last": False}],
                "handoff": None,
                "env_steps": 10,
                "env_step_bucket": "normal",
                "env_steps_normal": 10,
                "env_steps_repair_recovery": 0,
                "flower_inferences": 1,
                "detector_inferences": 1,
                "t_phys": 10,
                "t_det": 10,
                "truncated_by_360": False,
            }
            for arm in ("direct_handoff", "peek_handoff"):
                began.clear()
                term_arm = self.loop.terminate_local_two_stage(arm, 3, 5, True, 40, False)
                self.assertTrue(term_arm["ran_next_subtask"])
                nxt = self.batch._run_next_subtask_if_needed(
                    term_arm, FakeSession(), sealed, 3, FakePolicy(), FakeBundle(), None, ledger, annotations,
                )
                self.assertIsNotNone(nxt)
                self.assertEqual(began, [("task4", "lang-4")])
                self.assertEqual(nxt["sequence_task"]["name"], "task4")
                self.assertEqual(nxt["blocks"][0]["t_phys"], 10)
                clock_arg = run_fresh.call_args[0][7]
                self.assertEqual(clock_arg.t_phys, 0)
                self.assertEqual(clock_arg.t_det, 0)
                self.assertEqual(run_fresh.call_args[0][4], "lang-4")
                self.assertEqual(run_fresh.call_args[0][6], 4)

    def test_continue_repair_arms_truncated_local_two_stage(self):
        """D: continue/repair on truncated chain also schedule next sequence task."""
        _assert_no_cuda()
        for arm in ("direct_continue", "direct_repair", "peek_continue", "peek_repair"):
            term = self.loop.terminate_local_two_stage(arm, 3, 5, True, 80, False)
            self.assertTrue(term["ran_next_subtask"], arm)
            self.assertEqual(term["termination_reason"], "handoff_then_next_subtask", arm)

    def test_full_sequence_five_tasks_behavior(self):
        """E: intact 5-task chain still continues current from t_cand and next from 0."""
        _assert_no_cuda()
        sealed = {
            "chain_id": "full5",
            "sequence": ["t0", "t1", "t2", "t3", "t4"],
            "subtasks": [{"index": i, "name": f"t{i}", "lang": f"l{i}"} for i in range(5)],
        }
        annotations = {f"t{i}": [f"lang-{i}"] for i in range(5)}
        self.assertFalse(self.batch.is_truncated_sequence_last_executed(sealed, 3))
        # mid-chain handoff uses sequence index 4 language
        spec = self.batch.sequence_task_spec(sealed, annotations, 4)
        self.assertEqual(spec["lang"], "lang-4")
        term = self.loop.terminate_local_two_stage("direct_continue", 2, 5, True, 50, False)
        self.assertTrue(term["ran_next_subtask"])
        # EP_LEN contract
        self.assertEqual(self.loop.EP_LEN, 360)

    def test_no_forged_next_when_sequence_exhausted(self):
        """F: no next_subtask when already on the last sequence skill."""
        _assert_no_cuda()
        sealed = {
            "chain_id": "end",
            "sequence": ["a", "b", "c", "d", "e"],
            "subtasks": [{"index": i, "name": x, "lang": x} for i, x in enumerate("abcde")],
        }
        annotations = {x: [x] for x in "abcde"}
        term = self.loop.terminate_local_two_stage("direct_handoff", 4, 5, True, 20, False)
        self.assertFalse(term["ran_next_subtask"])
        nxt = self.batch._run_next_subtask_if_needed(
            term, None, sealed, 4, None, None, None, self.batch._empty_ledger(), annotations,
        )
        self.assertIsNone(nxt)

    def test_natural_preflight_digest_gate(self):
        _assert_no_cuda()
        # On a dirty tree this may refuse; bind against current cpu_precheck if present and clean digest.
        pre = self.nat.CPU_PRECHECK
        if not pre.is_file():
            self.skipTest("cpu_precheck not yet written")
        payload = json.loads(pre.read_text())
        current = self.nat.compute_source_digest()
        # Byte-change rejection: mutate a tracked digest entry in a copy of precheck logic.
        bad = dict(payload)
        files = dict(bad.get("source_files_sha256") or {})
        if not files:
            self.skipTest("no source file map")
        key = next(iter(files))
        files[key] = "0" * 64
        with mock.patch.object(self.nat, "CPU_PRECHECK", pre):
            with mock.patch.object(self.nat, "compute_source_digest", return_value={
                "source_files_sha256": files,
                "source_digest_sha256": "1" * 64,
            }):
                with mock.patch("smoke_flower_calvin.code_dirty", return_value=("deadbeef", [])):
                    with self.assertRaises(self.nat.AuthError):
                        self.nat.check_preflight_or_raise()


if __name__ == "__main__":
    raise SystemExit(unittest.main())
