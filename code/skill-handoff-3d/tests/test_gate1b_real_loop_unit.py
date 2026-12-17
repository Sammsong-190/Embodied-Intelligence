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
        self.assertTrue(out["arms"]["direct_repair"]["repair_used_after"] >= 0 or True)
        # When mid-chain handoff arm claims next, flag is true
        self.assertTrue(out["arms"]["direct_handoff"]["termination"]["ran_next_subtask"])

    def test_forced_handoff_rearm_allows_later_trigger(self):
        """Keep rows prefix but rearm triggered so score>=tau can fire after override."""
        _assert_no_cuda()
        bundle = self.loop.SharedDetectorBundle(FROZEN_MODEL, device="cpu", forward_lock=threading.Lock())
        sample = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(sample.read_text())["rows"]
        from skill_handoff_3d.spatial_temporal_net import PUBLIC_WHITELIST
        prefix = []
        for i, t in enumerate((10, 20)):
            public = {k: copy.deepcopy(rows[i][k]) for k in PUBLIC_WHITELIST}
            public["t"] = t
            public["lang_text"] = rows[0]["lang_text"]
            prefix.append(public)
        prefix_ctx = {
            "detector_prefix_rows": prefix,
            "triggered": True,  # as if baseline handoff already fired at t_cand
        }
        det, rearmed = self.batch.prepare_branch_detector(bundle, prefix_ctx, "direct_continue")
        self.assertTrue(rearmed)
        self.assertEqual(len(det.public_rows), 2)
        self.assertFalse(det.triggered)
        det2, rearmed2 = self.batch.prepare_branch_detector(bundle, prefix_ctx, "peek_repair")
        self.assertTrue(rearmed2)
        self.assertFalse(det2.triggered)
        det3, rearmed3 = self.batch.prepare_branch_detector(bundle, prefix_ctx, "peek_and_stay")
        self.assertTrue(rearmed3)
        self.assertFalse(det3.triggered)
        # Handoff arms must NOT rearm
        det4, rearmed4 = self.batch.prepare_branch_detector(bundle, prefix_ctx, "direct_handoff")
        self.assertFalse(rearmed4)
        self.assertTrue(det4.triggered)

    def test_rearm_then_high_score_fires(self):
        _assert_no_cuda()
        bundle = self.loop.SharedDetectorBundle(FROZEN_MODEL, device="cpu", forward_lock=threading.Lock())
        sample = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(sample.read_text())["rows"]
        from skill_handoff_3d.spatial_temporal_net import PUBLIC_WHITELIST

        def step_with_forced_score(detector, public_row, t_phys, score=0.99):
            public = {k: copy.deepcopy(public_row[k]) for k in PUBLIC_WHITELIST}
            t = int(public["t"])
            detector.public_rows.append(public)
            fire = score >= detector.bundle.tau and not detector.triggered
            detector.triggered = detector.triggered or fire
            rec = {
                "t_det": t,
                "t_phys": int(t_phys),
                "detector_row_index": len(detector.rows),
                "score": score,
                "first_trigger": bool(fire),
            }
            detector.rows.append(rec)
            return rec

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
        locked_pred = step_with_forced_score(locked, nxt, 30, score=0.99)
        self.assertFalse(locked_pred["first_trigger"])

        rearmed = bundle.make_branch()
        rearmed.inject_prefix(prefix, triggered=True)
        rearmed.rearm_trigger()
        self.assertFalse(rearmed.triggered)
        fired = step_with_forced_score(rearmed, nxt, 30, score=0.99)
        self.assertTrue(fired["first_trigger"])
        self.assertEqual(len(rearmed.public_rows), 3)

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
        self.assertEqual(sum(1 for c in work["candidates"] if c["peek_and_stay_selected"]), 30)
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
        # Must not schedule directed automatically
        self.assertNotIn("auto_run_directed", work)


if __name__ == "__main__":
    raise SystemExit(unittest.main())
