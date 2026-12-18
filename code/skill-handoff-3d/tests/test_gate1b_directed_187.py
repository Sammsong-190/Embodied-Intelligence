#!/usr/bin/env python3
"""Gate 1B Directed 187 regressions.

All tests here are STRUCTURAL: fake sessions / synthetic records / real sealed chain JSON
read-only. No WorkerSession, no Mesa, no FLOWER weights, no CUDA. Real-simulation evidence
comes only from the GPU run itself (sealed gate + session proxy logs), audited separately.
Every write goes to a TemporaryDirectory; accepted reports are never touched.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
STRUCTURAL = "structural"


def _load(path: Path, name: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    for p in (str(ROOT / "scripts"), str(ROOT / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_no_cuda(tc):
    import torch

    tc.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
    tc.assertFalse(torch.cuda.is_initialized())


def _fake_raw(oracle=False, ee=(0.0, 0.0, 0.4)):
    robot = np.zeros(15, dtype=np.float64)
    robot_bytes = robot.tobytes()
    return {
        "rgb": {
            "rgb_static": np.zeros((200, 200, 3), dtype=np.uint8),
            "rgb_gripper": np.zeros((84, 84, 3), dtype=np.uint8),
        },
        "physics": {
            "ee_pos": list(ee),
            "ee_orn": [0.0, 0.0, 0.0, 1.0],
            "blocks": {"block_red": {"pos": [0.1, 0.1, 0.0], "orn": [0.0, 0.0, 0.0, 1.0]}},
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


class FakeSession:
    def __init__(self):
        self.steps = 0
        self.tasks = []
        self.closed = False
        self.boot = {"cuda_visible_devices": "", "scales": {"max_rel_pos": 0.02, "magic_pos": 1.0}}

    def observe(self, _inc=True):
        return _fake_raw()

    def step(self, cmd, **kw):
        self.steps += 1
        return _fake_raw()

    def step_bits(self, bits, **kw):
        return _fake_raw()

    def begin_task(self, name, lang):
        self.tasks.append((name, lang))

    def reset(self, *a, **k):
        return None

    def close(self):
        self.closed = True


class _Base(unittest.TestCase):
    kind = STRUCTURAL

    @classmethod
    def setUpClass(cls):
        cls.d = _load(ROOT / "scripts/gate1b_directed_187.py", "gate1b_directed_187")
        cls.loop = _load(ROOT / "scripts/gate1b_real_loop.py", "gate1b_real_loop")
        cls.batch = _load(ROOT / "scripts/gate1b_4chain_gpu_batch.py", "gate1b_4chain_gpu_batch")
        cls.audit = _load(ROOT / "scripts/audit_gate1b_directed_187.py", "audit_gate1b_directed_187")

    @classmethod
    def workset(cls):
        if not hasattr(_Base, "_ws"):
            _Base._ws = cls.d.build_workset()
        return _Base._ws


class TestWorksetStructural(_Base):
    def test_counts_and_terminal(self):
        ws = self.workset()
        self.assertEqual(len(ws["candidates"]), 591)
        self.assertEqual(len(ws["truncated"]), 86)
        self.assertEqual(len(ws["chains_with_candidates"]), 185)
        self.assertEqual(len(ws["zero_candidate_chains"]), 2)
        idx = [c["directed_candidate_index"] for c in ws["candidates"]]
        self.assertEqual(idx, list(range(591)))
        keys = {self.d.candidate_key(c) for c in ws["candidates"]}
        self.assertEqual(len(keys), 591)
        terminal = [c for c in ws["candidates"] if c["t_phys"] == 360]
        self.assertEqual([c["directed_candidate_index"] for c in terminal], [180, 243])
        self.assertTrue(all(c["subtask_index"] == 3 for c in terminal))
        _assert_no_cuda(self)

    def test_workset_deterministic(self):
        a = self.workset()
        b = self.d.build_workset()
        for key in ("workset_sha256", "workset_full_sha256", "diagnostic_subset_sha256", "sealed_gate_set_sha256"):
            self.assertEqual(a[key], b[key])

    def test_sealed_gate_dedupe_with_reasons(self):
        ws = self.workset()
        gate = ws["sealed_gate_set"]
        self.assertEqual(len(gate), 8)
        keys = [self.d.candidate_key(g) for g in gate]
        self.assertEqual(len(set(keys)), 8)
        trunc_in_gate = [g for g in gate if g["truncated_sequence_last_executed"]]
        self.assertEqual(len(trunc_in_gate), 4)
        for g in trunc_in_gate:
            self.assertGreaterEqual(len(g["reasons"]), 2, g)
        first4 = ws["chains_with_candidates"][:4]
        self.assertTrue(all(g["chain_id"] in first4 for g in gate))

    def test_diagnostic_subset_budget(self):
        ws = self.workset()
        sel = [c for c in ws["candidates"] if c["peek_and_stay_selected"]]
        self.assertEqual(len(sel), 30)
        self.assertEqual(len({c["chain_id"] for c in sel}), 30)
        self.assertTrue(all(360 - c["t_phys"] >= 5 for c in sel))


class TestNextTaskStructural(_Base):
    def test_truncated_prefix_resolves_next_task(self):
        from smoke_flower_calvin import load_annotations

        ann = load_annotations()
        ws = self.workset()
        for c in ws["truncated"][:10]:
            sealed = self.d.load_sealed(c["chain_id"])
            si = c["subtask_index"]
            self.assertTrue(self.batch.is_truncated_sequence_last_executed(sealed, si))
            self.assertEqual(si + 1, len(sealed["subtasks"]))
            spec = self.batch.sequence_task_spec(sealed, ann, si + 1)
            self.assertEqual(spec["name"], sealed["sequence"][si + 1])
            self.assertEqual(spec["lang"], ann[spec["name"]][0])

    def test_handoff_arms_share_next_requirement(self):
        f = self.loop.terminate_local_two_stage
        for n in (3, 4, 5):
            for cur in range(n):
                for t in (40, 340, 350, 360):
                    a = f("direct_handoff", cur, n, True, t, False)
                    b = f("peek_handoff", cur, n, True, t, False)
                    self.assertEqual(a["ran_next_subtask"], b["ran_next_subtask"])
                    self.assertEqual(a["ran_next_subtask"], cur + 1 < n)
                    self.assertEqual(a["stop_mode"], "local_two_stage")

    def test_terminal_candidate_handoff_still_runs_next(self):
        ws = self.workset()
        for c in ws["candidates"]:
            if c["t_phys"] != 360:
                continue
            sealed = self.d.load_sealed(c["chain_id"])
            n = len(sealed["sequence"])
            term = self.loop.terminate_local_two_stage("peek_handoff", c["subtask_index"], n, True, 360, False)
            self.assertTrue(term["ran_next_subtask"])


class TestPeekBudgetStructural(_Base):
    def _peek(self, t, stay=False):
        clock = self.loop.DualClock(t_phys=t, t_det=t)
        budget = self.loop.BranchBudget()
        session = FakeSession()
        out = self.loop.run_peek_prefix(session, clock, budget, 1.0, stay=stay)
        return out, clock, budget, session

    def test_budget_rules_340_350_360(self):
        for t, executed in ((340, True), (350, True), (360, False)):
            out, clock, budget, session = self._peek(t)
            self.assertEqual(not out.get("skipped"), executed, t)
            self.assertEqual(session.steps, 10 if executed else 0)
            self.assertEqual(budget.peek_used, 1 if executed else 0)
            self.assertEqual(clock.t_phys, t + (10 if executed else 0))
            if not executed:
                self.assertEqual(out["reason"], "peek_skipped_insufficient_budget")
                self.assertNotIn("peek_obs_files", out)
        for t, executed in ((350, True), (355, True), (360, False)):
            out, clock, _, session = self._peek(t, stay=True)
            self.assertEqual(not out.get("skipped"), executed, t)
            self.assertEqual(session.steps, 5 if executed else 0)

    def test_peek_does_not_advance_t_det(self):
        for t in (40, 340, 350):
            out, clock, _, _ = self._peek(t)
            self.assertEqual(clock.t_det, t)
            self.assertEqual(out["t_det"], t)

    def test_blind_strip_at_construction(self):
        out, _, _, _ = self._peek(100)
        self.assertIsNone(out["blind"]["I_peek"])
        self.assertIsNone(out["blind"]["I_peek_derivatives"])
        self.assertEqual(out["blind"]["I_return"], out["I_return"])
        self.assertIsNotNone(out["informed"]["I_peek"])
        L = self.audit.Ledger()
        self.audit.check_blind_payload(L, "a", "shared_peek_prefix", out, stay=False)
        self.assertEqual(L.errors, [])
        leaked = copy.deepcopy(out)
        leaked["blind"]["I_peek"] = out["I_peek"]
        L2 = self.audit.Ledger()
        self.audit.check_blind_payload(L2, "a", "shared_peek_prefix", leaked, stay=False)
        self.assertIn("blind_I_peek_not_none", [e["check"] for e in L2.errors])

    def _synthetic_exp(self, t, selected=False):
        out, _, _, _ = self._peek(t)
        peek_rec = {k: out.get(k) for k in ("physical_steps", "I_peek", "I_return", "blind", "informed", "peek_obs_files")}
        shared = dict(peek_rec)
        shared["skipped"] = bool(out.get("skipped"))
        shared["termination"] = {"termination_reason": out.get("reason", "shared_prefix_complete")}
        arms = {
            "shared_peek_prefix": shared,
            "peek_continue": {"peek": out, "continuation": {"env_steps": 0 if t == 360 else 10, "t_phys": 360 if t == 360 else t + 20}},
            "peek_handoff": {"peek": peek_rec, "next_subtask": {"env_steps": 10}},
            "peek_repair": {"peek": out, "repair_skipped_at_limit": t >= 350},
            "direct_continue": {"continuation": {"env_steps": 0 if t == 360 else 10, "t_phys": 360 if t == 360 else t + 10}},
            "direct_handoff": {},
            "direct_repair": {"repair_skipped_at_limit": t == 360},
        }
        if selected:
            stay, _, _, _ = self._peek(t, stay=True)
            arms["peek_and_stay"] = stay
        return {"arms": arms}

    def test_classify_execution_denominators(self):
        entry = {"t_phys": 360, "peek_and_stay_selected": False}
        avail, elig = self.d.classify_execution(self._synthetic_exp(360), entry)
        self.assertFalse(avail["shared_peek_executed"])
        self.assertFalse(elig["valid_peek_treatment"])
        self.assertEqual(elig["excluded_reason"], "peek_skipped_insufficient_budget")
        self.assertTrue(avail["peek_handoff_next_subtask_without_executed_peek"])
        ops = {(o["arm"], o["operation"]) for o in avail["unexecuted_operations"]}
        self.assertIn(("shared_peek_prefix", "peek"), ops)
        self.assertIn(("direct_repair", "repair_retreat_and_recovery"), ops)
        self.assertIn(("direct_continue", "current_subtask_continuation"), ops)
        for t in (340, 350):
            avail, elig = self.d.classify_execution(self._synthetic_exp(t), {"t_phys": t, "peek_and_stay_selected": False})
            self.assertTrue(avail["shared_peek_executed"])
            self.assertTrue(elig["peek_perturbation_denominator"])
        avail, _ = self.d.classify_execution(self._synthetic_exp(350), {"t_phys": 350, "peek_and_stay_selected": False})
        self.assertEqual(avail["post_peek_current_subtask_budget"], 0)

    def test_classify_rejects_inconsistent_peek(self):
        exp = self._synthetic_exp(340)
        exp["arms"]["peek_handoff"]["peek"]["physical_steps"] = None
        with self.assertRaises(RuntimeError):
            self.d.classify_execution(exp, {"t_phys": 340, "peek_and_stay_selected": False})


class TestContinuationStructural(_Base):
    def test_mid_subtask_fork_keeps_detector_history(self):
        class State:
            def __init__(self, c):
                self.chunk_idx = c

            def fork(self):
                return State(self.chunk_idx)

        ctx = {
            "subtask_index": 1, "t_cand": 40, "lang": "x", "feat0": np.ones(3), "robot0": np.zeros(2),
            "initial_grids": (np.zeros(2), np.zeros(2)), "previous_feat": np.full(3, 2.0),
            "previous_grids": (np.ones(2), np.ones(2)), "detector_prefix_rows": [{"t": 10}, {"t": 20}, {"t": 30}, {"t": 40}],
            "triggered": False, "next_chunk_idx": 4, "next_actions": np.zeros((10, 7)), "policy_state": State(4),
            "gripper_sign": 1.0,
        }
        a = self.loop.fork_prefix_ctx(ctx)
        b = self.loop.fork_prefix_ctx(ctx)
        self.assertEqual(a["detector_prefix_rows"], ctx["detector_prefix_rows"])
        a["detector_prefix_rows"].append({"t": 50})
        a["previous_feat"][0] = 99
        self.assertEqual(len(b["detector_prefix_rows"]), 4)
        self.assertEqual(len(ctx["detector_prefix_rows"]), 4)
        self.assertEqual(float(ctx["previous_feat"][0]), 2.0)
        self.assertEqual(a["next_chunk_idx"], 4)

    def test_continuation_clock_check(self):
        good = {
            "blocks": [{"t_det": 50, "t_phys": 60, "decision_used_oracle": False},
                       {"t_det": 60, "t_phys": 70, "decision_used_oracle": False}],
            "env_steps": 20, "detector_inferences": 2, "flower_inferences": 3, "t_phys": 70, "t_det": 60,
            "decision_used_oracle": False, "nested_peek": False, "tail_physical_steps": 0,
        }
        L = self.audit.Ledger()
        self.assertEqual(self.audit.check_continuation_record(L, "a", "w", good, 40, 10), 20)
        self.assertEqual(L.errors, [])
        bad = copy.deepcopy(good)
        bad["blocks"][1]["t_det"] = 70
        L = self.audit.Ledger()
        self.audit.check_continuation_record(L, "a", "w", bad, 40, 10)
        self.assertIn("block_t_det_sequence", [e["check"] for e in L.errors])
        oracle = copy.deepcopy(good)
        oracle["decision_used_oracle"] = True
        L = self.audit.Ledger()
        self.audit.check_continuation_record(L, "a", "w", oracle, 40, 10)
        self.assertIn("continuation_decision_used_oracle", [e["check"] for e in L.errors])


class TestIsolationStructural(_Base):
    def test_recording_session_per_branch(self):
        logs = []

        def factory():
            log = self.d.new_session_log(len(logs))
            logs.append(log)
            return self.d.RecordingSession(FakeSession(), log)

        s1, s2 = factory(), factory()
        s1.begin_task("a", "la")
        s1.step_bits([0])
        s1.step(np.zeros(7))
        s1.begin_task("b", "lb")
        s2.step(np.zeros(7))
        s1.close()
        s2.close()
        self.assertEqual(logs[0]["replay_steps"], 1)
        self.assertEqual(logs[0]["env_steps"], 1)
        self.assertEqual(logs[0]["begin_task"][1], {"name": "b", "lang": "lb", "env_steps_before": 1, "replay_steps_before": 1})
        self.assertEqual(logs[1]["env_steps"], 1)
        self.assertEqual(logs[1]["begin_task"], [])
        self.assertTrue(all(l["closed"] for l in logs))

    def test_peek_obs_cross_atom_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.d.Paths(Path(tmp) / "out")
            paths.peek_obs.mkdir(parents=True)
            other = paths.peek_obs / "chainB_s0_t40_return.npz"
            np.savez_compressed(other, x=np.zeros(2))
            exp = {"arms": {"shared_peek_prefix": {"peek_obs_files": {"npz": str(other)}}}}
            with self.assertRaises(RuntimeError):
                self.d.collect_peek_obs(paths, "chainA_s0_t40", exp)
            mine = paths.peek_obs / "chainA_s0_t40_return.npz"
            np.savez_compressed(mine, x=np.zeros(2))
            stray = paths.peek_obs / "chainA_s0_t40_I_peek_static.png"
            stray.write_bytes(b"")
            exp = {"arms": {"shared_peek_prefix": {"peek_obs_files": {"npz": str(mine)}}}}
            with self.assertRaises(RuntimeError):
                self.d.collect_peek_obs(paths, "chainA_s0_t40", exp)
            stray.unlink()
            manifest = self.d.collect_peek_obs(paths, "chainA_s0_t40", exp)
            self.assertEqual(list(manifest), ["chainA_s0_t40_return.npz"])


class TestOracleStructural(_Base):
    def test_oracle_labels_do_not_change_scheduling(self):
        ws = self.workset()
        res = self.audit.oracle_invariance_check({"params": ws["frozen"]["candidate_rule"], "chains": ws["chains_with_candidates"][:20]})
        self.assertEqual(res["public_candidate_fields_mismatch_chains"], [])
        self.assertEqual(res["chains_tested"], 20)

    def test_blind_export_perturbation(self):
        self.assertTrue(self.audit.blind_export_perturbation_check(None)["blind_output_unchanged"])


class TestResumeAndAuditStructural(_Base):
    def _expect(self, ws):
        return {
            "source_digest_sha256": "s" * 64,
            "input_digest_sha256": "i" * 64,
            "workset_sha256": ws["workset_sha256"],
            "diagnostic_subset_sha256": ws["diagnostic_subset_sha256"],
        }

    def test_resume_does_not_trust_file_existence(self):
        ws = self.workset()
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.d.Paths(Path(tmp) / "out")
            paths.candidates.mkdir(parents=True)
            e0, e1 = ws["candidates"][0], ws["candidates"][1]
            (paths.candidates / self.d.atom_filename(e0)).write_text("{}", encoding="utf-8")
            (paths.candidates / self.d.atom_filename(e1)).write_text("not json", encoding="utf-8")
            (paths.candidates / "zzz_not_in_workset.json").write_text("{}", encoding="utf-8")
            valid, invalid = self.d.scan_existing_atoms(paths, ws, self._expect(ws), "testrun")
            self.assertEqual(valid, [])
            self.assertEqual(len(invalid), 3)
            self.assertTrue((paths.errors / "resume_invalid_atoms__testrun.json").is_file())

    def test_resume_rejects_wrong_digest(self):
        ws = self.workset()
        e0 = ws["candidates"][0]
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.d.Paths(Path(tmp) / "out")
            paths.candidates.mkdir(parents=True)
            rec = {
                "protocol": self.d.ATOM_PROTOCOL,
                "candidate": dict(e0),
                "run_provenance": {**self._expect(ws), "source_digest_sha256": "x" * 64,
                                   "run_head_revision": "h", "source_code_revision": "s", "run_id": "r"},
            }
            p = paths.candidates / self.d.atom_filename(e0)
            p.write_text(json.dumps(rec), encoding="utf-8")
            problems = self.d.validate_atom(p, e0, self._expect(ws), paths)
            self.assertIn("provenance_source_digest_sha256_mismatch", problems)
            self.assertTrue(any(x.startswith("missing_arm_") for x in problems))

    def test_publish_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.json"
            self.d.publish_atom(p, {"a": 1})
            with self.assertRaises(RuntimeError):
                self.d.publish_atom(p, {"a": 2})
            self.assertEqual(json.loads(p.read_text()), {"a": 1})

    def test_archive_incomplete_moves_leftovers(self):
        ws = self.workset()
        e0 = ws["candidates"][0]
        aid = self.d.atom_id(e0["chain_id"], e0["subtask_index"], e0["t_phys"])
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.d.Paths(Path(tmp) / "out")
            paths.peek_obs.mkdir(parents=True)
            paths.candidates.mkdir(parents=True)
            (paths.peek_obs / f"{aid}_return.npz").write_bytes(b"partial")
            (paths.candidates / ".x.json.tmp").write_bytes(b"partial")
            rec = self.d.archive_incomplete(paths, "r1", [e0])
            self.assertEqual(rec["n"], 2)
            self.assertFalse(any(paths.peek_obs.iterdir()))
            self.assertTrue((paths.incomplete / "r1" / "peek_obs" / f"{aid}_return.npz").is_file())

    def test_audit_rejects_missing_illegal_and_wrong_digest(self):
        ws = self.workset()
        e0 = ws["candidates"][0]
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.d.Paths(Path(tmp) / "out")
            paths.candidates.mkdir(parents=True)
            paths.peek_obs.mkdir(parents=True)
            self.d.write_json(paths.cpu_precheck, {
                "passed": True, "workset_sha256": ws["workset_sha256"],
                "diagnostic_subset_sha256": ws["diagnostic_subset_sha256"],
                "sealed_gate_set_sha256": ws["sealed_gate_set_sha256"],
                "source_digest_sha256": "s" * 64, "input_digest_sha256": "i" * 64,
            })
            rec = {
                "protocol": self.d.ATOM_PROTOCOL, "chain_id": e0["chain_id"],
                "directed_candidate_index": 0, "candidate": dict(e0),
                "expansion": {"candidate": dict(e0), "arms": {}},
                "run_provenance": {"source_digest_sha256": "x" * 64},
            }
            (paths.candidates / self.d.atom_filename(e0)).write_text(json.dumps(rec), encoding="utf-8")
            (paths.candidates / "illegal_s0_t10.json").write_text("{}", encoding="utf-8")
            out = self.audit.run_audit(paths)
            checks = {e["check"] for e in out["errors"]}
            self.assertFalse(out["payload"]["passed"])
            self.assertIn("provenance_source_digest_sha256", checks)
            self.assertIn("atom_not_in_workset", checks)
            self.assertIn("atom_missing", checks)
            self.assertIn("missing", checks)
            rc = self.audit.write_summary_audited(paths)
            self.assertEqual(rc, 1)
            self.assertTrue((paths.out / "summary_audit_failed.json").is_file())
            self.assertFalse((paths.out / "summary_audited.json").exists())
        _assert_no_cuda(self)

    def test_audit_self_test(self):
        self.assertEqual(self.audit.self_test(), 0)


class TestEntryGatesStructural(_Base):
    def test_gpu_refused_without_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.d.Paths(Path(tmp) / "out")
            rc = self.d.main(["--gpu"], paths=paths)
            self.assertNotEqual(rc, 0)
            payload = json.loads(paths.gpu_refused.read_text())
            self.assertIn("confirm", json.dumps(payload))
        _assert_no_cuda(self)

    def test_code_dirty_exact_exclusion(self):
        import smoke_flower_calvin as s

        self.assertIn("code/skill-handoff-3d/outputs/gate1b_directed_187/", s.DIRTY_PREFIXES)
        self.assertNotIn("code/skill-handoff-3d/outputs/", s.DIRTY_PREFIXES)
        self.assertIn("scripts/smoke_flower_calvin.py", self.d.SOURCE_BIND_FILES)

    def test_core_files_unchanged(self):
        res = self.d.check_core_files_unchanged()
        self.assertEqual(set(res), set(self.d.CORE_FILES))
        for row in res.values():
            self.assertEqual(row["accepted_sha256"], row["current_sha256"])


if __name__ == "__main__":
    unittest.main()
