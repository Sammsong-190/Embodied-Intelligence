#!/usr/bin/env python3
"""Gate 1B M1 analysis regressions.

All tests are STRUCTURAL: synthetic records or read-only sealed atoms; no simulator, no model
weights, no CUDA. Outputs go to TemporaryDirectory only; accepted reports are never written.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import m1_outcomes as mo  # noqa: E402
import m1_stats as ms  # noqa: E402

NAT = ROOT / "outputs/gate1b_natural_100/candidates"
DIR = ROOT / "outputs/gate1b_directed_187/candidates"
CHAINS = ROOT / "outputs/gate1a_287/chains"
T350 = "a34fb5fbf5a674f15efc5416b0ac8d34886ac49bf39e17002bd171bf8b2a83c5_s2_t350.json"


def _load_atom(path: Path):
    atom = json.loads(path.read_text())
    sealed = json.loads((CHAINS / f"{atom['candidate']['chain_id']}.json").read_text())
    return atom, sealed


def _directed_t360():
    ws = json.loads((ROOT / "outputs/gate1b_directed_187/workset.json").read_text())
    out = []
    for c in ws["candidates"]:
        if c["directed_candidate_index"] in (180, 243):
            out.append(DIR / f"{c['chain_id']}_s{c['subtask_index']}_t{c['t_phys']}.json")
    return out


def _block(t, oracle_last, steps=None, trigger=False, t_det=None):
    return {"t_phys": t, "t_det": t if t_det is None else t_det, "oracle_last": oracle_last,
            "oracle_steps": steps if steps is not None else [oracle_last] * 10,
            "detector_first_trigger": trigger, "rgb_static_sha256": f"h{t}"}


def _synthetic(t0=40, n_seq=3, si=0, cont_handoff_ok=True, next_ok=True):
    """Minimal consistent atom: candidate at t0, subtask si, sequence length n_seq."""
    sealed = {
        "chain_id": "c" * 64,
        "sequence": [f"task_{i}" for i in range(n_seq)],
        "subtasks": [{"blocks": [_block(t, False) for t in range(10, 100, 10)]} for _ in range(n_seq)],
    }
    has_next = si + 1 < n_seq
    sealed["subtasks"][si]["blocks"] = [_block(t, t == t0) for t in range(10, t0 + 10, 10)] + [_block(t, True) for t in range(t0 + 10, 200, 10)]

    def seg(start_det, start_phys, ok):
        b = _block(start_phys + 10, ok, trigger=True, t_det=start_det + 10)
        return {"blocks": [b], "handoff": {"t": start_det + 10, "score": 0.99}, "oracle_at_handoff": ok,
                "env_steps": 10, "flower_inferences": 2, "detector_inferences": 1, "truncated_by_360": False,
                "tail_physical_steps": 0, "t_phys": start_phys + 10, "t_det": start_det + 10}

    def nxt():
        s = seg(0, 0, next_ok)
        return s

    peek = {"physical_steps": 10, "I_peek": {"valid_token_mean": [0.0]}, "I_return": {"valid_token_mean": [0.0]},
            "oracle_before_peek": True, "oracle_at_apex": True, "oracle_after_return": True}
    term = lambda arm, ran: {"ran_next_subtask": ran, "truncated_at_360": False, "stop_mode": "local_two_stage", "arm": arm}
    arms = {
        "shared_peek_prefix": {**peek, "prefix_rgb_static_sha256": f"h{t0}"},
        "direct_handoff": {"t_phys": t0, "termination": term("direct_handoff", has_next)},
        "peek_handoff": {"t_phys": t0 + 10, "peek": dict(peek), "termination": term("peek_handoff", has_next)},
        "direct_continue": {"t_phys": t0 + 10, "continuation": seg(t0, t0, cont_handoff_ok), "termination": term("direct_continue", has_next)},
        "peek_continue": {"t_phys": t0 + 20, "peek": dict(peek), "continuation": seg(t0, t0 + 10, cont_handoff_ok), "termination": term("peek_continue", has_next)},
        "direct_repair": {"t_phys": t0 + 14, "repair_retreat_steps": 4, "repair_used_after": 1, "termination": term("direct_repair", has_next)},
        "peek_repair": {"t_phys": t0 + 24, "repair_retreat_steps": 4, "repair_used_after": 1, "peek": dict(peek), "termination": term("peek_repair", has_next)},
    }
    arms["direct_repair"]["repair_recovery"] = seg(t0, t0 + 4, cont_handoff_ok)
    arms["direct_repair"]["repair_continuation"] = arms["direct_repair"]["repair_recovery"]
    arms["peek_repair"]["repair_recovery"] = seg(t0, t0 + 14, cont_handoff_ok)
    arms["peek_repair"]["repair_continuation"] = arms["peek_repair"]["repair_recovery"]
    for a in arms.values():
        a.setdefault("prefix_rgb_static_sha256", f"h{t0}")
    if has_next:
        for a in ("direct_handoff", "peek_handoff", "direct_continue", "peek_continue", "direct_repair", "peek_repair"):
            arms[a]["next_subtask"] = nxt()
    # handoff 0, peek_handoff 10, continue 10, peek_continue 20, repair 14, peek_repair 24, shared peek 10.
    total = 0 + 10 + 10 + 20 + 14 + 24 + 10 + (60 if has_next else 0)
    atom = {
        "candidate": {"chain_id": sealed["chain_id"], "subtask_index": si, "t_phys": t0},
        "expansion": {"arms": arms, "ledger": {"env_steps_total": total, "flower_inferences": 8 + (12 if has_next else 0),
                                               "detector_inferences": 4 + (6 if has_next else 0)}},
    }
    return atom, sealed


class TestStrictTypes(unittest.TestCase):
    kind = "structural"

    def test_none_not_coerced(self):
        iss = mo.Issues()
        self.assertIsNone(mo.strict_bool(None, iss, "w", "f"))
        self.assertIsNone(mo.strict_bool(0, iss, "w", "f"))
        self.assertEqual([i["check"] for i in iss.items], ["oracle_unknown", "oracle_non_bool"])
        self.assertIs(mo.strict_bool(False, iss, "w", "f"), False)

    def test_required_field_missing_recorded(self):
        iss = mo.Issues()
        self.assertIsNone(mo.req({}, "x", iss, "w"))
        self.assertEqual(iss.items[0]["check"], "required_field_missing")


class TestSyntheticOutcomes(unittest.TestCase):
    kind = "structural"

    def test_consistent_synthetic(self):
        atom, sealed = _synthetic()
        rows, meta, iss = mo.derive_candidate(atom, sealed, "syn")
        self.assertEqual(iss.items, [])
        by = {r["arm"]: r for r in rows}
        self.assertTrue(all(r["arm_status"] == "executed" for r in rows))
        self.assertIs(by["direct_handoff"]["cur_ok_at_handoff"], True)
        self.assertEqual(by["direct_handoff"]["cur_ok_source"], "gate1a_block_at_t_cand.oracle_last")
        self.assertEqual(by["peek_handoff"]["cur_ok_source"], "branch_peek.oracle_after_return")
        self.assertIs(by["direct_continue"]["local_joint_ok"], True)
        # Repair alias counted once: 4 retreat + 10 recovery + next 10.
        self.assertEqual(by["direct_repair"]["cost_arm_total_steps"], 4 + 10 + 10)
        self.assertEqual(by["direct_repair"]["cost_repair_recovery_steps"], 10)
        self.assertEqual(by["peek_repair"]["cost_arm_total_steps"], 10 + 4 + 10 + 10)
        self.assertFalse(by["peek_continue"]["cur_ever_oracle_observation_complete"])
        self.assertTrue(by["direct_handoff"]["cur_ever_oracle_observation_complete"])

    def test_repair_alias_mismatch_flagged(self):
        atom, sealed = _synthetic()
        atom["expansion"]["arms"]["direct_repair"]["repair_continuation"] = copy.deepcopy(atom["expansion"]["arms"]["direct_repair"]["repair_recovery"])
        atom["expansion"]["arms"]["direct_repair"]["repair_continuation"]["env_steps"] = 99
        _, _, iss = mo.derive_candidate(atom, sealed, "syn")
        self.assertIn("repair_alias_differs", [i["check"] for i in iss.items])

    def test_handoff_block_oracle_cross_check(self):
        atom, sealed = _synthetic()
        atom["expansion"]["arms"]["direct_continue"]["continuation"]["oracle_at_handoff"] = False
        _, _, iss = mo.derive_candidate(atom, sealed, "syn")
        self.assertIn("handoff_block_oracle_mismatch", [i["check"] for i in iss.items])

    def test_last_task_vs_next_not_run(self):
        atom, sealed = _synthetic(n_seq=1, si=0)
        rows, _, _ = mo.derive_candidate(atom, sealed, "syn")
        self.assertTrue(all(r["next_status"] == "no_next_task_last_in_sequence" for r in rows))
        self.assertTrue(all(r["local_joint_ok"] == r["cur_ok_at_handoff"] for r in rows))
        atom2, sealed2 = _synthetic(cont_handoff_ok=True)
        cont = atom2["expansion"]["arms"]["direct_continue"]
        cont["continuation"]["handoff"] = None
        cont["termination"]["ran_next_subtask"] = False
        del cont["next_subtask"]
        rows2, _, _ = mo.derive_candidate(atom2, sealed2, "syn")
        dc = next(r for r in rows2 if r["arm"] == "direct_continue")
        self.assertEqual(dc["next_status"], "next_not_run_no_current_handoff")
        self.assertIs(dc["cur_ok_at_handoff"], False)
        self.assertIs(dc["local_joint_ok"], False)

    def test_unknown_next_oracle_keeps_joint_unknown(self):
        atom, sealed = _synthetic()
        atom["expansion"]["arms"]["direct_handoff"]["next_subtask"]["oracle_at_handoff"] = None
        rows, _, iss = mo.derive_candidate(atom, sealed, "syn")
        dh = next(r for r in rows if r["arm"] == "direct_handoff")
        self.assertIsNone(dh["next_ok_at_handoff"])
        self.assertIsNone(dh["local_joint_ok"])

    def test_no_future_label_leakage(self):
        import analyze_gate1b_m1 as an

        atom, sealed = _synthetic(t0=40)
        rows, _, _ = mo.derive_candidate(atom, sealed, "syn")
        mutated = an.future_mutated(an.minimal_sealed(sealed), 0, 40)
        rows_m, _, _ = mo.derive_candidate(atom, mutated, "syn")
        self.assertEqual(rows, rows_m)
        # Changing the current prefix must change the observation evidence.
        prefix_changed = copy.deepcopy(sealed)
        for b in prefix_changed["subtasks"][0]["blocks"]:
            if b["t_phys"] < 40:
                b["oracle_steps"] = [None] * 10
        rows_p, _, _ = mo.derive_candidate(atom, prefix_changed, "syn")
        self.assertNotEqual(rows, rows_p)


class TestRealBoundaries(unittest.TestCase):
    kind = "structural (read-only sealed atoms)"

    def test_directed_t360(self):
        paths = _directed_t360()
        self.assertEqual(len(paths), 2)
        for p in paths:
            atom, sealed = _load_atom(p)
            rows, meta, iss = mo.derive_candidate(atom, sealed, p.name)
            by = {r["arm"]: r for r in rows}
            self.assertIs(meta["sealed_oracle_last_at_t"], True)
            self.assertFalse(meta["valid_peek"])
            self.assertIsNone(atom["expansion"]["arms"]["shared_peek_prefix"].get("oracle_before_peek"))
            self.assertEqual(by["direct_handoff"]["arm_status"], "executed")
            self.assertIs(by["direct_handoff"]["cur_ok_at_handoff"], True)
            self.assertEqual(by["peek_handoff"]["arm_status"], "handoff_without_peek_insufficient_budget")
            self.assertIs(by["peek_handoff"]["ran_next_subtask"], True)
            self.assertFalse(by["peek_handoff"]["valid_peek_candidate"])
            for a in ("direct_continue", "direct_repair"):
                self.assertEqual(by[a]["arm_status"], "not_executable_no_current_budget")
                self.assertIsNone(by[a]["cur_ok_at_handoff"])
            for a in ("peek_continue", "peek_repair"):
                self.assertEqual(by[a]["arm_status"], "not_executable_peek_insufficient_budget")
                self.assertIsNone(by[a]["local_joint_ok"])
            self.assertEqual([i for i in iss.items if i["check"] != "oracle_unknown"], [])

    def test_natural_t350(self):
        atom, sealed = _load_atom(NAT / T350)
        rows, meta, iss = mo.derive_candidate(atom, sealed, T350)
        by = {r["arm"]: r for r in rows}
        self.assertTrue(meta["valid_peek"])
        for a in ("peek_continue", "peek_repair"):
            self.assertEqual(by[a]["arm_status"], "executed_budget_exhausted_after_peek")
            self.assertIs(by[a]["cur_ok_at_handoff"], False)
            self.assertTrue(by[a]["cur_reached_phys_limit"])
            self.assertEqual(by[a]["current_continuation_steps"], 0)
        self.assertTrue(by["peek_repair"]["repair_blocked_at_limit"])
        self.assertEqual(by["direct_continue"]["arm_status"], "executed")
        self.assertEqual(by["peek_handoff"]["cur_t_phys_end"], 360)
        self.assertTrue(by["peek_handoff"]["cur_handoff_at_phys_limit"])
        self.assertEqual([i for i in iss.items if i["check"] != "oracle_unknown"], [])


class TestStats(unittest.TestCase):
    kind = "structural"

    def test_multiplicity_not_deduplicated(self):
        W = np.array([[2, 0, 1]])
        r = ms.ratio_with_ci(np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]), W)
        self.assertAlmostEqual(r["ci95"][0], 2 / 3)
        Wset = np.array([[1, 0, 1]])
        self.assertAlmostEqual(ms.ratio_with_ci(np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]), Wset)["ci95"][0], 0.5)

    def test_zero_denominator_invalid_not_zero(self):
        r = ms.ratio_with_ci(np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([[2, 0], [0, 2]]))
        self.assertEqual(r["bootstrap_invalid_zero_denominator"], 1)
        self.assertEqual(r["bootstrap_valid"], 1)
        self.assertEqual(r["ci95"], [1.0, 1.0])

    def test_resample_weights_reproducible(self):
        a = ms.resample_weights(5, 50, 0)
        b = ms.resample_weights(5, 50, 0)
        self.assertTrue((a == b).all())
        self.assertTrue((a.sum(axis=1) == 5).all())

    def test_gap_definition(self):
        # Two chains, one row each; arm A succeeds on chain 0, arm B on chain 1.
        maxv = np.array([1.0, 1.0])
        arms = np.array([[1.0, 0.0], [0.0, 1.0]])
        den = np.array([1.0, 1.0])
        g = ms.gap_with_ci(maxv, arms, den, np.array([[1, 1]]))
        self.assertAlmostEqual(g["upper_bound_mean_of_per_candidate_max"], 1.0)
        self.assertAlmostEqual(g["best_fixed_arm_mean"], 0.5)
        self.assertAlmostEqual(g["estimate"], 0.5)
        self.assertGreaterEqual(g["upper_bound_mean_of_per_candidate_max"], max(g["fixed_arm_means"]))

    def test_best_of_unknown(self):
        self.assertEqual(ms.best_of([False, None, True]), 1)
        self.assertEqual(ms.best_of([False, False]), 0)
        self.assertIsNone(ms.best_of([False, None]))

    def test_chain_equal(self):
        r = ms.chain_equal_with_ci(np.array([1.0, 0.0, 0.0]), np.array([1.0, 4.0, 0.0]), np.array([[1, 1, 1]]))
        self.assertAlmostEqual(r["estimate"], 0.5)
        self.assertEqual(r["chains_with_rows"], 2)


class TestEntry(unittest.TestCase):
    kind = "structural"

    def test_refuses_without_empty_cuda_env(self):
        import analyze_gate1b_m1 as an

        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get("CUDA_VISIBLE_DEVICES")
            os.environ["CUDA_VISIBLE_DEVICES"] = "3"
            try:
                self.assertEqual(an.run(Path(tmp) / "out", 10), 2)
            finally:
                os.environ["CUDA_VISIBLE_DEVICES"] = old if old is not None else ""
            self.assertFalse((Path(tmp) / "out").exists())

    def test_snapshot_compare(self):
        import analyze_gate1b_m1 as an

        a = {"content_sha256": {"x": "1"}, "metadata_size_mtime_ns": {}}
        b = {"content_sha256": {"x": "2", "y": "3"}, "metadata_size_mtime_ns": {}}
        d = an.compare_snapshots(a, b)
        self.assertFalse(d["unchanged"])
        self.assertEqual(d["content_sha256"]["changed"], ["x"])
        self.assertEqual(d["content_sha256"]["added"], ["y"])

    def test_early_log_parse(self):
        import analyze_gate1b_m1 as an

        txt = "nat100_done 1/283 chain=008621b75310 s0 t90 wall=1\n===== RESUME after n_sub hotfix HEAD=4444969 2026-12-17T10:45:32+00:00 =====\nnat100_done 1/281 chain=aaaaaaaaaaaa s1 t10"
        early, (head, ts) = an.parse_early_natural_atoms(txt)
        self.assertEqual(len(early), 1)
        self.assertEqual(early[0]["chain_prefix"], "008621b75310")
        self.assertEqual(head, "4444969")


if __name__ == "__main__":
    unittest.main()
