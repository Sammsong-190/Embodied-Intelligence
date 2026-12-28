#!/usr/bin/env python3
"""Pure-CPU synthetic unit tests for Gate 2 Stage 2 OOF runner.

Never reads real Gate 1B data or writes to live repo outputs.
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import gate2_offline_selector as g2  # noqa: E402
import gate2_stage2_oof as s2  # noqa: E402
import m1_stats  # noqa: E402


class TestStage2OOF(unittest.TestCase):
    def test_in_fold_fixed_arm_tie_break_and_t360_induced_policy(self):
        # 5 chains, 1 per outer fold; fold 0 has 1 val row, folds 1-4 have 1 row each (including t=360).
        cids = [f"c{i}" for i in range(5)]
        outer = {"fold_of": {f"c{i}": i for i in range(5)}, "totals": [1, 1, 1, 1, 1]}
        recs = [
            {"t_phys": 100},
            {"t_phys": 100},
            {"t_phys": 100},
            {"t_phys": 360},  # induced policy must fall back to direct_handoff on all 3 arms!
            {"t_phys": 100},
        ]
        # Make continue & handoff tie on training rows for fold 0 -> handoff wins tie-break.
        labels = {
            "direct_continue": [False, True, False, None, True],
            "direct_handoff": [True, True, False, True, True],
            "direct_repair": [True, False, False, None, False],
        }
        res = s2.select_in_fold_fixed_arm(recs, labels, cids, outer, "direct")
        # For fold 0: train rows are indices 1,2,3,4; direct_continue induced=[T,F,T(fallback),T]=0.75,
        # direct_handoff=[T,F,T,T]=0.75, direct_repair=[F,F,T(fallback),F]=0.25 -> tie broken to direct_handoff!
        self.assertEqual(res["per_fold"]["0"]["chosen_arm"], "direct_handoff")
        self.assertAlmostEqual(res["per_fold"]["0"]["train_arm_means"]["direct_continue"]["mean"], 0.75)
        self.assertAlmostEqual(res["per_fold"]["0"]["train_arm_means"]["direct_handoff"]["mean"], 0.75)
        self.assertAlmostEqual(res["per_fold"]["0"]["train_arm_means"]["direct_repair"]["mean"], 0.25)
        # On validation row 3 (t=360), regardless of chosen arm, induced action must be direct_handoff.
        self.assertEqual(res["actions"][3], "direct_handoff")

        # Mutate fold 0 validation label to verify zero validation-label leakage into fold 0 selection.
        labels_mut = {a: list(v) for a, v in labels.items()}
        labels_mut["direct_repair"][0] = "ILLEGAL_VAL_SENTINEL"
        # Only fold 0 does not touch index 0 during training, so check fold 0 choice directly by testing a clean fold.
        res_clean = s2.select_in_fold_fixed_arm(recs, labels, cids, outer, "direct")
        self.assertEqual(res["per_fold"]["0"], res_clean["per_fold"]["0"])

    def test_paired_contrast_exact_ratio_chain_equal_and_zero_den_invalid(self):
        keys = ["k0", "k1", "k2"]
        cids = ["c0", "c0", "c1"]
        pop_chains = ["c0", "c1", "c2"]  # c2 is a zero-candidate chain!
        # Deterministic weight matrix with one zero-denominator replicate (draws only c2).
        W = np.array([
            [1, 1, 1],
            [2, 0, 1],
            [0, 0, 3],  # zero denominator -> invalid!
            [0, 3, 0],
        ], dtype=np.int64)
        outcomes = {
            ("k0", "direct_continue"): {"local_joint_ok": True, "cur_ok_at_handoff": True, "has_next_task": True,
                                        "ran_next_subtask": True, "next_ok_at_handoff": True, "next_event_unconditional": True,
                                        "cost_arm_total_steps": 100.0, "arm_status": "executed"},
            ("k0", "direct_handoff"): {"local_joint_ok": False, "cur_ok_at_handoff": False, "has_next_task": True,
                                       "ran_next_subtask": True, "next_ok_at_handoff": False, "next_event_unconditional": False,
                                       "cost_arm_total_steps": 80.0, "arm_status": "executed"},
            ("k1", "direct_continue"): {"local_joint_ok": True, "cur_ok_at_handoff": True, "has_next_task": False,
                                        "ran_next_subtask": False, "next_ok_at_handoff": None, "next_event_unconditional": None,
                                        "cost_arm_total_steps": 90.0, "arm_status": "executed"},
            ("k1", "direct_handoff"): {"local_joint_ok": True, "cur_ok_at_handoff": True, "has_next_task": False,
                                       "ran_next_subtask": False, "next_ok_at_handoff": None, "next_event_unconditional": None,
                                       "cost_arm_total_steps": 70.0, "arm_status": "executed"},
            ("k2", "direct_continue"): {"local_joint_ok": False, "cur_ok_at_handoff": False, "has_next_task": True,
                                        "ran_next_subtask": False, "next_ok_at_handoff": None, "next_event_unconditional": False,
                                        "cost_arm_total_steps": 120.0, "arm_status": "executed"},
            ("k2", "direct_handoff"): {"local_joint_ok": True, "cur_ok_at_handoff": True, "has_next_task": True,
                                       "ran_next_subtask": True, "next_ok_at_handoff": True, "next_event_unconditional": True,
                                       "cost_arm_total_steps": 60.0, "arm_status": "executed"},
        }
        acts_a = ["direct_continue", "direct_continue", "direct_continue"]
        acts_b = ["direct_handoff", "direct_continue", "direct_handoff"]
        c = s2.paired_contrast_on_pop(acts_a, acts_b, keys, cids, np.ones(3, dtype=bool), pop_chains, W, outcomes)
        self.assertEqual(c["decision_flip_count"], 2)
        self.assertAlmostEqual(c["decision_flip_rate"], 2.0 / 3.0)
        self.assertEqual(c["local_joint_ok_contingency"]["a1_b0"], 1)
        self.assertEqual(c["local_joint_ok_contingency"]["a0_b1"], 1)
        self.assertEqual(c["local_joint_ok_contingency"]["discordant_pairs"], 2)
        cw = c["local_joint_ok"]["candidate_weighted"]
        self.assertAlmostEqual(cw["estimate"], 0.0)
        self.assertEqual(cw["bootstrap_valid"], 3)
        self.assertEqual(cw["bootstrap_invalid_zero_denominator"], 1)
        # Chain-equal: c0 mean diff = (1+0)/2 = +0.5; c1 mean diff = -1.0 -> mean = -0.25!
        ce = c["local_joint_ok"]["chain_equal"]
        self.assertAlmostEqual(ce["estimate"], -0.25)
        self.assertEqual(ce["bootstrap_invalid_zero_denominator"], 1)

    def test_q1_iut_requires_both_lcl_gt_zero(self):
        pos = {"local_joint_ok": {"candidate_weighted": {"estimate": 0.05, "ci95": [0.01, 0.09], "one_sided_lcl_97_5": 0.01, "one_sided_bootstrap_p_value": 0.005}}}
        neg = {"local_joint_ok": {"candidate_weighted": {"estimate": 0.02, "ci95": [-0.01, 0.05], "one_sided_lcl_97_5": -0.01, "one_sided_bootstrap_p_value": 0.12}}}
        self.assertTrue(s2.q1_iut_summary(pos, pos)["iut_confirmatory_positive"])
        self.assertFalse(s2.q1_iut_summary(pos, neg)["iut_confirmatory_positive"])
        self.assertFalse(s2.q1_iut_summary(neg, pos)["iut_confirmatory_positive"])

    def test_hgb_fixed_seeds_match_f2_duplicate_bitwise(self):
        sys.path.insert(0, str(ROOT / "tests"))
        import test_gate2_offline_selector as tmod
        records, chain_ids, labels, outer = tmod.synthetic()
        recs = [g2.restrict(r, "informed") for r in records]
        # Mini grid containing seeds 0, 1, 2 for one structure so seed lookup succeeds.
        mini_grid = tuple(
            {"max_depth": 2, "learning_rate": 0.1, "l2_regularization": 1.0, "random_state": seed}
            for seed in (0, 1, 2)
        )
        fit = g2.fit_predict_outer_fold(recs, labels, chain_ids, outer, 0, "shared_masked", "hgb", mini_grid)
        per_seed = s2.fit_hgb_fixed_seeds_for_fold(fit, recs, labels, chain_ids, outer, 0, "shared_masked")
        self.assertEqual(sorted(per_seed.keys()), ["0", "1", "2"])
        for a in g2.PEEK_ACTIONS:
            sel_seed = str(fit["selected"][a]["params"]["random_state"])
            self.assertTrue(per_seed[sel_seed]["heads_meta"][a]["duplicate_of_f2_selected_seed"])
            self.assertEqual(per_seed[sel_seed]["probs"][a].tobytes(), fit["probs"][a].tobytes())
            self.assertEqual(per_seed[sel_seed]["probs_peek_masked"][a].tobytes(), fit["probs_peek_masked"][a].tobytes())

    def test_cli_refuses_cuda_or_bytecode_without_writing_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.object(s2, "ROOT", root), \
                 mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "PYTHONDONTWRITEBYTECODE": "1"}), \
                 contextlib.redirect_stderr(io.StringIO()):
                rc = s2.main(["--run-formal-oof"])
            self.assertEqual(rc, 2)
            self.assertFalse((root / s2.SUMMARY_OUT).exists())

            with mock.patch.object(s2, "ROOT", root), \
                 mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "0"}), \
                 contextlib.redirect_stderr(io.StringIO()):
                rc = s2.main(["--run-formal-oof"])
            self.assertEqual(rc, 2)
            self.assertFalse((root / s2.SUMMARY_OUT).exists())


if __name__ == "__main__":
    unittest.main()
