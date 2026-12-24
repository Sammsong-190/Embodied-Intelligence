"""Unit tests for Gate 2 P1 selector hardening.

Synthetic fixtures and approved structural config/index checks only. No real labels, NPZ contents,
scaler/PCA/model fits on real data. Tests never call cpu_precheck() against the live worktree.
"""
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from collections import deque
from unittest import mock
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gate2_offline_selector as g  # noqa: E402

PY = sys.executable
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
_CACHE = {}


def block(t, score=0.1, first=False, **over):
    b = {
        "detector_score": float(score), "detector_first_trigger": False, "t_phys": t, "t_det": t,
        "tcp_pos": [0.1, 0.2, 0.3], "tcp_orn": [0.0, 0.1, 0.2],
        "delta_tcp_pos_prev_m": None if first else [0.01, 0.0, 0.0],
        "delta_tcp_orn_prev_rad": None if first else [0.0, 0.0, 0.01],
        "gripper_cmd_last": 1.0, "static_grid_l1_start": 0.5, "static_grid_l1_prev": None if first else 0.2,
        "gripper_grid_l1_start": 0.5, "gripper_grid_l1_prev": None if first else 0.3,
    }
    b.update(over)
    return b


def prefix(t0, scores=None):
    times = list(range(10, t0 + 1, 10))
    if scores is None:
        scores = [0.1] * len(times)
    if len(scores) != len(times):
        scores = list(scores) + [0.1] * (len(times) - len(scores))
    return [block(t, scores[i], first=(i == 0)) for i, t in enumerate(times)]


def record(t0=30, scores=None, group="nopeek", task="open_drawer", seed=0, subtask_index=1, is_last=False):
    blocks = prefix(t0, scores)
    rec = {"task_name": task, "subtask_index": subtask_index, "is_last_subtask": is_last,
           "t_phys": t0, "prefix_blocks": blocks}
    rng = np.random.default_rng(seed)
    if group in ("blind", "informed"):
        rec.update({"I_return_static_grid": rng.random((8, 8, 3)), "I_return_gripper_grid": rng.random((4, 4, 3)),
                    "I_return_valid_token_mean": rng.normal(size=1024), "I_return_robot_obs": rng.normal(size=15)})
    if group == "informed":
        rec.update({"I_peek_static_grid": rng.random((8, 8, 3)), "I_peek_gripper_grid": rng.random((4, 4, 3)),
                    "I_peek_valid_token_mean": rng.normal(size=1024)})
    return rec


def sealed_chain(sequence=None, n_saved=None, t_end=40, future=True):
    sequence = list(sequence or ["open_drawer", "move_slider_left", "place_in_slider", "close_drawer", "turn_on_lightbulb"])
    n_saved = len(sequence) if n_saved is None else n_saved
    subtasks = []
    for si in range(n_saved):
        blocks = prefix(t_end)
        if future:
            blocks = blocks + [block(t_end + 10, 0.2, first=False)]
            blocks[-1]["oracle_success"] = True
            blocks[-1]["cost_steps"] = 9
        subtasks.append({"index": si, "name": sequence[si], "blocks": blocks,
                         "oracle_any": True, "handoff": {"t": 20}})
    return {"sequence": sequence, "subtasks": subtasks, "chain_id": "syn-chain",
            "first_failure_subtask": 1, "failure_mode": "timeout"}


def write_npz(path, group="informed", **override):
    rng = np.random.default_rng(0)
    arrays = {
        "I_return_static_grid": rng.random((8, 8, 3)),
        "I_return_gripper_grid": rng.random((4, 4, 3)),
        "I_return_valid_token_mean": rng.normal(size=1024),
        "I_return_robot_obs": rng.normal(size=15),
        "I_peek_static_grid": rng.random((8, 8, 3)),
        "I_peek_gripper_grid": rng.random((4, 4, 3)),
        "I_peek_valid_token_mean": rng.normal(size=1024),
        "I_peek_robot_obs": rng.normal(size=15),
    }
    arrays.update(override)
    np.savez(path, **arrays)
    return path


def config_ids():
    sets = json.loads((ROOT / g.CONFIG_PATH).read_text())["sets"]
    return sets["natural_ids"], sets["directed_ids"]


def synthetic():
    if "syn" not in _CACHE:
        records, chain_ids, labels = g.synthetic_records()
        _CACHE["syn"] = (records, chain_ids, labels, g.synthetic_outer(chain_ids))
    return _CACHE["syn"]


def fitted(model_name, family="lr"):
    key = (model_name, family)
    if key not in _CACHE:
        records, chain_ids, labels, outer = synthetic()
        recs = [g.restrict(r, g.MODEL_ROLES[model_name]["group"]) for r in records]
        _CACHE[key] = g.fit_predict_outer_fold(recs, labels, chain_ids, outer, 0, model_name, family,
                                               g.SYNTHETIC_HGB_SMOKE_GRID)
    return _CACHE[key]


def layout_dims(pipe):
    return {b["block"]: b["dim"] for b in pipe.layout}


def block_slice(pipe, name):
    b = next(b for b in pipe.layout if b["block"] == name)
    return slice(b["start"], b["end"])


def expect_fail(testcase, fn, prefix):
    with testcase.assertRaises(g.FailClosed) as cm:
        fn()
    testcase.assertTrue(cm.exception.reason.startswith(prefix), cm.exception.reason)
    return cm.exception


class TestFolds(unittest.TestCase):
    def test_01_outer_fold_totals(self):
        outer = g.build_outer_folds(*config_ids())
        self.assertEqual(outer["totals"], [59, 58, 57, 57, 56])
        self.assertEqual(outer["n_folds"], 5)
        self.assertEqual(outer["counts_by_stratum"], {"natural_only": [15, 15, 15, 15, 14],
                                                      "overlap": [6, 5, 5, 5, 5],
                                                      "directed_only": [38, 38, 37, 37, 37]})

    def test_02_strata_sizes_and_fail_closed(self):
        nat, dirs = config_ids()
        outer = g.build_outer_folds(nat, dirs)
        self.assertEqual(outer["stratum_sizes"], {"natural_only": 74, "overlap": 26, "directed_only": 187})
        self.assertEqual(len(outer["fold_of"]), 287)
        expect_fail(self, lambda: g.build_outer_folds(nat[:-1], dirs), "stratum_sizes_mismatch")

    def test_03_inner_folds_exclude_validation(self):
        outer = g.build_outer_folds(*config_ids())
        for k in range(5):
            inner = g.build_inner_folds(outer, k)
            val = {c for c, f in outer["fold_of"].items() if f == k}
            self.assertFalse(val & set(inner["fold_of"]))
            self.assertEqual(set(inner["fold_of"]) | val, set(outer["fold_of"]))
            self.assertEqual(inner["n_folds"], 4)
        records, chain_ids, labels, syn_outer = synthetic()
        res = fitted("no_peek")
        val_chains = {chain_ids[i] for i in res["validation_rows"]}
        self.assertTrue(val_chains)
        self.assertTrue(all(syn_outer["fold_of"][c] == 0 for c in val_chains))
        self.assertFalse(val_chains & set(g.build_inner_folds(syn_outer, 0)["fold_of"]))

    def test_04_no_chain_spans_folds(self):
        outer = g.build_outer_folds(*config_ids())
        rows = [c for c in outer["fold_of"] for _ in range(3)]
        folds = g.row_folds(rows, outer["fold_of"])
        by_chain = {}
        for c, f in zip(rows, folds):
            by_chain.setdefault(c, set()).add(f)
        self.assertTrue(all(len(v) == 1 for v in by_chain.values()))
        expect_fail(self, lambda: g.row_folds(["not-a-chain"], outer["fold_of"]), "row_chain_without_fold")


class TestTaskEncoding(unittest.TestCase):
    def test_05_unknown_task_all_zero(self):
        enc = g.TaskEncoder().fit(["open_drawer", "close_drawer"])
        self.assertTrue(np.all(enc.transform(["definitely_unseen_task"])[0] == 0.0))
        fam_only = enc.transform(["lift_red_block_table"])[0]
        self.assertTrue(np.all(fam_only[: len(enc.name_columns)] == 0.0))
        self.assertEqual(fam_only[len(enc.name_columns) + g.FAMILY_ORDER.index("lift")], 1.0)

    def test_06_lift_pink_block_drawer_family(self):
        self.assertEqual(g.TASK_FAMILY["lift_pink_block_drawer"], "lift")
        self.assertEqual(g.FAMILY_ORDER, ("close", "lift", "move", "open", "place", "push", "rotate",
                                          "stack", "turn", "unstack"))
        text = (ROOT / g.SPEC_PATH).read_text()
        sec = text.split("### B.4", 1)[1].split("###", 1)[0]
        spec_map = {}
        for line in sec.splitlines():
            m = re.match(r"^\| (`[^|]+`) \| `(\w+)` \|$", line.strip())
            if m:
                for name in re.findall(r"`(\w+)`", m.group(1)):
                    spec_map[name] = m.group(2)
        self.assertEqual(spec_map, g.TASK_FAMILY)


class TestWhitelist(unittest.TestCase):
    def assertReason(self, rec, group, prefix):
        expect_fail(self, lambda: g.validate_record(rec, group), prefix)

    def test_07_rejects_oracle_and_branch_fields(self):
        cases = {"oracle_last_subtask_success": "oracle_field", "local_joint_ok": "branch_outcome",
                 "cur_ok_at_handoff": "branch_outcome", "tcp_return_error_mm": "tcp_return_error_audit_only",
                 "max_block_drift_mm": "block_drift_audit_only", "first_failure_subtask": "failure_label",
                 "next_task_name": "future_task_name", "cost_arm_steps": "cost_label",
                 "language_instruction": "language_string_not_encoded", "chain_id": "audit_metadata",
                 "I_peek_robot_obs": "peek_proprio_excluded", "grasp_retained": "grasp_label_audit_only",
                 "some_new_field": "not_whitelisted"}
        for key, reason in cases.items():
            rec = record()
            rec[key] = 1
            self.assertReason(rec, "nopeek", reason)
        rec = record()
        rec["prefix_blocks"][-1]["oracle_ok"] = True
        self.assertReason(rec, "nopeek", "oracle_field")
        rec = record(t0=20)
        rec["prefix_blocks"][0]["detector_score"] = None
        self.assertReason(rec, "nopeek", "illegal_missing")
        rec = record(t0=20)
        rec["t_phys"] = 10
        self.assertReason(rec, "nopeek", "future_block_t_phys_gt_t0")

    def test_08_nopeek_has_no_return_or_peek(self):
        self.assertFalse(any(k.startswith("I_") for k in g.GROUP_KEYS["nopeek"]))
        self.assertReason(record(group="blind"), "nopeek", "return_visual_not_allowed_for_group")
        self.assertNotIn("I_return_static_grid", layout_dims(fitted("no_peek")["pipeline"]))

    def test_09_blind_has_no_peek(self):
        self.assertFalse(any(k.startswith("I_peek") for k in g.GROUP_KEYS["blind"]))
        self.assertTrue(set(g.RETURN_KEYS) <= set(g.GROUP_KEYS["blind"]))
        self.assertReason(record(group="informed"), "blind", "peek_visual_not_allowed_for_group")
        dims = layout_dims(fitted("independent_blind")["pipeline"])
        self.assertFalse(any(k.startswith("I_peek") for k in dims))

    def test_10_informed_has_peek(self):
        self.assertTrue(set(g.PEEK_KEYS) <= set(g.GROUP_KEYS["informed"]))
        self.assertNotIn("I_peek_robot_obs", g.GROUP_KEYS["informed"])
        g.validate_record(record(group="informed"), "informed")
        rec = record(group="informed")
        del rec["I_peek_gripper_grid"]
        self.assertReason(rec, "informed", "required_field_missing")
        rec = record(group="informed")
        rec["I_peek_static_grid"] = rec["I_peek_static_grid"].astype(np.float32)
        self.assertReason(rec, "informed", "visual_dtype_not_float64")


class TestMasks(unittest.TestCase):
    def test_11_t360_direct_handoff_only(self):
        self.assertEqual(g.legal_actions(360, "six"), ["direct_handoff"])
        g.validate_record(g.synthetic_boundary_record(350, "informed", seed=350), "informed")
        g.validate_record(g.synthetic_boundary_record(360, "nopeek", seed=360), "nopeek")
        self.assertEqual(g.legal_actions(360, "peek"), [])
        self.assertEqual(g.choose_action({"direct_continue": 0.9, "direct_handoff": 0.1, "direct_repair": 0.9},
                                         g.legal_actions(360, "direct"), "direct"), "direct_handoff")

    def test_12_t350_masks_peek_continue_repair(self):
        self.assertEqual(g.legal_actions(350, "six"), list(g.DIRECT_ACTIONS) + ["peek_handoff"])
        self.assertEqual(g.legal_actions(340, "six"), list(g.DIRECT_ACTIONS) + list(g.PEEK_ACTIONS))
        self.assertEqual(g.choose_action({"peek_continue": 0.9, "peek_handoff": 0.1, "peek_repair": 0.9},
                                         g.legal_actions(350, "peek"), "peek"), "peek_handoff")
        rows = [{"in_union": True, "t_phys": t, "in_natural": n, "in_directed_nonoverlap": not n}
                for t, n in ((340, True), (350, True), (360, False))]
        self.assertEqual(g.support_sets(rows)["counts"]["main"], 1)

    def test_t360_direct_mask_keeps_only_handoff(self):
        records = [{"t_phys": 360}]
        labels = {a: [False] for a in g.DIRECT_ACTIONS}
        masked, audit = g.mask_action_labels(records, labels, "direct")
        self.assertEqual(masked, {
            "direct_continue": [None], "direct_handoff": [False], "direct_repair": [None],
        })
        self.assertEqual(audit["direct_handoff"]["n_legal"], 1)
        self.assertEqual(audit["direct_continue"]["n_masked"], 1)
        self.assertEqual(audit["direct_repair"]["n_masked"], 1)

    def test_budget_label_mask_excludes_illegal_labels(self):
        records = [record(t0=350, group="informed"), record(t0=360, group="nopeek")]
        labels = {a: [False, True] for a in g.PEEK_ACTIONS}
        masked, audit = g.mask_action_labels(records, labels, "peek")
        self.assertEqual(masked["peek_handoff"], [False, None])
        self.assertEqual(masked["peek_continue"], [None, None])
        self.assertEqual(masked["peek_repair"], [None, None])
        self.assertEqual(audit["peek_handoff"]["n_masked"], 1)
        self.assertEqual(audit["peek_continue"]["n_masked"], 2)
        self.assertEqual(audit["peek_repair"]["n_masked"], 2)
        malformed = {a: ["1", False] for a in g.PEEK_ACTIONS}
        expect_fail(self, lambda: g.mask_action_labels(records, malformed, "peek"), "illegal_label")

    def test_actions_from_probabilities_validates_masked_and_no_legal_rows(self):
        edge350 = [{"t_phys": 350}]
        expect_fail(self, lambda: g.actions_from_probabilities(
            edge350, {"peek_continue": [np.nan], "peek_handoff": [0.5], "peek_repair": [0.5]}, "peek"),
            "non_finite_action_prob")
        expect_fail(self, lambda: g.actions_from_probabilities(
            edge350, {"peek_continue": [999.0], "peek_handoff": [True], "peek_repair": [0.5]}, "peek"),
            "action_prob_out_of_range")
        expect_fail(self, lambda: g.actions_from_probabilities(
            edge350, {"peek_continue": [0.5], "peek_handoff": [np.bool_(True)], "peek_repair": [0.5]}, "peek"),
            "invalid_action_prob_bool")
        expect_fail(self, lambda: g.actions_from_probabilities(
            [{"t_phys": 360}], {"peek_continue": [np.inf], "peek_handoff": [0.5], "peek_repair": [0.5]}, "peek"),
            "non_finite_action_prob")
        expect_fail(self, lambda: g.actions_from_probabilities(
            edge350, [0.5, 0.5, 0.5], "peek"), "probabilities_not_dict")
        expect_fail(self, lambda: g.actions_from_probabilities(
            edge350, {"peek_continue": ["0.5"], "peek_handoff": [0.5], "peek_repair": [0.5]}, "peek"),
            "invalid_action_prob_type")
        for mixed in ([0.5, True], [np.float64(0.5), np.bool_(True)], [0, True], (0.5, False)):
            with self.subTest(mixed=repr(mixed)):
                expect_fail(self, lambda mixed=mixed: g.actions_from_probabilities(
                    [{"t_phys": 340}, {"t_phys": 340}],
                    {"peek_continue": mixed, "peek_handoff": [0.5, 0.5],
                     "peek_repair": [0.5, 0.5]}, "peek"), "invalid_action_prob_bool")
        for unsupported in (deque([0.5, True]), iter([0.5, True])):
            with self.subTest(unsupported=type(unsupported).__name__):
                expect_fail(self, lambda unsupported=unsupported: g.actions_from_probabilities(
                    [{"t_phys": 340}, {"t_phys": 340}],
                    {"peek_continue": unsupported, "peek_handoff": [0.5, 0.5],
                     "peek_repair": [0.5, 0.5]}, "peek"), "invalid_action_prob_container")


class TestSummaries(unittest.TestCase):
    def test_13_std_ddof0(self):
        self.assertEqual(g.prefix_summaries(record(t0=20, scores=(0.0, 1.0)))["score_std"], 0.5)

    def test_14_argmax_tie_earliest(self):
        self.assertEqual(g.prefix_summaries(record(t0=30, scores=(0.9, 0.2, 0.9)))["score_argmax_blocks_before_current"], 2)
        self.assertEqual(g.prefix_summaries(record(t0=40, scores=(0.1, 0.9, 0.9, 0.3)))["score_argmax_blocks_before_current"], 2)

    def test_15_trigger_strictly_before_t0(self):
        self.assertFalse(g.prefix_summaries(record(t0=30, scores=(0.1, 0.2, 0.95)))["triggered_before_t0"])
        self.assertTrue(g.prefix_summaries(record(t0=30, scores=(0.1, 0.88, 0.2)))["triggered_before_t0"])
        self.assertFalse(g.prefix_summaries(record(t0=30, scores=(0.1, 0.8799, 0.2)))["triggered_before_t0"])

    def test_16_diffs_use_j_ge_1_only(self):
        rec = record(t0=40, scores=(0.1, 0.2, 0.3, 0.4))
        b = rec["prefix_blocks"]
        # first-block diffs must stay None; poison values are rejected by schema, so only j>=1 values are aggregated
        b[1]["static_grid_l1_prev"], b[2]["static_grid_l1_prev"], b[3]["static_grid_l1_prev"] = 1.0, 5.0, 3.0
        s = g.prefix_summaries(rec)
        self.assertEqual(s["static_l1_prev"], (3.0, 5.0))
        self.assertAlmostEqual(s["tcp_disp"][2], 0.03)

    def test_17_missing_has_is_present(self):
        rec = record(t0=10, scores=(0.3,))
        self.assertIsNone(g.prefix_summaries(rec)["tcp_disp"])
        raw = g._raw_blocks(rec)
        bv = dict(zip(g.binary_columns(), raw["binary"]))
        self.assertEqual(bv["h0.static_grid_l1_prev.is_present"], 0.0)
        self.assertEqual(bv["h1.block_is_present"], 0.0)
        self.assertEqual(bv["summary.tcp_disp.is_present"], 0.0)
        self.assertTrue(any(raw["history_continuous_missing"]))
        train = [record(t0=30 + 10 * (n % 3), seed=n, task="open_drawer") for n in range(8)]
        pipe = g.FeaturePipeline("nopeek").fit(train)
        X = pipe.transform([rec])
        self.assertTrue(np.all(np.isfinite(X)))
        full = g._raw_blocks(record(t0=30))
        self.assertEqual(dict(zip(g.binary_columns(), full["binary"]))["h1.block_is_present"], 1.0)


class TestPreprocessing(unittest.TestCase):
    def test_18_binary_unscaled(self):
        pipe = fitted("shared_masked")["pipeline"]
        records, _, _, _ = synthetic()
        recs = [g.restrict(r, "informed") for r in records[:10]]
        X = pipe.transform(recs, 1)
        sl = block_slice(pipe, "binary_and_onehot")
        self.assertTrue(set(np.unique(X[:, sl]).tolist()) <= {0.0, 1.0})
        nb = len(g.binary_columns())
        raw_bin = np.asarray([g._raw_blocks(r)["binary"] for r in recs])
        self.assertTrue(np.array_equal(X[:, sl][:, -1 - nb:-1], raw_bin))
        self.assertTrue(np.all(X[:, sl][:, -1] == 1.0))
        self.assertFalse(next(b for b in pipe.layout if b["block"] == "binary_and_onehot")["scaled"])

    def test_19_visual_dims(self):
        dims = layout_dims(fitted("shared_masked")["pipeline"])
        for pre in ("I_return", "I_peek"):
            self.assertEqual((dims[f"{pre}_static_grid"], dims[f"{pre}_gripper_grid"], dims[f"{pre}_valid_token_mean"]),
                             (192, 48, 32))
        expect_fail(self, lambda: g.FeaturePipeline("blind").fit([record(t0=40, group="blind", seed=i) for i in range(10)]),
                    "pca_insufficient_training_rows")


class TestLossAndTies(unittest.TestCase):
    def test_20_clip_1e15(self):
        self.assertEqual(g.P_CLIP, 1e-15)
        self.assertAlmostEqual(g.log_loss_f64([True], [0.0]), -math.log(1e-15), places=9)
        self.assertTrue(math.isfinite(g.log_loss_f64([True, False], [0.0, 1.0])))

    def test_21_loss_key_rounding(self):
        self.assertEqual(g.loss_key(0.1234567890125), Decimal("0.123456789012"))
        self.assertEqual(g.loss_key(0.1234567890135), Decimal("0.123456789014"))
        self.assertEqual(g.loss_key(0.6931471805599453), Decimal("0.693147180560"))

    def test_22_lr_ties(self):
        res = [{"params": {"C": c}, "loss": 0.3 + d} for c, d in ((1.0, 0.0), (0.01, 1e-14), (0.1, 0.0))]
        ranked = g.rank_candidates("lr", res)
        self.assertEqual([r["params"]["C"] for r in ranked], [0.01, 0.1, 1.0])
        self.assertEqual(g.rank_candidates("lr", [{"params": {"C": 0.001}, "loss": 0.31},
                                                   {"params": {"C": 1.0}, "loss": 0.30}])[0]["params"]["C"], 1.0)

    def test_23_hgb_ties(self):
        def p(d, lr, l2, rs):
            return {"max_depth": d, "learning_rate": lr, "l2_regularization": l2, "random_state": rs}
        res = [{"params": q, "loss": 0.25} for q in (p(3, 0.05, 10.0, 0), p(2, 0.1, 10.0, 0), p(2, 0.05, 1.0, 0),
                                                     p(2, 0.05, 10.0, 1), p(2, 0.05, 10.0, 0))]
        ranked = [r["params"] for r in g.rank_candidates("hgb", res)]
        self.assertEqual(ranked, [p(2, 0.05, 10.0, 0), p(2, 0.05, 10.0, 1), p(2, 0.05, 1.0, 0),
                                  p(2, 0.1, 10.0, 0), p(3, 0.05, 10.0, 0)])
        self.assertEqual(len(g.HGB_GRID), 24)
        self.assertEqual(g.choose_action({"direct_continue": 0.5, "direct_handoff": 0.5, "direct_repair": 0.5},
                                         list(g.DIRECT_ACTIONS), "direct"), "direct_handoff")
        self.assertEqual(g.choose_action({"direct_continue": 0.5, "direct_handoff": 0.4, "direct_repair": 0.5},
                                         list(g.DIRECT_ACTIONS), "direct"), "direct_continue")


class TestMasking(unittest.TestCase):
    def test_24_paired_weights(self):
        pipe = fitted("shared_masked")["pipeline"]
        records, _, _, _ = synthetic()
        recs = [g.restrict(r, "informed") for r in records[:7]]
        X, y, w = g.paired_masked_training(pipe, recs, [True] * 7)
        self.assertEqual(X.shape[0], 14)
        self.assertTrue(np.all(w == 0.5))
        self.assertTrue(np.allclose(w[:7] + w[7:], 1.0))
        for name in g.PEEK_KEYS:
            sl = block_slice(pipe, name)
            self.assertTrue(np.all(X[7:, sl] == 0.0))
            self.assertFalse(np.all(X[:7, sl] == 0.0))
        expect_fail(self, lambda: g.paired_masked_training(
            fitted("independent_blind")["pipeline"], [g.restrict(r, "blind") for r in recs], [True] * 7),
                    "paired_masking_requires_informed_layout")

    def test_25_blind_zero_perturb_invariance(self):
        records, _, _, _ = synthetic()
        for family in ("lr", "hgb"):
            res = fitted("shared_masked", family)
            rep = g.zero_leak_check(res, [g.restrict(records[i], "informed") for i in res["validation_rows"]])
            self.assertTrue(rep["passed"], family)
            self.assertTrue(rep["peek_blocks_all_zero"])
            self.assertTrue(rep["peek_visible_indicator_zero"])

    def test_26_independent_blind_supplementary_only(self):
        role = g.MODEL_ROLES["independent_blind"]
        self.assertEqual(role["role"], "supplementary_cpu_control_only")
        self.assertFalse(role["replaces_primary_comparison"])
        for item in ("S0", "S2", "cost_sensitive_selector", "selective_peek", "gpu", "simulator", "online_closed_loop"):
            self.assertIn(item, g.NOT_AUTHORIZED)
        res = fitted("independent_blind")
        self.assertEqual(res["probs_peek_masked"], {})
        self.assertEqual(sorted(res["selected"]), sorted(g.PEEK_ACTIONS))

    def test_28_shared_masked_outputs_visible_zero_actions(self):
        res = fitted("shared_masked")
        self.assertEqual(set(res["probs_peek_masked"]), set(g.PEEK_ACTIONS))
        self.assertEqual(len(res["actions_peek_masked"]), len(res["validation_rows"]))
        sig = g._selection_signature(res)
        self.assertEqual(set(sig["probs_peek_masked"]), set(g.PEEK_ACTIONS))
        self.assertEqual(sig["actions_peek_masked"], res["actions_peek_masked"])
        records, _, _, _ = synthetic()
        rep = g.zero_leak_check(res, [g.restrict(records[i], "informed") for i in res["validation_rows"]])
        self.assertTrue(rep["stored_masked_probs_bitwise_equal"])
        self.assertTrue(rep["stored_masked_actions_equal"])

    def test_29_zero_leak_covers_masked_actions(self):
        records, _, _, _ = synthetic()
        rep = g.zero_leak_check(fitted("shared_masked"),
                                [g.restrict(records[i], "informed") for i in fitted("shared_masked")["validation_rows"]])
        self.assertTrue(rep["masked_actions_bitwise_equal"])

    def test_30_inner_prediction_audits_are_serialized(self):
        res = fitted("shared_masked")
        for action in g.PEEK_ACTIONS:
            ranked = res["audit"][action]["selection"]
            self.assertTrue(ranked)
            for candidate in ranked:
                self.assertEqual(len(candidate["per_inner_fold_prediction_visible_1"]), g.N_INNER)
                self.assertEqual(len(candidate["per_inner_fold_prediction_visible_0"]), g.N_INNER)
                self.assertTrue(all(x is not None for x in candidate["per_inner_fold_prediction_visible_1"]))
                self.assertTrue(all(x is not None for x in candidate["per_inner_fold_prediction_visible_0"]))

    def test_prediction_fallback_audit_is_distinct_from_fit(self):
        X = np.zeros((4, 3), dtype=np.float64)
        head = g.BinaryHead("lr", {"C": 1.0}).fit(X, [True, False, True, False])
        original_predict = head.model.predict_proba
        head.model.predict_proba = lambda Z: np.full((len(Z), 2), np.nan, dtype=np.float64)
        try:
            out = head.predict_proba(X[:2])
        finally:
            head.model.predict_proba = original_predict
        self.assertTrue(np.all(np.isfinite(out)))
        audit = head.prediction_audits[-1]
        self.assertEqual(audit["prediction_status"], "fallback_prior_nonfinite_predictions")
        self.assertEqual(audit["prediction_fallback_reason"], "nonfinite_or_out_of_range_predictions")
        self.assertIsNone(head.fit_audit["fallback_reason"])
        head.model.classes_ = np.asarray([0, 2])
        out = head.predict_proba(X[:2])
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertEqual(head.prediction_audits[-1]["prediction_status"],
                         "fallback_prior_invalid_model_classes")


class TestRuntimeHygiene(unittest.TestCase):
    def test_27_no_cuda_torch_pybullet_calvin_flower(self):
        code = (
            "import sys, json; sys.path.insert(0, 'scripts'); import gate2_offline_selector as g; "
            "bad = ('torch', 'pybullet', 'calvin_env', 'calvin_agent', 'flower', 'pycuda', 'cupy'); "
            "print(json.dumps({'mods': sorted(m for m in sys.modules if m.split('.')[0] in bad), "
            "'threads': g.thread_audit()['env']}))"
        )
        out = subprocess.run([PY, "-c", code], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        rep = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(rep["mods"], [])
        self.assertTrue(all(v == "1" for v in rep["threads"].values()))
        src = (ROOT / "scripts" / "gate2_offline_selector.py").read_text()
        self.assertIsNone(re.search(r"^\s*(import|from)\s+(torch|pybullet|calvin\w*|flower\w*)\b", src, re.M))
        bad_env = dict(ENV, CUDA_VISIBLE_DEVICES="0")
        out = subprocess.run([PY, "scripts/gate2_offline_selector.py", "--self-test"], cwd=ROOT,
                             env=bad_env, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 2)


class TestP1HistorySchema(unittest.TestCase):
    def test_complete_prefix_and_clock(self):
        g.validate_record(record(t0=30), "nopeek")
        for t0 in (10, 20, 30, 340, 350, 360):
            if t0 <= 40 or t0 >= 340:
                rec = record(t0=min(t0, 40) if t0 < 100 else 40)
                # explicit long prefixes for boundary clocks
        rec = record(t0=40)
        rec["t_phys"] = 40
        g.validate_record(rec, "nopeek")

    def test_non_integer_and_bool_time(self):
        for bad in (30.0, True, "30", np.int64(30)):
            rec = record(t0=30)
            rec["t_phys"] = bad
            expect_fail(self, lambda rec=rec: g.validate_record(rec, "nopeek"), "not_strict_int")
        rec = record(t0=30)
        rec["prefix_blocks"][1]["t_phys"] = 20.0
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "not_strict_int")

    def test_t_det_mismatch(self):
        rec = record(t0=30)
        rec["prefix_blocks"][1]["t_det"] = 10
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "t_det_ne_t_phys")

    def test_missing_first_middle_candidate_duplicate_disorder(self):
        rec = record(t0=30)
        rec["prefix_blocks"] = rec["prefix_blocks"][1:]
        rec["t_phys"] = 30
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "missing_first_prefix_block")
        rec = record(t0=40)
        rec["prefix_blocks"] = [rec["prefix_blocks"][0], rec["prefix_blocks"][2], rec["prefix_blocks"][3]]
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "incomplete_prefix_times")
        rec = record(t0=30)
        rec["prefix_blocks"] = rec["prefix_blocks"][:-1]
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "candidate_block_missing")
        rec = record(t0=30)
        rec["prefix_blocks"][2] = dict(rec["prefix_blocks"][1])
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "duplicate_prefix_time")
        rec = record(t0=30)
        rec["prefix_blocks"] = [rec["prefix_blocks"][0], rec["prefix_blocks"][2], rec["prefix_blocks"][1]]
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "prefix_blocks_not_increasing")

    def test_off_grid_time(self):
        rec = record(t0=30)
        rec["t_phys"] = 25
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "t_phys_not_on_block_grid")

    def test_diff_null_rules_and_vectors(self):
        rec = record(t0=20)
        rec["prefix_blocks"][1]["static_grid_l1_prev"] = None
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "illegal_missing")
        rec = record(t0=20)
        rec["prefix_blocks"][0]["delta_tcp_pos_prev_m"] = [0.0, 0.0, 0.0]
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "first_block_diff_not_null")
        rec = record(t0=20)
        rec["prefix_blocks"][0]["tcp_pos"] = [0.1, 0.2]
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "not_vec3")
        rec = record(t0=20)
        rec["prefix_blocks"][1]["tcp_orn"] = [0.0, float("nan"), 0.1]
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "non_finite")
        rec = record(t0=20)
        rec["prefix_blocks"][0]["detector_first_trigger"] = 1
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "not_strict_bool")
        rec = record(t0=20)
        rec["prefix_blocks"][0]["detector_score"] = True
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "not_finite_real")
        rec = record(t0=20)
        rec["prefix_blocks"][0]["gripper_cmd_last"] = "1.0"
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "not_finite_real")
        rec = record(t0=20)
        rec["prefix_blocks"][1]["static_grid_l1_prev"] = -0.1
        expect_fail(self, lambda: g.validate_record(rec, "nopeek"), "negative")

    def test_subtask_index_and_truncated_sequence(self):
        sealed = sealed_chain(n_saved=2, t_end=30)
        rec = g.build_record(sealed, 1, 30, "nopeek")
        self.assertEqual(rec["subtask_index"], 1)
        self.assertIs(rec["is_last_subtask"], False)
        self.assertEqual(rec["task_name"], sealed["sequence"][1])
        last = g.build_record(sealed_chain(n_saved=5, t_end=20), 4, 20, "nopeek")
        self.assertIs(last["is_last_subtask"], True)
        expect_fail(self, lambda: g.build_record(sealed, -1, 20, "nopeek"), "subtask_index_out_of_range")
        expect_fail(self, lambda: g.build_record(sealed, True, 20, "nopeek"), "not_strict_int")
        bad = sealed_chain(n_saved=2, t_end=20)
        bad["subtasks"][1]["name"] = "close_drawer"
        expect_fail(self, lambda: g.build_record(bad, 1, 20, "nopeek"), "task_name_mismatch_sequence")
        bad = sealed_chain(n_saved=2, t_end=20)
        bad["subtasks"][1]["index"] = 0
        expect_fail(self, lambda: g.build_record(bad, 1, 20, "nopeek"), "subtask_index_mismatch")

    def test_future_blocks_not_read(self):
        sealed = sealed_chain(t_end=30, future=True)
        a = g.build_record(sealed, 0, 30, "nopeek")
        sealed["subtasks"][0]["blocks"][-1]["detector_score"] = 0.99
        sealed["subtasks"][0]["blocks"][-1]["tcp_pos"] = [9.0, 9.0, 9.0]
        b = g.build_record(sealed, 0, 30, "nopeek")
        self.assertEqual(a["prefix_blocks"], b["prefix_blocks"])
        self.assertEqual(a["prefix_blocks"][-1]["t_phys"], 30)

    def test_raw_dims_and_padding(self):
        raw = g._raw_blocks(record(t0=10))
        for name, dim in g.RAW_DIMS.items():
            self.assertEqual(len(raw[name]), dim)
        self.assertTrue(all(raw["history_continuous_missing"][i] for i in range(19, 59)))
        # t0=30 window includes the subtask's first block, whose four diff fields are legal missing.
        raw30 = g._raw_blocks(record(t0=30))
        self.assertTrue(any(raw30["history_continuous_missing"]))
        raw40 = g._raw_blocks(record(t0=40))
        self.assertFalse(any(raw40["history_continuous_missing"]))


class TestP1MissingAndLabels(unittest.TestCase):
    def test_all_missing_training_column_fails(self):
        rows = [record(t0=10, seed=i) for i in range(6)]
        expect_fail(self, lambda: g.FeaturePipeline("nopeek").fit(rows), "training_column_all_missing")

    def test_illegal_nan_not_zeroed(self):
        train = [record(t0=40, seed=i) for i in range(6)]
        pipe = g.FeaturePipeline("nopeek").fit(train)
        bad = record(t0=40)
        bad["prefix_blocks"][1]["detector_score"] = float("nan")
        expect_fail(self, lambda: pipe.transform([bad]), "non_finite")
        expect_fail(self, lambda: g.FeaturePipeline("nopeek").fit([]), "empty_fit_records")
        expect_fail(self, lambda: pipe.transform([]), "empty_transform_records")

    def test_label_normalization(self):
        self.assertIs(g.normalize_binary_label(True), True)
        self.assertIs(g.normalize_binary_label(False), False)
        self.assertIs(g.normalize_binary_label(np.bool_(True)), True)
        self.assertIs(g.normalize_binary_label(np.bool_(False)), False)
        self.assertIs(g.normalize_binary_label("True"), True)
        self.assertIs(g.normalize_binary_label("False"), False)
        self.assertIsNone(g.normalize_binary_label(None))
        self.assertIsNone(g.normalize_binary_label(""))
        for bad in (0, 1, 0.0, 1.0, "0", "1", "true", "false", " True", "False ", "None", "nan",
                    float("nan"), float("inf")):
            expect_fail(self, lambda bad=bad: g.normalize_binary_label(bad), "illegal_label")

    def test_head_contract(self):
        X = np.zeros((4, 3))
        y = [True, False, True, False]
        head = g.BinaryHead("lr", {"C": 1.0}).fit(X, y)
        self.assertEqual(head.fit_audit["n_valid"], 4)
        expect_fail(self, lambda: g.BinaryHead("lr", {"C": 1.0}).fit(X, y[:3]), "head_length_mismatch_Xy")
        expect_fail(self, lambda: g.BinaryHead("lr", {"C": 1.0}).fit(X, y, [1.0, 1.0]), "head_weight_shape")
        expect_fail(self, lambda: g.BinaryHead("lr", {"C": 1.0}).fit(X, y, [1.0, 1.0, 0.0, 1.0]),
                    "head_weight_nonfinite_or_nonpositive")
        expect_fail(self, lambda: g.BinaryHead("lr", {"C": 1.0}).fit(X, y, [1.0, 1.0, float("nan"), 1.0]),
                    "head_weight_nonfinite_or_nonpositive")
        expect_fail(self, lambda: g.BinaryHead("lr", {"C": 1.0}).fit(X, [None, None, None, None]),
                    "no_labelled_training_rows")
        expect_fail(self, lambda: g.BinaryHead("lr", {"C": 1.0}).fit(X, [1, 0, 1, 0]), "illegal_label")
        single = g.BinaryHead("lr", {"C": 1.0}).fit(X, [True, True, True, None])
        self.assertEqual(single.fit_audit["fit_status"], "constant_single_class")
        self.assertTrue(np.allclose(single.predict_proba(X), single.prior))
        # negative index must not wrap a short weight vector into a match
        expect_fail(self, lambda: g.BinaryHead("lr", {"C": 1.0}).fit(X, y, np.ones(3)), "head_weight_shape")

    def test_log_loss_guards(self):
        expect_fail(self, lambda: g.log_loss_f64([], []), "log_loss_length")
        expect_fail(self, lambda: g.log_loss_f64([True], [0.2, 0.3]), "log_loss_length")
        expect_fail(self, lambda: g.log_loss_f64([True], [float("nan")]), "log_loss_prob_non_finite")
        expect_fail(self, lambda: g.log_loss_f64([True], [1.2]), "log_loss_prob_out_of_range")
        expect_fail(self, lambda: g.log_loss_f64([1.0], [0.2]), "illegal_label")
        expect_fail(self, lambda: g.loss_key(float("nan")), "loss_key_non_finite")

    def test_choose_action_guards(self):
        expect_fail(self, lambda: g.choose_action({"direct_handoff": 0.2}, [], "direct"), "no_legal_action")
        expect_fail(self, lambda: g.choose_action({"direct_handoff": 0.2}, ["direct_handoff", "direct_handoff"], "direct"),
                    "duplicate_legal_action")
        expect_fail(self, lambda: g.choose_action({"direct_continue": 0.2}, ["direct_handoff"], "direct"),
                    "missing_action_score")
        expect_fail(self, lambda: g.choose_action({"direct_handoff": float("nan")}, ["direct_handoff"], "direct"),
                    "non_finite_action_prob")
        expect_fail(self, lambda: g.choose_action({"direct_handoff": None}, ["direct_handoff"], "direct"),
                    "non_finite_action_prob")
        expect_fail(self, lambda: g.choose_action({"peek_handoff": 0.9, "direct_handoff": 0.1},
                                                  ["direct_handoff", "peek_handoff"], "direct"),
                    "illegal_action_in_legal_set")


class TestP1MaskAndFiles(unittest.TestCase):
    def test_peek_visible_rejected_values(self):
        pipe = fitted("shared_masked")["pipeline"]
        rec = g.restrict(synthetic()[0][0], "informed")
        for bad in (2, -1, 0.5, 0.0, 1.0, "0", "1", True, False, None, float("nan"), float("inf")):
            expect_fail(self, lambda bad=bad: pipe.transform([rec], bad), "invalid_peek_visible")
        blind = fitted("independent_blind")["pipeline"]
        brec = g.restrict(synthetic()[0][0], "blind")
        expect_fail(self, lambda: blind.transform([brec], 0), "invalid_peek_visible")
        X = pipe.transform([rec], 0)
        self.assertTrue(np.all(X[:, -1] == 0.0))
        for name in g.PEEK_KEYS:
            self.assertTrue(np.all(X[:, block_slice(pipe, name)] == 0.0))

    def test_string_zero_does_not_unmask(self):
        pipe = fitted("shared_masked")["pipeline"]
        rec = g.restrict(synthetic()[0][0], "informed")
        expect_fail(self, lambda: pipe.transform([rec], "0"), "invalid_peek_visible")

    def test_informed_connectivity(self):
        res = fitted("shared_masked")
        records = synthetic()[0]
        rep = g.informed_connectivity_check(res["pipeline"], [g.restrict(records[i], "informed") for i in res["validation_rows"][:8]])
        self.assertTrue(rep["passed"], rep)

    def test_file_interfaces_and_projection(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            npz = write_npz(td / "obs.npz")
            sealed = sealed_chain(n_saved=2, t_end=30, future=True)
            informed = g.build_record(sealed, 1, 30, "informed", npz)
            blind = g.build_record(sealed, 1, 30, "blind", npz)
            self.assertNotIn("I_peek_static_grid", blind)
            self.assertIn("I_peek_static_grid", informed)
            expect_fail(self, lambda: g.build_record(sealed, 0, 20, "nopeek", npz), "nopeek_npz_path_rejected")
            nopeek = g.build_record(sealed, 0, 20, "nopeek")
            self.assertEqual(set(nopeek), set(g.BASE_KEYS))
            # Blind must not index peek arrays: wrap load and record keys.
            accessed = []
            real_load = np.load

            def wrapped(path, allow_pickle=False):
                raw = real_load(path, allow_pickle=allow_pickle)

                class W:
                    files = raw.files
                    def __getitem__(self, k):
                        accessed.append(k)
                        return raw[k]
                    def __enter__(self):
                        return self
                    def __exit__(self, *a):
                        raw.close()
                        return False
                return W()

            g.np.load = wrapped
            try:
                g.build_record(sealed, 0, 20, "blind", npz)
            finally:
                g.np.load = real_load
            self.assertTrue(accessed)
            self.assertFalse(any(k.startswith("I_peek") for k in accessed))
            # forbidden mutation of sealed audit/oracle/future fields
            base = g.build_record(sealed, 0, 20, "nopeek")
            sealed["first_failure_subtask"] = 4
            sealed["failure_mode"] = "other"
            sealed["chain_id"] = "mutated"
            sealed["subtasks"][0]["oracle_any"] = False
            sealed["sequence"] = list(sealed["sequence"])  # names unchanged
            sealed["subtasks"][0]["blocks"][-1]["detector_score"] = 0.77
            again = g.build_record(sealed, 0, 20, "nopeek")
            self.assertEqual(base, again)
            # bad npz cases
            expect_fail(self, lambda: g.load_obs_npz(td / "missing.npz", g.RETURN_KEYS), "npz_missing")
            (td / "bad.npz").write_bytes(b"not an npz")
            expect_fail(self, lambda: g.load_obs_npz(td / "bad.npz", g.RETURN_KEYS), "npz_unreadable")
            write_npz(td / "f32.npz", I_return_robot_obs=np.zeros(15, dtype=np.float32))
            expect_fail(self, lambda: g.load_obs_npz(td / "f32.npz", ["I_return_robot_obs"]), "npz_dtype")
            write_npz(td / "shape.npz", I_return_robot_obs=np.zeros(14, dtype=np.float64))
            expect_fail(self, lambda: g.load_obs_npz(td / "shape.npz", ["I_return_robot_obs"]), "npz_shape")
            nan = np.zeros(15); nan[0] = np.nan
            write_npz(td / "nan.npz", I_return_robot_obs=nan)
            expect_fail(self, lambda: g.load_obs_npz(td / "nan.npz", ["I_return_robot_obs"]), "npz_non_finite")
            inf = np.zeros(15); inf[1] = np.inf
            write_npz(td / "inf.npz", I_return_robot_obs=inf)
            expect_fail(self, lambda: g.load_obs_npz(td / "inf.npz", ["I_return_robot_obs"]), "npz_non_finite")
            write_npz(td / "obj.npz", I_return_robot_obs=np.array([None] * 15, dtype=object))
            expect_fail(self, lambda: g.load_obs_npz(td / "obj.npz", ["I_return_robot_obs"]), "npz_")
            # missing key
            np.savez(td / "nokey.npz", I_return_robot_obs=np.zeros(15))
            expect_fail(self, lambda: g.load_obs_npz(td / "nokey.npz", g.RETURN_KEYS), "npz_key_missing")

    def test_csv_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "labels.csv"
            keys = ["c_s0_t20", "c_s0_t30"]
            rows = [
                {"key": "c_s0_t30", "arm": "peek_handoff", "local_joint_ok": "False"},
                {"key": "c_s0_t20", "arm": "peek_continue", "local_joint_ok": "True"},
                {"key": "c_s0_t20", "arm": "peek_handoff", "local_joint_ok": ""},
                {"key": "c_s0_t30", "arm": "peek_continue", "local_joint_ok": "True"},
                {"key": "c_s0_t20", "arm": "peek_repair", "local_joint_ok": "False"},
                {"key": "c_s0_t30", "arm": "peek_repair", "local_joint_ok": "True"},
            ]
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["key", "arm", "local_joint_ok"])
                w.writeheader()
                w.writerows(rows)
            got = g.load_label_csv(path, keys, g.PEEK_ACTIONS)
            self.assertEqual(got["peek_continue"], [True, True])
            self.assertEqual(got["peek_handoff"], [None, False])
            self.assertEqual(got["peek_repair"], [False, True])
            # duplicate
            with path.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=["key", "arm", "local_joint_ok"]).writerow(rows[0])
            expect_fail(self, lambda: g.load_label_csv(path, keys, g.PEEK_ACTIONS), "csv_duplicate_candidate_action")
            bad = Path(td) / "bad.csv"
            with bad.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["key", "arm", "local_joint_ok"])
                w.writeheader()
                for r in rows:
                    rr = dict(r)
                    if rr["key"] == "c_s0_t20" and rr["arm"] == "peek_continue":
                        rr["local_joint_ok"] = "true"
                    w.writerow(rr)
            expect_fail(self, lambda: g.load_label_csv(bad, keys, g.PEEK_ACTIONS), "illegal_label")
            missing = Path(td) / "miss.csv"
            with missing.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["key", "arm"])
                w.writeheader()
                w.writerow({"key": "c_s0_t20", "arm": "peek_continue"})
            expect_fail(self, lambda: g.load_label_csv(missing, keys, g.PEEK_ACTIONS), "csv_missing_field")

    def test_csv_universe_validation_then_slice(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "universe.csv"
            keys = ["c_s0_t20", "c_s0_t30"]
            rows = [{"key": k, "arm": a, "local_joint_ok": "True"}
                    for k in keys for a in g.KNOWN_ACTIONS]
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["key", "arm", "local_joint_ok"])
                w.writeheader()
                w.writerows(rows)
            got = g.load_label_csv_universe(path, keys, [keys[1]])
            self.assertEqual(set(got), set(g.KNOWN_ACTIONS))
            self.assertEqual({a: values[0] for a, values in got.items()},
                             {a: True for a in g.KNOWN_ACTIONS})
            peek = g.load_label_csv_universe(path, keys, [keys[1]], selected_actions=g.PEEK_ACTIONS)
            self.assertEqual(set(peek), set(g.PEEK_ACTIONS))
            for bad_keys, reason in (([keys[0], keys[0]], "csv_selected_keys_invalid"),
                                     ([], "csv_selected_keys_invalid")):
                expect_fail(self, lambda bad_keys=bad_keys: g.load_label_csv_universe(
                    path, keys, bad_keys), reason)
            expect_fail(self, lambda: g.load_label_csv_universe(path, keys, [keys[1]], actions=g.PEEK_ACTIONS),
                        "csv_universe_requires_all_known_actions")
            extra = dict(rows[0], key="unknown_s0_t20")
            with path.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=["key", "arm", "local_joint_ok"]).writerow(extra)
            expect_fail(self, lambda: g.load_label_csv_universe(path, keys), "csv_unexpected_candidate")


class TestP1IsolationAndAudit(unittest.TestCase):
    def test_inner_isolation_unknown_task_and_pairing_after_fit(self):
        records, chain_ids, labels, outer = synthetic()
        inner = g.build_inner_folds(outer, 0)
        train_ids = [c for c, f in outer["fold_of"].items() if f != 0]
        recs = [g.restrict(r, "informed") for r in records]
        # mutate inner validation features and confirm inner scaler digest unchanged
        folds = g.row_folds(chain_ids, outer["fold_of"])
        tr_idx = [i for i, f in enumerate(folds) if f != 0]
        tr = [recs[i] for i in tr_idx]
        tr_ids = [chain_ids[i] for i in tr_idx]
        cache = g.build_inner_cache(tr, tr_ids, inner["fold_of"], "informed", True)
        inner_folds = g.row_folds(tr_ids, inner["fold_of"])
        val_local = [i for i, f in enumerate(inner_folds) if f == 0]
        tr_local = [i for i, f in enumerate(inner_folds) if f != 0]
        pipe_a = g.FeaturePipeline("informed").fit([tr[i] for i in tr_local])
        mutated = []
        for i, r in enumerate(tr):
            rr = dict(r)
            if i in val_local:
                rr = dict(r)
                rr["I_return_robot_obs"] = np.asarray(r["I_return_robot_obs"]) + 1.0
                rr["task_name"] = "unseen_inner_task"
            mutated.append(rr)
        pipe_b = g.FeaturePipeline("informed").fit([mutated[i] for i in tr_local])
        self.assertEqual(pipe_a.fitted_state_digest()["sha256"], pipe_b.fitted_state_digest()["sha256"])
        # unknown task on validation encodes name columns as zero
        enc = pipe_a.task.transform(["unseen_inner_task"])[0]
        self.assertTrue(np.all(enc[: len(pipe_a.task.name_columns)] == 0.0))
        # paired copies stay inside the inner training matrix
        self.assertEqual(cache["folds"][0]["Xtr"].shape[0], 2 * len(tr_local))
        self.assertTrue(set(tr_ids[i] for i in val_local).isdisjoint(set(tr_ids[i] for i in tr_local)))
        # same chain stays in one outer fold
        self.assertTrue(all(len({outer["fold_of"][c] for c in chain_ids if c == cid}) == 1 for cid in set(chain_ids)))

    def test_outer_mutations_and_selection_audit(self):
        records, chain_ids, labels, outer = synthetic()
        lab = g.outer_label_mutation_check(records, labels, chain_ids, outer)
        feat = g.outer_feature_mutation_check(records, labels, chain_ids, outer)
        self.assertTrue(lab["passed"], lab)
        self.assertTrue(feat["passed"], feat)
        fit = fitted("shared_masked", "lr")
        sel = fit["audit"]["peek_continue"]["selection"]
        self.assertEqual(len(sel), 4)
        self.assertEqual(sum(1 for r in sel if r["selected"]), 1)
        for key in ("params", "raw_loss", "loss_key", "rank", "selected", "per_inner_fold_counts",
                    "per_inner_fold_fit_status", "per_inner_fold_warnings", "per_inner_fold_fallback",
                    "per_inner_fold_fit_fallback", "per_inner_fold_prediction_fallback_visible_1",
                    "per_inner_fold_prediction_fallback_visible_0", "loss_visible_1", "loss_visible_0",
                    "combined_loss"):
            self.assertIn(key, sel[0])
        self.assertAlmostEqual(sel[0]["combined_loss"], 0.5 * sel[0]["loss_visible_1"] + 0.5 * sel[0]["loss_visible_0"])
        fit_audit = fit["audit"]["peek_continue"]["fit"]
        self.assertEqual(fit_audit["n_paired_rows"], 2 * fit_audit["n_original_candidates"])
        self.assertAlmostEqual(fit_audit["weight_sum_after_pairing"], fit_audit["weight_sum_before_pairing"])
        self.assertIn("shared_visible_1", fit["audit"]["peek_continue"]["prediction"])
        self.assertIn("shared_visible_0", fit["audit"]["peek_continue"]["prediction"])

    def test_t350_masked_training_labels_do_not_change_fit_or_inner_selection(self):
        records, chain_ids, labels, outer = synthetic()
        idx = next(i for i, cid in enumerate(chain_ids) if outer["fold_of"][cid] != 0)
        recs = [g.restrict(r, "informed") for r in records]
        recs[idx] = g.synthetic_boundary_record(350, "informed", seed=35001)
        baseline_labels = {a: list(v) for a, v in labels.items()}
        flipped_labels = {a: list(v) for a, v in labels.items()}
        for action in ("peek_continue", "peek_repair"):
            baseline_labels[action][idx] = False
            flipped_labels[action][idx] = True

        base = g.fit_predict_outer_fold(recs, baseline_labels, chain_ids, outer, 0,
                                        "shared_masked", "lr", g.SYNTHETIC_HGB_SMOKE_GRID)
        flipped = g.fit_predict_outer_fold(recs, flipped_labels, chain_ids, outer, 0,
                                           "shared_masked", "lr", g.SYNTHETIC_HGB_SMOKE_GRID)
        self.assertEqual(g._selection_signature(base), g._selection_signature(flipped))
        self.assertEqual(base["pipeline_digest"], flipped["pipeline_digest"])
        self.assertEqual(base["inner_pipeline_digests"], flipped["inner_pipeline_digests"])
        train_idx = [i for i, fold in enumerate(g.row_folds(chain_ids, outer["fold_of"])) if fold != 0]
        local_idx = train_idx.index(idx)
        for action in ("peek_continue", "peek_repair"):
            self.assertIn(local_idx, base["label_mask"][action]["masked_indices"])
            self.assertEqual(base["audit"][action]["selection"], flipped["audit"][action]["selection"])
            head_a, head_b = base["heads"][action].model, flipped["heads"][action].model
            self.assertEqual(head_a.coef_.tobytes(), head_b.coef_.tobytes())
            self.assertEqual(head_a.intercept_.tobytes(), head_b.intercept_.tobytes())

    def test_t350_masked_labels_do_not_change_hgb_fit_or_inner_selection(self):
        records, chain_ids, labels, outer = synthetic()
        idx = next(i for i, cid in enumerate(chain_ids) if outer["fold_of"][cid] != 0)
        recs = [g.restrict(r, "informed") for r in records]
        recs[idx] = g.synthetic_boundary_record(350, "informed", seed=35002)
        baseline_labels = {a: list(v) for a, v in labels.items()}
        flipped_labels = {a: list(v) for a, v in labels.items()}
        for action in ("peek_continue", "peek_repair"):
            baseline_labels[action][idx] = False
            flipped_labels[action][idx] = True

        base = g.fit_predict_outer_fold(recs, baseline_labels, chain_ids, outer, 0,
                                        "shared_masked", "hgb", g.SYNTHETIC_HGB_SMOKE_GRID)
        flipped = g.fit_predict_outer_fold(recs, flipped_labels, chain_ids, outer, 0,
                                           "shared_masked", "hgb", g.SYNTHETIC_HGB_SMOKE_GRID)
        self.assertEqual(g._selection_signature(base), g._selection_signature(flipped))
        self.assertEqual(base["pipeline_digest"], flipped["pipeline_digest"])
        self.assertEqual(base["inner_pipeline_digests"], flipped["inner_pipeline_digests"])

    def test_outer_validation_labels_are_not_read_or_normalized(self):
        records, chain_ids, labels, outer = synthetic()
        base = g.fit_predict_outer_fold(
            [g.restrict(r, "informed") for r in records], labels, chain_ids, outer, 0,
            "shared_masked", "lr", g.SYNTHETIC_HGB_SMOKE_GRID)
        mutated = {a: list(v) for a, v in labels.items()}
        for i in base["validation_rows"]:
            for a in g.PEEK_ACTIONS:
                mutated[a][i] = "1"
        again = g.fit_predict_outer_fold(
            [g.restrict(r, "informed") for r in records], mutated, chain_ids, outer, 0,
            "shared_masked", "lr", g.SYNTHETIC_HGB_SMOKE_GRID)
        self.assertEqual(g._selection_signature(base), g._selection_signature(again))
        self.assertEqual(again["label_mask_scope"], "outer_train_only")

    def test_five_fold_thirty_combos_smoke_grid(self):
        if "five" not in _CACHE:
            _CACHE["five"] = g.run_five_fold_synthetic(g.SYNTHETIC_HGB_SMOKE_GRID)
        rep = _CACHE["five"]
        self.assertEqual(rep["n_combinations"], 30)
        self.assertTrue(rep["all_passed"])
        self.assertTrue(rep["zero_leak_all_passed"])
        self.assertFalse(rep["hgb_grid_is_official"])
        self.assertEqual(rep["official_hgb_grid_size"], 24)
        self.assertEqual(len(rep["zero_leak"]), 10)
        self.assertTrue(all(z["n_validation"] > 0 for z in rep["zero_leak"]))

    def test_official_grid_one_outer_fold(self):
        if "full" not in _CACHE:
            _CACHE["full"] = g.run_full_grid_one_fold()
        self.assertTrue(_CACHE["full"]["passed"])
        self.assertEqual(_CACHE["full"]["roles"]["shared_masked:hgb"]["grid_size"], 24)
        self.assertEqual(_CACHE["full"]["roles"]["no_peek:lr"]["grid_size"], 4)


class TestP1Provenance(unittest.TestCase):
    def test_code_dirty_and_digest_mismatch_in_temp_repo(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in g.watched_dirty_paths():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                src = ROOT / rel
                p.write_bytes(src.read_bytes() if src.is_file() else b"x")
            # asset index is part of digest but not dirty watch; create a stub
            (root / g.ASSET_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
            (root / g.ASSET_INDEX_PATH).write_text("{}\n")
            subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "add", "--", *g.watched_dirty_paths(), g.ASSET_INDEX_PATH], cwd=root, check=True, capture_output=True)
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "base"],
                           cwd=root, check=True, capture_output=True)
            clean = g.code_dirty_report(root)
            self.assertFalse(clean["code_dirty"], clean)
            d1 = g.source_digest(root)["source_digest_sha256"]
            (root / "scripts" / "gate2_offline_selector.py").write_text(
                (root / "scripts" / "gate2_offline_selector.py").read_text() + "\n# dirty\n")
            dirty = g.code_dirty_report(root)
            self.assertTrue(dirty["code_dirty"])
            d2 = g.source_digest(root)["source_digest_sha256"]
            self.assertNotEqual(d1, d2)
            (root / g.CONFIG_PATH).write_text((root / g.CONFIG_PATH).read_text() + "\n")
            self.assertNotEqual(d2, g.source_digest(root)["source_digest_sha256"])

    def test_structured_failure_and_old_report_protection(self):
        old = ROOT / g.OLD_PRECHECK_PATH
        before = hashlib.sha256(old.read_bytes()).hexdigest()
        self.assertEqual(before, g.OLD_PRECHECK_SHA256)
        rep = g._failure_report("unit", "FailClosed", "example_reason", ["example_reason"], {})
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["failure_stage"], "unit")
        self.assertEqual(rep["failure_type"], "FailClosed")
        self.assertEqual(rep["failure_reason"], "example_reason")
        self.assertEqual(rep["fail_closed_reasons"], ["example_reason"])
        self.assertEqual(rep["stop_point"], g.STOP_POINT)
        with self.assertRaises(g.FailClosed) as cm:
            g.atomic_write_json(old, {"passed": True})
        self.assertEqual(cm.exception.reason, "refusing_to_overwrite_archived_cpu_precheck")
        self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(), before)
        for rel in (g.PRECHECK_OUT, g.LEGACY_P2_PRECHECK_PATH, g.P2_PRECHECK_V2_PATH):
            with self.assertRaises(g.FailClosed) as cm:
                g.atomic_write_json(ROOT / rel, {"tampered": True})
            self.assertEqual(cm.exception.reason, "refusing_to_overwrite_protected_precheck")
        self.assertTrue(g.protected_artifact_audit()["passed"])
        self.assertIn(g.P3A_PRECHECK_OUT, g.source_digest()["excluded"])
        self.assertNotEqual(g.PRECHECK_OUT, g.OLD_PRECHECK_PATH)
        # gate1/gate1b sources must not import the selector
        hits = []
        for p in (ROOT / "scripts").glob("*.py"):
            if p.name.startswith("gate2_"):
                continue
            text = p.read_text(errors="ignore")
            if "gate2_offline_selector" in text:
                hits.append(p.name)
        self.assertEqual(hits, [])


class TestP3AFailClosedReporting(unittest.TestCase):
    def test_manifest_pin_and_exact_m1_count_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / g.REVIEW_MANIFEST_PATH
            path.parent.mkdir(parents=True)

            for count in (0, 17):
                payload = {"protected_files_sha256": {"after": {
                    f"synthetic/file_{i}.json": "0" * 64 for i in range(count)}}}
                path.write_text(json.dumps(payload))
                local_sha = hashlib.sha256(path.read_bytes()).hexdigest()
                with mock.patch.object(g, "ROOT", root), mock.patch.object(g, "REVIEW_MANIFEST_SHA256", local_sha):
                    report = g.protected_artifact_audit()
                self.assertFalse(report["passed"])
                self.assertFalse(report["m1_count_match"])
                self.assertIn("review_manifest_protected_count_mismatch", report["manifest_error"])

            payload = {"protected_files_sha256": {"after": {"synthetic/file.json": "0" * 64}}}
            path.write_text(json.dumps(payload))
            with mock.patch.object(g, "ROOT", root):
                report = g.protected_artifact_audit()
            self.assertFalse(report["passed"])
            self.assertFalse(report["review_manifest_sha256_match"])
            self.assertIn("review_manifest_sha256_mismatch", report["manifest_error"])

    def test_report_survives_git_thread_and_digest_exceptions(self):
        with mock.patch.object(g, "_git", side_effect=OSError("git unavailable")), \
             mock.patch.object(g, "thread_audit", side_effect=RuntimeError("thread probe failed")), \
             mock.patch.object(g, "source_digest", side_effect=OSError("digest failed")):
            report = g._p3a_report(["injected_failure"], {}, {"passed": False}, {"ok": False})
        self.assertFalse(report["passed"])
        self.assertIsNone(report["git_revision"])
        self.assertFalse(report["environment"]["threads"]["passed"])
        self.assertIn("thread probe failed", report["environment"]["threads"]["error"])
        self.assertIn("digest failed", report["source_digest"]["error"])
        self.assertEqual(report["failure_stage"], "checks")
        self.assertEqual(report["failure_type"], "FailClosed")
        self.assertEqual(report["asset_index_sha256"], g._safe_sha(g.ASSET_INDEX_PATH))

    def test_thread_exception_returns_structured_p3a_failure(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), \
             mock.patch.object(g, "thread_audit", side_effect=RuntimeError("thread probe failed")):
            report = g.p3a_precheck()
        self.assertFalse(report["passed"])
        self.assertEqual(report["failure_stage"], "environment")
        self.assertEqual(report["failure_type"], "RuntimeError")
        self.assertIn("thread probe failed", report["failure_reason"])

    def test_cuda_refusal_preserves_precheck_and_archived_reports(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / g.P3A_PRECHECK_OUT
            output.parent.mkdir(parents=True, exist_ok=True)
            original_output = b'{"previous": true}\n'
            output.write_bytes(original_output)

            protected = {}
            originals = {}
            for i, rel in enumerate(g.PROTECTED_PRECHECK_SHA256):
                payload = f"archived-report-{i}".encode()
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                protected[rel] = hashlib.sha256(payload).hexdigest()
                originals[rel] = payload

            with mock.patch.object(g, "ROOT", root), \
                 mock.patch.object(g, "PROTECTED_PRECHECK_SHA256", protected), \
                 mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
                 contextlib.redirect_stderr(io.StringIO()):
                rc = g.main(["--p3a-precheck"])

            self.assertEqual(rc, 2)
            self.assertEqual(output.read_bytes(), original_output)
            for rel, payload in originals.items():
                self.assertEqual((root / rel).read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
