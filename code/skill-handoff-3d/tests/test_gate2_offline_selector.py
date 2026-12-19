"""Unit tests for scripts/gate2_offline_selector.py (synthetic fixtures and config ids only; no fitting on real data).

Run: CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python -m unittest tests/test_gate2_offline_selector.py
"""
import json
import math
import os
import re
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gate2_offline_selector as g  # noqa: E402

FAST_HGB_GRID = (g.HGB_GRID[0],)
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


def record(scores=(0.1,), group="nopeek", task="open_drawer", seed=0):
    blocks = [block(10 * (j + 1), s, first=(j == 0)) for j, s in enumerate(scores)]
    rec = {"task_name": task, "subtask_index": 1, "is_last_subtask": False,
           "t_phys": blocks[-1]["t_phys"], "prefix_blocks": blocks}
    rng = np.random.default_rng(seed)
    if group in ("blind", "informed"):
        rec.update({"I_return_static_grid": rng.random((8, 8, 3)), "I_return_gripper_grid": rng.random((4, 4, 3)),
                    "I_return_valid_token_mean": rng.normal(size=1024), "I_return_robot_obs": rng.normal(size=15)})
    if group == "informed":
        rec.update({"I_peek_static_grid": rng.random((8, 8, 3)), "I_peek_gripper_grid": rng.random((4, 4, 3)),
                    "I_peek_valid_token_mean": rng.normal(size=1024)})
    return rec


def config_ids():
    sets = json.loads((ROOT / g.CONFIG_PATH).read_text())["sets"]
    return sets["natural_ids"], sets["directed_ids"]


def synthetic():
    if "syn" not in _CACHE:
        records, chain_ids, labels = g.synthetic_records()
        uniq = sorted(set(chain_ids))
        strata = {"natural_only": uniq[:20], "overlap": uniq[20:30], "directed_only": uniq[30:]}
        _CACHE["syn"] = (records, chain_ids, labels, g._stratified_rotation(strata, g.OUTER_SALT, g.N_OUTER))
    return _CACHE["syn"]


def fitted(model_name, family="lr"):
    key = (model_name, family)
    if key not in _CACHE:
        records, chain_ids, labels, outer = synthetic()
        grp = g.MODEL_ROLES[model_name]["group"]
        recs = [g.restrict(r, grp) for r in records]
        _CACHE[key] = g.fit_predict_outer_fold(recs, labels, chain_ids, outer, 0, model_name, family, FAST_HGB_GRID)
    return _CACHE[key]


def layout_dims(pipe):
    return {b["block"]: b["dim"] for b in pipe.layout}


def block_slice(pipe, name):
    b = next(b for b in pipe.layout if b["block"] == name)
    return slice(b["start"], b["end"])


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
        with self.assertRaises(g.FailClosed) as cm:
            g.build_outer_folds(nat[:-1], dirs)
        self.assertTrue(cm.exception.reason.startswith("stratum_sizes_mismatch"))

    def test_03_inner_folds_exclude_validation(self):
        outer = g.build_outer_folds(*config_ids())
        for k in range(5):
            inner = g.build_inner_folds(outer, k)
            val = {c for c, f in outer["fold_of"].items() if f == k}
            self.assertFalse(val & set(inner["fold_of"]))
            self.assertEqual(set(inner["fold_of"]) | val, set(outer["fold_of"]))
            self.assertEqual(inner["n_folds"], 4)
            self.assertEqual(sorted(set(inner["fold_of"].values())), [0, 1, 2, 3])
        records, chain_ids, labels, syn_outer = synthetic()
        res = fitted("no_peek")
        val_chains = {chain_ids[i] for i in res["validation_rows"]}
        self.assertTrue(val_chains)
        self.assertTrue(all(syn_outer["fold_of"][c] == 0 for c in val_chains))
        syn_inner = g.build_inner_folds(syn_outer, 0)
        self.assertFalse(val_chains & set(syn_inner["fold_of"]))

    def test_04_no_chain_spans_folds(self):
        outer = g.build_outer_folds(*config_ids())
        cids = list(outer["fold_of"])
        rows = [c for c in cids for _ in range(3)]
        folds = g.row_folds(rows, outer["fold_of"])
        by_chain = {}
        for c, f in zip(rows, folds):
            by_chain.setdefault(c, set()).add(f)
        self.assertTrue(all(len(v) == 1 for v in by_chain.values()))
        with self.assertRaises(g.FailClosed):
            g.row_folds(["not-a-chain"], outer["fold_of"])
        inner = g.build_inner_folds(outer, 2)
        ifolds = g.row_folds([c for c in inner["fold_of"] for _ in range(2)], inner["fold_of"])
        self.assertEqual(len(ifolds), 2 * len(inner["fold_of"]))


class TestTaskEncoding(unittest.TestCase):
    def test_05_unknown_task_all_zero(self):
        enc = g.TaskEncoder().fit(["open_drawer", "close_drawer"])
        row = enc.transform(["definitely_unseen_task"])[0]
        self.assertTrue(np.all(row == 0.0))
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
        self.assertTrue(all(name.split("_", 1)[0] == fam for name, fam in g.TASK_FAMILY.items()))


class TestWhitelist(unittest.TestCase):
    def assertReason(self, rec, group, prefix):
        with self.assertRaises(g.FailClosed) as cm:
            g.validate_record(rec, group)
        self.assertTrue(cm.exception.reason.startswith(prefix), cm.exception.reason)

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
        rec = record(scores=(0.1, 0.2))
        rec["prefix_blocks"][0]["detector_score"] = None
        self.assertReason(rec, "nopeek", "illegal_missing")
        rec = record(scores=(0.1, 0.2))
        rec["t_phys"] = 10
        self.assertReason(rec, "nopeek", "future_block_t_phys_gt_t0")

    def test_08_nopeek_has_no_return_or_peek(self):
        self.assertFalse(any(k.startswith("I_") for k in g.GROUP_KEYS["nopeek"]))
        self.assertReason(record(group="blind"), "nopeek", "return_visual_not_allowed_for_group")
        self.assertNotIn("I_return_static_grid", layout_dims(fitted("no_peek")["pipeline"]))

    def test_09_blind_has_no_peek(self):
        self.assertFalse(any(k.startswith("I_peek") for k in g.GROUP_KEYS["blind"]))
        self.assertEqual(set(g.RETURN_KEYS) <= set(g.GROUP_KEYS["blind"]), True)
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
        self.assertEqual(g.legal_actions(360, "peek"), [])
        self.assertEqual(g.choose_action({"direct_continue": 0.9, "direct_handoff": 0.1, "direct_repair": 0.9},
                                         g.legal_actions(360, "direct")), "direct_handoff")

    def test_12_t350_masks_peek_continue_repair(self):
        self.assertEqual(g.legal_actions(350, "six"), list(g.DIRECT_ACTIONS) + ["peek_handoff"])
        self.assertEqual(g.legal_actions(340, "six"), list(g.DIRECT_ACTIONS) + list(g.PEEK_ACTIONS))
        self.assertEqual(g.choose_action({"peek_continue": 0.9, "peek_handoff": 0.1, "peek_repair": 0.9},
                                         g.legal_actions(350, "peek")), "peek_handoff")
        rows = [{"in_union": True, "t_phys": t, "in_natural": n, "in_directed_nonoverlap": not n}
                for t, n in ((340, True), (350, True), (360, False))]
        sup = g.support_sets(rows)
        self.assertEqual(sup["counts"]["sensitivity"], 3)
        self.assertEqual(sup["counts"]["main"], 1)


class TestSummaries(unittest.TestCase):
    def test_13_std_ddof0(self):
        s = g.prefix_summaries(record(scores=(0.0, 1.0)))
        self.assertEqual(s["score_std"], 0.5)

    def test_14_argmax_tie_earliest(self):
        s = g.prefix_summaries(record(scores=(0.9, 0.2, 0.9)))
        self.assertEqual(s["score_argmax_blocks_before_current"], 2)
        s = g.prefix_summaries(record(scores=(0.1, 0.9, 0.9, 0.3)))
        self.assertEqual(s["score_argmax_blocks_before_current"], 2)

    def test_15_trigger_strictly_before_t0(self):
        self.assertFalse(g.prefix_summaries(record(scores=(0.1, 0.2, 0.95)))["triggered_before_t0"])
        self.assertTrue(g.prefix_summaries(record(scores=(0.1, 0.88, 0.2)))["triggered_before_t0"])
        self.assertFalse(g.prefix_summaries(record(scores=(0.1, 0.8799, 0.2)))["triggered_before_t0"])

    def test_16_diffs_use_j_ge_1_only(self):
        rec = record(scores=(0.1, 0.2, 0.3, 0.4))
        b = rec["prefix_blocks"]
        b[0]["static_grid_l1_prev"] = 100.0
        b[0]["delta_tcp_pos_prev_m"] = [100.0, 0.0, 0.0]
        b[1]["static_grid_l1_prev"], b[2]["static_grid_l1_prev"], b[3]["static_grid_l1_prev"] = 1.0, None, 3.0
        s = g.prefix_summaries(rec)
        self.assertEqual(s["static_l1_prev"], (2.0, 3.0))
        self.assertAlmostEqual(s["tcp_disp"][1], 0.01)
        self.assertAlmostEqual(s["tcp_disp"][2], 0.03)

    def test_17_missing_has_is_present(self):
        rec = record(scores=(0.3,))
        s = g.prefix_summaries(rec)
        self.assertIsNone(s["tcp_disp"])
        raw = g._raw_blocks(rec)
        cols = g.binary_columns()
        bv = dict(zip(cols, raw["binary"]))
        self.assertEqual(bv["h0.static_grid_l1_prev.is_present"], 0.0)
        self.assertEqual(bv["h1.block_is_present"], 0.0)
        self.assertEqual(bv["summary.tcp_disp.is_present"], 0.0)
        self.assertTrue(any(math.isnan(v) for v in raw["history_continuous"]))
        pipe = g.FeaturePipeline("nopeek").fit([record(scores=(0.1,) * n, seed=n) for n in range(1, 6)] + [rec])
        X = pipe.transform([rec])
        self.assertTrue(np.all(np.isfinite(X)))
        full = g._raw_blocks(record(scores=(0.1, 0.2, 0.3)))
        self.assertEqual(dict(zip(cols, full["binary"]))["h1.block_is_present"], 1.0)


class TestPreprocessing(unittest.TestCase):
    def test_18_binary_unscaled(self):
        res = fitted("shared_masked")
        pipe = res["pipeline"]
        records, chain_ids, labels, outer = synthetic()
        recs = [g.restrict(r, "informed") for r in records[:10]]
        X = pipe.transform(recs, 1)
        sl = block_slice(pipe, "binary_and_onehot")
        self.assertTrue(set(np.unique(X[:, sl]).tolist()) <= {0.0, 1.0})
        nb = len(g.binary_columns())
        raw_bin = np.asarray([g._raw_blocks(r)["binary"] for r in recs])
        self.assertTrue(np.array_equal(X[:, sl][:, -1 - nb:-1], raw_bin))
        self.assertTrue(np.all(X[:, sl][:, -1] == 1.0))
        lay = {b["block"]: b for b in pipe.layout}
        self.assertFalse(lay["binary_and_onehot"]["scaled"])

    def test_19_visual_dims(self):
        dims = layout_dims(fitted("shared_masked")["pipeline"])
        for pre in ("I_return", "I_peek"):
            self.assertEqual(dims[f"{pre}_static_grid"], 192)
            self.assertEqual(dims[f"{pre}_gripper_grid"], 48)
            self.assertEqual(dims[f"{pre}_valid_token_mean"], 32)
        self.assertEqual(dims["return_robot_obs_continuous"], 15)
        self.assertEqual(dims["budget_continuous"], 3)
        with self.assertRaises(g.FailClosed):
            g.FeaturePipeline("blind").fit([record(group="blind", seed=i) for i in range(10)])


class TestLossAndTies(unittest.TestCase):
    def test_20_clip_1e15(self):
        self.assertEqual(g.P_CLIP, 1e-15)
        self.assertAlmostEqual(g.log_loss_f64([1.0], [0.0]), -math.log(1e-15), places=9)
        self.assertAlmostEqual(g.log_loss_f64([0.0], [1.0]), -math.log(1.0 - (1.0 - 1e-15)), places=6)
        self.assertTrue(math.isfinite(g.log_loss_f64([1.0, 0.0], np.array([0.0, 1.0], dtype=np.float32))))

    def test_21_loss_key_rounding(self):
        self.assertEqual(g.loss_key(0.1234567890125), Decimal("0.123456789012"))
        self.assertEqual(g.loss_key(0.1234567890135), Decimal("0.123456789014"))
        self.assertEqual(g.loss_key(0.5), Decimal("0.500000000000"))
        self.assertEqual(g.loss_key(0.6931471805599453), Decimal("0.693147180560"))

    def test_22_lr_ties(self):
        res = [{"params": {"C": c}, "loss": 0.3 + d} for c, d in ((1.0, 0.0), (0.01, 1e-14), (0.1, 0.0))]
        ranked = g.rank_candidates("lr", res)
        self.assertEqual([r["params"]["C"] for r in ranked], [0.01, 0.1, 1.0])
        self.assertTrue(all("loss" in r and "loss_key" in r for r in ranked))
        res = [{"params": {"C": 0.001}, "loss": 0.31}, {"params": {"C": 1.0}, "loss": 0.30}]
        self.assertEqual(g.rank_candidates("lr", res)[0]["params"]["C"], 1.0)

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
                                         list(g.DIRECT_ACTIONS)), "direct_handoff")
        self.assertEqual(g.choose_action({"direct_continue": 0.5, "direct_handoff": 0.4, "direct_repair": 0.5},
                                         list(g.DIRECT_ACTIONS)), "direct_continue")


class TestMasking(unittest.TestCase):
    def test_24_paired_weights(self):
        pipe = fitted("shared_masked")["pipeline"]
        records, chain_ids, labels, outer = synthetic()
        recs = [g.restrict(r, "informed") for r in records[:7]]
        X, y, w = g.paired_masked_training(pipe, recs, [True] * 7)
        self.assertEqual(X.shape[0], 14)
        self.assertEqual(len(y), 14)
        self.assertTrue(np.all(w == 0.5))
        for name in ("I_peek_static_grid", "I_peek_gripper_grid", "I_peek_valid_token_mean"):
            sl = block_slice(pipe, name)
            self.assertTrue(np.all(X[7:, sl] == 0.0))
            self.assertFalse(np.all(X[:7, sl] == 0.0))
        self.assertTrue(np.all(X[:7, -1] == 1.0) and np.all(X[7:, -1] == 0.0))
        with self.assertRaises(g.FailClosed):
            g.paired_masked_training(fitted("independent_blind")["pipeline"], [g.restrict(r, "blind") for r in recs], [True] * 7)

    def test_25_blind_zero_perturb_invariance(self):
        records, chain_ids, labels, outer = synthetic()
        for family in ("lr", "hgb"):
            res = fitted("shared_masked", family)
            rep = g.zero_leak_check(res, [g.restrict(records[i], "informed") for i in res["validation_rows"]])
            self.assertTrue(rep["features_bitwise_equal"], family)
            self.assertTrue(rep["probs_bitwise_equal"], family)
            self.assertTrue(rep["actions_equal"], family)

    def test_26_independent_blind_supplementary_only(self):
        role = g.MODEL_ROLES["independent_blind"]
        self.assertEqual(role["role"], "supplementary_cpu_control_only")
        self.assertFalse(role["replaces_primary_comparison"])
        self.assertFalse(role["paired_masking"])
        self.assertEqual(g.MODEL_ROLES["shared_masked"]["role"], "primary_C1_blind_vs_informed")
        for item in ("S0", "S2", "cost_sensitive_selector", "selective_peek", "gpu", "simulator", "online_closed_loop"):
            self.assertIn(item, g.NOT_AUTHORIZED)
        res = fitted("independent_blind")
        self.assertEqual(res["probs_peek_masked"], {})
        self.assertEqual(sorted(res["selected"]), sorted(g.PEEK_ACTIONS))


class TestRuntimeHygiene(unittest.TestCase):
    def test_27_no_cuda_torch_pybullet_calvin_flower(self):
        code = (
            "import sys, json; sys.path.insert(0, 'scripts'); import gate2_offline_selector as g; "
            "r = g.self_test(hgb_grid=(g.HGB_GRID[0],)); "
            "bad = ('torch', 'pybullet', 'calvin_env', 'calvin_agent', 'flower', 'pycuda', 'cupy', 'tensorflow', 'jax'); "
            "mods = sorted(m for m in sys.modules if m.split('.')[0] in bad); "
            "print(json.dumps({'passed': r['passed'], 'mods': mods}))"
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        rep = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["mods"], [])
        src = (ROOT / "scripts" / "gate2_offline_selector.py").read_text()
        self.assertIsNone(re.search(r"^\s*(import|from)\s+(torch|pybullet|calvin\w*|flower\w*)\b", src, re.M))
        env_bad = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1")
        out = subprocess.run([sys.executable, "scripts/gate2_offline_selector.py", "--self-test"], cwd=ROOT,
                             env=env_bad, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 2)


if __name__ == "__main__":
    unittest.main()
