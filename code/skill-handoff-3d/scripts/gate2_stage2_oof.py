#!/usr/bin/env python3
"""Gate 2 Stage 2: Pure-CPU formal Train-287 offline OOF selector evaluation.

Implements docs/gate2_offline_selector_spec_v1.md (sha256 d7eb708b...) after
signed-off Stage 1 Zero-Fit audit (sha256 de2554fd...).

Runs strictly on CPU with approved Train-287/M1 files only:
- Never touches Gate-Dev, Locked-Test, GPU, CUDA, PyBullet, CALVIN, or FLOWER.
- Never modifies historical precheck reports, M1 outputs, or prior Gate 2 scripts.
- Primary confirmatory Q1: No-Peek (Direct-3, LR) vs Frozen Detector (tau=0.88
  latched) and In-Fold Fixed-Arm (induced policy) on Union-871 (stratified on
  Natural-282 and Directed-nonoverlap-589), Berger IUT alpha=0.025 one-sided.
- Pre-registered key secondary Q2: Shared-Masked Informed vs Blind (LR) on
  identical Peek trajectories & shared I_return (alpha=0.025 one-sided; joint
  Q1+Q2 one-sided FWER <= 0.05), verified by 5/5 outer-fold zero_leak_check.
- Pre-declared sensitivity: 874 No-Peek & 872 Valid Peek (peek_infeasible_excluded_n=2).
- Non-confirmatory appendix: Independent Blind (LR) & HGB (official 24-grid F.2
  plus fixed random_state in {0, 1, 2} on F.2-selected non-seed hyperparameters).
- Bootstrap: chain-clustered paired percentile bootstrap, B=10000, seed=0.
"""
from __future__ import annotations

import os

STARTUP_ENV = {
    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
}
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import gate2_offline_selector as g2  # noqa: E402
import gate2_real_interface_audit as p2  # noqa: E402
import gate2_stage1_zero_fit as s1  # noqa: E402
import m1_stats  # noqa: E402

PROTOCOL = "gate2-stage2-formal-cpu-oof-v1"
STOP_POINT = "gate2_stage2_oof_complete_awaiting_review"
STAGE1_REPORT_PATH = s1.OUT_PATH
STAGE1_REPORT_SHA256 = "de2554fdbfb0e1f3408a5582396174f6100d9905dae1ac46674f4cc0f80d649e"
OUT_DIR = "outputs/gate2_stage2_oof"
SUMMARY_OUT = f"{OUT_DIR}/stage2_oof_summary.json"
PREDS_OUT = f"{OUT_DIR}/stage2_oof_predictions.jsonl"
REPORT_OUT = f"{OUT_DIR}/stage2_oof_report.md"
MANIFEST_OUT = f"{OUT_DIR}/stage2_oof_manifest.json"

BOOT_B = 10000
BOOT_SEED = 0
HGB_SEEDS = (0, 1, 2)
DECIMAL_12 = Decimal("0.000000000001")
WATCHED_CODE_PATHS = (
    "scripts/gate2_stage2_oof.py",
    "tests/test_gate2_stage2_oof.py",
    *s1.CODE_PATHS,
    s1.SPEC_PATH,
    s1.CONFIG_PATH,
)


class Stage2Error(RuntimeError):
    pass


def _parse_opt_bool(raw: str):
    if raw == "True":
        return True
    if raw == "False":
        return False
    if raw == "":
        return None
    raise Stage2Error(f"unexpected_bool_cell:{raw!r}")


def _parse_opt_float(raw: str):
    if raw == "":
        return None
    val = float(raw)
    if not math.isfinite(val):
        raise Stage2Error(f"non_finite_float_cell:{raw!r}")
    return val


def quantize_mean(val: float) -> Decimal:
    return Decimal(str(float(val))).quantize(DECIMAL_12, rounding=ROUND_HALF_EVEN)


def induced_arm_for_row(fixed_arm: str, t_phys: int, action_set: str) -> str:
    legal = g2.legal_actions(int(t_phys), action_set)
    if fixed_arm in legal:
        return fixed_arm
    if action_set == "direct" and "direct_handoff" in legal:
        return "direct_handoff"
    if action_set == "peek" and "peek_handoff" in legal:
        return "peek_handoff"
    raise Stage2Error(f"no_legal_fallback:{fixed_arm}:{t_phys}:{action_set}")


def select_in_fold_fixed_arm(records: list[dict], labels_by_action: dict, chain_ids: list[str],
                             outer: dict, action_set: str) -> dict:
    """Spec v1 G.1.2: select best fixed arm induced policy inside each outer training fold."""
    actions = g2.DIRECT_ACTIONS if action_set == "direct" else g2.PEEK_ACTIONS
    folds = g2.row_folds(chain_ids, outer["fold_of"])
    oof_actions: list[str | None] = [None] * len(records)
    per_fold = {}
    for k in range(g2.N_OUTER):
        tr_idx = [i for i, f in enumerate(folds) if f != k]
        va_idx = [i for i, f in enumerate(folds) if f == k]
        if not tr_idx or not va_idx:
            raise Stage2Error(f"empty_outer_fold:{k}")
        scores = {}
        for cand_arm in actions:
            vals = []
            for i in tr_idx:
                eff = induced_arm_for_row(cand_arm, records[i]["t_phys"], action_set)
                y = labels_by_action[eff][i]
                if type(y) is not bool:
                    raise Stage2Error(f"non_bool_label_in_fold_fixed:{eff}:{i}")
                vals.append(1.0 if y else 0.0)
            mean_val = float(sum(vals) / len(vals))
            scores[cand_arm] = {
                "mean": mean_val,
                "mean_key": str(quantize_mean(mean_val)),
                "n_train": len(vals),
            }
        # Descending by quantized mean; tie-break handoff > continue > repair.
        chosen = min(
            actions,
            key=lambda a: (
                -Decimal(scores[a]["mean_key"]),
                g2.ACTION_KIND_PRIORITY.index(a.split("_", 1)[1]),
            ),
        )
        for i in va_idx:
            oof_actions[i] = induced_arm_for_row(chosen, records[i]["t_phys"], action_set)
        per_fold[str(k)] = {
            "chosen_arm": chosen,
            "n_train": len(tr_idx),
            "n_val": len(va_idx),
            "train_arm_means": scores,
        }
    return {"actions": oof_actions, "per_fold": per_fold}


def fixed_single_arm_actions(records: list[dict], fixed_arm: str, action_set: str) -> list[str]:
    return [induced_arm_for_row(fixed_arm, r["t_phys"], action_set) for r in records]


def load_outcomes_table(csv_path: Path, expected_keys: list[str]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    key_set = set(expected_keys)
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key, arm = row["key"], row["arm"]
            if key not in key_set or arm not in g2.KNOWN_ACTIONS:
                raise Stage2Error(f"unexpected_csv_row:{key}:{arm}")
            if (key, arm) in out:
                raise Stage2Error(f"duplicate_csv_row:{key}:{arm}")
            out[(key, arm)] = {
                "local_joint_ok": _parse_opt_bool(row["local_joint_ok"]),
                "cur_ok_at_handoff": _parse_opt_bool(row["cur_ok_at_handoff"]),
                "has_next_task": _parse_opt_bool(row["has_next_task"]),
                "ran_next_subtask": _parse_opt_bool(row["ran_next_subtask"]),
                "next_ok_at_handoff": _parse_opt_bool(row["next_ok_at_handoff"]),
                "next_event_unconditional": _parse_opt_bool(row["next_event_unconditional"]),
                "cost_arm_total_steps": _parse_opt_float(row["cost_arm_total_steps"]),
                "arm_status": row["arm_status"],
            }
    if len(out) != len(expected_keys) * len(g2.KNOWN_ACTIONS):
        raise Stage2Error(f"csv_outcome_count_mismatch:{len(out)}")
    return out


def _ratio_and_chain_equal(values: np.ndarray, mask: np.ndarray, chain_idx: np.ndarray,
                           n_chains: int, W: np.ndarray) -> dict:
    num, den = m1_stats.chain_sums(chain_idx, values, mask, n_chains)
    cw = m1_stats.ratio_with_ci(num, den, W)
    ce = m1_stats.chain_equal_with_ci(num, den, W)
    return {
        "candidate_weighted": cw,
        "chain_equal": ce,
    }


def _paired_diff_stats(vals_a: np.ndarray, vals_b: np.ndarray, mask: np.ndarray,
                       chain_idx: np.ndarray, n_chains: int, W: np.ndarray) -> dict:
    diff = vals_a - vals_b
    num, den = m1_stats.chain_sums(chain_idx, diff, mask, n_chains)
    tot_n, tot_d = float(num.sum()), float(den.sum())
    est_cw = (tot_n / tot_d) if tot_d > 0 else None
    bd = W @ den
    valid_cw = bd > 0
    reps_cw = (W @ num)[valid_cw] / bd[valid_cw]
    ci_cw = [float(np.percentile(reps_cw, 2.5)), float(np.percentile(reps_cw, 97.5))] if reps_cw.size else None
    p_one_cw = float(np.mean(reps_cw <= 0.0)) if reps_cw.size else None

    has = den > 0
    r = np.zeros_like(num)
    r[has] = num[has] / den[has]
    est_ce = float(r[has].mean()) if has.any() else None
    bw = W[:, has]
    tot_w = bw.sum(axis=1)
    valid_ce = tot_w > 0
    reps_ce = (bw @ r[has])[valid_ce] / tot_w[valid_ce]
    ci_ce = [float(np.percentile(reps_ce, 2.5)), float(np.percentile(reps_ce, 97.5))] if reps_ce.size else None
    p_one_ce = float(np.mean(reps_ce <= 0.0)) if reps_ce.size else None

    return {
        "candidate_weighted": {
            "numerator_diff": tot_n,
            "denominator": tot_d,
            "estimate": est_cw,
            "ci95": ci_cw,
            "one_sided_lcl_97_5": None if ci_cw is None else ci_cw[0],
            "one_sided_bootstrap_p_value": p_one_cw,
            "bootstrap_valid": int(valid_cw.sum()),
            "bootstrap_invalid_zero_denominator": int((~valid_cw).sum()),
            "chains_with_rows": int(has.sum()),
            "interval_scope": "conditional_on_fitted_oof_models",
        },
        "chain_equal": {
            "chains_with_rows": int(has.sum()),
            "estimate": est_ce,
            "ci95": ci_ce,
            "one_sided_lcl_97_5": None if ci_ce is None else ci_ce[0],
            "one_sided_bootstrap_p_value": p_one_ce,
            "bootstrap_valid": int(valid_ce.sum()),
            "bootstrap_invalid_zero_denominator": int((~valid_ce).sum()),
            "interval_scope": "conditional_on_fitted_oof_models",
        },
    }


def _extract_vectors(actions: list[str], keys: list[str], outcomes: dict[tuple[str, str], dict]) -> dict:
    n = len(keys)
    lj = np.zeros(n, dtype=float)
    lj_m = np.zeros(n, dtype=bool)
    cur = np.zeros(n, dtype=float)
    cur_m = np.zeros(n, dtype=bool)
    neu = np.zeros(n, dtype=float)
    neu_m = np.zeros(n, dtype=bool)
    cnext = np.zeros(n, dtype=float)
    cnext_m = np.zeros(n, dtype=bool)
    cost = np.zeros(n, dtype=float)
    cost_m = np.zeros(n, dtype=bool)
    for i, (k, a) in enumerate(zip(keys, actions)):
        rec = outcomes[(k, a)]
        if rec["local_joint_ok"] is not None:
            lj[i] = 1.0 if rec["local_joint_ok"] else 0.0
            lj_m[i] = True
        if rec["cur_ok_at_handoff"] is not None:
            cur[i] = 1.0 if rec["cur_ok_at_handoff"] else 0.0
            cur_m[i] = True
        if rec["next_event_unconditional"] is not None:
            neu[i] = 1.0 if rec["next_event_unconditional"] else 0.0
            neu_m[i] = True
        if rec["ran_next_subtask"] is True and rec["next_ok_at_handoff"] is not None:
            cnext[i] = 1.0 if rec["next_ok_at_handoff"] else 0.0
            cnext_m[i] = True
        if rec["cost_arm_total_steps"] is not None:
            cost[i] = float(rec["cost_arm_total_steps"])
            cost_m[i] = True
    return {
        "local_joint_ok": (lj, lj_m),
        "cur_ok_at_handoff": (cur, cur_m),
        "next_event_unconditional": (neu, neu_m),
        "next_ok_given_ran_next": (cnext, cnext_m),
        "cost_arm_total_steps": (cost, cost_m),
    }


def evaluate_strategy_on_pop(actions: list[str], keys: list[str], chain_ids: list[str],
                             row_mask: np.ndarray, pop_chains: list[str], W: np.ndarray,
                             outcomes: dict[tuple[str, str], dict]) -> dict:
    sub_idx = [i for i, keep in enumerate(row_mask) if keep]
    sub_keys = [keys[i] for i in sub_idx]
    sub_actions = [actions[i] for i in sub_idx]
    c2i = {c: idx for idx, c in enumerate(pop_chains)}
    cidx = np.asarray([c2i[chain_ids[i]] for i in sub_idx], dtype=np.int64)
    vecs = _extract_vectors(sub_actions, sub_keys, outcomes)
    n_c = len(pop_chains)
    out = {
        "n_rows": len(sub_idx),
        "n_population_chains": n_c,
        "chains_with_rows": len(set(cidx.tolist())),
        "zero_candidate_chains": n_c - len(set(cidx.tolist())),
        "action_counts": dict(sorted(Counter(sub_actions).items())),
    }
    for metric in ("local_joint_ok", "cur_ok_at_handoff", "next_event_unconditional", "cost_arm_total_steps"):
        v, m = vecs[metric]
        out[metric] = _ratio_and_chain_equal(v, m, cidx, n_c, W)
    cn_v, cn_m = vecs["next_ok_given_ran_next"]
    out["next_ok_given_ran_next_descriptive_only"] = {
        **_ratio_and_chain_equal(cn_v, cn_m, cidx, n_c, W),
        "note": "descriptive_only_per_strategy_conditional_on_entered_next",
    }
    return out


def paired_contrast_on_pop(actions_a: list[str], actions_b: list[str], keys: list[str],
                           chain_ids: list[str], row_mask: np.ndarray, pop_chains: list[str],
                           W: np.ndarray, outcomes: dict[tuple[str, str], dict]) -> dict:
    sub_idx = [i for i, keep in enumerate(row_mask) if keep]
    sub_keys = [keys[i] for i in sub_idx]
    sub_a = [actions_a[i] for i in sub_idx]
    sub_b = [actions_b[i] for i in sub_idx]
    c2i = {c: idx for idx, c in enumerate(pop_chains)}
    cidx = np.asarray([c2i[chain_ids[i]] for i in sub_idx], dtype=np.int64)
    va = _extract_vectors(sub_a, sub_keys, outcomes)
    vb = _extract_vectors(sub_b, sub_keys, outcomes)
    n_c = len(pop_chains)

    flips = sum(1 for a, b in zip(sub_a, sub_b) if a != b)
    lj_a, lj_ma = va["local_joint_ok"]
    lj_b, lj_mb = vb["local_joint_ok"]
    both_m = lj_ma & lj_mb
    a1_b0 = int(np.sum((lj_a == 1.0) & (lj_b == 0.0) & both_m))
    a0_b1 = int(np.sum((lj_a == 0.0) & (lj_b == 1.0) & both_m))
    both_1 = int(np.sum((lj_a == 1.0) & (lj_b == 1.0) & both_m))
    both_0 = int(np.sum((lj_a == 0.0) & (lj_b == 0.0) & both_m))
    discordant_pairs = a1_b0 + a0_b1

    res = {
        "n_rows": len(sub_idx),
        "decision_flip_count": flips,
        "decision_flip_rate": (flips / len(sub_idx)) if sub_idx else None,
        "local_joint_ok_contingency": {
            "a1_b0": a1_b0,
            "a0_b1": a0_b1,
            "both_1": both_1,
            "both_0": both_0,
            "discordant_pairs": discordant_pairs,
        },
    }
    for metric in ("local_joint_ok", "cur_ok_at_handoff", "next_event_unconditional", "cost_arm_total_steps"):
        xa, ma = va[metric]
        xb, mb = vb[metric]
        res[metric] = _paired_diff_stats(xa, xb, ma & mb, cidx, n_c, W)
    return res


def fit_hgb_fixed_seeds_for_fold(fold_out: dict, records: list[dict], labels_by_action: dict,
                                 chain_ids: list[str], outer: dict, k: int, model_name: str) -> dict:
    """Spec v1 H: refit F.2-selected non-seed HGB structure with random_state in {0, 1, 2}."""
    role = g2.MODEL_ROLES[model_name]
    paired = role["paired_masking"]
    actions = g2.DIRECT_ACTIONS if model_name == "no_peek" else g2.PEEK_ACTIONS
    action_set = "direct" if model_name == "no_peek" else "peek"
    folds = g2.row_folds(chain_ids, outer["fold_of"])
    tr_idx = [i for i, f in enumerate(folds) if f != k]
    va_idx = [i for i, f in enumerate(folds) if f == k]
    tr = [records[i] for i in tr_idx]
    va = [records[i] for i in va_idx]
    train_labels = {a: [labels_by_action[a][i] for i in tr_idx] for a in actions}
    masked_labels, _ = g2.mask_action_labels(tr, train_labels, action_set)
    pipe = fold_out["pipeline"]
    Xtr, wtr = g2._train_matrix(pipe, tr, paired)
    Xva1 = pipe.transform(va, 1)
    Xva0 = pipe.transform(va, 0) if paired else None

    per_seed = {}
    for seed in HGB_SEEDS:
        probs1 = {}
        probs0 = {}
        head_meta = {}
        for a in actions:
            f2_params = dict(fold_out["selected"][a]["params"])
            seed_params = dict(f2_params)
            seed_params["random_state"] = seed
            dup = (seed == f2_params["random_state"])
            # Lookup exact inner-CV log-loss from the 24-config F.2 selection table.
            inner_match = [r for r in fold_out["audit"][a]["selection"] if r["params"] == seed_params]
            if len(inner_match) != 1:
                raise Stage2Error(f"missing_seed_in_f2_selection:{model_name}:{k}:{a}:{seed}")
            lab_tr = g2._normalize_action_labels(masked_labels[a])
            y_fit = g2._labels_for(lab_tr, paired)
            head = g2.BinaryHead("hgb", seed_params).fit(Xtr, y_fit, wtr)
            p1 = head.predict_proba(Xva1)
            probs1[a] = p1
            if dup and p1.tobytes() != fold_out["probs"][a].tobytes():
                raise Stage2Error(f"hgb_seed_duplicate_mismatch:{model_name}:{k}:{a}:{seed}")
            if paired:
                p0 = head.predict_proba(Xva0)
                probs0[a] = p0
                if dup and p0.tobytes() != fold_out["probs_peek_masked"][a].tobytes():
                    raise Stage2Error(f"hgb_seed_duplicate_masked_mismatch:{model_name}:{k}:{a}:{seed}")
            head_meta[a] = {
                "params": seed_params,
                "duplicate_of_f2_selected_seed": dup,
                "inner_raw_loss": inner_match[0]["raw_loss"],
                "inner_loss_key": inner_match[0]["loss_key"],
                "fit_status": head.fit_audit.get("status"),
            }
        entry = {
            "actions": g2.actions_from_probabilities(va, probs1, action_set),
            "probs": probs1,
            "heads_meta": head_meta,
        }
        if paired:
            entry["actions_peek_masked"] = g2.actions_from_probabilities(va, probs0, "peek")
            entry["probs_peek_masked"] = probs0
        per_seed[str(seed)] = entry
    return per_seed


def run_five_fold_model(records: list[dict], labels_by_action: dict, chain_ids: list[str],
                        outer: dict, model_name: str, family: str, *,
                        hgb_grid=None, run_fixed_hgb_seeds: bool = False) -> dict:
    role = g2.MODEL_ROLES[model_name]
    paired = role["paired_masking"]
    actions = g2.DIRECT_ACTIONS if model_name == "no_peek" else g2.PEEK_ACTIONS
    n = len(records)
    oof_actions: list[str | None] = [None] * n
    oof_actions_masked: list[str | None] = [None] * n if paired else []
    oof_probs = {a: np.full(n, np.nan, dtype=np.float64) for a in actions}
    oof_probs_masked = {a: np.full(n, np.nan, dtype=np.float64) for a in actions} if paired else {}

    seed_oof_actions = {str(s): [None] * n for s in HGB_SEEDS} if run_fixed_hgb_seeds else {}
    seed_oof_actions_masked = {str(s): [None] * n for s in HGB_SEEDS} if (run_fixed_hgb_seeds and paired) else {}
    seed_fold_audits = {str(s): {} for s in HGB_SEEDS} if run_fixed_hgb_seeds else {}

    per_fold = {}
    zero_leak_folds = {}
    for k in range(g2.N_OUTER):
        t0 = time.time()
        fit = g2.fit_predict_outer_fold(records, labels_by_action, chain_ids, outer, k,
                                        model_name, family, hgb_grid=hgb_grid)
        dt = time.time() - t0
        va_idx = fit["validation_rows"]
        for local_i, global_i in enumerate(va_idx):
            oof_actions[global_i] = fit["actions"][local_i]
            for a in actions:
                oof_probs[a][global_i] = float(fit["probs"][a][local_i])
            if paired:
                oof_actions_masked[global_i] = fit["actions_peek_masked"][local_i]
                for a in actions:
                    oof_probs_masked[a][global_i] = float(fit["probs_peek_masked"][a][local_i])
        zl = None
        if paired:
            va_recs = [records[i] for i in va_idx]
            zl = g2.zero_leak_check(fit, va_recs)
            if not zl["passed"]:
                raise Stage2Error(f"zero_leak_check_failed:{model_name}:{family}:fold{k}:{zl}")
            zero_leak_folds[str(k)] = zl

        if run_fixed_hgb_seeds:
            s_out = fit_hgb_fixed_seeds_for_fold(fit, records, labels_by_action, chain_ids, outer, k, model_name)
            for s_str, sd in s_out.items():
                for local_i, global_i in enumerate(va_idx):
                    seed_oof_actions[s_str][global_i] = sd["actions"][local_i]
                    if paired:
                        seed_oof_actions_masked[s_str][global_i] = sd["actions_peek_masked"][local_i]
                seed_fold_audits[s_str][str(k)] = sd["heads_meta"]

        per_fold[str(k)] = {
            "n_validation": len(va_idx),
            "elapsed_sec": round(dt, 3),
            "selected": fit["selected"],
            "pipeline_digest_sha256": fit["pipeline_digest"]["sha256"],
            "label_mask_counts": {a: fit["label_mask"][a]["n_masked"] for a in actions},
            "fit_status": {a: fit["head_info"][a].get("status") for a in actions},
            "fit_warnings": {a: fit["head_info"][a].get("warnings", []) for a in actions},
            "prediction_fallback": {
                a: {vk: vd.get("fallback_used") for vk, vd in fit["audit"][a]["prediction"].items()}
                for a in actions
            },
            "zero_leak_passed": None if zl is None else zl["passed"],
        }

    if any(x is None for x in oof_actions):
        raise Stage2Error(f"incomplete_oof_actions:{model_name}:{family}")
    if paired and any(x is None for x in oof_actions_masked):
        raise Stage2Error(f"incomplete_oof_actions_masked:{model_name}:{family}")

    res = {
        "model_name": model_name,
        "family": family,
        "actions": oof_actions,
        "probs": oof_probs,
        "per_fold": per_fold,
    }
    if paired:
        res["actions_peek_masked"] = oof_actions_masked
        res["probs_peek_masked"] = oof_probs_masked
        res["zero_leak_all_passed"] = all(v["passed"] for v in zero_leak_folds.values())
        res["zero_leak_folds"] = zero_leak_folds
    if run_fixed_hgb_seeds:
        res["fixed_seed_oof"] = {
            s_str: {
                "actions": seed_oof_actions[s_str],
                **({"actions_peek_masked": seed_oof_actions_masked[s_str]} if paired else {}),
                "per_fold_heads": seed_fold_audits[s_str],
            }
            for s_str in seed_oof_actions
        }
    return res


def per_fold_local_joint_summary(actions: list[str], keys: list[str], chain_ids: list[str],
                                 outer: dict, outcomes: dict[tuple[str, str], dict]) -> dict:
    folds = g2.row_folds(chain_ids, outer["fold_of"])
    out = {}
    for k in range(g2.N_OUTER):
        idx = [i for i, f in enumerate(folds) if f == k]
        vals = [1.0 if outcomes[(keys[i], actions[i])]["local_joint_ok"] else 0.0 for i in idx]
        costs = [float(outcomes[(keys[i], actions[i])]["cost_arm_total_steps"]) for i in idx]
        out[str(k)] = {
            "n_rows": len(idx),
            "local_joint_ok": float(sum(vals) / len(vals)) if vals else None,
            "mean_cost_steps": float(sum(costs) / len(costs)) if costs else None,
            "action_counts": dict(sorted(Counter(actions[i] for i in idx).items())),
        }
    return out


def q1_iut_summary(contrast_det: dict, contrast_fix: dict) -> dict:
    d_det = contrast_det["local_joint_ok"]["candidate_weighted"]
    d_fix = contrast_fix["local_joint_ok"]["candidate_weighted"]
    lcl_det = d_det["one_sided_lcl_97_5"]
    lcl_fix = d_fix["one_sided_lcl_97_5"]
    pass_det = (lcl_det is not None and lcl_det > 0.0)
    pass_fix = (lcl_fix is not None and lcl_fix > 0.0)
    return {
        "test_type": "Berger_intersection_union_test_one_sided_alpha_0_025",
        "delta_det_estimate": d_det["estimate"],
        "delta_det_ci95": d_det["ci95"],
        "delta_det_one_sided_p": d_det["one_sided_bootstrap_p_value"],
        "delta_det_lcl_gt_0": pass_det,
        "delta_fixed_estimate": d_fix["estimate"],
        "delta_fixed_ci95": d_fix["ci95"],
        "delta_fixed_one_sided_p": d_fix["one_sided_bootstrap_p_value"],
        "delta_fixed_lcl_gt_0": pass_fix,
        "iut_confirmatory_positive": bool(pass_det and pass_fix),
        "interpretation": "positive_evidence" if (pass_det and pass_fix) else "inconclusive_under_spec_v1_no_mde_threshold",
        "note": "CI conditional on fitted OOF models; non-significance is uncertainty, not proof of zero effect.",
    }


def q2_secondary_summary(contrast_info: dict) -> dict:
    d_info = contrast_info["local_joint_ok"]["candidate_weighted"]
    lcl = d_info["one_sided_lcl_97_5"]
    pos = (lcl is not None and lcl > 0.0)
    return {
        "test_type": "paired_one_sided_alpha_0_025_bonferroni_with_q1_fwer_le_0_05",
        "delta_info_estimate": d_info["estimate"],
        "delta_info_ci95": d_info["ci95"],
        "delta_info_one_sided_p": d_info["one_sided_bootstrap_p_value"],
        "delta_info_lcl_gt_0": pos,
        "confirmatory_positive": bool(pos),
        "decision_flip_rate": contrast_info["decision_flip_rate"],
        "discordant_pairs": contrast_info["local_joint_ok_contingency"]["discordant_pairs"],
        "interpretation": "positive_evidence" if pos else "inconclusive_under_spec_v1_no_mde_threshold",
        "note": "Fixed Peek trajectory incremental offline utility of I_peek over Blind (shared I_return); conditional on fitted OOF models.",
    }


def _fmt_ci(block: dict) -> str:
    est = block.get("estimate")
    ci = block.get("ci95")
    if est is None or ci is None:
        return "N/A"
    return f"{est:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _fmt_rate(block: dict) -> str:
    est = block.get("estimate")
    ci = block.get("ci95")
    if est is None or ci is None:
        return "N/A"
    return f"{est:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"


def render_markdown_report(summary: dict) -> str:
    lines = [
        "# Gate 2 Stage 2 Pure-CPU Formal OOF Report (Train 287)",
        "",
        f"- Protocol: `{summary['protocol']}`",
        f"- Stop point: `{summary['stop_point']}`",
        f"- Git revision: `{summary['git_revision']}` (`code_dirty={summary['code_dirty']}`)",
        f"- Spec v1 SHA256: `{summary['spec_sha256']}`",
        f"- Stage 1 SHA256: `{summary['stage1_binding']['report_sha256']}`",
        f"- Bootstrap: chain-clustered paired percentile, `B={summary['bootstrap']['B']}`, `seed={summary['bootstrap']['seed']}` (all intervals conditional on fitted OOF models)",
        f"- Strict boundaries: `gate_dev_locked_test_opened=0`, `gpu_touched=False`, `cuda_initialized=False`, `forbidden_modules={summary['runtime']['forbidden_modules']}`",
        "",
        "## 1. Confirmatory Tests (Union-871 Primary, LR; Q1 IUT + Q2 Key Secondary, Joint One-Sided FWER <= 0.05)",
        "",
        "| Population | Q1 `Delta_det` (No-Peek − Detector `tau=0.88`) | Q1 `Delta_fixed` (No-Peek − InFold-Fixed) | Q1 IUT (`LCL>0` both) | Q2 `Delta_info` (Shared Informed − Blind) | Q2 (`LCL>0`) | Q2 Flip Rate / Discordant |",
        "|---|---|---|---|---|---|---|",
    ]
    for pop in ("union", "natural", "directed_nonoverlap"):
        q1 = summary["confirmatory"]["q1_iut_by_population"][pop]
        q2 = summary["confirmatory"]["q2_secondary_by_population"][pop]
        c_det = summary["main_871"]["contrasts"][pop]["no_peek_lr_vs_detector_tau_0_88"]["local_joint_ok"]["candidate_weighted"]
        c_fix = summary["main_871"]["contrasts"][pop]["no_peek_lr_vs_in_fold_fixed_direct"]["local_joint_ok"]["candidate_weighted"]
        c_inf = summary["main_871"]["contrasts"][pop]["shared_informed_lr_vs_shared_blind_lr"]["local_joint_ok"]["candidate_weighted"]
        tag = f"**{pop}** (primary)" if pop == "union" else pop
        lines.append(
            f"| {tag} | {_fmt_ci(c_det)} (p={q1['delta_det_one_sided_p']:.4f}) | "
            f"{_fmt_ci(c_fix)} (p={q1['delta_fixed_one_sided_p']:.4f}) | **{q1['iut_confirmatory_positive']}** | "
            f"{_fmt_ci(c_inf)} (p={q2['delta_info_one_sided_p']:.4f}) | **{q2['confirmatory_positive']}** | "
            f"{q2['decision_flip_rate']:.4f} / {q2['discordant_pairs']} |"
        )

    lines.extend([
        "",
        "## 2. Main Support `Union-871` Strategy Summary (LR & Baselines, Candidate-Weighted Primary + Chain-Equal Sensitivity)",
        "",
        "| Strategy | Local Joint OK (Cand-Wt) | Local Joint OK (Chain-Eq) | Cur OK at Handoff | Next Uncond | Next \| Ran Next (Desc) | Mean Cost Steps | Actions |",
        "|---|---|---|---|---|---|---:|---|",
    ])
    order = [
        "no_peek_lr", "detector_tau_0_88", "in_fold_fixed_direct",
        "shared_informed_lr", "shared_blind_lr", "independent_blind_lr", "in_fold_fixed_peek",
        "fixed_direct_continue", "fixed_direct_handoff", "fixed_direct_repair",
        "fixed_peek_continue", "fixed_peek_handoff", "fixed_peek_repair",
    ]
    for name in order:
        st = summary["main_871"]["strategies"]["union"][name]
        lines.append(
            f"| `{name}` | {_fmt_rate(st['local_joint_ok']['candidate_weighted'])} | "
            f"{_fmt_rate(st['local_joint_ok']['chain_equal'])} | "
            f"{_fmt_rate(st['cur_ok_at_handoff']['candidate_weighted'])} | "
            f"{_fmt_rate(st['next_event_unconditional']['candidate_weighted'])} | "
            f"{_fmt_rate(st['next_ok_given_ran_next_descriptive_only']['candidate_weighted'])} | "
            f"{st['cost_arm_total_steps']['candidate_weighted']['estimate']:.1f} | `{st['action_counts']}` |"
        )

    lines.extend([
        "",
        "## 3. Stratified `Natural-282` and `Directed-Nonoverlap-589` Key Strategies (LR & Baselines)",
        "",
    ])
    for pop, title in (("natural", "Natural-282"), ("directed_nonoverlap", "Directed-Nonoverlap-589")):
        lines.extend([
            f"### {title}",
            "",
            "| Strategy | Local Joint OK (Cand-Wt) | Local Joint OK (Chain-Eq) | Mean Cost Steps | Actions |",
            "|---|---|---|---:|---|",
        ])
        for name in ("no_peek_lr", "detector_tau_0_88", "in_fold_fixed_direct",
                     "shared_informed_lr", "shared_blind_lr", "independent_blind_lr", "in_fold_fixed_peek"):
            st = summary["main_871"]["strategies"][pop][name]
            lines.append(
                f"| `{name}` | {_fmt_rate(st['local_joint_ok']['candidate_weighted'])} | "
                f"{_fmt_rate(st['local_joint_ok']['chain_equal'])} | "
                f"{st['cost_arm_total_steps']['candidate_weighted']['estimate']:.1f} | `{st['action_counts']}` |"
            )
        lines.append("")

    lines.extend([
        "## 4. Descriptive Total-Intervention Contrast (Non-Confirmatory Q3: `Shared Informed LR − No-Peek LR`)",
        "",
        "| Population | `Local Joint OK` Diff (Cand-Wt) | `Cost Steps` Diff (Cand-Wt) | Note |",
        "|---|---|---|---|",
    ])
    for pop in ("union", "natural", "directed_nonoverlap"):
        c = summary["main_871"]["contrasts"][pop]["shared_informed_lr_vs_no_peek_lr_descriptive_q3"]
        lines.append(
            f"| `{pop}` | {_fmt_ci(c['local_joint_ok']['candidate_weighted'])} | "
            f"{_fmt_ci(c['cost_arm_total_steps']['candidate_weighted'])} | Total intervention diff (not pure visual VoI) |"
        )

    lines.extend([
        "",
        "## 5. Pre-Declared Sensitivity Supports (`874` No-Peek & `872` Valid Peek, LR)",
        "",
        f"- No-Peek sensitivity `874` (`t=350`: 1 row, `t=360`: 2 rows): `No-Peek LR` = {_fmt_rate(summary['sensitivity_874_nopeek']['strategies']['union']['no_peek_lr']['local_joint_ok']['candidate_weighted'])}, "
        f"`Delta_det` = {_fmt_ci(summary['sensitivity_874_nopeek']['contrasts']['union']['no_peek_lr_vs_detector_tau_0_88']['local_joint_ok']['candidate_weighted'])}, "
        f"`Delta_fixed` = {_fmt_ci(summary['sensitivity_874_nopeek']['contrasts']['union']['no_peek_lr_vs_in_fold_fixed_direct']['local_joint_ok']['candidate_weighted'])}.",
        f"- Peek sensitivity `872` (`peek_infeasible_excluded_n = {summary['sensitivity_872_peek']['peek_infeasible_excluded_n']}`): "
        f"`Shared Informed LR` = {_fmt_rate(summary['sensitivity_872_peek']['strategies']['union']['shared_informed_lr']['local_joint_ok']['candidate_weighted'])}, "
        f"`Shared Blind LR` = {_fmt_rate(summary['sensitivity_872_peek']['strategies']['union']['shared_blind_lr']['local_joint_ok']['candidate_weighted'])}, "
        f"`Delta_info` = {_fmt_ci(summary['sensitivity_872_peek']['contrasts']['union']['shared_informed_lr_vs_shared_blind_lr']['local_joint_ok']['candidate_weighted'])}.",
        "",
        "## 6. Non-Confirmatory Appendix: HGB (24-Grid F.2 & Fixed-Seed `{0,1,2}` Sensitivity) on `Union-871`",
        "",
        "| Strategy | Local Joint OK (Union Cand-Wt) | Local Joint OK (Natural Cand-Wt) | Paired Diff vs Key Baseline (Union) |",
        "|---|---|---|---|",
    ])
    app = summary["appendix_hgb_871"]
    for name, ref_contrast in (
        ("no_peek_hgb_f2", "no_peek_hgb_f2_vs_in_fold_fixed_direct"),
        ("no_peek_hgb_seed0", "no_peek_hgb_seed0_vs_in_fold_fixed_direct"),
        ("no_peek_hgb_seed1", "no_peek_hgb_seed1_vs_in_fold_fixed_direct"),
        ("no_peek_hgb_seed2", "no_peek_hgb_seed2_vs_in_fold_fixed_direct"),
        ("shared_informed_hgb_f2", "shared_informed_hgb_f2_vs_shared_blind_hgb_f2"),
        ("shared_blind_hgb_f2", None),
        ("shared_informed_hgb_seed0", "shared_informed_hgb_seed0_vs_shared_blind_hgb_seed0"),
        ("shared_informed_hgb_seed1", "shared_informed_hgb_seed1_vs_shared_blind_hgb_seed1"),
        ("shared_informed_hgb_seed2", "shared_informed_hgb_seed2_vs_shared_blind_hgb_seed2"),
        ("independent_blind_hgb_f2", None),
    ):
        u = app["strategies"]["union"][name]["local_joint_ok"]["candidate_weighted"]
        n = app["strategies"]["natural"][name]["local_joint_ok"]["candidate_weighted"]
        c_str = "—" if ref_contrast is None else _fmt_ci(app["contrasts"]["union"][ref_contrast]["local_joint_ok"]["candidate_weighted"])
        lines.append(f"| `{name}` | {_fmt_rate(u)} | {_fmt_rate(n)} | {c_str} |")

    lines.append("")
    return "\n".join(lines)


def run_stage2(root: Path = ROOT, *, require_clean_git: bool = True, boot_b: int = BOOT_B,
               hgb_grid=None) -> tuple[dict, list[dict], str]:
    root = Path(root).resolve()
    t_start = time.time()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise Stage2Error("cuda_visible_devices_must_be_empty")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise Stage2Error("pythondontwritebytecode_must_be_one")
    if any(os.environ.get(v) != "1" for v in s1.THREAD_VARS):
        raise Stage2Error("numeric_thread_env_not_one")
    threads = g2.thread_audit()
    if not threads.get("passed"):
        raise Stage2Error(f"thread_audit_failed:{threads}")

    # 1. Verify frozen Spec v1, Stage 1, P2 v2, P3-A, and protected artifacts.
    spec_path = root / s1.SPEC_PATH
    s1.assert_allowed_path(spec_path, root)
    if s1.sha256_file(spec_path) != s1.SPEC_SHA256:
        raise Stage2Error("spec_v1_sha256_mismatch")

    st1_path = root / STAGE1_REPORT_PATH
    if s1.sha256_file(st1_path) != STAGE1_REPORT_SHA256:
        raise Stage2Error("stage1_report_sha256_mismatch")
    st1_rep = json.loads(st1_path.read_text(encoding="utf-8"))
    if st1_rep.get("passed") is not True or st1_rep.get("code_dirty") is not False:
        raise Stage2Error("stage1_report_not_clean_passed")

    p2_path = root / s1.P2_REPORT_PATH
    s1.assert_allowed_path(p2_path, root)
    if s1.sha256_file(p2_path) != s1.P2_REPORT_SHA256:
        raise Stage2Error("p2_report_sha256_mismatch")
    p2_manifest = s1.verify_p2_manifest(json.loads(p2_path.read_text(encoding="utf-8")))

    p3a_path = root / s1.P3A_REPORT_PATH
    s1.assert_allowed_path(p3a_path, root)
    if s1.sha256_file(p3a_path) != s1.P3A_REPORT_SHA256:
        raise Stage2Error("p3a_report_sha256_mismatch")
    p3a_manifest = s1.verify_p3a_report(json.loads(p3a_path.read_text(encoding="utf-8")))

    for rel in (s1.CONFIG_PATH, s1.ASSET_INDEX_PATH, s1.CHAIN_INDEX_PATH, s1.LABEL_CSV_PATH):
        s1.verify_manifest_file(rel, p2_manifest, root, check_data_allowlist=True)
    for rel in ("scripts/gate2_offline_selector.py", "tests/test_gate2_offline_selector.py"):
        s1.verify_manifest_file(rel, p3a_manifest, root, check_data_allowlist=False)

    protected_audit = g2.protected_artifact_audit() if root == ROOT.resolve() else {"passed": True}
    if not protected_audit.get("passed"):
        raise Stage2Error("protected_artifact_audit_failed")

    git_revision = None
    dirty: list[str] = []
    if require_clean_git:
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", *WATCHED_CODE_PATHS],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        dirty = [line for line in dirty if line.strip()]
        if dirty:
            raise Stage2Error(f"code_dirty:{dirty}")
        git_revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
        ).stdout.strip()

    # 2. Load real Train-287 assets (strict allowlist + P2 manifest hash checks).
    cfg = json.loads((root / s1.CONFIG_PATH).read_text(encoding="utf-8"))
    config_sets = cfg["sets"]
    workset_rep, candidates, disk_atoms, sets_meta = p2.audit_workset(root, p2.EXPECTED_REAL_COUNTS)
    if not workset_rep["passed"] or len(candidates) != 874:
        raise Stage2Error("workset_validation_failed")
    for key, disk in disk_atoms.items():
        rel = disk["atom_path"]
        s1.assert_allowed_path(root / rel, root)
        if p2_manifest.get(rel) != disk["atom_sha256"]:
            raise Stage2Error(f"atom_hash_mismatch:{key}")

    chain_ids_union = sorted(sets_meta["union"])
    natural_chains = sorted(config_sets["natural_ids"])
    directed_nonoverlap_chains = sorted(set(config_sets["directed_ids"]) - set(config_sets["natural_ids"]))
    if len(chain_ids_union) != 287 or len(natural_chains) != 100 or len(directed_nonoverlap_chains) != 187:
        raise Stage2Error("population_chain_counts_invalid")

    chain_cache: dict[str, dict] = {}
    for cid in chain_ids_union:
        rel = f"{s1.CHAIN_DIR}/{cid}.json"
        s1.assert_allowed_path(root / rel, root)
        raw = (root / rel).read_bytes()
        if p2_manifest.get(rel) != s1.sha256_bytes(raw):
            raise Stage2Error(f"chain_hash_mismatch:{cid}")
        chain_cache[cid] = json.loads(raw.decode("utf-8"))

    ordered_keys = s1.canonical_key_sort(candidates)
    ordered_cands = [candidates[k] for k in ordered_keys]
    support = g2.support_sets(ordered_cands)
    if support["counts"] != s1.EXPECTED_SUPPORT:
        raise Stage2Error(f"support_counts_mismatch:{support['counts']}")
    main_key_set = {r["key"] for r in support["main"]}

    # Build records for 874 (nopeek), 872 (valid peek), and 871 (main common executable).
    recs_nopeek_874: list[dict] = []
    recs_informed_872: list[dict] = []
    recs_blind_872: list[dict] = []
    keys_872: list[str] = []
    det_actions_874: list[str] = []

    for key in ordered_keys:
        cand = candidates[key]
        cid, si, t0 = cand["chain_id"], int(cand["subtask_index"]), int(cand["t_phys"])
        sealed = chain_cache[cid]
        no = g2.build_record(sealed, si, t0, "nopeek")
        g2.validate_record(no, "nopeek")
        recs_nopeek_874.append(no)
        det_actions_874.append(s1.detector_baseline_action(no))
        if t0 == g2.EP_LEN:
            continue
        atom = disk_atoms[key]["atom"]
        obs_files = atom["expansion"]["arms"]["shared_peek_prefix"]["peek_obs_files"]
        npz_path = Path(obs_files["npz"])
        if not npz_path.is_absolute():
            npz_path = root / npz_path
        rel = s1.assert_allowed_path(npz_path, root)
        if p2_manifest.get(rel) != s1.sha256_file(root / rel):
            raise Stage2Error(f"npz_hash_mismatch:{key}")
        inf = g2.build_record(sealed, si, t0, "informed", root / rel)
        bld = g2.restrict(inf, "blind")
        s1.assert_blind_informed_return_parity(inf, bld, key)
        g2.validate_record(inf, "informed")
        g2.validate_record(bld, "blind")
        recs_informed_872.append(inf)
        recs_blind_872.append(bld)
        keys_872.append(key)

    if len(recs_nopeek_874) != 874 or len(recs_informed_872) != 872:
        raise Stage2Error("record_counts_mismatch")

    # Strict label loading + full outcome table (evaluation only, never fed into models).
    labels_874 = g2.load_label_csv_universe(root / s1.LABEL_CSV_PATH, ordered_keys, selected_actions=g2.KNOWN_ACTIONS)
    outcomes = load_outcomes_table(root / s1.LABEL_CSV_PATH, ordered_keys)

    # Index slices for 871 and 872.
    idx_874 = {k: i for i, k in enumerate(ordered_keys)}
    idx_872 = {k: i for i, k in enumerate(keys_872)}
    keys_871 = [k for k in ordered_keys if k in main_key_set]
    if len(keys_871) != 871:
        raise Stage2Error("main_keys_not_871")

    recs_nopeek_871 = [recs_nopeek_874[idx_874[k]] for k in keys_871]
    recs_informed_871 = [recs_informed_872[idx_872[k]] for k in keys_871]
    recs_blind_871 = [recs_blind_872[idx_872[k]] for k in keys_871]
    det_actions_871 = [det_actions_874[idx_874[k]] for k in keys_871]
    cids_874 = [candidates[k]["chain_id"] for k in ordered_keys]
    cids_872 = [candidates[k]["chain_id"] for k in keys_872]
    cids_871 = [candidates[k]["chain_id"] for k in keys_871]

    labels_871 = {a: [labels_874[a][idx_874[k]] for k in keys_871] for a in g2.KNOWN_ACTIONS}
    labels_872 = {a: [labels_874[a][idx_874[k]] for k in keys_872] for a in g2.KNOWN_ACTIONS}

    outer = g2.build_outer_folds(config_sets["natural_ids"], config_sets["directed_ids"])
    if outer["totals"] != s1.EXPECTED_FOLD_COUNTS:
        raise Stage2Error(f"outer_fold_counts_mismatch:{outer['totals']}")

    # Precompute shared chain-clustered bootstrap weight matrices (B=10000, seed=0).
    pop_chains_map = {
        "union": chain_ids_union,
        "natural": natural_chains,
        "directed_nonoverlap": directed_nonoverlap_chains,
    }
    W_map = {
        pop: m1_stats.resample_weights(len(c_list), B=boot_b, seed=BOOT_SEED)
        for pop, c_list in pop_chains_map.items()
    }

    def pop_masks(key_list: list[str]) -> dict[str, np.ndarray]:
        return {
            "union": np.ones(len(key_list), dtype=bool),
            "natural": np.asarray([bool(candidates[k]["in_natural"]) for k in key_list], dtype=bool),
            "directed_nonoverlap": np.asarray([bool(candidates[k]["in_directed_nonoverlap"]) for k in key_list], dtype=bool),
        }

    # ------------------------------------------------------------------
    # 3. Main Support Union-871: Confirmatory LR + Baselines + Appendix
    # ------------------------------------------------------------------
    infold_direct_871 = select_in_fold_fixed_arm(recs_nopeek_871, labels_871, cids_871, outer, "direct")
    infold_peek_871 = select_in_fold_fixed_arm(recs_informed_871, labels_871, cids_871, outer, "peek")

    no_peek_lr_871 = run_five_fold_model(recs_nopeek_871, labels_871, cids_871, outer, "no_peek", "lr")
    shared_lr_871 = run_five_fold_model(recs_informed_871, labels_871, cids_871, outer, "shared_masked", "lr")
    ind_blind_lr_871 = run_five_fold_model(recs_blind_871, labels_871, cids_871, outer, "independent_blind", "lr")

    actions_871 = {
        "no_peek_lr": no_peek_lr_871["actions"],
        "detector_tau_0_88": det_actions_871,
        "in_fold_fixed_direct": infold_direct_871["actions"],
        "shared_informed_lr": shared_lr_871["actions"],
        "shared_blind_lr": shared_lr_871["actions_peek_masked"],
        "independent_blind_lr": ind_blind_lr_871["actions"],
        "in_fold_fixed_peek": infold_peek_871["actions"],
        "fixed_direct_continue": fixed_single_arm_actions(recs_nopeek_871, "direct_continue", "direct"),
        "fixed_direct_handoff": fixed_single_arm_actions(recs_nopeek_871, "direct_handoff", "direct"),
        "fixed_direct_repair": fixed_single_arm_actions(recs_nopeek_871, "direct_repair", "direct"),
        "fixed_peek_continue": fixed_single_arm_actions(recs_informed_871, "peek_continue", "peek"),
        "fixed_peek_handoff": fixed_single_arm_actions(recs_informed_871, "peek_handoff", "peek"),
        "fixed_peek_repair": fixed_single_arm_actions(recs_informed_871, "peek_repair", "peek"),
    }

    masks_871 = pop_masks(keys_871)
    main_strategies = {pop: {} for pop in pop_chains_map}
    main_contrasts = {pop: {} for pop in pop_chains_map}
    contrast_pairs_871 = [
        ("no_peek_lr_vs_detector_tau_0_88", "no_peek_lr", "detector_tau_0_88"),
        ("no_peek_lr_vs_in_fold_fixed_direct", "no_peek_lr", "in_fold_fixed_direct"),
        ("shared_informed_lr_vs_shared_blind_lr", "shared_informed_lr", "shared_blind_lr"),
        ("shared_informed_lr_vs_independent_blind_lr_appendix", "shared_informed_lr", "independent_blind_lr"),
        ("shared_informed_lr_vs_in_fold_fixed_peek", "shared_informed_lr", "in_fold_fixed_peek"),
        ("shared_informed_lr_vs_no_peek_lr_descriptive_q3", "shared_informed_lr", "no_peek_lr"),
    ]
    for pop in pop_chains_map:
        for s_name, acts in actions_871.items():
            main_strategies[pop][s_name] = evaluate_strategy_on_pop(
                acts, keys_871, cids_871, masks_871[pop], pop_chains_map[pop], W_map[pop], outcomes
            )
        for c_name, a_name, b_name in contrast_pairs_871:
            main_contrasts[pop][c_name] = paired_contrast_on_pop(
                actions_871[a_name], actions_871[b_name], keys_871, cids_871,
                masks_871[pop], pop_chains_map[pop], W_map[pop], outcomes
            )

    q1_by_pop = {
        pop: q1_iut_summary(
            main_contrasts[pop]["no_peek_lr_vs_detector_tau_0_88"],
            main_contrasts[pop]["no_peek_lr_vs_in_fold_fixed_direct"],
        )
        for pop in pop_chains_map
    }
    q2_by_pop = {
        pop: q2_secondary_summary(main_contrasts[pop]["shared_informed_lr_vs_shared_blind_lr"])
        for pop in pop_chains_map
    }

    # ------------------------------------------------------------------
    # 4. Pre-Declared Sensitivity Supports: 874 No-Peek & 872 Valid Peek
    # ------------------------------------------------------------------
    infold_direct_874 = select_in_fold_fixed_arm(recs_nopeek_874, labels_874, cids_874, outer, "direct")
    no_peek_lr_874 = run_five_fold_model(recs_nopeek_874, labels_874, cids_874, outer, "no_peek", "lr")
    acts_874 = {
        "no_peek_lr": no_peek_lr_874["actions"],
        "detector_tau_0_88": det_actions_874,
        "in_fold_fixed_direct": infold_direct_874["actions"],
        "fixed_direct_continue": fixed_single_arm_actions(recs_nopeek_874, "direct_continue", "direct"),
        "fixed_direct_handoff": fixed_single_arm_actions(recs_nopeek_874, "direct_handoff", "direct"),
        "fixed_direct_repair": fixed_single_arm_actions(recs_nopeek_874, "direct_repair", "direct"),
    }
    masks_874 = pop_masks(ordered_keys)
    sens_874_strats = {pop: {} for pop in pop_chains_map}
    sens_874_contrasts = {pop: {} for pop in pop_chains_map}
    for pop in pop_chains_map:
        for s_name, acts in acts_874.items():
            sens_874_strats[pop][s_name] = evaluate_strategy_on_pop(
                acts, ordered_keys, cids_874, masks_874[pop], pop_chains_map[pop], W_map[pop], outcomes
            )
        for c_name, a_name, b_name in (
            ("no_peek_lr_vs_detector_tau_0_88", "no_peek_lr", "detector_tau_0_88"),
            ("no_peek_lr_vs_in_fold_fixed_direct", "no_peek_lr", "in_fold_fixed_direct"),
        ):
            sens_874_contrasts[pop][c_name] = paired_contrast_on_pop(
                acts_874[a_name], acts_874[b_name], ordered_keys, cids_874,
                masks_874[pop], pop_chains_map[pop], W_map[pop], outcomes
            )

    infold_peek_872 = select_in_fold_fixed_arm(recs_informed_872, labels_872, cids_872, outer, "peek")
    shared_lr_872 = run_five_fold_model(recs_informed_872, labels_872, cids_872, outer, "shared_masked", "lr")
    acts_872 = {
        "shared_informed_lr": shared_lr_872["actions"],
        "shared_blind_lr": shared_lr_872["actions_peek_masked"],
        "in_fold_fixed_peek": infold_peek_872["actions"],
        "fixed_peek_continue": fixed_single_arm_actions(recs_informed_872, "peek_continue", "peek"),
        "fixed_peek_handoff": fixed_single_arm_actions(recs_informed_872, "peek_handoff", "peek"),
        "fixed_peek_repair": fixed_single_arm_actions(recs_informed_872, "peek_repair", "peek"),
    }
    masks_872 = pop_masks(keys_872)
    sens_872_strats = {pop: {} for pop in pop_chains_map}
    sens_872_contrasts = {pop: {} for pop in pop_chains_map}
    for pop in pop_chains_map:
        for s_name, acts in acts_872.items():
            sens_872_strats[pop][s_name] = evaluate_strategy_on_pop(
                acts, keys_872, cids_872, masks_872[pop], pop_chains_map[pop], W_map[pop], outcomes
            )
        sens_872_contrasts[pop]["shared_informed_lr_vs_shared_blind_lr"] = paired_contrast_on_pop(
            acts_872["shared_informed_lr"], acts_872["shared_blind_lr"], keys_872, cids_872,
            masks_872[pop], pop_chains_map[pop], W_map[pop], outcomes
        )

    # ------------------------------------------------------------------
    # 5. Non-Confirmatory Appendix: HGB (24-grid F.2 + fixed seeds 0/1/2)
    # ------------------------------------------------------------------
    used_hgb_grid = g2.HGB_GRID if hgb_grid is None else hgb_grid
    no_peek_hgb_871 = run_five_fold_model(
        recs_nopeek_871, labels_871, cids_871, outer, "no_peek", "hgb",
        hgb_grid=used_hgb_grid, run_fixed_hgb_seeds=True,
    )
    shared_hgb_871 = run_five_fold_model(
        recs_informed_871, labels_871, cids_871, outer, "shared_masked", "hgb",
        hgb_grid=used_hgb_grid, run_fixed_hgb_seeds=True,
    )
    ind_blind_hgb_871 = run_five_fold_model(
        recs_blind_871, labels_871, cids_871, outer, "independent_blind", "hgb",
        hgb_grid=used_hgb_grid, run_fixed_hgb_seeds=True,
    )

    hgb_actions_871 = {
        "no_peek_hgb_f2": no_peek_hgb_871["actions"],
        "shared_informed_hgb_f2": shared_hgb_871["actions"],
        "shared_blind_hgb_f2": shared_hgb_871["actions_peek_masked"],
        "independent_blind_hgb_f2": ind_blind_hgb_871["actions"],
    }
    for s_str in ("0", "1", "2"):
        hgb_actions_871[f"no_peek_hgb_seed{s_str}"] = no_peek_hgb_871["fixed_seed_oof"][s_str]["actions"]
        hgb_actions_871[f"shared_informed_hgb_seed{s_str}"] = shared_hgb_871["fixed_seed_oof"][s_str]["actions"]
        hgb_actions_871[f"shared_blind_hgb_seed{s_str}"] = shared_hgb_871["fixed_seed_oof"][s_str]["actions_peek_masked"]
        hgb_actions_871[f"independent_blind_hgb_seed{s_str}"] = ind_blind_hgb_871["fixed_seed_oof"][s_str]["actions"]

    hgb_strats = {pop: {} for pop in pop_chains_map}
    hgb_contrasts = {pop: {} for pop in pop_chains_map}
    hgb_pairs = [
        ("no_peek_hgb_f2_vs_detector_tau_0_88", "no_peek_hgb_f2", "detector_tau_0_88"),
        ("no_peek_hgb_f2_vs_in_fold_fixed_direct", "no_peek_hgb_f2", "in_fold_fixed_direct"),
        ("shared_informed_hgb_f2_vs_shared_blind_hgb_f2", "shared_informed_hgb_f2", "shared_blind_hgb_f2"),
        ("shared_informed_hgb_f2_vs_independent_blind_hgb_f2", "shared_informed_hgb_f2", "independent_blind_hgb_f2"),
    ]
    for s_str in ("0", "1", "2"):
        hgb_pairs.append((f"no_peek_hgb_seed{s_str}_vs_detector_tau_0_88", f"no_peek_hgb_seed{s_str}", "detector_tau_0_88"))
        hgb_pairs.append((f"no_peek_hgb_seed{s_str}_vs_in_fold_fixed_direct", f"no_peek_hgb_seed{s_str}", "in_fold_fixed_direct"))
        hgb_pairs.append((f"shared_informed_hgb_seed{s_str}_vs_shared_blind_hgb_seed{s_str}",
                          f"shared_informed_hgb_seed{s_str}", f"shared_blind_hgb_seed{s_str}"))
    all_acts_ref = {**actions_871, **hgb_actions_871}
    for pop in pop_chains_map:
        for s_name, acts in hgb_actions_871.items():
            hgb_strats[pop][s_name] = evaluate_strategy_on_pop(
                acts, keys_871, cids_871, masks_871[pop], pop_chains_map[pop], W_map[pop], outcomes
            )
        for c_name, a_name, b_name in hgb_pairs:
            hgb_contrasts[pop][c_name] = paired_contrast_on_pop(
                all_acts_ref[a_name], all_acts_ref[b_name], keys_871, cids_871,
                masks_871[pop], pop_chains_map[pop], W_map[pop], outcomes
            )

    forbidden_mods = g2.forbidden_runtime_modules()
    if forbidden_mods:
        raise Stage2Error(f"forbidden_runtime_modules:{forbidden_mods}")

    # Row-level OOF predictions for independent recomputation.
    folds_871 = g2.row_folds(cids_871, outer["fold_of"])
    pred_rows: list[dict] = []
    for i, key in enumerate(keys_871):
        cand = candidates[key]
        pred_rows.append({
            "support": "main_871",
            "key": key,
            "chain_id": cand["chain_id"],
            "subtask_index": int(cand["subtask_index"]),
            "t_phys": int(cand["t_phys"]),
            "outer_fold": int(folds_871[i]),
            "in_natural": bool(cand["in_natural"]),
            "in_directed_nonoverlap": bool(cand["in_directed_nonoverlap"]),
            "actions": {name: acts[i] for name, acts in all_acts_ref.items()},
            "probs_lr": {
                "no_peek": {a: float(no_peek_lr_871["probs"][a][i]) for a in g2.DIRECT_ACTIONS},
                "shared_informed": {a: float(shared_lr_871["probs"][a][i]) for a in g2.PEEK_ACTIONS},
                "shared_blind": {a: float(shared_lr_871["probs_peek_masked"][a][i]) for a in g2.PEEK_ACTIONS},
                "independent_blind": {a: float(ind_blind_lr_871["probs"][a][i]) for a in g2.PEEK_ACTIONS},
            },
        })

    elapsed = round(time.time() - t_start, 2)
    summary = {
        "protocol": PROTOCOL,
        "stop_point": STOP_POINT,
        "passed": True,
        "elapsed_sec": elapsed,
        "git_revision": git_revision,
        "code_dirty": bool(dirty),
        "spec_path": s1.SPEC_PATH,
        "spec_sha256": s1.SPEC_SHA256,
        "stage1_binding": {
            "report_path": STAGE1_REPORT_PATH,
            "report_sha256": STAGE1_REPORT_SHA256,
            "stage1_git_revision": st1_rep.get("git_revision"),
        },
        "p2_report_sha256": s1.P2_REPORT_SHA256,
        "p3a_report_sha256": s1.P3A_REPORT_SHA256,
        "protected_artifact_audit_passed": bool(protected_audit.get("passed")),
        "bootstrap": {
            "method": "chain_clustered_paired_percentile",
            "B": boot_b,
            "seed": BOOT_SEED,
            "population_chain_counts": {k: len(v) for k, v in pop_chains_map.items()},
            "interval_scope": "conditional_on_fitted_oof_models",
        },
        "confirmatory": {
            "primary_population": "union",
            "primary_support": "main_871",
            "stratified_populations": ["natural", "directed_nonoverlap"],
            "fwer_control": "Q1 Berger IUT (alpha=0.025 one-sided) + Q2 paired (alpha=0.025 one-sided) => joint one-sided FWER <= 0.05",
            "q1_iut_by_population": q1_by_pop,
            "q2_secondary_by_population": q2_by_pop,
        },
        "main_871": {
            "n_rows": 871,
            "strategies": main_strategies,
            "contrasts": main_contrasts,
            "in_fold_fixed_direct": infold_direct_871["per_fold"],
            "in_fold_fixed_peek": infold_peek_871["per_fold"],
            "per_fold_oof_rates": {
                "no_peek_lr": per_fold_local_joint_summary(actions_871["no_peek_lr"], keys_871, cids_871, outer, outcomes),
                "detector_tau_0_88": per_fold_local_joint_summary(actions_871["detector_tau_0_88"], keys_871, cids_871, outer, outcomes),
                "in_fold_fixed_direct": per_fold_local_joint_summary(actions_871["in_fold_fixed_direct"], keys_871, cids_871, outer, outcomes),
                "shared_informed_lr": per_fold_local_joint_summary(actions_871["shared_informed_lr"], keys_871, cids_871, outer, outcomes),
                "shared_blind_lr": per_fold_local_joint_summary(actions_871["shared_blind_lr"], keys_871, cids_871, outer, outcomes),
            },
            "model_audits": {
                "no_peek_lr": no_peek_lr_871["per_fold"],
                "shared_masked_lr": shared_lr_871["per_fold"],
                "shared_masked_lr_zero_leak_all_passed": shared_lr_871["zero_leak_all_passed"],
                "independent_blind_lr": ind_blind_lr_871["per_fold"],
            },
        },
        "sensitivity_874_nopeek": {
            "n_rows": 874,
            "strategies": sens_874_strats,
            "contrasts": sens_874_contrasts,
            "in_fold_fixed_direct": infold_direct_874["per_fold"],
            "model_audits": {"no_peek_lr": no_peek_lr_874["per_fold"]},
        },
        "sensitivity_872_peek": {
            "n_rows": 872,
            "peek_infeasible_excluded_n": 2,
            "strategies": sens_872_strats,
            "contrasts": sens_872_contrasts,
            "in_fold_fixed_peek": infold_peek_872["per_fold"],
            "model_audits": {
                "shared_masked_lr": shared_lr_872["per_fold"],
                "shared_masked_lr_zero_leak_all_passed": shared_lr_872["zero_leak_all_passed"],
            },
        },
        "appendix_hgb_871": {
            "role": "non_confirmatory_appendix",
            "hgb_grid_size": len(used_hgb_grid),
            "hgb_grid_is_official_24": len(used_hgb_grid) == 24,
            "strategies": hgb_strats,
            "contrasts": hgb_contrasts,
            "model_audits": {
                "no_peek_hgb": no_peek_hgb_871["per_fold"],
                "shared_masked_hgb": shared_hgb_871["per_fold"],
                "shared_masked_hgb_zero_leak_all_passed": shared_hgb_871["zero_leak_all_passed"],
                "independent_blind_hgb": ind_blind_hgb_871["per_fold"],
                "fixed_seed_heads": {
                    "no_peek_hgb": {s: d["per_fold_heads"] for s, d in no_peek_hgb_871["fixed_seed_oof"].items()},
                    "shared_masked_hgb": {s: d["per_fold_heads"] for s, d in shared_hgb_871["fixed_seed_oof"].items()},
                    "independent_blind_hgb": {s: d["per_fold_heads"] for s, d in ind_blind_hgb_871["fixed_seed_oof"].items()},
                },
            },
        },
        "runtime": {
            "startup_env": STARTUP_ENV,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "pythondontwritebytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "thread_audit": threads,
            "forbidden_modules": forbidden_mods,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "flags": {
            "real_data_fit": True,
            "real_data_pca": True,
            "real_data_oof": True,
            "real_data_scoring": True,
            "gate2_started": True,
            "gate_dev_opened": False,
            "locked_test_opened": False,
            "gpu_touched": False,
            "cuda_initialized": False,
            "simulator_started": False,
        },
    }
    report_md = render_markdown_report(summary)
    return summary, pred_rows, report_md


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    if path.exists():
        raise Stage2Error(f"refusing_to_overwrite_stage2_artifact:{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def write_stage2_outputs(root: Path, summary: dict, pred_rows: list[dict], report_md: str) -> dict:
    root = Path(root).resolve()
    summary_text = json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False, default=str) + "\n"
    preds_text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in pred_rows)
    _atomic_write_text(root / SUMMARY_OUT, summary_text)
    _atomic_write_text(root / PREDS_OUT, preds_text)
    _atomic_write_text(root / REPORT_OUT, report_md)
    manifest = {
        "protocol": PROTOCOL,
        "stop_point": STOP_POINT,
        "git_revision": summary["git_revision"],
        "spec_sha256": summary["spec_sha256"],
        "stage1_report_sha256": STAGE1_REPORT_SHA256,
        "files_sha256": {
            SUMMARY_OUT: s1.sha256_file(root / SUMMARY_OUT),
            PREDS_OUT: s1.sha256_file(root / PREDS_OUT),
            REPORT_OUT: s1.sha256_file(root / REPORT_OUT),
        },
    }
    _atomic_write_text(root / MANIFEST_OUT, json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-formal-oof", action="store_true")
    args = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        print("refusing: CUDA_VISIBLE_DEVICES must be empty", file=sys.stderr)
        return 2
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        print("refusing: PYTHONDONTWRITEBYTECODE must be 1", file=sys.stderr)
        return 2
    for var in s1.THREAD_VARS:
        os.environ[var] = "1"
    if args.run_formal_oof:
        summary, pred_rows, report_md = run_stage2(ROOT)
        manifest = write_stage2_outputs(ROOT, summary, pred_rows, report_md)
        print(
            json.dumps(
                {
                    "passed": summary["passed"],
                    "stop_point": summary["stop_point"],
                    "elapsed_sec": summary["elapsed_sec"],
                    "git_revision": summary["git_revision"],
                    "q1_union_iut": summary["confirmatory"]["q1_iut_by_population"]["union"],
                    "q2_union": summary["confirmatory"]["q2_secondary_by_population"]["union"],
                    "manifest_files_sha256": manifest["files_sha256"],
                },
                indent=1,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
