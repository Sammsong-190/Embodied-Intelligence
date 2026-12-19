#!/usr/bin/env python3
"""Gate 2 offline information-restricted selector: pure-CPU building blocks.

Implements docs/gate2_offline_selector_spec_draft_v1.md (sha256 SPEC_SHA256, commit 88f3c92):
stratified hash-rotation folds (F.1), task encoding (B.4), explicit input whitelists (B.8),
history summaries (B.2), block preprocessing (D.1/D.2), deterministic paired masking (D.3),
zero-leak mutation check (D.4), model heads with fallbacks (E), log-loss keys and tie rules (F.2)
and public budget masks (G).

There is deliberately no entry point that fits models on real Gate 1B data. `--self-test` uses
synthetic records only; `--cpu-precheck` additionally reads config and manifest structure
(chain ids, t_phys, population flags) and never reads labels, features or observation files.
Never imports torch, PyBullet, CALVIN or FLOWER.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import warnings
from collections import Counter
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = "docs/gate2_offline_selector_spec_draft_v1.md"
SPEC_SHA256 = "dbb43427782734358afa272ce11d66c38e99fbcfcda54c1eba6af6adbeee0af1"
CONFIG_PATH = "configs/gate1_train_287.json"
ASSET_INDEX_PATH = "outputs/gate1b_m1_analysis/asset_index.jsonl"
ASSET_INDEX_SHA256 = "91a4e1e8f03447b4c40afbd3dbfe8cb3ae9114da46c17a550822d87ec450df59"
PRECHECK_OUT = "outputs/gate2_selector_cpu_prep/cpu_precheck.json"
PROTOCOL = "gate2-offline-selector-cpu-prep-v1"

# F.1 folds
OUTER_SALT = "gate2-offline-v1:"
INNER_SALT = "gate2-offline-v1-inner:"
N_OUTER = 5
N_INNER = 4
STRATA = ("natural_only", "overlap", "directed_only")
EXPECTED_STRATUM_SIZES = {"natural_only": 74, "overlap": 26, "directed_only": 187}
EXPECTED_UNION = 287
EXPECTED_OUTER_COUNTS = (59, 58, 57, 57, 56)

# G budget
EP_LEN = 360
PEEK_STEPS = 10
DIRECT_ACTIONS = ("direct_continue", "direct_handoff", "direct_repair")
PEEK_ACTIONS = ("peek_continue", "peek_handoff", "peek_repair")
ACTION_KIND_PRIORITY = ("handoff", "continue", "repair")
EXPECTED_SUPPORT = {"main": 871, "sensitivity": 874, "main_natural": 282, "main_directed_nonoverlap": 589}

# B.2 history
HISTORY_L = 3
TRIGGER_TAU = 0.88  # outputs/calib_200_299/detector_v2/selection.json tau_final
SCORE_THRESHOLDS = (0.5, 0.88)
BLOCK_FIELDS = (
    "detector_score", "detector_first_trigger", "t_phys", "t_det", "tcp_pos", "tcp_orn",
    "delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad", "gripper_cmd_last",
    "static_grid_l1_start", "static_grid_l1_prev", "gripper_grid_l1_start", "gripper_grid_l1_prev",
)
VECTOR3_FIELDS = ("tcp_pos", "tcp_orn", "delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad")
NULLABLE_BLOCK_FIELDS = ("delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad", "static_grid_l1_prev", "gripper_grid_l1_prev")
DIFF_FIELDS = NULLABLE_BLOCK_FIELDS
HISTORY_CONT_FIELDS = (
    "detector_score", "t_det", "tcp_pos", "tcp_orn", "delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad",
    "gripper_cmd_last", "static_grid_l1_start", "static_grid_l1_prev", "gripper_grid_l1_start", "gripper_grid_l1_prev",
)

# B.4 task families (fixed; must equal the spec table, checked by tests)
TASK_FAMILY_TABLE = {
    "rotate": ("rotate_blue_block_left", "rotate_blue_block_right", "rotate_pink_block_left",
               "rotate_pink_block_right", "rotate_red_block_left", "rotate_red_block_right"),
    "push": ("push_blue_block_left", "push_blue_block_right", "push_pink_block_left", "push_pink_block_right",
             "push_red_block_left", "push_red_block_right", "push_into_drawer"),
    "lift": ("lift_blue_block_drawer", "lift_blue_block_slider", "lift_blue_block_table", "lift_pink_block_drawer",
             "lift_pink_block_slider", "lift_pink_block_table", "lift_red_block_drawer", "lift_red_block_slider",
             "lift_red_block_table"),
    "place": ("place_in_drawer", "place_in_slider"),
    "move": ("move_slider_left", "move_slider_right"),
    "open": ("open_drawer",),
    "close": ("close_drawer",),
    "turn": ("turn_on_lightbulb", "turn_off_lightbulb", "turn_on_led", "turn_off_led"),
    "stack": ("stack_block",),
    "unstack": ("unstack_block",),
}
FAMILY_ORDER = tuple(sorted(TASK_FAMILY_TABLE))
TASK_FAMILY = {name: fam for fam, names in TASK_FAMILY_TABLE.items() for name in names}

# B.8 whitelists (raw record keys)
BASE_KEYS = ("task_name", "subtask_index", "is_last_subtask", "t_phys", "prefix_blocks")
RETURN_KEYS = ("I_return_static_grid", "I_return_gripper_grid", "I_return_valid_token_mean", "I_return_robot_obs")
PEEK_KEYS = ("I_peek_static_grid", "I_peek_gripper_grid", "I_peek_valid_token_mean")
GROUP_KEYS = {
    "nopeek": BASE_KEYS,
    "blind": BASE_KEYS + RETURN_KEYS,
    "informed": BASE_KEYS + RETURN_KEYS + PEEK_KEYS,
}
VISUAL_SHAPES = {
    "static_grid": (8, 8, 3),
    "gripper_grid": (4, 4, 3),
    "valid_token_mean": (1024,),
    "robot_obs": (15,),
}
PCA_COMPONENTS = 32

# E / F.2 models
LR_GRID = (0.001, 0.01, 0.1, 1.0)
HGB_GRID = tuple(
    {"max_depth": d, "learning_rate": lr, "l2_regularization": l2, "random_state": rs}
    for d, lr, l2, rs in itertools.product((2, 3), (0.05, 0.1), (1.0, 10.0), (0, 1, 2))
)
HGB_FIXED = {"max_iter": 100, "min_samples_leaf": 20, "early_stopping": False}
LR_FIXED = {"penalty": "l2", "solver": "lbfgs", "max_iter": 2000, "tol": 1e-4, "fit_intercept": True, "random_state": 0}
P_CLIP = 1e-15
LOSS_QUANTUM = Decimal("0.000000000001")
PAIRED_WEIGHT = 0.5
LAMBDA = 0.0

MODEL_ROLES = {
    "shared_masked": {"role": "primary_C1_blind_vs_informed", "group": "informed", "paired_masking": True},
    "independent_blind": {"role": "supplementary_cpu_control_only", "group": "blind", "paired_masking": False,
                          "replaces_primary_comparison": False},
    "no_peek": {"role": "Q1_direct_three_arms", "group": "nopeek", "paired_masking": False},
}
NOT_AUTHORIZED = ("S0", "S2", "cost_sensitive_selector", "selective_peek", "gpu", "simulator", "online_closed_loop")


class FailClosed(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------- F.1 folds

def _hash_key(salt: str, chain_id: str) -> str:
    return hashlib.sha256((salt + chain_id).encode("utf-8")).hexdigest()


def stratify(natural_ids, directed_ids) -> dict:
    n, d = set(natural_ids), set(directed_ids)
    return {"natural_only": sorted(n - d), "overlap": sorted(n & d), "directed_only": sorted(d - n)}


def _stratified_rotation(strata: dict, salt: str, k: int) -> dict:
    fold_of, stratum_of = {}, {}
    for s in STRATA:
        keyed = sorted((_hash_key(salt, cid), cid) for cid in strata.get(s, ()))
        for position, (_, cid) in enumerate(keyed):
            fold_of[cid] = position % k
            stratum_of[cid] = s
    counts = {s: [sum(1 for c in strata.get(s, ()) if fold_of[c] == f) for f in range(k)] for s in STRATA}
    totals = [sum(counts[s][f] for s in STRATA) for f in range(k)]
    return {"fold_of": fold_of, "stratum_of": stratum_of, "counts_by_stratum": counts, "totals": totals, "n_folds": k}


def build_outer_folds(natural_ids, directed_ids) -> dict:
    strata = stratify(natural_ids, directed_ids)
    sizes = {s: len(v) for s, v in strata.items()}
    if sizes != EXPECTED_STRATUM_SIZES:
        raise FailClosed(f"stratum_sizes_mismatch:{sizes}")
    if len(set(natural_ids) | set(directed_ids)) != EXPECTED_UNION:
        raise FailClosed("union_size_mismatch")
    out = _stratified_rotation(strata, OUTER_SALT, N_OUTER)
    if tuple(out["totals"]) != EXPECTED_OUTER_COUNTS:
        raise FailClosed(f"outer_fold_counts_mismatch:{out['totals']}")
    out["stratum_sizes"] = sizes
    out["salt"] = OUTER_SALT
    return out


def build_inner_folds(outer_fold_assignments: dict, outer_validation_fold: int) -> dict:
    """Inner rotation over outer training chains only; reads ids and strata, never validation data."""
    fold_of = outer_fold_assignments["fold_of"]
    stratum_of = outer_fold_assignments["stratum_of"]
    train = {c for c, f in fold_of.items() if f != outer_validation_fold}
    strata = {s: sorted(c for c in train if stratum_of[c] == s) for s in STRATA}
    out = _stratified_rotation(strata, INNER_SALT, N_INNER)
    if set(out["fold_of"]) != train or any(fold_of[c] == outer_validation_fold for c in out["fold_of"]):
        raise FailClosed("inner_folds_touch_validation_chains")
    out["outer_validation_fold"] = outer_validation_fold
    out["salt"] = INNER_SALT
    return out


def row_folds(row_chain_ids, fold_of: dict) -> list:
    """Every row (candidate, sibling arm, population reference) inherits its chain's fold."""
    missing = [c for c in row_chain_ids if c not in fold_of]
    if missing:
        raise FailClosed(f"row_chain_without_fold:{missing[0]}")
    return [fold_of[c] for c in row_chain_ids]


# ---------------------------------------------------------------- B.4 task encoding

class TaskEncoder:
    """Task-name one-hot fitted on the training fold (handle_unknown="ignore") plus fixed family one-hot."""

    def fit(self, names):
        from sklearn.preprocessing import OneHotEncoder

        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        self.ohe.fit(np.asarray(list(names), dtype=object).reshape(-1, 1))
        self.name_columns = [f"task={c}" for c in self.ohe.categories_[0]]
        self.family_columns = [f"family={f}" for f in FAMILY_ORDER]
        return self

    def transform(self, names) -> np.ndarray:
        names = list(names)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            a = self.ohe.transform(np.asarray(names, dtype=object).reshape(-1, 1))
        fam = np.zeros((len(names), len(FAMILY_ORDER)), dtype=np.float64)
        for i, n in enumerate(names):
            if n in TASK_FAMILY:
                fam[i, FAMILY_ORDER.index(TASK_FAMILY[n])] = 1.0
        return np.hstack([a, fam])


# ---------------------------------------------------------------- B.8 whitelist

def classify_forbidden(key: str) -> str:
    k = key.lower()
    rules = (
        ("oracle", "oracle_field"),
        ("i_peek_robot_obs", "peek_proprio_excluded"),
        ("ee_pos", "ee_pos_excluded"),
        ("tcp_return", "tcp_return_error_audit_only"),
        ("drift", "block_drift_audit_only"),
        ("contact", "contact_change_audit_only"),
        ("grasp", "grasp_label_audit_only"),
        ("command_bits", "command_bits_not_decoded"),
        ("first_failure", "failure_label"), ("failure", "failure_label"), ("ff_stratum", "failure_label"),
        ("cost", "cost_label"), ("compute_", "cost_label"), ("env_steps", "cost_label"), ("wall", "cost_label"),
        ("sequence", "future_task_name"), ("future", "future_task_name"), ("next_task", "future_task_name"),
        ("following_task", "future_task_name"),
        ("local_joint_ok", "branch_outcome"), ("cur_", "branch_outcome"), ("next_", "branch_outcome"),
        ("arm_status", "branch_outcome"), ("handed", "branch_outcome"), ("ran_next", "branch_outcome"),
        ("prior_task", "undefined_prior_task_summary"), ("completed", "undefined_prior_task_summary"),
        ("rgb", "history_rgb"), ("image", "history_rgb"), ("png", "history_rgb"),
        ("hidden", "flower_hidden_state"), ("latent", "flower_hidden_state"), ("flower", "flower_hidden_state"),
        ("token", "history_token"), ("grid", "history_visual_tensor"),
        ("lang", "language_string_not_encoded"),
        ("chain_id", "audit_metadata"), ("path", "audit_metadata"), ("sha", "audit_metadata"), ("hash", "audit_metadata"),
        ("index", "audit_metadata"), ("lineage", "audit_metadata"), ("in_", "audit_metadata"), ("population", "audit_metadata"),
        ("blind", "nested_record_not_allowed"), ("informed", "nested_record_not_allowed"), ("detector_rows", "nested_record_not_allowed"),
    )
    for pat, reason in rules:
        if pat in k:
            return reason
    return "not_whitelisted"


def _check_array(rec: dict, key: str):
    field = key.split("_", 2)[2]
    a = rec[key]
    if not isinstance(a, np.ndarray) or a.dtype != np.float64:
        raise FailClosed(f"visual_dtype_not_float64:{key}")
    if tuple(a.shape) != VISUAL_SHAPES[field]:
        raise FailClosed(f"visual_shape:{key}:{list(a.shape)}")
    if not np.all(np.isfinite(a)):
        raise FailClosed(f"visual_non_finite:{key}")


def validate_record(rec: dict, group: str) -> None:
    allowed = GROUP_KEYS[group]
    for k in rec:
        if k not in allowed:
            if k in PEEK_KEYS:
                raise FailClosed(f"peek_visual_not_allowed_for_group:{group}:{k}")
            if k in RETURN_KEYS:
                raise FailClosed(f"return_visual_not_allowed_for_group:{group}:{k}")
            raise FailClosed(f"{classify_forbidden(k)}:{k}")
    for k in allowed:
        if k not in rec:
            raise FailClosed(f"required_field_missing:{k}")
    t0 = rec["t_phys"]
    if not isinstance(t0, int) or not (PEEK_STEPS <= t0 <= EP_LEN):
        raise FailClosed("t_phys_out_of_range")
    if not isinstance(rec["is_last_subtask"], bool):
        raise FailClosed("is_last_subtask_not_bool")
    if not isinstance(rec["task_name"], str):
        raise FailClosed("task_name_not_str")
    blocks = rec["prefix_blocks"]
    if not isinstance(blocks, list) or not blocks:
        raise FailClosed("prefix_blocks_empty")
    prev_t = None
    for j, b in enumerate(blocks):
        if not isinstance(b, dict):
            raise FailClosed("prefix_block_not_dict")
        for k in b:
            if k not in BLOCK_FIELDS:
                raise FailClosed(f"{classify_forbidden(k)}:prefix_blocks.{k}")
        for k in BLOCK_FIELDS:
            if k not in b:
                raise FailClosed(f"required_field_missing:prefix_blocks.{k}")
            if b[k] is None and not (k in NULLABLE_BLOCK_FIELDS):
                raise FailClosed(f"illegal_missing:prefix_blocks.{k}")
        if int(b["t_phys"]) > t0:
            raise FailClosed("future_block_t_phys_gt_t0")
        if prev_t is not None and int(b["t_phys"]) <= prev_t:
            raise FailClosed("prefix_blocks_not_increasing")
        prev_t = int(b["t_phys"])
    if int(blocks[-1]["t_phys"]) != t0:
        raise FailClosed("candidate_block_missing")
    for k in allowed:
        if k.startswith("I_"):
            _check_array(rec, k)


def public_prefix_blocks(sealed: dict, si: int, t0: int) -> list:
    """Explicit projection of current-subtask public block fields with t_phys <= t0."""
    out = []
    for b in sealed["subtasks"][si]["blocks"]:
        if int(b["t_phys"]) <= int(t0):
            out.append({k: b[k] for k in BLOCK_FIELDS})
    return sorted(out, key=lambda b: int(b["t_phys"]))


def load_obs_npz(path: Path, keys) -> dict:
    """allow_pickle=False; raw dtype/shape/finite asserted before any conversion."""
    out = {}
    with np.load(path, allow_pickle=False) as d:
        for k in keys:
            if k not in d.files:
                raise FailClosed(f"npz_key_missing:{k}")
            a = d[k]
            if a.dtype != np.float64:
                raise FailClosed(f"npz_dtype:{k}:{a.dtype}")
            if tuple(a.shape) != VISUAL_SHAPES[k.split("_", 2)[2]]:
                raise FailClosed(f"npz_shape:{k}:{list(a.shape)}")
            if not np.all(np.isfinite(a)):
                raise FailClosed(f"npz_non_finite:{k}")
            out[k] = np.array(a, dtype=np.float64, copy=True)
    return out


def build_record(sealed: dict, si: int, t0: int, group: str, npz_path: Path | None = None) -> dict:
    rec = {
        "task_name": sealed["subtasks"][si]["name"],
        "subtask_index": int(si),
        "is_last_subtask": int(si) == len(sealed["sequence"]) - 1,
        "t_phys": int(t0),
        "prefix_blocks": public_prefix_blocks(sealed, si, t0),
    }
    extra = [k for k in GROUP_KEYS[group] if k.startswith("I_")]
    if extra:
        if npz_path is None:
            raise FailClosed("npz_required_for_group")
        rec.update(load_obs_npz(npz_path, extra))
    validate_record(rec, group)
    return rec


# ---------------------------------------------------------------- B.2 summaries

def _nan_vec(v, n):
    return [math.nan] * n if v is None else [float(x) for x in v]


def history_window(rec: dict) -> list:
    """Positions 0 (current), 1, 2 from the L=3 tail of the t_phys <= t0 prefix; absent -> None."""
    blocks = rec["prefix_blocks"]
    win = list(reversed(blocks[-HISTORY_L:]))
    return win + [None] * (HISTORY_L - len(win))


def prefix_summaries(rec: dict) -> dict:
    t0 = rec["t_phys"]
    blocks = [b for b in rec["prefix_blocks"] if int(b["t_phys"]) <= t0]
    scores = np.asarray([float(b["detector_score"]) for b in blocks], dtype=np.float64)
    idx = int(np.argmax(scores))  # first occurrence == earliest block on ties
    diffs = blocks[1:]  # j >= 1 only

    def agg(field, fn):
        vals = [b[field] for b in diffs if b[field] is not None]
        if not vals:
            return None
        return fn(vals)

    disp = agg("delta_tcp_pos_prev_m", lambda v: [float(np.linalg.norm(np.asarray(x, dtype=np.float64))) for x in v])
    st = agg("static_grid_l1_prev", lambda v: [float(x) for x in v])
    gr = agg("gripper_grid_l1_prev", lambda v: [float(x) for x in v])
    return {
        "score_first": float(scores[0]),
        "score_max": float(scores.max()),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std(ddof=0)),
        "score_argmax_blocks_before_current": len(blocks) - 1 - idx,
        "score_count_ge_0_5": int((scores >= SCORE_THRESHOLDS[0]).sum()),
        "score_count_ge_0_88": int((scores >= SCORE_THRESHOLDS[1]).sum()),
        "triggered_before_t0": bool(any(int(b["t_phys"]) < t0 and float(b["detector_score"]) >= TRIGGER_TAU for b in blocks)),
        "tcp_disp": None if disp is None else (float(np.mean(disp)), float(np.max(disp)), float(np.sum(disp))),
        "static_l1_prev": None if st is None else (float(np.mean(st)), float(np.max(st))),
        "gripper_l1_prev": None if gr is None else (float(np.mean(gr)), float(np.max(gr))),
    }


# ---------------------------------------------------------------- D.1 raw block assembly

def _raw_blocks(rec: dict) -> dict:
    """Unscaled per-record block vectors (NaN = legal missing) and binary columns."""
    win = history_window(rec)
    hist, binary = [], []
    for p, b in enumerate(win):
        present = b is not None
        for f in HISTORY_CONT_FIELDS:
            v = None if b is None else b[f]
            hist.extend(_nan_vec(v, 3) if f in VECTOR3_FIELDS else [math.nan if v is None else float(v)])
        if p > 0:
            hist.append(math.nan if b is None else float(b["t_phys"]))
        binary.append(1.0 if (present and b["detector_first_trigger"] is True) else 0.0)
        if p > 0:
            binary.append(1.0 if present else 0.0)
        for f in NULLABLE_BLOCK_FIELDS:
            binary.append(1.0 if (present and b[f] is not None) else 0.0)
    s = prefix_summaries(rec)
    summ = [s["score_first"], s["score_max"], s["score_mean"], s["score_std"]]
    for g, n in (("tcp_disp", 3), ("static_l1_prev", 2), ("gripper_l1_prev", 2)):
        summ.extend([math.nan] * n if s[g] is None else list(s[g]))
        binary.append(0.0 if s[g] is None else 1.0)
    counts = [float(s["score_argmax_blocks_before_current"]), float(s["score_count_ge_0_5"]), float(s["score_count_ge_0_88"])]
    binary.append(1.0 if s["triggered_before_t0"] else 0.0)
    binary.append(1.0 if rec["is_last_subtask"] else 0.0)
    t0 = rec["t_phys"]
    budget = [float(t0), float(EP_LEN - t0), float(rec["subtask_index"])]
    return {"history_continuous": hist, "prefix_summary_continuous": summ,
            "prefix_summary_counts_continuous": counts, "budget_continuous": budget, "binary": binary}


def binary_columns() -> list:
    cols = []
    for p in range(HISTORY_L):
        cols.append(f"h{p}.detector_first_trigger")
        if p > 0:
            cols.append(f"h{p}.block_is_present")
        cols.extend(f"h{p}.{f}.is_present" for f in NULLABLE_BLOCK_FIELDS)
    cols.extend(f"summary.{g}.is_present" for g in ("tcp_disp", "static_l1_prev", "gripper_l1_prev"))
    cols.extend(["summary.triggered_before_t0", "is_last_subtask"])
    return cols


CONT_BLOCKS = ("history_continuous", "prefix_summary_continuous", "prefix_summary_counts_continuous", "budget_continuous")
VISUAL_BLOCKS = {
    "blind": ("I_return_static_grid", "I_return_gripper_grid", "I_return_valid_token_mean"),
    "informed": ("I_return_static_grid", "I_return_gripper_grid", "I_return_valid_token_mean",
                 "I_peek_static_grid", "I_peek_gripper_grid", "I_peek_valid_token_mean"),
}
BLOCK_DIMS_IN_MODEL = {"static_grid": 192, "gripper_grid": 48, "valid_token_mean": PCA_COMPONENTS, "robot_obs": 15}


# ---------------------------------------------------------------- D.1/D.2 pipeline

class FeaturePipeline:
    """Training-fold-only preprocessing; order: raw -> StandardScaler -> PCA (tokens) -> /sqrt(dim) -> I_peek mask."""

    def __init__(self, group: str):
        if group not in GROUP_KEYS:
            raise FailClosed(f"unknown_group:{group}")
        self.group = group
        self.fitted = False

    def fit(self, records: list):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        for r in records:
            validate_record(r, self.group)
        self.task = TaskEncoder().fit([r["task_name"] for r in records])
        raw = [_raw_blocks(r) for r in records]
        self.scalers = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for blk in CONT_BLOCKS:
                self.scalers[blk] = StandardScaler().fit(np.asarray([x[blk] for x in raw], dtype=np.float64))
        self.visual = {}
        if self.group != "nopeek":
            self.scalers["return_robot_obs_continuous"] = StandardScaler().fit(
                np.stack([r["I_return_robot_obs"] for r in records]).astype(np.float64))
            for key in VISUAL_BLOCKS[self.group]:
                X = np.stack([r[key].reshape(-1) for r in records]).astype(np.float64)
                sc = StandardScaler().fit(X)
                pca = None
                if key.endswith("valid_token_mean"):
                    if min(X.shape) < PCA_COMPONENTS:
                        raise FailClosed(f"pca_insufficient_training_rows:{key}:{X.shape[0]}")
                    pca = PCA(n_components=PCA_COMPONENTS, svd_solver="full", random_state=0).fit(sc.transform(X))
                self.visual[key] = (sc, pca)
        self.fitted = True
        self.layout = self._layout()
        return self

    def _layout(self):
        L, start = [], 0

        def add(name, ncols, scaled, cols=None):
            nonlocal start
            L.append({"block": name, "start": start, "end": start + ncols, "dim": ncols, "scaled": scaled,
                      "columns": cols})
            start += ncols

        for blk in CONT_BLOCKS:
            add(blk, self.scalers[blk].n_features_in_, True)
        if self.group != "nopeek":
            add("return_robot_obs_continuous", 15, True)
            for key in VISUAL_BLOCKS[self.group]:
                add(key, BLOCK_DIMS_IN_MODEL[key.split("_", 2)[2]], True)
        add("binary_and_onehot", len(self.task.name_columns) + len(FAMILY_ORDER) + len(binary_columns())
            + (1 if self.group == "informed" else 0), False,
            self.task.name_columns + self.task.family_columns + binary_columns()
            + (["peek_visible"] if self.group == "informed" else []))
        return L

    @staticmethod
    def _scale(Z: np.ndarray, dim: int) -> np.ndarray:
        Z = np.where(np.isnan(Z), 0.0, Z)
        return Z / math.sqrt(dim)

    def transform(self, records: list, peek_visible: int = 1) -> np.ndarray:
        if not self.fitted:
            raise FailClosed("pipeline_not_fitted")
        if self.group != "informed" and peek_visible != 1:
            raise FailClosed("peek_visible_only_for_informed_layout")
        for r in records:
            validate_record(r, self.group)
        raw = [_raw_blocks(r) for r in records]
        parts = []
        for blk in CONT_BLOCKS:
            Z = self.scalers[blk].transform(np.asarray([x[blk] for x in raw], dtype=np.float64))
            parts.append(self._scale(Z, Z.shape[1]))
        if self.group != "nopeek":
            Z = self.scalers["return_robot_obs_continuous"].transform(np.stack([r["I_return_robot_obs"] for r in records]))
            parts.append(self._scale(Z, 15))
            for key in VISUAL_BLOCKS[self.group]:
                sc, pca = self.visual[key]
                Z = sc.transform(np.stack([r[key].reshape(-1) for r in records]).astype(np.float64))
                if pca is not None:
                    Z = pca.transform(Z)
                Z = self._scale(Z, Z.shape[1])
                if key.startswith("I_peek") and peek_visible == 0:
                    Z = np.zeros_like(Z)
                parts.append(Z)
        bin_cols = [self.task.transform([r["task_name"] for r in records]),
                    np.asarray([x["binary"] for x in raw], dtype=np.float64)]
        if self.group == "informed":
            bin_cols.append(np.full((len(records), 1), float(peek_visible)))
        parts.append(np.hstack(bin_cols))
        X = np.hstack(parts).astype(np.float64)
        if X.shape[1] != self.layout[-1]["end"]:
            raise FailClosed("layout_width_mismatch")
        return X


def paired_masked_training(pipe: FeaturePipeline, records: list, y: list):
    """D.3: one peek_visible=1 copy and one peek_visible=0 copy per row, each weight 0.5."""
    if pipe.group != "informed":
        raise FailClosed("paired_masking_requires_informed_layout")
    X1 = pipe.transform(records, peek_visible=1)
    X0 = pipe.transform(records, peek_visible=0)
    X = np.vstack([X1, X0])
    yy = list(y) + list(y)
    w = np.full(len(yy), PAIRED_WEIGHT, dtype=np.float64)
    return X, yy, w


# ---------------------------------------------------------------- E heads

def make_estimator(family: str, params: dict):
    if family == "lr":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=float(params["C"]), **LR_FIXED)
    if family == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(**HGB_FIXED, **params)
    raise FailClosed(f"unknown_model_family:{family}")


class BinaryHead:
    """One action head; fallbacks per spec E.3."""

    def __init__(self, family: str, params: dict):
        self.family, self.params = family, dict(params)
        self.info = {"family": family, "params": dict(params), "status": None, "n_missing_labels_dropped": 0,
                     "convergence_warnings": 0}

    def fit(self, X: np.ndarray, y, w=None):
        from sklearn.exceptions import ConvergenceWarning

        y = list(y)
        keep = [i for i, v in enumerate(y) if v is True or v is False]
        self.info["n_missing_labels_dropped"] = len(y) - len(keep)
        if not keep:
            raise FailClosed("no_labelled_training_rows")
        X = np.asarray(X, dtype=np.float64)[keep]
        yv = np.asarray([1.0 if y[i] else 0.0 for i in keep], dtype=np.float64)
        wv = np.ones(len(keep)) if w is None else np.asarray(w, dtype=np.float64)[keep]
        self.prior = float(np.sum(wv * yv) / np.sum(wv))
        if len(set(yv.tolist())) < 2:
            self.model = None
            self.info["status"] = "constant_single_class"
            return self
        self.model = make_estimator(self.family, self.params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.model.fit(X, yv.astype(int), sample_weight=wv)
        self.info["convergence_warnings"] = sum(1 for c in caught if issubclass(c.category, ConvergenceWarning))
        params_finite = True
        if self.family == "lr":
            params_finite = bool(np.all(np.isfinite(self.model.coef_)) and np.all(np.isfinite(self.model.intercept_)))
        if not params_finite:
            self.model = None
            self.info["status"] = "fallback_prior_nonfinite_params"
        else:
            self.info["status"] = "fitted"
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = np.asarray(X).shape[0]
        if self.model is None:
            return np.full(n, self.prior, dtype=np.float64)
        p = self.model.predict_proba(np.asarray(X, dtype=np.float64))[:, 1].astype(np.float64)
        if not np.all(np.isfinite(p)):
            self.info["status"] = "fallback_prior_nonfinite_predictions"
            return np.full(n, self.prior, dtype=np.float64)
        return p


# ---------------------------------------------------------------- F.2 loss and ranking

def log_loss_f64(y, p) -> float:
    y = np.asarray(y, dtype=np.float64)
    p_clip = np.clip(np.asarray(p).astype(np.float64), P_CLIP, 1.0 - P_CLIP)
    return float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))


def loss_key(loss: float) -> Decimal:
    return Decimal(str(float(loss))).quantize(LOSS_QUANTUM, rounding=ROUND_HALF_EVEN)


def shared_objective(loss_visible_1: float, loss_visible_0: float) -> float:
    return PAIRED_WEIGHT * float(loss_visible_1) + PAIRED_WEIGHT * float(loss_visible_0)


def rank_candidates(family: str, results: list) -> list:
    """results: [{"params": ..., "loss": float}] -> sorted with loss_key attached."""
    for r in results:
        r["loss_key"] = loss_key(r["loss"])
    if family == "lr":
        return sorted(results, key=lambda r: (r["loss_key"], r["params"]["C"]))
    if family == "hgb":
        return sorted(results, key=lambda r: (r["loss_key"], r["params"]["max_depth"], r["params"]["learning_rate"],
                                              -r["params"]["l2_regularization"], r["params"]["random_state"]))
    raise FailClosed(f"unknown_model_family:{family}")


def grid(family: str, hgb_grid=None) -> list:
    if family == "lr":
        return [{"C": c} for c in LR_GRID]
    return [dict(g) for g in (HGB_GRID if hgb_grid is None else hgb_grid)]


# ---------------------------------------------------------------- G masks and action choice

def legal_actions(t_phys: int, action_set: str) -> list:
    """Public budget only. action_set in {"direct", "peek", "six"}."""
    rem = EP_LEN - int(t_phys)
    direct = ["direct_handoff"] if rem <= 0 else list(DIRECT_ACTIONS)
    if rem < PEEK_STEPS:
        peek = []
    elif rem - PEEK_STEPS <= 0:
        peek = ["peek_handoff"]
    else:
        peek = list(PEEK_ACTIONS)
    if action_set == "direct":
        return direct
    if action_set == "peek":
        return peek
    if action_set == "six":
        return direct + peek
    raise FailClosed(f"unknown_action_set:{action_set}")


def choose_action(scores: dict, legal: list) -> str:
    """argmax over legal actions (illegal = -inf); ties: handoff > continue > repair."""
    if not legal:
        raise FailClosed("no_legal_action")
    vals = {a: (float(scores[a]) if a in legal else -math.inf) for a in scores}
    best = max(vals[a] for a in legal)
    tied = [a for a in legal if vals[a] == best]
    return min(tied, key=lambda a: ACTION_KIND_PRIORITY.index(a.split("_", 1)[1]))


def support_sets(asset_rows: list) -> dict:
    rows = [r for r in asset_rows if r.get("in_union") is True]
    main = [r for r in rows if len(legal_actions(int(r["t_phys"]), "six")) == 6]
    return {
        "sensitivity": rows,
        "main": main,
        "counts": {
            "sensitivity": len(rows),
            "main": len(main),
            "main_natural": sum(1 for r in main if r["in_natural"]),
            "main_directed_nonoverlap": sum(1 for r in main if r["in_directed_nonoverlap"]),
        },
    }


# ---------------------------------------------------------------- fold fitting (synthetic use only in this round)

def _train_matrix(pipe, records, paired):
    if paired:
        X, _, w = paired_masked_training(pipe, records, [None] * len(records))
        return X, w
    return pipe.transform(records), None


def _labels_for(labels, paired):
    return list(labels) + list(labels) if paired else list(labels)


def build_inner_cache(records, chain_ids, inner_fold_of, group, paired):
    """Per inner fold: pipeline fitted on inner-training rows only, plus transformed matrices."""
    folds = row_folds(chain_ids, inner_fold_of)
    cache = []
    for f in range(N_INNER):
        tr_idx = [i for i, ff in enumerate(folds) if ff != f]
        va_idx = [i for i, ff in enumerate(folds) if ff == f]
        tr = [records[i] for i in tr_idx]
        va = [records[i] for i in va_idx]
        pipe = FeaturePipeline(group).fit(tr)
        Xtr, wtr = _train_matrix(pipe, tr, paired)
        cache.append({"tr_idx": tr_idx, "va_idx": va_idx, "Xtr": Xtr, "wtr": wtr,
                      "Xva1": pipe.transform(va, 1), "Xva0": pipe.transform(va, 0) if paired else None})
    return {"folds": cache, "paired": paired}


def inner_cv_select(cache, labels, family, hgb_grid=None) -> list:
    """Pooled 4-fold inner candidate-equal log-loss per config; paired models use the 0.5/0.5 objective."""
    paired = cache["paired"]
    results = []
    for params in grid(family, hgb_grid):
        ys, p1, p0 = [], [], []
        for c in cache["folds"]:
            ytr = _labels_for([labels[i] for i in c["tr_idx"]], paired)
            head = BinaryHead(family, params).fit(c["Xtr"], ytr, c["wtr"])
            lab = [labels[i] for i in c["va_idx"]]
            ok = [j for j, v in enumerate(lab) if v is True or v is False]
            ys.extend(1.0 if lab[j] else 0.0 for j in ok)
            p1.extend(head.predict_proba(c["Xva1"])[ok])
            if paired:
                p0.extend(head.predict_proba(c["Xva0"])[ok])
        l1 = log_loss_f64(ys, p1)
        loss = shared_objective(l1, log_loss_f64(ys, p0)) if paired else l1
        results.append({"params": params, "loss": loss})
    return rank_candidates(family, results)


def fit_predict_outer_fold(records, labels_by_action, chain_ids, outer, k, model_name, family, hgb_grid=None):
    """Fit one outer fold for one model role. Validation rows are touched only after fitting, for prediction."""
    role = MODEL_ROLES[model_name]
    group, paired = role["group"], role["paired_masking"]
    actions = DIRECT_ACTIONS if model_name == "no_peek" else PEEK_ACTIONS
    folds = row_folds(chain_ids, outer["fold_of"])
    tr_idx = [i for i, f in enumerate(folds) if f != k]
    va_idx = [i for i, f in enumerate(folds) if f == k]
    inner = build_inner_folds(outer, k)
    tr = [records[i] for i in tr_idx]
    cache = build_inner_cache(tr, [chain_ids[i] for i in tr_idx], inner["fold_of"], group, paired)
    pipe = FeaturePipeline(group).fit(tr)
    Xtr, wtr = _train_matrix(pipe, tr, paired)
    va = [records[i] for i in va_idx]
    Xva1 = pipe.transform(va, 1)
    Xva0 = pipe.transform(va, 0) if paired else None
    out = {"validation_rows": va_idx, "selected": {}, "probs": {}, "probs_peek_masked": {}, "head_info": {}, "heads": {}}
    for a in actions:
        lab = [labels_by_action[a][i] for i in tr_idx]
        best = inner_cv_select(cache, lab, family, hgb_grid)[0]
        head = BinaryHead(family, best["params"]).fit(Xtr, _labels_for(lab, paired), wtr)
        out["selected"][a] = {"params": best["params"], "loss": best["loss"], "loss_key": str(best["loss_key"])}
        out["head_info"][a] = head.info
        out["heads"][a] = head
        out["probs"][a] = head.predict_proba(Xva1)
        if paired:
            out["probs_peek_masked"][a] = head.predict_proba(Xva0)
    out["pipeline"] = pipe
    out["heads_layout"] = pipe.layout
    return out


# ---------------------------------------------------------------- synthetic data and self-test

def synthetic_records(n_chains: int = 60, per_chain: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    names = list(TASK_FAMILY)[:12]
    records, chain_ids, labels = [], [], {a: [] for a in DIRECT_ACTIONS + PEEK_ACTIONS}
    for c in range(n_chains):
        cid = hashlib.sha256(f"syn{c}".encode()).hexdigest()
        for j in range(per_chain):
            t0 = int(rng.choice([10, 20, 50, 120, 340]))
            blocks = []
            for t in range(10, t0 + 10, 10):
                first = t == 10
                blocks.append({
                    "detector_score": float(rng.random()), "detector_first_trigger": bool(rng.random() < 0.1),
                    "t_phys": t, "t_det": t, "tcp_pos": rng.normal(size=3).tolist(), "tcp_orn": rng.normal(size=3).tolist(),
                    "delta_tcp_pos_prev_m": None if first else rng.normal(0, 0.05, 3).tolist(),
                    "delta_tcp_orn_prev_rad": None if first else rng.normal(0, 0.05, 3).tolist(),
                    "gripper_cmd_last": float(rng.choice([-1.0, 1.0])),
                    "static_grid_l1_start": float(rng.random()), "static_grid_l1_prev": None if first else float(rng.random()),
                    "gripper_grid_l1_start": float(rng.random()), "gripper_grid_l1_prev": None if first else float(rng.random()),
                })
            rec = {
                "task_name": str(rng.choice(names)), "subtask_index": int(rng.integers(0, 5)),
                "is_last_subtask": bool(rng.random() < 0.2), "t_phys": t0, "prefix_blocks": blocks,
                "I_return_static_grid": rng.random((8, 8, 3)), "I_return_gripper_grid": rng.random((4, 4, 3)),
                "I_return_valid_token_mean": rng.normal(size=1024), "I_return_robot_obs": rng.normal(size=15),
                "I_peek_static_grid": rng.random((8, 8, 3)), "I_peek_gripper_grid": rng.random((4, 4, 3)),
                "I_peek_valid_token_mean": rng.normal(size=1024),
            }
            signal = rec["I_peek_valid_token_mean"][0] + blocks[-1]["detector_score"]
            for a in labels:
                labels[a].append(bool(signal + rng.normal(0, 0.5) > 0.5) if rng.random() > 0.05 else None)
            records.append(rec)
            chain_ids.append(cid)
    return records, chain_ids, labels


def restrict(rec: dict, group: str) -> dict:
    return {k: rec[k] for k in GROUP_KEYS[group]}


def zero_leak_check(fold_out: dict, records: list) -> dict:
    """D.4 on a fitted shared model: at peek_visible=0, original / all-zero / fixed-Gaussian I_peek must give
    bitwise-identical features, probabilities and actions."""
    pipe, heads = fold_out["pipeline"], fold_out["heads"]
    rng = np.random.default_rng(12345)
    variants = {"original": records,
                "zeros": [{**r, **{k: np.zeros_like(r[k]) for k in PEEK_KEYS}} for r in records],
                "gaussian": [{**r, **{k: rng.normal(size=r[k].shape) for k in PEEK_KEYS}} for r in records]}
    X = {n: pipe.transform(v, 0) for n, v in variants.items()}
    P = {n: {a: heads[a].predict_proba(X[n]) for a in heads} for n in X}
    A = {n: [choose_action({a: P[n][a][i] for a in heads}, legal_actions(records[i]["t_phys"], "peek"))
             for i in range(len(records))] for n in X}
    same_X = all(X["original"].tobytes() == X[n].tobytes() for n in X)
    same_P = all(P["original"][a].tobytes() == P[n][a].tobytes() for n in P for a in heads)
    same_A = all(A["original"] == A[n] for n in A)
    return {"features_bitwise_equal": same_X, "probs_bitwise_equal": same_P, "actions_equal": same_A,
            "variants": list(variants), "n_rows": len(records),
            "passed": bool(same_X and same_P and same_A)}


def self_test(hgb_grid=None) -> dict:
    """Synthetic-only end-to-end check of every building block; no real data is read."""
    from sklearn.linear_model import LogisticRegression  # noqa: F401  (import check)

    rep = {"synthetic_only": True}
    fake_nat = [f"n{i:03d}" for i in range(100)]
    fake_dir = fake_nat[74:] + [f"d{i:03d}" for i in range(187)]
    outer_fake = build_outer_folds(fake_nat, fake_dir)
    rep["fake_outer_counts"] = outer_fake["totals"]

    records, chain_ids, labels = synthetic_records()
    uniq = sorted(set(chain_ids))
    strata = {"natural_only": uniq[:20], "overlap": uniq[20:30], "directed_only": uniq[30:]}
    outer = _stratified_rotation(strata, OUTER_SALT, N_OUTER)
    k = 0
    res = {}
    for model_name in ("no_peek", "independent_blind", "shared_masked"):
        g = MODEL_ROLES[model_name]["group"]
        recs = [restrict(r, g) for r in records]
        res[model_name] = fit_predict_outer_fold(recs, labels, chain_ids, outer, k, model_name, "lr")
    hgb = fit_predict_outer_fold([restrict(r, "informed") for r in records], {a: labels[a] for a in PEEK_ACTIONS},
                                 chain_ids, outer, k, "shared_masked", "hgb", hgb_grid)
    va = res["shared_masked"]["validation_rows"]
    leak = zero_leak_check(res["shared_masked"], [restrict(records[i], "informed") for i in va])
    leak_hgb = zero_leak_check(hgb, [restrict(records[i], "informed") for i in hgb["validation_rows"]])
    rep.update({
        "models_fitted_on_synthetic": list(res) + ["shared_masked_hgb"],
        "selected_lr": {m: {a: v["selected"][a] for a in v["selected"]} for m, v in res.items()},
        "selected_hgb": hgb["selected"],
        "head_status": {m: {a: v["head_info"][a]["status"] for a in v["head_info"]} for m, v in res.items()},
        "zero_leak": {"lr_shared": leak, "hgb_shared": leak_hgb},
        "layout_dims": {m: {b["block"]: b["dim"] for b in v["heads_layout"]} for m, v in res.items()},
    })
    rep["passed"] = (
        rep["fake_outer_counts"] == list(EXPECTED_OUTER_COUNTS)
        and leak["passed"] and leak_hgb["passed"]
        and rep["layout_dims"]["shared_masked"]["I_peek_static_grid"] == 192
        and rep["layout_dims"]["shared_masked"]["I_peek_gripper_grid"] == 48
        and rep["layout_dims"]["shared_masked"]["I_peek_valid_token_mean"] == 32
        and "I_peek_static_grid" not in rep["layout_dims"]["independent_blind"]
        and "I_return_static_grid" not in rep["layout_dims"]["no_peek"]
    )
    return rep


# ---------------------------------------------------------------- CPU precheck

def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forbidden_runtime_modules() -> list:
    bad = ("torch", "pybullet", "calvin_env", "calvin_agent", "flower", "pycuda", "cupy")
    return sorted(m for m in sys.modules if m.split(".")[0] in bad)


def run_unit_tests() -> dict:
    import unittest

    sys.path.insert(0, str(ROOT / "tests"))
    suite = unittest.defaultTestLoader.loadTestsFromName("test_gate2_offline_selector")
    with open(os.devnull, "w") as sink:
        res = unittest.TextTestRunner(stream=sink, verbosity=0).run(suite)
    return {"ran": res.testsRun, "failures": len(res.failures), "errors": len(res.errors),
            "skipped": len(res.skipped), "ok": res.wasSuccessful(),
            "failed_tests": [str(t) for t, _ in res.failures + res.errors]}


def cpu_precheck() -> dict:
    reasons, checks = [], {}

    def check(name, ok, **detail):
        checks[name] = {"passed": bool(ok), **detail}
        if not ok:
            reasons.append(name)

    spec_sha = _sha256(ROOT / SPEC_PATH)
    check("spec_sha256_matches_signed_spec", spec_sha == SPEC_SHA256, sha256=spec_sha)
    code_files = ["scripts/gate2_offline_selector.py", "tests/test_gate2_offline_selector.py"]
    dirty = _git("status", "--porcelain", "--", *code_files)
    cfg = json.loads((ROOT / CONFIG_PATH).read_text())["sets"]
    try:
        outer = build_outer_folds(cfg["natural_ids"], cfg["directed_ids"])
        check("outer_folds", True, totals=outer["totals"], counts_by_stratum=outer["counts_by_stratum"],
              stratum_sizes=outer["stratum_sizes"], n_folds=outer["n_folds"])
        union_ok = set(cfg["union_ids"]) == set(outer["fold_of"])
        check("union_ids_equal_fold_chains", union_ok, n=len(cfg["union_ids"]))
        inner_rep = {}
        for k in range(N_OUTER):
            inner = build_inner_folds(outer, k)
            inner_rep[k] = {"totals": inner["totals"], "counts_by_stratum": inner["counts_by_stratum"],
                            "n_train_chains": len(inner["fold_of"])}
        check("inner_folds_exclude_validation", True, per_outer_fold=inner_rep)
    except FailClosed as e:
        check("outer_inner_folds", False, reason=e.reason)
        outer = None
    idx_path = ROOT / ASSET_INDEX_PATH
    idx_sha = _sha256(idx_path)
    check("asset_index_sha256_matches_m1_archive", idx_sha == ASSET_INDEX_SHA256, sha256=idx_sha)
    fields = ("key", "chain_id", "t_phys", "in_union", "in_natural", "in_directed_nonoverlap")
    rows = []
    for line in idx_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({f: r[f] for f in fields})
    sup = support_sets(rows)
    check("support_counts", sup["counts"] == EXPECTED_SUPPORT, counts=sup["counts"], expected=EXPECTED_SUPPORT)
    t_edge = sorted((r["t_phys"], r["key"], legal_actions(r["t_phys"], "six")) for r in sup["sensitivity"]
                    if r["t_phys"] > EP_LEN - 2 * PEEK_STEPS)
    t_edge = [(k, t, legal) for t, k, legal in t_edge]
    check("budget_edge_masks", [x[1] for x in t_edge] == [350, 360, 360]
          and all(x[2] == ["direct_handoff"] for x in t_edge if x[1] == 360)
          and all(x[2] == list(DIRECT_ACTIONS) + ["peek_handoff"] for x in t_edge if x[1] == 350), edges=t_edge)
    if outer is not None:
        per_fold = {}
        for name in ("main", "sensitivity"):
            fr = row_folds([r["chain_id"] for r in sup[name]], outer["fold_of"])
            per_fold[name] = {f: {"rows": sum(1 for x in fr if x == f),
                                  "natural_rows": sum(1 for x, r in zip(fr, sup[name]) if x == f and r["in_natural"]),
                                  "directed_nonoverlap_rows": sum(1 for x, r in zip(fr, sup[name]) if x == f and r["in_directed_nonoverlap"])}
                              for f in range(N_OUTER)}
        check("rows_per_outer_fold_recorded", True, per_fold=per_fold)
    st = self_test()
    check("synthetic_self_test", st["passed"], summary={k: st[k] for k in ("fake_outer_counts", "zero_leak", "layout_dims")})
    tests = run_unit_tests()
    check("unit_tests", tests["ok"], result=tests)
    mods = forbidden_runtime_modules()
    check("no_forbidden_runtime_modules", not mods, modules=mods)
    rep = {
        "protocol": PROTOCOL,
        "stage": "gate2_selector_cpu_prep",
        "stop_point": "gate2_selector_spec_awaiting_freeze_signoff",
        "git_revision": _git("rev-parse", "HEAD"),
        "spec": {"path": SPEC_PATH, "sha256": spec_sha, "expected_sha256": SPEC_SHA256},
        "code_dirty": bool(dirty),
        "code_dirty_detail": dirty.splitlines(),
        "code_files_sha256": {f: _sha256(ROOT / f) for f in code_files},
        "environment": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
                        "python": sys.version.split()[0], "numpy": np.__version__,
                        "sklearn": __import__("sklearn").__version__},
        "inputs_read": {"config": CONFIG_PATH, "asset_index_fields_only": list(fields),
                        "labels_read": False, "features_read": False, "observation_files_read": False},
        "real_data_fit": False,
        "real_data_pca": False,
        "real_data_oof": False,
        "gpu_touched": False,
        "cuda_initialized": False,
        "gate2_started": False,
        "model_roles": MODEL_ROLES,
        "not_authorized": list(NOT_AUTHORIZED),
        "fail_closed_rules": [
            "stratum_sizes_mismatch", "union_size_mismatch", "outer_fold_counts_mismatch",
            "inner_folds_touch_validation_chains", "row_chain_without_fold", "whitelist (forbidden field classes)",
            "peek_visual_not_allowed_for_group", "return_visual_not_allowed_for_group", "required_field_missing",
            "illegal_missing", "future_block_t_phys_gt_t0", "candidate_block_missing", "visual dtype/shape/non-finite",
            "npz key/dtype/shape/non-finite (allow_pickle=False)", "pca_insufficient_training_rows",
            "no_labelled_training_rows", "no_legal_action", "zero-leak mismatch", "support count mismatch",
            "spec sha mismatch",
        ],
        "checks": checks,
        "fail_closed_reasons": reasons,
        "passed": not reasons,
    }
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--cpu-precheck", action="store_true")
    args = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        print("refusing: CUDA_VISIBLE_DEVICES must be empty", file=sys.stderr)
        return 2
    if args.self_test:
        rep = self_test()
        rep["forbidden_runtime_modules"] = forbidden_runtime_modules()
        print(json.dumps({k: rep[k] for k in ("passed", "fake_outer_counts", "zero_leak", "layout_dims", "forbidden_runtime_modules")}, indent=1, default=str))
        return 0 if rep["passed"] and not rep["forbidden_runtime_modules"] else 1
    rep = cpu_precheck()
    out = ROOT / PRECHECK_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({"passed": rep["passed"], "fail_closed_reasons": rep["fail_closed_reasons"], "out": str(out),
                      "code_dirty": rep["code_dirty"], "unit_tests": {k: rep["checks"]["unit_tests"]["result"][k] for k in ("ran", "ok")}}, indent=1))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
