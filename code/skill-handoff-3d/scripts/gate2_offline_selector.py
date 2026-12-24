#!/usr/bin/env python3
"""Gate 2 offline information-restricted selector: pure-CPU building blocks (P1 hardened).

Implements docs/gate2_offline_selector_spec_draft_v1.md (sha256 SPEC_SHA256, commit 88f3c92)
with P1 engineering hardening: strict history/record validation, explicit legal-missing masks,
strict label normalization, Blind mask protection, model fallbacks with separate fit/prediction
status, auditable nested selection, synthetic file-interface checks and a bound source digest.

There is deliberately no entry point that fits models on real Gate 1B data. `--self-test` uses
synthetic records only. `--cpu-precheck` writes the P1 report
outputs/gate2_selector_cpu_prep/p1_cpu_precheck.json and never overwrites the archived
cpu_precheck.json. It reads config ids and M1 index structure fields only.
Never imports torch, PyBullet, CALVIN or FLOWER.
"""
from __future__ import annotations

import os

# P1-H: force single-threaded numeric libraries BEFORE numpy/scipy/sklearn import.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import hashlib
import itertools
import json
import math
import subprocess
import sys
import tempfile
import traceback
import warnings
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = "docs/gate2_offline_selector_spec_draft_v1.md"
SPEC_SHA256 = "dbb43427782734358afa272ce11d66c38e99fbcfcda54c1eba6af6adbeee0af1"
CONFIG_PATH = "configs/gate1_train_287.json"
CONFIG_SHA256 = "267a9925d121b393c014e7a6893c61aeb53d8fcf59d63fda5d84bd3801c8e294"
ASSET_INDEX_PATH = "outputs/gate1b_m1_analysis/asset_index.jsonl"
ASSET_INDEX_SHA256 = "91a4e1e8f03447b4c40afbd3dbfe8cb3ae9114da46c17a550822d87ec450df59"
OLD_PRECHECK_PATH = "outputs/gate2_selector_cpu_prep/cpu_precheck.json"
OLD_PRECHECK_SHA256 = "3d68981b176307dd395fc68e9320a892ef6da0bd76df4a838ada4b9336115575"
PRECHECK_OUT = "outputs/gate2_selector_cpu_prep/p1_cpu_precheck.json"
PRECHECK_OUT_SHA256 = "b5aad5f9dcdb024c8fc017319715c7135f7f695de93c871a123564d9664f3b1c"
LEGACY_P2_PRECHECK_PATH = "outputs/gate2_selector_cpu_prep/p2_real_interface_precheck.json"
LEGACY_P2_PRECHECK_SHA256 = "4cc9eb164da45583ba045758202f0969150f8451933a7e6beeeacadbaef89b11"
P2_PRECHECK_V2_PATH = "outputs/gate2_selector_cpu_prep/p2_real_interface_precheck_v2.json"
P2_PRECHECK_V2_SHA256 = "d437b82feab2752a79148090df9ac837f9cd58ffdc45b7de09b782744cbd4117"
REVIEW_MANIFEST_PATH = "outputs/gate1b_m1_review/review_manifest.json"
REVIEW_MANIFEST_SHA256 = "37e4315935491685feee502b14f17db02fea7d12db6aaed92ebcdf1c081636bc"
PROTECTED_PRECHECK_SHA256 = {
    OLD_PRECHECK_PATH: OLD_PRECHECK_SHA256,
    PRECHECK_OUT: PRECHECK_OUT_SHA256,
    LEGACY_P2_PRECHECK_PATH: LEGACY_P2_PRECHECK_SHA256,
    P2_PRECHECK_V2_PATH: P2_PRECHECK_V2_SHA256,
}
PROTOCOL = "gate2-offline-selector-cpu-prep-p1"
STOP_POINT = "gate2_selector_cpu_prep_complete_awaiting_review"
P3A_PRECHECK_OUT = "outputs/gate2_selector_cpu_prep/p3a_synthetic_precheck.json"
P3A_PROTOCOL = "gate2-offline-selector-p3a-synthetic"
P3A_STOP_POINT = "gate2_p3a_synthetic_ready_awaiting_review"
CODE_FILES = ("scripts/gate2_offline_selector.py",)
TEST_FILES = ("tests/test_gate2_offline_selector.py",)
HELPER_MODULES = ()  # no Gate 2 helper module in this round
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
HGB_FINITE_CHECK = {
    "sklearn_version_required": "1.5.2",
    "method": "public check_is_fitted + n_iter_ + decision_function/predict_proba finite on training rows; "
              "sklearn 1.5.2 tree node values via _predictors[].nodes['value'/'num_threshold'] and _baseline_prediction",
    "private_fields": ["_predictors", "_baseline_prediction"],
    "compatibility": "validated on scikit-learn 1.5.2 only; other versions fail closed",
}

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
BLOCK_STRIDE = 10
DIRECT_ACTIONS = ("direct_continue", "direct_handoff", "direct_repair")
PEEK_ACTIONS = ("peek_continue", "peek_handoff", "peek_repair")
KNOWN_ACTIONS = DIRECT_ACTIONS + PEEK_ACTIONS
ACTION_KIND_PRIORITY = ("handoff", "continue", "repair")
EXPECTED_SUPPORT = {"main": 871, "sensitivity": 874, "main_natural": 282, "main_directed_nonoverlap": 589}

# B.2 history
HISTORY_L = 3
TRIGGER_TAU = 0.88
SCORE_THRESHOLDS = (0.5, 0.88)
BLOCK_FIELDS = (
    "detector_score", "detector_first_trigger", "t_phys", "t_det", "tcp_pos", "tcp_orn",
    "delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad", "gripper_cmd_last",
    "static_grid_l1_start", "static_grid_l1_prev", "gripper_grid_l1_start", "gripper_grid_l1_prev",
)
VECTOR3_FIELDS = ("tcp_pos", "tcp_orn", "delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad")
NULLABLE_BLOCK_FIELDS = ("delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad", "static_grid_l1_prev", "gripper_grid_l1_prev")
DIFF_FIELDS = NULLABLE_BLOCK_FIELDS
GRID_L1_FIELDS = ("static_grid_l1_start", "static_grid_l1_prev", "gripper_grid_l1_start", "gripper_grid_l1_prev")
HISTORY_CONT_FIELDS = (
    "detector_score", "t_det", "tcp_pos", "tcp_orn", "delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad",
    "gripper_cmd_last", "static_grid_l1_start", "static_grid_l1_prev", "gripper_grid_l1_start", "gripper_grid_l1_prev",
)
RAW_DIMS = {
    "history_continuous": 59,
    "prefix_summary_continuous": 11,
    "prefix_summary_counts_continuous": 3,
    "budget_continuous": 3,
    "binary": 22,
}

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

LR_GRID = (0.001, 0.01, 0.1, 1.0)
HGB_GRID = tuple(
    {"max_depth": d, "learning_rate": lr, "l2_regularization": l2, "random_state": rs}
    for d, lr, l2, rs in itertools.product((2, 3), (0.05, 0.1), (1.0, 10.0), (0, 1, 2))
)
# Reduced grid used only by synthetic five-fold smoke coverage; never replaces HGB_GRID.
SYNTHETIC_HGB_SMOKE_GRID = (
    {"max_depth": 2, "learning_rate": 0.1, "l2_regularization": 1.0, "random_state": 0},
    {"max_depth": 3, "learning_rate": 0.05, "l2_regularization": 10.0, "random_state": 1},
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
NOT_AUTHORIZED = ("S0", "S2", "cost_sensitive_selector", "selective_peek", "gpu", "simulator", "online_closed_loop", "p2")
CSV_LABEL_COLUMNS = ("key", "arm", "local_joint_ok")


class FailClosed(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _fail(reason: str, exc: BaseException | None = None):
    err = FailClosed(reason)
    if exc is not None:
        raise err from exc
    raise err


# ---------------------------------------------------------------- strict scalars

def require_int(value, name: str) -> int:
    if type(value) is not int:
        _fail(f"not_strict_int:{name}:{type(value).__name__}")
    return value


def require_bool(value, name: str) -> bool:
    if type(value) is not bool:
        _fail(f"not_strict_bool:{name}:{type(value).__name__}")
    return value


def require_finite_real(value, name: str, lo=None, hi=None, nonneg=False) -> float:
    if type(value) is bool or type(value) not in (int, float):
        # numpy floating scalars are rejected: records must carry Python numbers after projection.
        if isinstance(value, (np.floating, np.integer)) and type(value) is not np.bool_:
            value = value.item()
            if type(value) is bool or type(value) not in (int, float):
                _fail(f"not_finite_real:{name}")
        else:
            _fail(f"not_finite_real:{name}:{type(value).__name__}")
    v = float(value)
    if not math.isfinite(v):
        _fail(f"non_finite:{name}")
    if lo is not None and v < lo:
        _fail(f"below_range:{name}")
    if hi is not None and v > hi:
        _fail(f"above_range:{name}")
    if nonneg and v < 0.0:
        _fail(f"negative:{name}")
    return v


def require_vec3(value, name: str) -> list:
    if type(value) is bool or not isinstance(value, (list, tuple)) or len(value) != 3:
        _fail(f"not_vec3:{name}")
    return [require_finite_real(x, f"{name}[{i}]") for i, x in enumerate(value)]


def require_candidate_time(t_phys) -> int:
    t0 = require_int(t_phys, "t_phys")
    if not (BLOCK_STRIDE <= t0 <= EP_LEN) or t0 % BLOCK_STRIDE != 0:
        _fail(f"t_phys_not_on_block_grid:{t0}")
    return t0


def expected_prefix_times(t0: int) -> list:
    return list(range(BLOCK_STRIDE, t0 + 1, BLOCK_STRIDE))


def require_peek_visible(peek_visible, group: str) -> int:
    if group == "informed":
        if type(peek_visible) is not int or peek_visible not in (0, 1):
            _fail("invalid_peek_visible")
        return peek_visible
    # No-Peek and Independent Blind have no shared mask state.
    if peek_visible is None:
        return 1
    if type(peek_visible) is not int or peek_visible != 1:
        _fail("invalid_peek_visible")
    return 1


def normalize_binary_label(value):
    """Return True, False or None. Reject every other encoding, including 0/1 and loose strings."""
    if value is True:
        return True
    if value is False:
        return False
    if type(value) is np.bool_:
        return bool(value)
    if value is None:
        return None
    if type(value) is str:
        if value == "True":
            return True
        if value == "False":
            return False
        if value == "":
            return None
        _fail(f"illegal_label:{value!r}")
    _fail(f"illegal_label:{type(value).__name__}:{value!r}"[:120])


def normalize_label_sequence(values) -> list:
    return [normalize_binary_label(v) for v in values]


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
        _fail(f"stratum_sizes_mismatch:{sizes}")
    if len(set(natural_ids) | set(directed_ids)) != EXPECTED_UNION:
        _fail("union_size_mismatch")
    out = _stratified_rotation(strata, OUTER_SALT, N_OUTER)
    if tuple(out["totals"]) != EXPECTED_OUTER_COUNTS:
        _fail(f"outer_fold_counts_mismatch:{out['totals']}")
    out["stratum_sizes"] = sizes
    out["salt"] = OUTER_SALT
    return out


def build_inner_folds(outer_fold_assignments: dict, outer_validation_fold: int) -> dict:
    fold_of = outer_fold_assignments["fold_of"]
    stratum_of = outer_fold_assignments["stratum_of"]
    train = {c for c, f in fold_of.items() if f != outer_validation_fold}
    strata = {s: sorted(c for c in train if stratum_of[c] == s) for s in STRATA}
    out = _stratified_rotation(strata, INNER_SALT, N_INNER)
    if set(out["fold_of"]) != train or any(fold_of[c] == outer_validation_fold for c in out["fold_of"]):
        _fail("inner_folds_touch_validation_chains")
    out["outer_validation_fold"] = outer_validation_fold
    out["salt"] = INNER_SALT
    return out


def row_folds(row_chain_ids, fold_of: dict) -> list:
    missing = [c for c in row_chain_ids if c not in fold_of]
    if missing:
        _fail(f"row_chain_without_fold:{missing[0]}")
    return [fold_of[c] for c in row_chain_ids]


# ---------------------------------------------------------------- B.4 task encoding

class TaskEncoder:
    def fit(self, names):
        from sklearn.preprocessing import OneHotEncoder

        names = list(names)
        if not names:
            _fail("empty_task_encoder_fit")
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        self.ohe.fit(np.asarray(names, dtype=object).reshape(-1, 1))
        self.name_columns = [f"task={c}" for c in self.ohe.categories_[0]]
        self.family_columns = [f"family={f}" for f in FAMILY_ORDER]
        self.categories_ = list(self.ohe.categories_[0])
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
        ("success", "branch_outcome"),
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
        _fail(f"visual_dtype_not_float64:{key}")
    if tuple(a.shape) != VISUAL_SHAPES[field]:
        _fail(f"visual_shape:{key}:{list(a.shape)}")
    if not np.all(np.isfinite(a)):
        _fail(f"visual_non_finite:{key}")


def _validate_block(b: dict, j: int, expect_t: int) -> None:
    if not isinstance(b, dict):
        _fail("prefix_block_not_dict")
    for k in b:
        if k not in BLOCK_FIELDS:
            _fail(f"{classify_forbidden(k)}:prefix_blocks.{k}")
    for k in BLOCK_FIELDS:
        if k not in b:
            _fail(f"required_field_missing:prefix_blocks.{k}")
    t_phys = require_int(b["t_phys"], "prefix_blocks.t_phys")
    t_det = require_int(b["t_det"], "prefix_blocks.t_det")
    if t_phys != expect_t:
        if t_phys > expect_t and expect_t != t_phys:
            # distinguish future / gap / disorder after the sequence check in validate_record
            pass
        _fail(f"prefix_time_mismatch:j={j}:expected={expect_t}:got={t_phys}")
    if t_det != t_phys:
        _fail("t_det_ne_t_phys")
    for f in BLOCK_FIELDS:
        if b[f] is None and not (j == 0 and f in NULLABLE_BLOCK_FIELDS):
            _fail(f"illegal_missing:prefix_blocks.{f}")
    require_finite_real(b["detector_score"], "detector_score", lo=0.0, hi=1.0)
    require_bool(b["detector_first_trigger"], "detector_first_trigger")
    require_vec3(b["tcp_pos"], "tcp_pos")
    require_vec3(b["tcp_orn"], "tcp_orn")
    require_finite_real(b["gripper_cmd_last"], "gripper_cmd_last")
    for f in ("static_grid_l1_start", "gripper_grid_l1_start"):
        require_finite_real(b[f], f, nonneg=True)
    if j == 0:
        for f in NULLABLE_BLOCK_FIELDS:
            if b[f] is not None:
                _fail(f"first_block_diff_not_null:{f}")
    else:
        for f in NULLABLE_BLOCK_FIELDS:
            if f in VECTOR3_FIELDS:
                require_vec3(b[f], f)
            else:
                require_finite_real(b[f], f, nonneg=True)


def validate_record(rec: dict, group: str) -> None:
    if group not in GROUP_KEYS:
        _fail(f"unknown_group:{group}")
    if not isinstance(rec, dict):
        _fail("record_not_dict")
    allowed = GROUP_KEYS[group]
    for k in rec:
        if k not in allowed:
            if k in PEEK_KEYS:
                _fail(f"peek_visual_not_allowed_for_group:{group}:{k}")
            if k in RETURN_KEYS:
                _fail(f"return_visual_not_allowed_for_group:{group}:{k}")
            _fail(f"{classify_forbidden(k)}:{k}")
    for k in allowed:
        if k not in rec:
            _fail(f"required_field_missing:{k}")
    t0 = require_candidate_time(rec["t_phys"])
    require_bool(rec["is_last_subtask"], "is_last_subtask")
    if type(rec["task_name"]) is not str or rec["task_name"] == "":
        _fail("task_name_not_str")
    si = require_int(rec["subtask_index"], "subtask_index")
    if si < 0 or si > 4:
        _fail(f"subtask_index_out_of_range:{si}")
    blocks = rec["prefix_blocks"]
    if not isinstance(blocks, list) or not blocks:
        _fail("prefix_blocks_empty")
    expect = expected_prefix_times(t0)
    times = []
    for b in blocks:
        if not isinstance(b, dict) or "t_phys" not in b:
            _fail("prefix_block_not_dict")
        times.append(require_int(b["t_phys"], "prefix_blocks.t_phys"))
    if any(t > t0 for t in times):
        _fail("future_block_t_phys_gt_t0")
    if len(times) != len(set(times)):
        _fail("duplicate_prefix_time")
    if times != sorted(times):
        _fail("prefix_blocks_not_increasing")
    if times[0] != BLOCK_STRIDE:
        _fail("missing_first_prefix_block")
    if times[-1] != t0:
        _fail("candidate_block_missing")
    if times != expect:
        _fail("incomplete_prefix_times")
    for j, b in enumerate(blocks):
        _validate_block(b, j, expect[j])
    for k in allowed:
        if k.startswith("I_"):
            _check_array(rec, k)


def _sealed_subtask(sealed: dict, si) -> dict:
    if not isinstance(sealed, dict):
        _fail("sealed_not_dict")
    if "sequence" not in sealed or "subtasks" not in sealed:
        _fail("sealed_missing_sequence_or_subtasks")
    sequence = sealed["sequence"]
    if not isinstance(sequence, list) or not sequence or any(type(n) is not str or n == "" for n in sequence):
        _fail("sealed_sequence_invalid")
    si = require_int(si, "subtask_index")
    if si < 0 or si >= len(sequence) or si > 4:
        _fail(f"subtask_index_out_of_range:{si}")
    subtasks = sealed["subtasks"]
    if not isinstance(subtasks, list):
        _fail("sealed_subtasks_not_list")
    if si >= len(subtasks):
        _fail("subtask_record_missing")
    sub = subtasks[si]
    if not isinstance(sub, dict):
        _fail("subtask_record_not_dict")
    if "index" in sub and require_int(sub["index"], "subtask.index") != si:
        _fail("subtask_index_mismatch")
    if type(sub.get("name")) is not str or sub.get("name") != sequence[si]:
        _fail("task_name_mismatch_sequence")
    if "blocks" not in sub or not isinstance(sub["blocks"], list):
        _fail("subtask_blocks_missing")
    return sub


def public_prefix_blocks(sealed: dict, si: int, t0: int) -> list:
    """Project the current-subtask prefix in original order. Stop at t0; do not read later block features."""
    t0 = require_candidate_time(t0)
    sub = _sealed_subtask(sealed, si)
    expect = expected_prefix_times(t0)
    out = []
    blocks = sub["blocks"]
    for j, b in enumerate(blocks):
        if not isinstance(b, dict) or "t_phys" not in b:
            _fail("sealed_block_missing_t_phys")
        t = require_int(b["t_phys"], "sealed.t_phys")
        if t > t0:
            break  # future blocks: do not read feature contents
        if out and t == out[-1]["t_phys"]:
            _fail("duplicate_prefix_time")
        if out and t < out[-1]["t_phys"]:
            _fail("prefix_blocks_not_increasing")
        if j >= len(expect) or t != expect[j]:
            _fail("incomplete_prefix_times")
        projected = {}
        for k in BLOCK_FIELDS:
            if k not in b:
                _fail(f"required_field_missing:sealed.blocks.{k}")
            projected[k] = b[k]
        _validate_block(projected, j, expect[j])
        out.append(projected)
    if len(out) != len(expect):
        if not out:
            _fail("missing_first_prefix_block")
        if out[-1]["t_phys"] != t0:
            _fail("candidate_block_missing")
        _fail("incomplete_prefix_times")
    return out


def load_obs_npz(path: Path, keys) -> dict:
    """allow_pickle=False; raw dtype/shape/finite asserted before any conversion. Only requested keys are indexed."""
    path = Path(path)
    if not path.is_file():
        _fail(f"npz_missing:{path.name}")
    out = {}
    try:
        loaded = np.load(path, allow_pickle=False)
    except Exception as exc:
        _fail(f"npz_unreadable:{type(exc).__name__}", exc)
    try:
        with loaded as d:
            for k in keys:
                if k not in d.files:
                    _fail(f"npz_key_missing:{k}")
                a = d[k]
                if not isinstance(a, np.ndarray) or a.dtype == object or a.dtype.hasobject:
                    _fail(f"npz_object_or_pickle:{k}")
                if a.dtype != np.float64:
                    _fail(f"npz_dtype:{k}:{a.dtype}")
                field = k.split("_", 2)[2]
                if field not in VISUAL_SHAPES or tuple(a.shape) != VISUAL_SHAPES[field]:
                    _fail(f"npz_shape:{k}:{list(getattr(a, 'shape', ())) }")
                if not np.all(np.isfinite(a)):
                    _fail(f"npz_non_finite:{k}")
                out[k] = np.array(a, dtype=np.float64, copy=True)
    except FailClosed:
        raise
    except Exception as exc:
        _fail(f"npz_read_error:{type(exc).__name__}", exc)
    return out


def build_record(sealed: dict, si: int, t0: int, group: str, npz_path=None) -> dict:
    if group not in GROUP_KEYS:
        _fail(f"unknown_group:{group}")
    if group == "nopeek" and npz_path is not None:
        _fail("nopeek_npz_path_rejected")
    sub = _sealed_subtask(sealed, require_int(si, "subtask_index"))
    sequence = sealed["sequence"]
    rec = {
        "task_name": sub["name"],
        "subtask_index": si,
        "is_last_subtask": si == len(sequence) - 1,
        "t_phys": require_candidate_time(t0),
        "prefix_blocks": public_prefix_blocks(sealed, si, t0),
    }
    extra = [k for k in GROUP_KEYS[group] if k.startswith("I_")]
    if extra:
        if npz_path is None:
            _fail("npz_required_for_group")
        rec.update(load_obs_npz(Path(npz_path), extra))
    validate_record(rec, group)
    return rec


# ---------------------------------------------------------------- CSV labels (synthetic / later interface; not used on real files here)

def load_label_csv(path, candidate_keys, actions) -> dict:
    """Align local_joint_ok to candidate keys and actions. One-to-one; duplicates and gaps fail closed."""
    path = Path(path)
    if not path.is_file():
        _fail("csv_missing")
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                _fail("csv_missing_header")
            for col in CSV_LABEL_COLUMNS:
                if col not in reader.fieldnames:
                    _fail(f"csv_missing_field:{col}")
            rows = list(reader)
    except FailClosed:
        raise
    except Exception as exc:
        _fail(f"csv_unreadable:{type(exc).__name__}", exc)
    actions = tuple(actions)
    wanted = {(k, a) for k in candidate_keys for a in actions}
    seen = {}
    for i, row in enumerate(rows):
        if row.get("key") in (None, "") or row.get("arm") in (None, ""):
            _fail(f"csv_missing_field:row={i}")
        key, arm = row["key"], row["arm"]
        if arm not in actions:
            continue  # other arms are outside this label request
        pair = (key, arm)
        if pair in seen:
            _fail(f"csv_duplicate_candidate_action:{key}:{arm}")
        if "local_joint_ok" not in row:
            _fail("csv_missing_field:local_joint_ok")
        seen[pair] = normalize_binary_label(row["local_joint_ok"])
    missing = [p for p in wanted if p not in seen]
    if missing:
        _fail(f"csv_candidate_action_missing:{missing[0][0]}:{missing[0][1]}")
    extra = [p for p in seen if p not in wanted]
    if extra:
        _fail(f"csv_unexpected_candidate:{extra[0][0]}:{extra[0][1]}")
    return {a: [seen[(k, a)] for k in candidate_keys] for a in actions}


def load_label_csv_universe(path, universe_keys, selected_keys=None, actions=KNOWN_ACTIONS, *,
                            selected_actions=None) -> dict:
    """Validate the complete six-arm CSV universe before returning a strict slice.

    ``actions`` is retained as a compatibility argument and must remain the complete
    ``KNOWN_ACTIONS`` tuple.  Callers that need only Peek outputs use ``selected_actions``
    after the full six-arm table has passed integrity checks.
    """
    path = Path(path)
    if not path.is_file():
        _fail("csv_missing")
    try:
        universe_keys = tuple(universe_keys)
        selected_keys = universe_keys if selected_keys is None else tuple(selected_keys)
        requested_universe_actions = tuple(actions)
        output_actions = KNOWN_ACTIONS if selected_actions is None else tuple(selected_actions)
    except Exception as exc:
        _fail(f"csv_universe_arguments_invalid:{type(exc).__name__}", exc)
    if (not universe_keys or any(type(k) is not str or k == "" for k in universe_keys)
            or len(set(universe_keys)) != len(universe_keys)):
        _fail("csv_universe_keys_invalid")
    if (not selected_keys or any(type(k) is not str or k == "" for k in selected_keys)
            or len(set(selected_keys)) != len(selected_keys)):
        _fail("csv_selected_keys_invalid")
    universe_set = set(universe_keys)
    if any(k not in universe_set for k in selected_keys):
        _fail("csv_selected_key_outside_universe")
    if requested_universe_actions != KNOWN_ACTIONS:
        _fail("csv_universe_requires_all_known_actions")
    if (not output_actions or len(set(output_actions)) != len(output_actions)
            or any(a not in KNOWN_ACTIONS for a in output_actions)):
        _fail("csv_selected_actions_invalid")
    expected = {(k, a) for k in universe_keys for a in KNOWN_ACTIONS}
    seen = {}
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                _fail("csv_missing_header")
            for col in CSV_LABEL_COLUMNS:
                if col not in reader.fieldnames:
                    _fail(f"csv_missing_field:{col}")
            for i, row in enumerate(reader):
                key, arm = row.get("key"), row.get("arm")
                if key in (None, "") or arm in (None, ""):
                    _fail(f"csv_missing_field:row={i}")
                if key not in universe_set:
                    _fail(f"csv_unexpected_candidate:{key}:{arm}")
                if arm not in KNOWN_ACTIONS:
                    _fail(f"csv_unexpected_arm:{key}:{arm}")
                pair = (key, arm)
                if pair in seen:
                    _fail(f"csv_duplicate_candidate_action:{key}:{arm}")
                seen[pair] = normalize_binary_label(row.get("local_joint_ok"))
    except FailClosed:
        raise
    except Exception as exc:
        _fail(f"csv_unreadable:{type(exc).__name__}", exc)
    missing = sorted(expected - set(seen))
    extra = sorted(set(seen) - expected)
    if missing:
        _fail(f"csv_candidate_action_missing:{missing[0][0]}:{missing[0][1]}")
    if extra:
        _fail(f"csv_unexpected_candidate:{extra[0][0]}:{extra[0][1]}")
    return {a: [seen[(k, a)] for k in selected_keys] for a in output_actions}


# ---------------------------------------------------------------- B.2 summaries

def history_window(rec: dict) -> list:
    blocks = rec["prefix_blocks"]
    win = list(reversed(blocks[-HISTORY_L:]))
    return win + [None] * (HISTORY_L - len(win))


def prefix_summaries(rec: dict) -> dict:
    t0 = rec["t_phys"]
    blocks = rec["prefix_blocks"]
    scores = np.asarray([float(b["detector_score"]) for b in blocks], dtype=np.float64)
    idx = int(np.argmax(scores))
    diffs = blocks[1:]

    def agg(field, fn):
        vals = [b[field] for b in diffs]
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

def _append_cont(values, missing, raw, is_missing):
    values.append(math.nan if is_missing else float(raw))
    missing.append(bool(is_missing))


def _raw_blocks(rec: dict) -> dict:
    """Unscaled vectors plus explicit legal-missing masks. Illegal non-finite values fail closed."""
    win = history_window(rec)
    hist, hist_m, binary = [], [], []
    for p, b in enumerate(win):
        present = b is not None
        for f in HISTORY_CONT_FIELDS:
            width = 3 if f in VECTOR3_FIELDS else 1
            if not present:
                for _ in range(width):
                    _append_cont(hist, hist_m, 0.0, True)
                continue
            v = b[f]
            if f in NULLABLE_BLOCK_FIELDS and v is None:
                # legal only on the subtask's first block, already enforced by validate_record
                if int(b["t_phys"]) != BLOCK_STRIDE:
                    _fail(f"illegal_missing_in_features:{f}")
                for _ in range(width):
                    _append_cont(hist, hist_m, 0.0, True)
                continue
            if v is None:
                _fail(f"illegal_missing_in_features:{f}")
            if f in VECTOR3_FIELDS:
                vec = require_vec3(v, f)
                for x in vec:
                    _append_cont(hist, hist_m, x, False)
            else:
                _append_cont(hist, hist_m, require_finite_real(v, f), False)
        if p > 0:
            if not present:
                _append_cont(hist, hist_m, 0.0, True)
            else:
                _append_cont(hist, hist_m, float(require_int(b["t_phys"], "t_phys")), False)
        binary.append(1.0 if (present and b["detector_first_trigger"] is True) else 0.0)
        if p > 0:
            binary.append(1.0 if present else 0.0)
        for f in NULLABLE_BLOCK_FIELDS:
            binary.append(1.0 if (present and b[f] is not None) else 0.0)
    s = prefix_summaries(rec)
    summ, summ_m = [], []
    for key in ("score_first", "score_max", "score_mean", "score_std"):
        _append_cont(summ, summ_m, require_finite_real(s[key], key), False)
    for gname, n in (("tcp_disp", 3), ("static_l1_prev", 2), ("gripper_l1_prev", 2)):
        if s[gname] is None:
            for _ in range(n):
                _append_cont(summ, summ_m, 0.0, True)
        else:
            for x in s[gname]:
                _append_cont(summ, summ_m, require_finite_real(x, gname), False)
        binary.append(0.0 if s[gname] is None else 1.0)
    counts = [float(s["score_argmax_blocks_before_current"]), float(s["score_count_ge_0_5"]), float(s["score_count_ge_0_88"])]
    if any(not math.isfinite(v) for v in counts):
        _fail("non_finite_prefix_counts")
    binary.append(1.0 if s["triggered_before_t0"] else 0.0)
    binary.append(1.0 if rec["is_last_subtask"] else 0.0)
    t0 = rec["t_phys"]
    budget = [float(t0), float(EP_LEN - t0), float(rec["subtask_index"])]
    out = {
        "history_continuous": hist, "history_continuous_missing": hist_m,
        "prefix_summary_continuous": summ, "prefix_summary_continuous_missing": summ_m,
        "prefix_summary_counts_continuous": counts,
        "prefix_summary_counts_continuous_missing": [False, False, False],
        "budget_continuous": budget, "budget_continuous_missing": [False, False, False],
        "binary": binary,
    }
    assert_raw_dims(out)
    _assert_legal_missing_contract(out)
    return out


def assert_raw_dims(raw: dict) -> None:
    for name, dim in RAW_DIMS.items():
        if len(raw[name]) != dim:
            _fail(f"raw_dim_mismatch:{name}:{len(raw[name])}!={dim}")
    for name in ("history_continuous", "prefix_summary_continuous", "prefix_summary_counts_continuous", "budget_continuous"):
        if len(raw[name + "_missing"]) != RAW_DIMS[name]:
            _fail(f"missing_mask_dim_mismatch:{name}")


def _assert_legal_missing_contract(raw: dict) -> None:
    for name in ("history_continuous", "prefix_summary_continuous", "prefix_summary_counts_continuous", "budget_continuous"):
        for v, m in zip(raw[name], raw[name + "_missing"]):
            if m:
                continue
            if not math.isfinite(v):
                _fail(f"illegal_nan_in_observed:{name}")
    if any(v not in (0.0, 1.0) for v in raw["binary"]):
        _fail("binary_not_01")


def binary_columns() -> list:
    cols = []
    for p in range(HISTORY_L):
        cols.append(f"h{p}.detector_first_trigger")
        if p > 0:
            cols.append(f"h{p}.block_is_present")
        cols.extend(f"h{p}.{f}.is_present" for f in NULLABLE_BLOCK_FIELDS)
    cols.extend(f"summary.{g}.is_present" for g in ("tcp_disp", "static_l1_prev", "gripper_l1_prev"))
    cols.extend(["summary.triggered_before_t0", "is_last_subtask"])
    if len(cols) != RAW_DIMS["binary"]:
        _fail(f"binary_columns_dim:{len(cols)}")
    return cols


CONT_BLOCKS = ("history_continuous", "prefix_summary_continuous", "prefix_summary_counts_continuous", "budget_continuous")
VISUAL_BLOCKS = {
    "blind": ("I_return_static_grid", "I_return_gripper_grid", "I_return_valid_token_mean"),
    "informed": ("I_return_static_grid", "I_return_gripper_grid", "I_return_valid_token_mean",
                 "I_peek_static_grid", "I_peek_gripper_grid", "I_peek_valid_token_mean"),
}
BLOCK_DIMS_IN_MODEL = {"static_grid": 192, "gripper_grid": 48, "valid_token_mean": PCA_COMPONENTS, "robot_obs": 15}


class MaskedStandardScaler:
    """Fit mean/scale on observed training values only. A fully missing column fails closed."""

    def fit(self, X: np.ndarray, missing: np.ndarray, name: str):
        X = np.asarray(X, dtype=np.float64)
        missing = np.asarray(missing, dtype=bool)
        if X.ndim != 2 or X.shape != missing.shape or X.shape[0] == 0:
            _fail(f"scaler_bad_shape:{name}")
        n_features = X.shape[1]
        mean = np.empty(n_features, dtype=np.float64)
        scale = np.empty(n_features, dtype=np.float64)
        var = np.empty(n_features, dtype=np.float64)
        for j in range(n_features):
            obs = X[~missing[:, j], j]
            if obs.size == 0:
                _fail(f"training_column_all_missing:{name}:{j}")
            if not np.all(np.isfinite(obs)):
                _fail(f"illegal_nan_in_training:{name}:{j}")
            mean[j] = float(obs.mean())
            var[j] = float(obs.var(ddof=0))
            scale[j] = math.sqrt(var[j]) if var[j] > 0.0 else 1.0
        self.mean_ = mean
        self.var_ = var
        self.scale_ = scale
        self.n_features_in_ = n_features
        self.name = name
        return self

    def transform(self, X: np.ndarray, missing: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        missing = np.asarray(missing, dtype=bool)
        if X.shape != missing.shape or X.shape[1] != self.n_features_in_:
            _fail(f"scaler_transform_shape:{self.name}")
        Z = np.empty_like(X, dtype=np.float64)
        for j in range(X.shape[1]):
            observed = ~missing[:, j]
            col = X[observed, j]
            if col.size and not np.all(np.isfinite(col)):
                _fail(f"illegal_nan_at_transform:{self.name}:{j}")
            Z[observed, j] = (col - self.mean_[j]) / self.scale_[j]
            Z[missing[:, j], j] = 0.0  # legal missing only
        if not np.all(np.isfinite(Z)):
            _fail(f"non_finite_after_scale:{self.name}")
        return Z


# ---------------------------------------------------------------- D.1/D.2 pipeline

class FeaturePipeline:
    """Training-fold-only preprocessing. peek_visible is validated before any feature work."""

    def __init__(self, group: str):
        if group not in GROUP_KEYS:
            _fail(f"unknown_group:{group}")
        self.group = group
        self.fitted = False

    def fit(self, records: list):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        if not records:
            _fail("empty_fit_records")
        for r in records:
            validate_record(r, self.group)
        self.task = TaskEncoder().fit([r["task_name"] for r in records])
        raw = [_raw_blocks(r) for r in records]
        self.scalers = {}
        for blk in CONT_BLOCKS:
            X = np.asarray([x[blk] for x in raw], dtype=np.float64)
            M = np.asarray([x[blk + "_missing"] for x in raw], dtype=bool)
            self.scalers[blk] = MaskedStandardScaler().fit(X, M, blk)
        self.visual = {}
        if self.group != "nopeek":
            robot = np.stack([r["I_return_robot_obs"] for r in records]).astype(np.float64)
            if not np.all(np.isfinite(robot)):
                _fail("illegal_nan_robot_obs")
            self.scalers["return_robot_obs_continuous"] = StandardScaler().fit(robot)
            for key in VISUAL_BLOCKS[self.group]:
                X = np.stack([r[key].reshape(-1) for r in records]).astype(np.float64)
                if not np.all(np.isfinite(X)):
                    _fail(f"illegal_nan_visual:{key}")
                sc = StandardScaler().fit(X)
                pca = None
                if key.endswith("valid_token_mean"):
                    if min(X.shape) < PCA_COMPONENTS:
                        _fail(f"pca_insufficient_training_rows:{key}:{X.shape[0]}")
                    pca = PCA(n_components=PCA_COMPONENTS, svd_solver="full", random_state=0).fit(sc.transform(X))
                self.visual[key] = (sc, pca)
        self.fitted = True
        self.layout = self._layout()
        self.n_fit_records = len(records)
        return self

    def fitted_state_digest(self) -> dict:
        if not self.fitted:
            _fail("pipeline_not_fitted")
        state = {"group": self.group, "task_categories": list(self.task.categories_), "scalers": {}, "visual": {}}
        for name, sc in self.scalers.items():
            state["scalers"][name] = {
                "mean": np.asarray(sc.mean_, dtype=np.float64).tolist(),
                "scale": np.asarray(sc.scale_, dtype=np.float64).tolist(),
            }
        for key, (sc, pca) in self.visual.items():
            item = {"mean": np.asarray(sc.mean_, dtype=np.float64).tolist(),
                    "scale": np.asarray(sc.scale_, dtype=np.float64).tolist()}
            if pca is not None:
                item["pca_components"] = np.asarray(pca.components_, dtype=np.float64).tolist()
                item["pca_mean"] = np.asarray(pca.mean_, dtype=np.float64).tolist()
            state["visual"][key] = item
        blob = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {"sha256": hashlib.sha256(blob).hexdigest(), "task_categories": state["task_categories"]}

    def _layout(self):
        L, start = [], 0

        def add(name, ncols, scaled, cols=None):
            nonlocal start
            L.append({"block": name, "start": start, "end": start + ncols, "dim": ncols, "scaled": scaled, "columns": cols})
            start += ncols

        for blk in CONT_BLOCKS:
            add(blk, RAW_DIMS[blk], True)
        if self.group != "nopeek":
            add("return_robot_obs_continuous", 15, True)
            for key in VISUAL_BLOCKS[self.group]:
                add(key, BLOCK_DIMS_IN_MODEL[key.split("_", 2)[2]], True)
        add("binary_and_onehot", len(self.task.name_columns) + len(FAMILY_ORDER) + RAW_DIMS["binary"]
            + (1 if self.group == "informed" else 0), False,
            self.task.name_columns + self.task.family_columns + binary_columns()
            + (["peek_visible"] if self.group == "informed" else []))
        return L

    @staticmethod
    def _block_scale(Z: np.ndarray, dim: int) -> np.ndarray:
        if Z.shape[1] != dim:
            _fail(f"block_dim_mismatch:{Z.shape[1]}!={dim}")
        out = Z / math.sqrt(dim)
        if not np.all(np.isfinite(out)):
            _fail("non_finite_after_block_scale")
        return out

    def transform(self, records: list, peek_visible=1) -> np.ndarray:
        peek_visible = require_peek_visible(peek_visible, self.group)
        if not self.fitted:
            _fail("pipeline_not_fitted")
        if not records:
            _fail("empty_transform_records")
        for r in records:
            validate_record(r, self.group)
        raw = [_raw_blocks(r) for r in records]
        parts = []
        for blk in CONT_BLOCKS:
            X = np.asarray([x[blk] for x in raw], dtype=np.float64)
            M = np.asarray([x[blk + "_missing"] for x in raw], dtype=bool)
            Z = self.scalers[blk].transform(X, M)
            parts.append(self._block_scale(Z, RAW_DIMS[blk]))
        if self.group != "nopeek":
            robot = np.stack([r["I_return_robot_obs"] for r in records]).astype(np.float64)
            Z = self.scalers["return_robot_obs_continuous"].transform(robot)
            parts.append(self._block_scale(Z, 15))
            for key in VISUAL_BLOCKS[self.group]:
                sc, pca = self.visual[key]
                Z = sc.transform(np.stack([r[key].reshape(-1) for r in records]).astype(np.float64))
                if pca is not None:
                    Z = pca.transform(Z)
                Z = self._block_scale(Z, Z.shape[1])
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
            _fail("layout_width_mismatch")
        if not np.all(np.isfinite(X)):
            _fail("non_finite_model_matrix")
        return X


def paired_masked_training(pipe: FeaturePipeline, records: list, y: list):
    if pipe.group != "informed":
        _fail("paired_masking_requires_informed_layout")
    if len(records) != len(y):
        _fail("paired_length_mismatch")
    X1 = pipe.transform(records, peek_visible=1)
    X0 = pipe.transform(records, peek_visible=0)
    X = np.vstack([X1, X0])
    yy = list(y) + list(y)
    w = np.full(len(yy), PAIRED_WEIGHT, dtype=np.float64)
    if not np.allclose(w[:len(records)] + w[len(records):], 1.0):
        _fail("paired_weight_not_one")
    return X, yy, w


# ---------------------------------------------------------------- E heads

def make_estimator(family: str, params: dict):
    if family == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=float(params["C"]), **LR_FIXED)
    if family == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(**HGB_FIXED, **params)
    _fail(f"unknown_model_family:{family}")


def _hgb_params_finite(model) -> bool:
    import sklearn
    from sklearn.utils.validation import check_is_fitted

    if sklearn.__version__ != HGB_FINITE_CHECK["sklearn_version_required"]:
        _fail(f"hgb_finite_check_sklearn_mismatch:{sklearn.__version__}")
    try:
        check_is_fitted(model)
    except Exception:
        return False
    if type(getattr(model, "n_iter_", None)) is not int or model.n_iter_ < 1:
        return False
    baseline = np.asarray(model._baseline_prediction, dtype=np.float64)
    if not np.all(np.isfinite(baseline)):
        return False
    for stage in model._predictors:
        for pred in stage:
            nodes = pred.nodes
            if not np.all(np.isfinite(nodes["value"])) or not np.all(np.isfinite(nodes["num_threshold"])):
                return False
    return True


def _binary_classes_valid(model) -> bool:
    try:
        classes = np.asarray(getattr(model, "classes_"))
    except Exception:
        return False
    return bool(classes.shape == (2,) and np.array_equal(classes, np.asarray([0, 1])))


def _model_finite(model, family: str, X: np.ndarray) -> bool:
    if not _binary_classes_valid(model):
        return False
    if family == "lr":
        return bool(np.all(np.isfinite(model.coef_)) and np.all(np.isfinite(model.intercept_)))
    if family == "hgb":
        if not _hgb_params_finite(model):
            return False
        proba = model.predict_proba(X)
        dec = model.decision_function(X)
        return bool(np.all(np.isfinite(proba)) and np.all(np.isfinite(dec)))
    _fail(f"unknown_model_family:{family}")


class BinaryHead:
    def __init__(self, family: str, params: dict):
        self.family, self.params = family, dict(params)
        self.model = None
        self.prior = None
        self.fit_audit = None
        self.prediction_audits = []

    def fit(self, X: np.ndarray, y, w=None):
        from sklearn.exceptions import ConvergenceWarning

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0:
            _fail("head_X_not_2d_nonempty")
        if not np.all(np.isfinite(X)):
            _fail("head_X_non_finite")
        y_norm = normalize_label_sequence(y)
        if len(y_norm) != X.shape[0]:
            _fail("head_length_mismatch_Xy")
        if w is None:
            wv_all = np.ones(X.shape[0], dtype=np.float64)
        else:
            wv_all = np.asarray(w, dtype=np.float64)
            if wv_all.ndim != 1 or len(wv_all) != len(y_norm):
                _fail("head_weight_shape")
            if not np.all(np.isfinite(wv_all)) or np.any(wv_all <= 0.0):
                _fail("head_weight_nonfinite_or_nonpositive")
        keep = [i for i, v in enumerate(y_norm) if v is True or v is False]
        n_missing = len(y_norm) - len(keep)
        if not keep:
            _fail("no_labelled_training_rows")
        Xk = X[keep]
        yk = np.asarray([1.0 if y_norm[i] else 0.0 for i in keep], dtype=np.float64)
        wk = wv_all[keep]
        n_pos = int(np.sum(yk == 1.0))
        n_neg = int(np.sum(yk == 0.0))
        weight_sum = float(np.sum(wk))
        self.prior = float(np.sum(wk * yk) / weight_sum)
        audit = {
            "n_input": int(X.shape[0]), "n_valid": len(keep), "n_missing": n_missing,
            "n_pos": n_pos, "n_neg": n_neg, "weight_sum": weight_sum, "prior": self.prior,
            "fit_status": None, "convergence_warnings": 0, "fallback_reason": None,
            "family": self.family, "params": dict(self.params),
        }
        if n_pos == 0 or n_neg == 0:
            self.model = None
            audit["fit_status"] = "constant_single_class"
            audit["fallback_reason"] = "single_class_training_fold"
            self.fit_audit = audit
            return self
        self.model = make_estimator(self.family, self.params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.model.fit(Xk, yk.astype(int), sample_weight=wk)
        audit["convergence_warnings"] = sum(1 for c in caught if issubclass(c.category, ConvergenceWarning))
        if not _model_finite(self.model, self.family, Xk):
            self.model = None
            audit["fit_status"] = "fallback_prior_nonfinite_params"
            audit["fallback_reason"] = "nonfinite_params"
        else:
            audit["fit_status"] = "fitted"
        self.fit_audit = audit
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0 or not np.all(np.isfinite(X)):
            _fail("predict_X_invalid")
        n = X.shape[0]
        audit = {"prediction_status": None, "prediction_fallback_count": 0, "prediction_fallback_reason": None, "n": n}
        if self.model is None:
            p = np.full(n, self.prior, dtype=np.float64)
            audit["prediction_status"] = self.fit_audit["fit_status"] if self.fit_audit else "prior"
            self.prediction_audits.append(audit)
            return p
        if not _binary_classes_valid(self.model):
            audit["prediction_status"] = "fallback_prior_invalid_model_classes"
            audit["prediction_fallback_count"] = n
            audit["prediction_fallback_reason"] = "model_classes_not_binary_0_1"
            self.prediction_audits.append(audit)
            return np.full(n, self.prior, dtype=np.float64)
        p = self.model.predict_proba(X)[:, 1].astype(np.float64)
        if p.shape != (n,) or not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
            audit["prediction_status"] = "fallback_prior_nonfinite_predictions"
            audit["prediction_fallback_count"] = n
            audit["prediction_fallback_reason"] = "nonfinite_or_out_of_range_predictions"
            self.prediction_audits.append(audit)
            return np.full(n, self.prior, dtype=np.float64)
        audit["prediction_status"] = "predicted"
        self.prediction_audits.append(audit)
        return p

    def paired_training_audit(self, n_original: int, weights_before, weights_after) -> dict:
        wb = np.asarray(weights_before, dtype=np.float64)
        wa = np.asarray(weights_after, dtype=np.float64)
        if wa.shape[0] != 2 * n_original:
            _fail("paired_row_count_mismatch")
        per = wa[:n_original] + wa[n_original:]
        if not np.allclose(per, 1.0):
            _fail("paired_candidate_weight_not_one")
        return {
            "n_original_candidates": n_original,
            "n_paired_rows": int(wa.shape[0]),
            "weight_sum_before_pairing": float(np.sum(wb)),
            "weight_sum_after_pairing": float(np.sum(wa)),
        }


# ---------------------------------------------------------------- F.2 loss and ranking

def _as_binary_float_labels(y) -> np.ndarray:
    out = []
    for v in y:
        nv = normalize_binary_label(v)
        if nv is not True and nv is not False:
            _fail("log_loss_label_not_binary")
        out.append(1.0 if nv else 0.0)
    return np.asarray(out, dtype=np.float64)


def log_loss_f64(y, p) -> float:
    y_list = list(y)
    p_arr = np.asarray(p)
    if len(y_list) == 0 or len(y_list) != len(p_arr):
        _fail("log_loss_length")
    yv = _as_binary_float_labels(y_list)
    if p_arr.dtype == object:
        _fail("log_loss_prob_type")
    try:
        pv = p_arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        _fail("log_loss_prob_type", exc)
    if pv.shape != (len(y_list),) or not np.all(np.isfinite(pv)):
        _fail("log_loss_prob_non_finite")
    if np.any(pv < 0.0) or np.any(pv > 1.0):
        _fail("log_loss_prob_out_of_range")
    p_clip = np.clip(pv, P_CLIP, 1.0 - P_CLIP)
    loss = float(-np.mean(yv * np.log(p_clip) + (1.0 - yv) * np.log(1.0 - p_clip)))
    if not math.isfinite(loss):
        _fail("log_loss_non_finite")
    return loss


def loss_key(loss: float) -> Decimal:
    if type(loss) is bool or not isinstance(loss, (int, float)) or not math.isfinite(float(loss)):
        _fail("loss_key_non_finite")
    try:
        key = Decimal(str(float(loss))).quantize(LOSS_QUANTUM, rounding=ROUND_HALF_EVEN)
    except (InvalidOperation, ValueError) as exc:
        _fail("loss_key_invalid", exc)
    if not key.is_finite():
        _fail("loss_key_non_finite")
    return key


def shared_objective(loss_visible_1: float, loss_visible_0: float) -> float:
    a, b = float(loss_visible_1), float(loss_visible_0)
    if not math.isfinite(a) or not math.isfinite(b):
        _fail("shared_objective_non_finite")
    return PAIRED_WEIGHT * a + PAIRED_WEIGHT * b


def rank_candidates(family: str, results: list) -> list:
    for r in results:
        r["loss_key"] = loss_key(r["loss"])
        r["raw_loss"] = float(r["loss"])
    if family == "lr":
        ranked = sorted(results, key=lambda r: (r["loss_key"], r["params"]["C"]))
    elif family == "hgb":
        ranked = sorted(results, key=lambda r: (r["loss_key"], r["params"]["max_depth"], r["params"]["learning_rate"],
                                                -r["params"]["l2_regularization"], r["params"]["random_state"]))
    else:
        _fail(f"unknown_model_family:{family}")
    for i, r in enumerate(ranked):
        r["rank"] = i + 1
        r["selected"] = i == 0
        r["loss_key"] = str(r["loss_key"])
    return ranked


def grid(family: str, hgb_grid=None) -> list:
    if family == "lr":
        return [{"C": c} for c in LR_GRID]
    chosen = HGB_GRID if hgb_grid is None else hgb_grid
    if hgb_grid is None and len(HGB_GRID) != 24:
        _fail("hgb_grid_size_changed")
    return [dict(g) for g in chosen]


# ---------------------------------------------------------------- G masks and action choice

def legal_actions(t_phys, action_set: str) -> list:
    t = require_candidate_time(t_phys)
    rem = EP_LEN - t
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
    _fail(f"unknown_action_set:{action_set}")


def choose_action(scores: dict, legal: list, action_set: str | None = None) -> str:
    if not isinstance(scores, dict):
        _fail("scores_not_dict")
    if not legal:
        _fail("no_legal_action")
    if len(legal) != len(set(legal)):
        _fail("duplicate_legal_action")
    allowed = set(KNOWN_ACTIONS)
    if action_set == "direct":
        allowed = set(DIRECT_ACTIONS)
    elif action_set == "peek":
        allowed = set(PEEK_ACTIONS)
    elif action_set not in (None, "six"):
        _fail(f"unknown_action_set:{action_set}")
    for a in legal:
        if a not in KNOWN_ACTIONS or a not in allowed:
            _fail(f"illegal_action_in_legal_set:{a}")
        if a not in scores:
            _fail(f"missing_action_score:{a}")
        v = scores[a]
        if type(v) is bool or not isinstance(v, (int, float, np.floating)) or not math.isfinite(float(v)):
            _fail(f"non_finite_action_prob:{a}")
        if not (0.0 <= float(v) <= 1.0):
            _fail(f"action_prob_out_of_range:{a}")
    best = max(float(scores[a]) for a in legal)
    tied = [a for a in legal if float(scores[a]) == best]
    return min(tied, key=lambda a: ACTION_KIND_PRIORITY.index(a.split("_", 1)[1]))


def _validated_probability_arrays(probabilities: dict, actions: tuple, n: int) -> dict:
    if not isinstance(probabilities, dict):
        _fail("probabilities_not_dict")
    if set(probabilities) != set(actions):
        _fail("probability_actions_mismatch")
    arrays = {}
    for action in actions:
        raw_values = probabilities[action]
        if not isinstance(raw_values, (np.ndarray, list, tuple)):
            _fail(f"invalid_action_prob_container:{action}:{type(raw_values).__name__}")
        if isinstance(raw_values, (list, tuple)):
            for i, raw in enumerate(raw_values):
                if type(raw) is bool or type(raw) is np.bool_:
                    _fail(f"invalid_action_prob_bool:{action}:{i}")
                if not isinstance(raw, (int, float, np.integer, np.floating)):
                    _fail(f"invalid_action_prob_type:{action}:{i}")
        try:
            arr = np.asarray(raw_values)
        except Exception as exc:
            _fail(f"probability_array_unreadable:{action}", exc)
        if arr.shape != (n,):
            _fail(f"probability_length_mismatch:{action}")
        if arr.dtype.kind == "b":
            _fail(f"invalid_action_prob_bool:{action}")
        if arr.dtype.kind not in "iuf":
            _fail(f"invalid_action_prob_dtype:{action}:{arr.dtype}")
        for i, raw in enumerate(arr):
            if type(raw) is bool or type(raw) is np.bool_:
                _fail(f"invalid_action_prob_bool:{action}:{i}")
            if not isinstance(raw, (int, float, np.integer, np.floating)):
                _fail(f"invalid_action_prob_type:{action}:{i}")
            value = float(raw)
            if not math.isfinite(value):
                _fail(f"non_finite_action_prob:{action}:{i}")
            if not (0.0 <= value <= 1.0):
                _fail(f"action_prob_out_of_range:{action}:{i}")
        arrays[action] = arr
    return arrays


def actions_from_probabilities(records, probabilities: dict, action_set: str) -> list:
    """Validate every probability, including masked rows, before choosing legal actions."""
    actions = PEEK_ACTIONS if action_set == "peek" else DIRECT_ACTIONS if action_set == "direct" else None
    if actions is None:
        _fail(f"unknown_action_set:{action_set}")
    if not isinstance(records, (list, tuple)):
        _fail("records_not_sequence")
    arrays = _validated_probability_arrays(probabilities, actions, len(records))
    chosen = []
    for i, rec in enumerate(records):
        legal = legal_actions(rec["t_phys"], action_set)
        if not legal:
            chosen.append(None)
        else:
            scores = {a: float(arrays[a][i]) for a in actions}
            chosen.append(choose_action(scores, legal, action_set))
    return chosen


def support_sets(asset_rows: list) -> dict:
    rows = [r for r in asset_rows if r.get("in_union") is True]
    main = [r for r in rows if len(legal_actions(r["t_phys"], "six")) == 6]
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


# ---------------------------------------------------------------- fold fitting (synthetic use only)

def _normalize_action_labels(labels) -> list:
    return normalize_label_sequence(labels)


def mask_action_labels(records, labels_by_action, action_set: str) -> tuple[dict, dict]:
    """Apply public-budget legality before any fit or inner-CV loss is computed.

    A recorded False for an action that could not legally execute is not a failure
    label.  It becomes a legal missing value and is excluded from that action head.
    Raw encodings are still normalized first so malformed labels cannot bypass the
    strict label contract by hiding behind an illegal action.
    """
    if action_set == "direct":
        actions = DIRECT_ACTIONS
    elif action_set == "peek":
        actions = PEEK_ACTIONS
    else:
        _fail(f"unknown_action_set:{action_set}")
    if not isinstance(records, list) or not records:
        _fail("empty_label_mask_records")
    masked = {}
    audit = {}
    for action in actions:
        if action not in labels_by_action:
            _fail(f"missing_action_labels:{action}")
        values = list(labels_by_action[action])
        if len(values) != len(records):
            _fail(f"label_length_mismatch:{action}")
        out = []
        masked_keys = []
        legal_count = 0
        for i, (rec, raw) in enumerate(zip(records, values)):
            value = normalize_binary_label(raw)
            legal = legal_actions(rec["t_phys"], action_set)
            if action not in legal:
                out.append(None)
                masked_keys.append(i)
            else:
                out.append(value)
                legal_count += 1
        masked[action] = out
        audit[action] = {
            "n_total": len(records),
            "n_legal": legal_count,
            "n_masked": len(masked_keys),
            "masked_indices": masked_keys,
        }
    return masked, audit


def _train_matrix(pipe, records, paired):
    if paired:
        X, _, w = paired_masked_training(pipe, records, [None] * len(records))
        return X, w
    return pipe.transform(records), np.ones(len(records), dtype=np.float64)


def _labels_for(labels, paired):
    labels = _normalize_action_labels(labels)
    return labels + labels if paired else labels


def build_inner_cache(records, chain_ids, inner_fold_of, group, paired):
    folds = row_folds(chain_ids, inner_fold_of)
    cache = []
    for f in range(N_INNER):
        tr_idx = [i for i, ff in enumerate(folds) if ff != f]
        va_idx = [i for i, ff in enumerate(folds) if ff == f]
        if not tr_idx or not va_idx:
            _fail(f"inner_fold_empty:{f}")
        tr = [records[i] for i in tr_idx]
        va = [records[i] for i in va_idx]
        # scaler/PCA fitted before any paired copies
        pipe = FeaturePipeline(group).fit(tr)
        Xtr, wtr = _train_matrix(pipe, tr, paired)
        cache.append({
            "fold": f, "tr_idx": tr_idx, "va_idx": va_idx, "pipe_digest": pipe.fitted_state_digest(),
            "Xtr": Xtr, "wtr": wtr,
            "Xva1": pipe.transform(va, 1),
            "Xva0": pipe.transform(va, 0) if paired else None,
            "n_train": len(tr_idx), "n_val": len(va_idx),
        })
    return {"folds": cache, "paired": paired}


def inner_cv_select(cache, labels, family, hgb_grid=None) -> list:
    paired = cache["paired"]
    labels = _normalize_action_labels(labels)
    results = []
    for params in grid(family, hgb_grid):
        ys, p1, p0 = [], [], []
        per_fold = []
        for c in cache["folds"]:
            ytr = _labels_for([labels[i] for i in c["tr_idx"]], paired)
            head = BinaryHead(family, params).fit(c["Xtr"], ytr, c["wtr"])
            lab = [labels[i] for i in c["va_idx"]]
            ok = [j for j, v in enumerate(lab) if v is True or v is False]
            fold_rec = {
                "inner_fold": c["fold"],
                "n_val": len(lab),
                "n_labelled": len(ok),
                "n_missing": len(lab) - len(ok),
                "fit_status": head.fit_audit["fit_status"],
                "warnings": head.fit_audit["convergence_warnings"],
                "fallback": head.fit_audit["fallback_reason"],
                "zero_labelled_validation": len(ok) == 0,
            }
            ys.extend(lab[j] for j in ok)
            p1_all = head.predict_proba(c["Xva1"])
            pred1 = dict(head.prediction_audits[-1])
            fold_rec["prediction_visible_1"] = pred1
            p1.extend(p1_all[ok])
            if paired:
                p0_all = head.predict_proba(c["Xva0"])
                pred0 = dict(head.prediction_audits[-1])
                fold_rec["prediction_visible_0"] = pred0
                p0.extend(p0_all[ok])
            per_fold.append(fold_rec)
        if not ys:
            _fail("no_labelled_inner_validation_rows")
        l1 = log_loss_f64(ys, p1)
        if paired:
            l0 = log_loss_f64(ys, p0)
            loss = shared_objective(l1, l0)
            extra = {"loss_visible_1": l1, "loss_visible_0": l0, "combined_loss": loss}
        else:
            loss = l1
            extra = {}
        results.append({"params": params, "loss": loss, "per_inner_fold": per_fold, **extra})
    ranked = rank_candidates(family, results)
    return ranked


def _jsonable_rank(ranked: list) -> list:
    out = []
    for r in ranked:
        item = {
            "params": r["params"],
            "raw_loss": r["raw_loss"],
            "loss_key": r["loss_key"],
            "rank": r["rank"],
            "selected": r["selected"],
            "per_inner_fold_counts": [
                {"inner_fold": f["inner_fold"], "n_val": f["n_val"], "n_labelled": f["n_labelled"],
                 "n_missing": f["n_missing"], "zero_labelled_validation": f["zero_labelled_validation"]}
                for f in r["per_inner_fold"]
            ],
            "per_inner_fold_fit_status": [f["fit_status"] for f in r["per_inner_fold"]],
            "per_inner_fold_warnings": [f["warnings"] for f in r["per_inner_fold"]],
            "per_inner_fold_fallback": [f["fallback"] for f in r["per_inner_fold"]],
            "per_inner_fold_fit_fallback": [f["fallback"] for f in r["per_inner_fold"]],
            "per_inner_fold_prediction_visible_1": [f.get("prediction_visible_1") for f in r["per_inner_fold"]],
            "per_inner_fold_prediction_visible_0": [f.get("prediction_visible_0") for f in r["per_inner_fold"]],
            "per_inner_fold_prediction_fallback_visible_1": [
                (f.get("prediction_visible_1") or {}).get("prediction_fallback_reason")
                for f in r["per_inner_fold"]
            ],
            "per_inner_fold_prediction_fallback_visible_0": [
                (f.get("prediction_visible_0") or {}).get("prediction_fallback_reason")
                for f in r["per_inner_fold"]
            ],
        }
        if "combined_loss" in r:
            item["loss_visible_1"] = r["loss_visible_1"]
            item["loss_visible_0"] = r["loss_visible_0"]
            item["combined_loss"] = r["combined_loss"]
        out.append(item)
    return out


def fit_predict_outer_fold(records, labels_by_action, chain_ids, outer, k, model_name, family, hgb_grid=None):
    role = MODEL_ROLES[model_name]
    group, paired = role["group"], role["paired_masking"]
    actions = DIRECT_ACTIONS if model_name == "no_peek" else PEEK_ACTIONS
    action_set = "direct" if model_name == "no_peek" else "peek"
    if not isinstance(labels_by_action, dict) or not set(actions) <= set(labels_by_action):
        _fail("missing_action_labels_for_outer_fold")
    n_records = len(records)
    for action in actions:
        try:
            n_labels = len(labels_by_action[action])
        except Exception as exc:
            _fail(f"label_length_unreadable:{action}", exc)
        if n_labels != n_records:
            _fail(f"label_length_mismatch:{action}")
    folds = row_folds(chain_ids, outer["fold_of"])
    tr_idx = [i for i, f in enumerate(folds) if f != k]
    va_idx = [i for i, f in enumerate(folds) if f == k]
    if not tr_idx or not va_idx:
        _fail("outer_fold_empty")
    inner = build_inner_folds(outer, k)
    tr = [records[i] for i in tr_idx]
    train_labels = {a: [labels_by_action[a][i] for i in tr_idx] for a in actions}
    masked_labels, label_mask = mask_action_labels(tr, train_labels, action_set)
    cache = build_inner_cache(tr, [chain_ids[i] for i in tr_idx], inner["fold_of"], group, paired)
    pipe = FeaturePipeline(group).fit(tr)
    Xtr, wtr = _train_matrix(pipe, tr, paired)
    va = [records[i] for i in va_idx]
    vis_key = {"shared_masked": None, "independent_blind": "independent_blind", "no_peek": "no_peek"}[model_name]
    out = {
        "validation_rows": va_idx, "selected": {}, "probs": {}, "probs_peek_masked": {},
        "head_info": {}, "heads": {}, "audit": {}, "actions": [], "actions_peek_masked": [],
        "label_mask": label_mask,
        "label_mask_scope": "outer_train_only",
        "pipeline_digest": pipe.fitted_state_digest(),
        "inner_pipeline_digests": [c["pipe_digest"]["sha256"] for c in cache["folds"]],
    }
    for a in actions:
        lab_tr = _normalize_action_labels(masked_labels[a])
        ranked = inner_cv_select(cache, lab_tr, family, hgb_grid)
        best = ranked[0]
        y_fit = _labels_for(lab_tr, paired)
        head = BinaryHead(family, best["params"]).fit(Xtr, y_fit, wtr)
        fit_audit = dict(head.fit_audit)
        if paired:
            before = np.ones(len(tr), dtype=np.float64)
            fit_audit.update(head.paired_training_audit(len(tr), before, wtr))
        Xva1 = pipe.transform(va, 1)
        p1 = head.predict_proba(Xva1)
        pred1 = dict(head.prediction_audits[-1])
        out["selected"][a] = {"params": best["params"], "loss": best["raw_loss"], "loss_key": best["loss_key"]}
        out["head_info"][a] = fit_audit
        out["heads"][a] = head
        out["probs"][a] = p1
        pred_block = {"shared_visible_1": pred1} if paired else {vis_key: pred1}
        if paired:
            p0 = head.predict_proba(pipe.transform(va, 0))
            out["probs_peek_masked"][a] = p0
            pred_block["shared_visible_0"] = dict(head.prediction_audits[-1])
        out["audit"][a] = {
            "selection": _jsonable_rank(ranked),
            "fit": fit_audit,
            "prediction": pred_block,
        }
    # actions from visible predictions
    out["actions"] = actions_from_probabilities(va, out["probs"], action_set)
    if paired:
        out["actions_peek_masked"] = actions_from_probabilities(va, out["probs_peek_masked"], "peek")
    out["pipeline"] = pipe
    out["heads_layout"] = pipe.layout
    return out


# ---------------------------------------------------------------- synthetic data

def _syn_block(t, rng, first):
    return {
        "detector_score": float(rng.random()),
        "detector_first_trigger": bool(rng.random() < 0.1),
        "t_phys": t, "t_det": t,
        "tcp_pos": rng.normal(size=3).tolist(),
        "tcp_orn": rng.normal(size=3).tolist(),
        "delta_tcp_pos_prev_m": None if first else rng.normal(0, 0.05, 3).tolist(),
        "delta_tcp_orn_prev_rad": None if first else rng.normal(0, 0.05, 3).tolist(),
        "gripper_cmd_last": float(rng.choice([-1.0, 1.0])),
        "static_grid_l1_start": float(rng.random()),
        "static_grid_l1_prev": None if first else float(rng.random()),
        "gripper_grid_l1_start": float(rng.random()),
        "gripper_grid_l1_prev": None if first else float(rng.random()),
    }


def synthetic_boundary_record(t0: int, group: str, seed: int = 0) -> dict:
    """Build a fully schema-valid synthetic record at a budget boundary."""
    if group not in GROUP_KEYS:
        _fail(f"unknown_group:{group}")
    rng = np.random.default_rng(seed)
    blocks = [_syn_block(t, rng, first=(t == BLOCK_STRIDE))
              for t in range(BLOCK_STRIDE, t0 + 1, BLOCK_STRIDE)]
    rec = {
        "task_name": "open_drawer", "subtask_index": 1, "is_last_subtask": False,
        "t_phys": t0, "prefix_blocks": blocks,
    }
    if group in ("blind", "informed"):
        rec.update({
            "I_return_static_grid": rng.random((8, 8, 3)),
            "I_return_gripper_grid": rng.random((4, 4, 3)),
            "I_return_valid_token_mean": rng.normal(size=1024),
            "I_return_robot_obs": rng.normal(size=15),
        })
    if group == "informed":
        rec.update({
            "I_peek_static_grid": rng.random((8, 8, 3)),
            "I_peek_gripper_grid": rng.random((4, 4, 3)),
            "I_peek_valid_token_mean": rng.normal(size=1024),
        })
    validate_record(rec, group)
    return rec


def synthetic_records(n_chains: int = 60, per_chain: int = 2, seed: int = 0):
    """Strict-schema synthetic records. t0 >= 30 so L=3 history and diffs are observed in normal fits."""
    rng = np.random.default_rng(seed)
    names = list(TASK_FAMILY)[:12]
    records, chain_ids, labels = [], [], {a: [] for a in DIRECT_ACTIONS + PEEK_ACTIONS}
    t_choices = [30, 50, 80, 120, 200, 340]
    for c in range(n_chains):
        cid = hashlib.sha256(f"syn{c}".encode()).hexdigest()
        for j in range(per_chain):
            t0 = int(t_choices[(c + j) % len(t_choices)])
            blocks = [_syn_block(t, rng, first=(t == BLOCK_STRIDE)) for t in range(BLOCK_STRIDE, t0 + 1, BLOCK_STRIDE)]
            rec = {
                "task_name": str(names[(c + j) % len(names)]),
                "subtask_index": int((c + j) % 5),
                "is_last_subtask": bool((c + j) % 5 == 4),
                "t_phys": t0, "prefix_blocks": blocks,
                "I_return_static_grid": rng.random((8, 8, 3)),
                "I_return_gripper_grid": rng.random((4, 4, 3)),
                "I_return_valid_token_mean": rng.normal(size=1024),
                "I_return_robot_obs": rng.normal(size=15),
                "I_peek_static_grid": rng.random((8, 8, 3)),
                "I_peek_gripper_grid": rng.random((4, 4, 3)),
                "I_peek_valid_token_mean": rng.normal(size=1024),
            }
            validate_record(rec, "informed")
            signal = float(rec["I_peek_valid_token_mean"][0] + blocks[-1]["detector_score"])
            for a_i, a in enumerate(labels):
                # both classes present: threshold alternates by action
                bit = bool(signal + 0.15 * a_i > 0.55)
                labels[a].append(bit if rng.random() > 0.05 else None)
            # guarantee both classes later if a fold collapses; checked by callers if needed
            records.append(rec)
            chain_ids.append(cid)
    return records, chain_ids, labels


def synthetic_outer(chain_ids):
    uniq = sorted(set(chain_ids))
    if len(uniq) < 30:
        _fail("synthetic_chains_too_few")
    strata = {"natural_only": uniq[: len(uniq) // 3], "overlap": uniq[len(uniq) // 3: 2 * len(uniq) // 3],
              "directed_only": uniq[2 * len(uniq) // 3:]}
    return _stratified_rotation(strata, OUTER_SALT, N_OUTER)


def restrict(rec: dict, group: str) -> dict:
    return {k: rec[k] for k in GROUP_KEYS[group]}


def zero_leak_check(fold_out: dict, records: list) -> dict:
    pipe, heads = fold_out["pipeline"], fold_out["heads"]
    rng = np.random.default_rng(12345)
    alt = np.random.default_rng(7)

    def replace(recs, kind):
        out = []
        for r in recs:
            rr = dict(r)
            if kind == "zeros":
                rr.update({k: np.zeros_like(r[k]) for k in PEEK_KEYS})
            elif kind == "gaussian":
                rr.update({k: rng.normal(size=r[k].shape).astype(np.float64) for k in PEEK_KEYS})
            elif kind == "alternate":
                rr.update({
                    "I_peek_static_grid": alt.random((8, 8, 3)),
                    "I_peek_gripper_grid": alt.random((4, 4, 3)),
                    "I_peek_valid_token_mean": alt.normal(size=1024),
                })
            out.append(rr)
        return out

    variants = {"original": records, "zeros": replace(records, "zeros"),
                "gaussian": replace(records, "gaussian"), "alternate": replace(records, "alternate")}
    X = {n: pipe.transform(v, 0) for n, v in variants.items()}
    peek_slices = []
    for b in pipe.layout:
        if str(b["block"]).startswith("I_peek"):
            peek_slices.append(slice(b["start"], b["end"]))
    peek_zero = all(np.all(X[n][:, sl] == 0.0) for n in X for sl in peek_slices)
    indicator_zero = all(np.all(X[n][:, -1] == 0.0) for n in X)
    public_same = True
    base = X["original"]
    for n in X:
        # all columns except none: full matrix must match, which implies public features match
        public_same = public_same and base.tobytes() == X[n].tobytes()
    P = {n: {a: heads[a].predict_proba(X[n]) for a in heads} for n in X}
    A = {n: actions_from_probabilities(records, P[n], "peek") for n in X}
    same_X = all(X["original"].tobytes() == X[n].tobytes() for n in X)
    same_P = all(P["original"][a].tobytes() == P[n][a].tobytes() for n in P for a in heads)
    same_A = all(A["original"] == A[n] for n in A)
    stored_probs = fold_out.get("probs_peek_masked")
    stored_probs_match = (isinstance(stored_probs, dict) and set(stored_probs) == set(heads)
                          and all(np.asarray(stored_probs[a]).shape == P["original"][a].shape
                                  and np.asarray(stored_probs[a]).tobytes() == P["original"][a].tobytes()
                                  for a in heads))
    stored_actions = fold_out.get("actions_peek_masked")
    stored_actions_match = isinstance(stored_actions, list) and stored_actions == A["original"]
    return {
        "features_bitwise_equal": same_X, "probs_bitwise_equal": same_P, "actions_equal": same_A,
        "masked_actions_bitwise_equal": same_A,
        "stored_masked_probs_bitwise_equal": stored_probs_match,
        "stored_masked_actions_equal": stored_actions_match,
        "peek_blocks_all_zero": peek_zero, "peek_visible_indicator_zero": indicator_zero,
        "public_features_equal": public_same, "variants": list(variants), "n_rows": len(records),
        "passed": bool(same_X and same_P and same_A and stored_probs_match and stored_actions_match
                       and peek_zero and indicator_zero and public_same),
    }


def informed_connectivity_check(pipe: FeaturePipeline, records: list) -> dict:
    if not records:
        _fail("empty_connectivity_records")
    base = [dict(r) for r in records]
    changed = []
    rng = np.random.default_rng(99)
    for r in base:
        rr = dict(r)
        rr["I_peek_static_grid"] = np.clip(r["I_peek_static_grid"] + 0.25, 0.0, 1.0)
        rr["I_peek_gripper_grid"] = np.clip(r["I_peek_gripper_grid"] + 0.25, 0.0, 1.0)
        rr["I_peek_valid_token_mean"] = r["I_peek_valid_token_mean"] + rng.normal(0, 0.5, size=1024)
        changed.append(rr)
    X1 = pipe.transform(base, 1)
    X2 = pipe.transform(changed, 1)
    layout = {b["block"]: slice(b["start"], b["end"]) for b in pipe.layout}
    peek_changed = any(not np.array_equal(X1[:, layout[k]], X2[:, layout[k]]) for k in PEEK_KEYS)
    ret_same = all(np.array_equal(X1[:, layout[k]], X2[:, layout[k]]) for k in
                   ("I_return_static_grid", "I_return_gripper_grid", "I_return_valid_token_mean", "return_robot_obs_continuous"))
    hist_same = all(np.array_equal(X1[:, layout[k]], X2[:, layout[k]]) for k in CONT_BLOCKS)
    indicator_one = bool(np.all(X1[:, -1] == 1.0) and np.all(X2[:, -1] == 1.0))
    return {"peek_blocks_changed": peek_changed, "return_blocks_unchanged": ret_same,
            "history_budget_unchanged": hist_same, "peek_visible_is_1": indicator_one,
            "passed": bool(peek_changed and ret_same and hist_same and indicator_one)}


def _selection_signature(fold_out: dict) -> dict:
    return {
        "pipeline": fold_out["pipeline_digest"]["sha256"],
        "inner": list(fold_out["inner_pipeline_digests"]),
        "selected": {a: fold_out["selected"][a] for a in fold_out["selected"]},
        "ranks": {a: [(c["params"], c["loss_key"], c["rank"]) for c in fold_out["audit"][a]["selection"]]
                  for a in fold_out["audit"]},
        "probs": {a: fold_out["probs"][a].tobytes().hex() for a in fold_out["probs"]},
        "probs_peek_masked": {a: fold_out["probs_peek_masked"][a].tobytes().hex()
                              for a in fold_out.get("probs_peek_masked", {})},
        "actions": list(fold_out["actions"]),
        "actions_peek_masked": list(fold_out.get("actions_peek_masked", [])),
    }


def outer_label_mutation_check(records, labels, chain_ids, outer, model_name="shared_masked", family="lr", k=0) -> dict:
    group = MODEL_ROLES[model_name]["group"]
    recs = [restrict(r, group) for r in records]
    base = fit_predict_outer_fold(recs, labels, chain_ids, outer, k, model_name, family, SYNTHETIC_HGB_SMOKE_GRID)
    mutated = {a: list(v) for a, v in labels.items()}
    val_chains = {chain_ids[i] for i in base["validation_rows"]}
    for i, cid in enumerate(chain_ids):
        if cid in val_chains:
            for a in mutated:
                v = mutated[a][i]
                mutated[a][i] = (not v) if v is True or v is False else True
    again = fit_predict_outer_fold(recs, mutated, chain_ids, outer, k, model_name, family, SYNTHETIC_HGB_SMOKE_GRID)
    same = _selection_signature(base) == _selection_signature(again)
    return {"passed": same, "n_validation": len(base["validation_rows"])}


def outer_feature_mutation_check(records, labels, chain_ids, outer, model_name="shared_masked", family="lr", k=0) -> dict:
    group = MODEL_ROLES[model_name]["group"]
    recs = [restrict(r, group) for r in records]
    base = fit_predict_outer_fold(recs, labels, chain_ids, outer, k, model_name, family, SYNTHETIC_HGB_SMOKE_GRID)
    mutated = []
    val = set(base["validation_rows"])
    for i, r in enumerate(recs):
        rr = {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in r.items()}
        if i in val:
            blocks = [dict(b) for b in r["prefix_blocks"]]
            blocks[-1] = dict(blocks[-1])
            blocks[-1]["detector_score"] = float(min(1.0, blocks[-1]["detector_score"] + 0.05))
            rr["prefix_blocks"] = blocks
            if "I_return_robot_obs" in rr:
                rr["I_return_robot_obs"] = np.asarray(rr["I_return_robot_obs"], dtype=np.float64) + 0.01
        mutated.append(rr)
    again = fit_predict_outer_fold(mutated, labels, chain_ids, outer, k, model_name, family, SYNTHETIC_HGB_SMOKE_GRID)
    train_same = (
        base["pipeline_digest"]["sha256"] == again["pipeline_digest"]["sha256"]
        and base["inner_pipeline_digests"] == again["inner_pipeline_digests"]
        and base["selected"] == again["selected"]
        and {a: [(c["params"], c["loss_key"]) for c in base["audit"][a]["selection"]] for a in base["audit"]}
        == {a: [(c["params"], c["loss_key"]) for c in again["audit"][a]["selection"]] for a in again["audit"]}
    )
    return {"passed": bool(train_same), "n_validation": len(base["validation_rows"]),
            "validation_predictions_may_change": True}


def run_five_fold_synthetic(hgb_grid=None, records=None, chain_ids=None, labels=None) -> dict:
    if records is None:
        records, chain_ids, labels = synthetic_records()
    outer = synthetic_outer(chain_ids)
    grid_used = HGB_GRID if hgb_grid is None else hgb_grid
    combos = []
    leak = []
    for k in range(N_OUTER):
        for model_name in ("no_peek", "independent_blind", "shared_masked"):
            group = MODEL_ROLES[model_name]["group"]
            recs = [restrict(r, group) for r in records]
            for family in ("lr", "hgb"):
                use_grid = None if family == "lr" else grid_used
                fit = fit_predict_outer_fold(recs, labels, chain_ids, outer, k, model_name, family, use_grid)
                actions = DIRECT_ACTIONS if model_name == "no_peek" else PEEK_ACTIONS
                ok = set(fit["selected"]) == set(actions) and all(
                    len(fit["audit"][a]["selection"]) == (len(LR_GRID) if family == "lr" else len(grid_used))
                    for a in actions
                )
                combos.append({
                    "outer_fold": k, "model": model_name, "family": family,
                    "n_validation": len(fit["validation_rows"]),
                    "actions": list(actions), "passed": bool(ok),
                    "hgb_grid_size": None if family == "lr" else len(grid_used),
                })
                if model_name == "shared_masked":
                    z = zero_leak_check(fit, [restrict(records[i], "informed") for i in fit["validation_rows"]])
                    leak.append({"outer_fold": k, "family": family, "n_validation": z["n_rows"], **{kk: z[kk] for kk in (
                        "features_bitwise_equal", "probs_bitwise_equal", "actions_equal", "passed")}})
    return {
        "n_combinations": len(combos),
        "combinations": combos,
        "all_passed": all(c["passed"] for c in combos) and len(combos) == 30,
        "zero_leak": leak,
        "zero_leak_all_passed": all(z["passed"] for z in leak) and len(leak) == 10,
        "hgb_grid_size": len(grid_used),
        "hgb_grid_is_official": grid_used is HGB_GRID or list(grid_used) == [dict(g) for g in HGB_GRID],
        "official_hgb_grid_size": len(HGB_GRID),
        "official_lr_grid_size": len(LR_GRID),
    }


def run_full_grid_one_fold(records=None, chain_ids=None, labels=None) -> dict:
    if records is None:
        records, chain_ids, labels = synthetic_records()
    outer = synthetic_outer(chain_ids)
    out = {}
    for model_name in ("no_peek", "independent_blind", "shared_masked"):
        recs = [restrict(r, MODEL_ROLES[model_name]["group"]) for r in records]
        for family in ("lr", "hgb"):
            fit = fit_predict_outer_fold(recs, labels, chain_ids, outer, 0, model_name, family, None)
            n_grid = len(LR_GRID) if family == "lr" else len(HGB_GRID)
            out[f"{model_name}:{family}"] = {
                "grid_size": n_grid,
                "selection_len_ok": all(len(fit["audit"][a]["selection"]) == n_grid for a in fit["audit"]),
                "n_validation": len(fit["validation_rows"]),
            }
    return {"outer_fold": 0, "official_grids": True, "roles": out,
            "passed": all(v["selection_len_ok"] for v in out.values())}


def self_test(hgb_grid=None) -> dict:
    """Synthetic-only end-to-end check. Default five-fold uses the smoke HGB grid; one fold uses official grids."""
    smoke = SYNTHETIC_HGB_SMOKE_GRID if hgb_grid is None else hgb_grid
    rep = {"synthetic_only": True, "smoke_hgb_grid": [dict(g) for g in smoke],
           "official_hgb_grid_size": len(HGB_GRID), "official_lr_grid": list(LR_GRID)}
    fake_nat = [f"n{i:03d}" for i in range(100)]
    fake_dir = fake_nat[74:] + [f"d{i:03d}" for i in range(187)]
    outer_fake = build_outer_folds(fake_nat, fake_dir)
    rep["fake_outer_counts"] = outer_fake["totals"]
    records, chain_ids, labels = synthetic_records()
    five = run_five_fold_synthetic(smoke, records, chain_ids, labels)
    full = run_full_grid_one_fold(records, chain_ids, labels)
    outer = synthetic_outer(chain_ids)
    label_mut = outer_label_mutation_check(records, labels, chain_ids, outer)
    feat_mut = outer_feature_mutation_check(records, labels, chain_ids, outer)
    # connectivity on a fitted informed pipeline
    shared = fit_predict_outer_fold([restrict(r, "informed") for r in records], labels, chain_ids, outer, 0,
                                    "shared_masked", "lr")
    conn = informed_connectivity_check(shared["pipeline"], [restrict(records[i], "informed") for i in shared["validation_rows"][:8]])
    edge_records = [
        synthetic_boundary_record(350, "informed", seed=350),
        synthetic_boundary_record(360, "nopeek", seed=360),
    ]
    edge_labels = {a: [False, True] for a in PEEK_ACTIONS}
    edge_masked, edge_mask_audit = mask_action_labels(edge_records, edge_labels, "peek")
    shared_audit_present = all(
        all(item.get("per_inner_fold_prediction_visible_1") for item in c["audit"][a]["selection"])
        and all(item.get("per_inner_fold_prediction_visible_0") for item in c["audit"][a]["selection"])
        for a in PEEK_ACTIONS for c in (shared,)
    )
    rep.update({
        "five_fold": {k: five[k] for k in ("n_combinations", "all_passed", "zero_leak_all_passed", "hgb_grid_size",
                                           "hgb_grid_is_official", "official_hgb_grid_size")},
        "five_fold_zero_leak": five["zero_leak"],
        "full_grid_one_fold": full,
        "label_mutation": label_mut,
        "feature_mutation": feat_mut,
        "informed_connectivity": conn,
        "budget_label_mask": {"labels": edge_masked, "audit": edge_mask_audit},
        "shared_masked_actions": list(shared["actions_peek_masked"]),
        "inner_prediction_audits_present": shared_audit_present,
        "layout_dims": {b["block"]: b["dim"] for b in shared["heads_layout"]},
    })
    dims = rep["layout_dims"]
    rep["passed"] = bool(
        rep["fake_outer_counts"] == list(EXPECTED_OUTER_COUNTS)
        and five["all_passed"] and five["zero_leak_all_passed"]
        and full["passed"] and label_mut["passed"] and feat_mut["passed"] and conn["passed"]
        and edge_masked["peek_handoff"] == [False, None]
        and edge_masked["peek_continue"] == [None, None]
        and edge_masked["peek_repair"] == [None, None]
        and shared_audit_present
        and dims.get("I_peek_static_grid") == 192 and dims.get("I_peek_gripper_grid") == 48
        and dims.get("I_peek_valid_token_mean") == 32
    )
    return rep


# ---------------------------------------------------------------- provenance, threads, precheck

def _git(*args, cwd=None) -> str:
    return subprocess.run(["git", *args], cwd=cwd or ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(root: Path | None = None) -> dict:
    """Stable digest: sorted project-relative paths, per-file SHA256, UTF-8, compact JSON."""
    root = ROOT if root is None else Path(root)
    files = list(CODE_FILES) + list(HELPER_MODULES) + list(TEST_FILES) + [SPEC_PATH, CONFIG_PATH, ASSET_INDEX_PATH]
    files = sorted(set(files))
    entries = []
    for rel in files:
        entries.append({"path": rel, "sha256": _sha256(root / rel)})
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {
        "algorithm": "sha256(utf8(json.dumps([{path, sha256}, ...], sort_keys=True, separators=(',', ':'))))",
        "files": entries,
        "source_digest_sha256": digest,
        "excluded": [PRECHECK_OUT, OLD_PRECHECK_PATH, P3A_PRECHECK_OUT,
                     LEGACY_P2_PRECHECK_PATH, P2_PRECHECK_V2_PATH],
    }


def watched_dirty_paths() -> list:
    return sorted(set(list(CODE_FILES) + list(HELPER_MODULES) + list(TEST_FILES) + [SPEC_PATH, CONFIG_PATH]))


def code_dirty_report(root: Path | None = None) -> dict:
    root = ROOT if root is None else Path(root)
    paths = watched_dirty_paths()
    porcelain = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *paths],
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout
    # untracked gate2 sources even if not yet in the watched list
    extra = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", "scripts/gate2_*.py", "tests/test_gate2_*.py"],
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout
    lines = sorted({ln for ln in (porcelain + "\n" + extra).splitlines() if ln.strip()})
    return {"code_dirty": bool(lines), "detail": lines, "watched": paths}


def thread_audit() -> dict:
    env = {k: os.environ.get(k) for k in THREAD_VARS}
    env_ok = all(env[k] == "1" for k in THREAD_VARS)
    info = None
    actual_ok = False
    err = None
    try:
        from threadpoolctl import threadpool_info
        info = [{"user_api": p.get("user_api"), "internal_api": p.get("internal_api"),
                 "num_threads": p.get("num_threads"), "prefix": p.get("prefix")} for p in threadpool_info()]
        actual_ok = bool(info) and all(int(p["num_threads"]) == 1 for p in info)
    except Exception as exc:
        err = f"{type(exc).__name__}:{exc}"
    return {"env": env, "env_all_one": env_ok, "threadpoolctl": info, "threadpoolctl_error": err,
            "actual_threads_verified_one": actual_ok, "passed": bool(env_ok and actual_ok)}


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


def atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    resolved = path.resolve()
    if resolved == (ROOT / OLD_PRECHECK_PATH).resolve():
        _fail("refusing_to_overwrite_archived_cpu_precheck")
    protected = {(ROOT / rel).resolve() for rel in PROTECTED_PRECHECK_SHA256}
    if resolved in protected:
        _fail("refusing_to_overwrite_protected_precheck")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _base_flags() -> dict:
    return {
        "stage": "gate2_selector_cpu_prep_p1",
        "stop_point": STOP_POINT,
        "synthetic_only_fit": True,
        "real_data_fit": False,
        "real_data_pca": False,
        "real_data_oof": False,
        "real_data_scoring": False,
        "real_observation_npz_read": False,
        "real_label_analysis": False,
        "simulator_started": False,
        "gpu_touched": False,
        "cuda_initialized": False,
        "gate2_started": False,
        "p2_started": False,
    }


def cpu_precheck() -> dict:
    reasons = []
    checks = {}
    stage = "start"

    def check(name, ok, **detail):
        checks[name] = {"passed": bool(ok), **detail}
        if not ok:
            reasons.append(name)

    try:
        stage = "environment"
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            _fail("cuda_visible_devices_not_empty")
        threads = thread_audit()
        check("single_thread", threads["passed"], **threads)

        stage = "provenance"
        spec_sha = _sha256(ROOT / SPEC_PATH)
        cfg_sha = _sha256(ROOT / CONFIG_PATH)
        idx_sha = _sha256(ROOT / ASSET_INDEX_PATH)
        old_sha = _sha256(ROOT / OLD_PRECHECK_PATH)
        check("spec_sha256", spec_sha == SPEC_SHA256, sha256=spec_sha)
        check("config_sha256", cfg_sha == CONFIG_SHA256, sha256=cfg_sha)
        check("asset_index_sha256", idx_sha == ASSET_INDEX_SHA256, sha256=idx_sha)
        check("old_precheck_preserved", old_sha == OLD_PRECHECK_SHA256, sha256=old_sha)
        dirty = code_dirty_report()
        check("code_dirty_false", dirty["code_dirty"] is False, **dirty)
        digest = source_digest()
        check("source_digest_recorded", True, source_digest_sha256=digest["source_digest_sha256"])

        stage = "structure"
        cfg = json.loads((ROOT / CONFIG_PATH).read_text())["sets"]
        outer = build_outer_folds(cfg["natural_ids"], cfg["directed_ids"])
        check("outer_folds", True, totals=outer["totals"], counts_by_stratum=outer["counts_by_stratum"],
              stratum_sizes=outer["stratum_sizes"], n_folds=outer["n_folds"])
        check("union_ids_equal_fold_chains", set(cfg["union_ids"]) == set(outer["fold_of"]), n=len(cfg["union_ids"]))
        inner_rep = {}
        for k in range(N_OUTER):
            inner = build_inner_folds(outer, k)
            inner_rep[str(k)] = {"totals": inner["totals"], "n_train_chains": len(inner["fold_of"])}
        check("inner_folds_exclude_validation", True, per_outer_fold=inner_rep)
        fields = ("key", "chain_id", "t_phys", "in_union", "in_natural", "in_directed_nonoverlap")
        rows = []
        for line in (ROOT / ASSET_INDEX_PATH).read_text().splitlines():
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
              and all(x[2] == list(DIRECT_ACTIONS) + ["peek_handoff"] for x in t_edge if x[1] == 350),
              edges=t_edge)

        stage = "synthetic_self_test"
        st = self_test()
        check("synthetic_self_test", st["passed"], summary={
            "five_fold": st["five_fold"], "full_grid_one_fold": st["full_grid_one_fold"]["passed"],
            "label_mutation": st["label_mutation"], "feature_mutation": st["feature_mutation"],
            "informed_connectivity": st["informed_connectivity"], "zero_leak": st["five_fold_zero_leak"],
        })

        stage = "unit_tests"
        tests = run_unit_tests()
        check("unit_tests", tests["ok"], result=tests)

        stage = "runtime_modules"
        mods = forbidden_runtime_modules()
        check("no_forbidden_runtime_modules", not mods, modules=mods)

        stage = "protected_hashes"
        manifest = json.loads((ROOT / "outputs/gate1b_m1_review/review_manifest.json").read_text())
        protected = manifest["protected_files_sha256"]["after"]
        mism = [p for p, h in protected.items() if _sha256(ROOT / p) != h]
        check("m1_protected_hashes", not mism and len(protected) == 18, n=len(protected), mismatch=mism)
    except FailClosed as exc:
        reasons.append(exc.reason)
        return _failure_report(stage, "FailClosed", exc.reason, reasons, checks)
    except Exception as exc:
        reasons.append(f"{type(exc).__name__}:{exc}")
        return _failure_report(stage, type(exc).__name__, str(exc), reasons, checks)

    digest = source_digest()
    dirty = code_dirty_report()
    rep = {
        **_base_flags(),
        "protocol": PROTOCOL,
        "passed": not reasons and dirty["code_dirty"] is False,
        "code_dirty": dirty["code_dirty"],
        "code_dirty_detail": dirty["detail"],
        "git_revision": _git("rev-parse", "HEAD"),
        "source_digest": digest,
        "source_digest_sha256": digest["source_digest_sha256"],
        "spec_sha256": _sha256(ROOT / SPEC_PATH),
        "config_sha256": _sha256(ROOT / CONFIG_PATH),
        "asset_index_sha256": _sha256(ROOT / ASSET_INDEX_PATH),
        "code_files_sha256": {f: _sha256(ROOT / f) for f in CODE_FILES},
        "test_files_sha256": {f: _sha256(ROOT / f) for f in TEST_FILES},
        "helper_modules": list(HELPER_MODULES),
        "old_precheck": {"path": OLD_PRECHECK_PATH, "sha256": _sha256(ROOT / OLD_PRECHECK_PATH),
                         "preserved": _sha256(ROOT / OLD_PRECHECK_PATH) == OLD_PRECHECK_SHA256},
        "environment": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
                        "threads": thread_audit(),
                        "python": sys.version.split()[0], "numpy": np.__version__,
                        "sklearn": __import__("sklearn").__version__},
        "hgb_finite_check": HGB_FINITE_CHECK,
        "inputs_read": {"config": CONFIG_PATH, "asset_index_fields_only": list(fields),
                        "labels_read": False, "features_read": False, "observation_files_read": False},
        "model_roles": MODEL_ROLES,
        "not_authorized": list(NOT_AUTHORIZED),
        "checks": checks,
        "fail_closed_reasons": reasons,
        "failure_stage": None,
        "failure_type": None,
        "failure_reason": None,
    }
    if dirty["code_dirty"]:
        rep["passed"] = False
        if "code_dirty_false" not in rep["fail_closed_reasons"]:
            rep["fail_closed_reasons"].append("code_dirty_false")
    return rep


def protected_artifact_audit() -> dict:
    """Verify the pinned M1 manifest, its exact protected set and archived reports."""
    manifest_path = ROOT / REVIEW_MANIFEST_PATH
    m1_missing, m1_mismatch = [], []
    report_missing, report_mismatch = [], []
    manifest_sha = _safe_sha(REVIEW_MANIFEST_PATH)
    manifest_sha_match = manifest_sha == REVIEW_MANIFEST_SHA256
    manifest_error = None
    protected = {}
    try:
        if not manifest_sha_match:
            _fail("review_manifest_sha256_mismatch")
        manifest = json.loads(manifest_path.read_text())
        protected = manifest["protected_files_sha256"]["after"]
        if not isinstance(protected, dict) or len(protected) != 18:
            _fail("review_manifest_protected_count_mismatch")
        for rel, expected in protected.items():
            if not isinstance(rel, str) or not isinstance(expected, str):
                _fail("review_manifest_protected_entry_invalid")
            path = ROOT / rel
            if not path.is_file():
                m1_missing.append(rel)
            elif _sha256(path) != expected:
                m1_mismatch.append(rel)
    except Exception as exc:
        manifest_error = f"{type(exc).__name__}:{exc}"
        if not m1_missing:
            m1_missing.append(REVIEW_MANIFEST_PATH)
    for rel, expected in PROTECTED_PRECHECK_SHA256.items():
        path = ROOT / rel
        if not path.is_file():
            report_missing.append(rel)
        elif _sha256(path) != expected:
            report_mismatch.append(rel)
    count_match = isinstance(protected, dict) and len(protected) == 18
    return {
        "passed": manifest_sha_match and count_match and not manifest_error
                   and not m1_missing and not m1_mismatch
                   and not report_missing and not report_mismatch,
        "review_manifest_sha256": manifest_sha,
        "review_manifest_sha256_expected": REVIEW_MANIFEST_SHA256,
        "review_manifest_sha256_match": manifest_sha_match,
        "m1_expected_count": len(protected) if isinstance(protected, dict) else None,
        "m1_count_match": count_match,
        "m1_missing": m1_missing,
        "m1_mismatch": m1_mismatch,
        "precheck_report_missing": report_missing,
        "precheck_report_mismatch": report_mismatch,
        "manifest_error": manifest_error,
    }


def _safe_dirty_report() -> dict:
    try:
        return code_dirty_report()
    except Exception as exc:
        return {"code_dirty": True, "git_error": True,
                "detail": [f"dirty_check_failed:{type(exc).__name__}:{exc}"]}


def _safe_git_head() -> str | None:
    try:
        return _git("rev-parse", "HEAD")
    except Exception:
        return None


def _safe_thread_audit() -> dict:
    try:
        return thread_audit()
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}:{exc}",
                "env": {k: os.environ.get(k) for k in THREAD_VARS},
                "threadpoolctl": None, "actual_threads_verified_one": False}


def _safe_source_digest() -> dict:
    try:
        return source_digest()
    except Exception as exc:
        return {"source_digest_sha256": None, "files": [],
                "error": f"{type(exc).__name__}:{exc}"}


def _p3a_report(reasons, checks, st, tests, dirty=None, digest=None, failure=None) -> dict:
    dirty = _safe_dirty_report() if dirty is None else dirty
    digest = _safe_source_digest() if digest is None else digest
    code_sha = {f: _safe_sha(f) for f in CODE_FILES}
    test_sha = {f: _safe_sha(f) for f in TEST_FILES}
    if failure is None and reasons:
        failure = {"stage": "checks", "type": "FailClosed", "reason": reasons[0]}
    failure = failure or {}
    return {
        "protocol": P3A_PROTOCOL,
        "stop_point": P3A_STOP_POINT,
        "passed": not reasons and dirty.get("code_dirty") is False,
        "fail_closed_reasons": list(reasons),
        "code_dirty": dirty.get("code_dirty"),
        "code_dirty_detail": dirty.get("detail", []),
        "git_revision": _safe_git_head(),
        "source_digest": digest,
        "source_digest_sha256": digest.get("source_digest_sha256"),
        "spec_sha256": _safe_sha(SPEC_PATH),
        "config_sha256": _safe_sha(CONFIG_PATH),
        "asset_index_sha256": _safe_sha(ASSET_INDEX_PATH),
        "code_files_sha256": code_sha,
        "test_files_sha256": test_sha,
        "synthetic_self_test": st,
        "unit_tests": tests,
        "environment": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "threads": _safe_thread_audit(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "inputs_read": {
            "real_atom_json": False,
            "real_chain_json": False,
            "real_candidate_arm_outcomes_csv": False,
            "real_return_npz": False,
            "real_stay_npz": False,
            "real_labels": False,
            "real_features": False,
            "protected_hash_manifest": True,
            "synthetic_records_only": True,
        },
        "flags": {
            "real_data_fit": False,
            "real_data_pca": False,
            "real_data_oof": False,
            "real_data_scoring": False,
            "gpu_touched": False,
            "cuda_initialized": False,
            "gate2_started": False,
        },
        "checks": checks,
        "failure_stage": failure.get("stage"),
        "failure_type": failure.get("type"),
        "failure_reason": failure.get("reason"),
    }


def p3a_precheck() -> dict:
    """Pure-synthetic P3-A gate. It never opens real Gate 1B observation or label files."""
    reasons = []
    checks = {}
    st = {"passed": False, "not_run": True}
    tests = {"ok": False, "not_run": True}
    stage = "environment"
    failure = None
    dirty = None
    digest = None

    def check(name, ok, **detail):
        nonlocal failure
        checks[name] = {"passed": bool(ok), **detail}
        if not ok:
            reasons.append(name)
            if failure is None:
                failure = {"stage": stage, "type": "FailClosed", "reason": name}

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        reason = "cuda_visible_devices_not_empty"
        check(reason, False, value=os.environ.get("CUDA_VISIBLE_DEVICES"))
        return _p3a_report(reasons, checks, st, tests,
                           failure={"stage": stage, "type": "FailClosed", "reason": reason})

    try:
        stage = "environment"
        threads = thread_audit()
        check("single_thread", threads["passed"], **threads)
        stage = "synthetic_self_test"
        st = self_test()
        check("synthetic_self_test", st["passed"], summary=st)
        stage = "unit_tests"
        tests = run_unit_tests()
        check("isolated_unit_tests", tests["ok"], result=tests)
        stage = "runtime_modules"
        mods = forbidden_runtime_modules()
        check("no_forbidden_runtime_modules", not mods, modules=mods)
        stage = "provenance"
        dirty = _safe_dirty_report()
        check("code_dirty_false", dirty["code_dirty"] is False, **dirty)
        digest = _safe_source_digest()
        check("source_digest_recorded", bool(digest.get("source_digest_sha256")),
              source_digest_sha256=digest.get("source_digest_sha256"), error=digest.get("error"))
        spec_sha = _safe_sha(SPEC_PATH)
        config_sha = _safe_sha(CONFIG_PATH)
        asset_index_sha = _safe_sha(ASSET_INDEX_PATH)
        check("spec_sha256", spec_sha == SPEC_SHA256, sha256=spec_sha)
        check("config_sha256", config_sha == CONFIG_SHA256, sha256=config_sha)
        check("asset_index_sha256", asset_index_sha == ASSET_INDEX_SHA256, sha256=asset_index_sha)
        stage = "protected_hashes"
        protected = protected_artifact_audit()
        check("protected_hashes", protected["passed"], **protected)
    except Exception as exc:
        reason = f"{type(exc).__name__}:{exc}"
        reasons.append(reason)
        checks["structured_exception"] = {
            "passed": False, "type": type(exc).__name__, "message": str(exc),
        }
        failure = {"stage": stage, "type": type(exc).__name__, "reason": reason}

    return _p3a_report(reasons, checks, st, tests, dirty=dirty, digest=digest, failure=failure)


def _failure_report(stage, ftype, reason, reasons, checks) -> dict:
    dirty = None
    digest = None
    try:
        dirty = code_dirty_report()
    except Exception as exc:
        dirty = {"code_dirty": True, "detail": [f"dirty_check_failed:{exc}"]}
    try:
        digest = source_digest()
    except Exception as exc:
        digest = {"source_digest_sha256": None, "error": str(exc)}
    rev = None
    try:
        rev = _git("rev-parse", "HEAD")
    except Exception:
        rev = None
    return {
        **_base_flags(),
        "protocol": PROTOCOL,
        "passed": False,
        "code_dirty": None if dirty is None else dirty.get("code_dirty"),
        "git_revision": rev,
        "source_digest_sha256": None if digest is None else digest.get("source_digest_sha256"),
        "spec_sha256": _safe_sha(SPEC_PATH),
        "config_sha256": _safe_sha(CONFIG_PATH),
        "asset_index_sha256": _safe_sha(ASSET_INDEX_PATH),
        "checks": checks,
        "fail_closed_reasons": reasons,
        "failure_stage": stage,
        "failure_type": ftype,
        "failure_reason": reason,
    }


def _safe_sha(rel):
    try:
        return _sha256(ROOT / rel)
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--cpu-precheck", action="store_true")
    g.add_argument("--p3a-precheck", action="store_true")
    args = ap.parse_args(argv)
    if args.p3a_precheck:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            print("refusing: CUDA_VISIBLE_DEVICES must be empty", file=sys.stderr)
            return 2
        try:
            rep = p3a_precheck()
            atomic_write_json(ROOT / P3A_PRECHECK_OUT, rep)
        except Exception as exc:
            print(f"p3a precheck aborted before durable report: {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc()
            return 1
        print(json.dumps({"passed": rep["passed"], "fail_closed_reasons": rep["fail_closed_reasons"],
                          "out": P3A_PRECHECK_OUT, "code_dirty": rep.get("code_dirty"),
                          "git_revision": rep.get("git_revision"),
                          "stop_point": rep.get("stop_point")}, indent=1))
        return 0 if rep.get("passed") else 1
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        print("refusing: CUDA_VISIBLE_DEVICES must be empty", file=sys.stderr)
        return 2
    # numeric libs already imported; env was forced at module import. Re-assert.
    for var in THREAD_VARS:
        os.environ[var] = "1"
    if args.self_test:
        try:
            rep = self_test()
        except Exception as exc:
            print(f"self-test failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc()
            return 1
        rep["forbidden_runtime_modules"] = forbidden_runtime_modules()
        print(json.dumps({k: rep[k] for k in ("passed", "fake_outer_counts", "five_fold", "full_grid_one_fold",
                                              "label_mutation", "feature_mutation", "informed_connectivity",
                                              "forbidden_runtime_modules")}, indent=1, default=str))
        return 0 if rep["passed"] and not rep["forbidden_runtime_modules"] else 1
    try:
        rep = cpu_precheck()
        atomic_write_json(ROOT / PRECHECK_OUT, rep)
    except Exception as exc:
        print(f"p1 cpu-precheck aborted before durable report: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    print(json.dumps({"passed": rep["passed"], "fail_closed_reasons": rep["fail_closed_reasons"],
                      "out": PRECHECK_OUT, "code_dirty": rep.get("code_dirty"),
                      "git_revision": rep.get("git_revision"),
                      "stop_point": rep.get("stop_point")}, indent=1))
    return 0 if rep.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
