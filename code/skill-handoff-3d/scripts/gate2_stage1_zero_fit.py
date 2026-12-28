#!/usr/bin/env python3
"""Gate 2 Stage 1: real-interface Zero-Fit audit for the frozen Train-287 spec.

This entrypoint validates only approved Train-287/M1 files against
docs/gate2_offline_selector_spec_v1.md. It does not fit, score, calibrate,
build PCA/scalers, emit per-arm success rates, create OOF predictions, or start
Gate 2. Existing P2 v2 source-manifest hashes are reused and verified for all
consumed data files without rescanning untouched files; P3-A code/test files
are bound to the signed-off P3-A report.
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
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import gate2_offline_selector as g2  # noqa: E402
import gate2_real_interface_audit as p2  # noqa: E402

PROTOCOL = "gate2-stage1-zero-fit-real-interface-v1"
STOP_POINT = "gate2_stage1_zero_fit_awaiting_review"
SPEC_PATH = "docs/gate2_offline_selector_spec_v1.md"
SPEC_SHA256 = "d7eb708b59a34a34fe98a8faef61d96d9d1e42892f3a2cbd467c633d8e77d427"
P2_REPORT_PATH = "outputs/gate2_selector_cpu_prep/p2_real_interface_precheck_v2.json"
P2_REPORT_SHA256 = "d437b82feab2752a79148090df9ac837f9cd58ffdc45b7de09b782744cbd4117"
P2_SOURCE_DIGEST_SHA256 = "e61f3200141cc4f6b5272ee122c22ef12bf28aeafabc1baeadc21f23f91e29a2"
P2_SOURCE_FILE_COUNT = 2102
P3A_REPORT_PATH = "outputs/gate2_selector_cpu_prep/p3a_synthetic_precheck.json"
P3A_REPORT_SHA256 = "4bceff1496b0ee0c1d131faefa59585fe9c572c9a0626e6cb4edbcf5b9912dfa"
OUT_PATH = "outputs/gate2_selector_cpu_prep/stage1_zero_fit_precheck.json"

CONFIG_PATH = "configs/gate1_train_287.json"
ASSET_INDEX_PATH = "outputs/gate1b_m1_analysis/asset_index.jsonl"
CHAIN_INDEX_PATH = "outputs/gate1b_m1_analysis/chain_index.csv"
LABEL_CSV_PATH = "outputs/gate1b_m1_analysis/candidate_arm_outcomes.csv"
CHAIN_DIR = "outputs/gate1a_287/chains"
NAT_CAND_DIR = "outputs/gate1b_natural_100/candidates"
DIR_CAND_DIR = "outputs/gate1b_directed_187/candidates"
NAT_PEEK_DIR = "outputs/gate1b_natural_100/peek_obs"
DIR_PEEK_DIR = "outputs/gate1b_directed_187/peek_obs"

CODE_PATHS = (
    "scripts/gate2_stage1_zero_fit.py",
    "tests/test_gate2_stage1_zero_fit.py",
    "scripts/gate2_offline_selector.py",
    "scripts/gate2_real_interface_audit.py",
    "tests/test_gate2_offline_selector.py",
    "tests/test_gate2_real_interface.py",
)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
EXPECTED_FOLD_COUNTS = [59, 58, 57, 57, 56]
EXPECTED_SUPPORT = {"main": 871, "sensitivity": 874, "main_natural": 282, "main_directed_nonoverlap": 589}
EXPECTED_DIRECT_MASKED = {"direct_continue": 2, "direct_handoff": 0, "direct_repair": 2}
EXPECTED_PEEK_MASKED = {"peek_continue": 3, "peek_handoff": 2, "peek_repair": 3}
EXPECTED_RAW_DIMS = {
    "history_continuous": 59,
    "prefix_summary_continuous": 11,
    "prefix_summary_counts_continuous": 3,
    "budget_continuous": 3,
    "binary": 22,
}
PUBLIC_KEYS = frozenset({"task_name", "subtask_index", "is_last_subtask", "t_phys", "prefix_blocks"})
RETURN_KEYS = ("I_return_static_grid", "I_return_gripper_grid", "I_return_robot_obs", "I_return_valid_token_mean")
PEEK_KEYS = ("I_peek_static_grid", "I_peek_gripper_grid", "I_peek_valid_token_mean")
EXPECTED_GROUP_KEYS = {
    "nopeek": PUBLIC_KEYS,
    "blind": PUBLIC_KEYS | frozenset(RETURN_KEYS),
    "informed": PUBLIC_KEYS | frozenset(RETURN_KEYS) | frozenset(PEEK_KEYS),
}
FORBIDDEN_MODULES = ("sklearn", "torch", "pybullet", "calvin_env", "calvin_agent", "flower", "pycuda", "cupy")
FORBIDDEN_PATH_TOKENS = (
    "gate_dev", "locked_test", "gate-dev", "locked-test", "calib_100_199",
    "calib_160", "calib_200_299", "calib_300_359", "calib_360",
)


class Stage1Error(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relpath(path: Path, root: Path = ROOT) -> str:
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError as exc:
        raise Stage1Error(f"path_outside_repo:{path}") from exc


def assert_allowed_path(path: Path, root: Path = ROOT) -> str:
    rel = relpath(path, root)
    low = rel.lower()
    if any(tok in low for tok in FORBIDDEN_PATH_TOKENS):
        raise Stage1Error(f"forbidden_input_path:{rel}")
    exact = {
        CONFIG_PATH, ASSET_INDEX_PATH, CHAIN_INDEX_PATH, LABEL_CSV_PATH,
        P2_REPORT_PATH, P3A_REPORT_PATH, SPEC_PATH,
        "docs/gate1b_m1_analysis_errata_v1.md",
        "outputs/gate1b_m1_review/review_manifest.json",
        "outputs/gate1b_m1_review/stay_npz_schema_audit.json",
    }
    if rel in exact:
        return rel
    for prefix, suffix in (
        (CHAIN_DIR, ".json"), (NAT_CAND_DIR, ".json"), (DIR_CAND_DIR, ".json"),
        (NAT_PEEK_DIR, ".npz"), (DIR_PEEK_DIR, ".npz"),
    ):
        if rel.startswith(prefix + "/") and rel.endswith(suffix) and "/../" not in rel:
            return rel
    raise Stage1Error(f"unapproved_input_path:{rel}")


def current_forbidden_modules() -> list[str]:
    return sorted(m for m in sys.modules if m.split(".", 1)[0] in FORBIDDEN_MODULES)


def verify_p2_manifest(report: dict) -> dict[str, str]:
    if report.get("passed") is not True:
        raise Stage1Error("p2_report_not_passed")
    src = report.get("source_digest")
    if not isinstance(src, dict) or src.get("source_digest_sha256") != P2_SOURCE_DIGEST_SHA256:
        raise Stage1Error("p2_source_digest_mismatch")
    files = src.get("files")
    if not isinstance(files, list) or len(files) != P2_SOURCE_FILE_COUNT:
        raise Stage1Error("p2_source_manifest_count_mismatch")
    expected: dict[str, str] = {}
    for entry in files:
        if not isinstance(entry, dict) or type(entry.get("path")) is not str or type(entry.get("sha256")) is not str:
            raise Stage1Error("p2_source_manifest_entry_invalid")
        rel, digest = entry["path"], entry["sha256"]
        if rel in expected or len(digest) != 64:
            raise Stage1Error(f"p2_source_manifest_duplicate_or_bad_hash:{rel}")
        expected[rel] = digest
    if len(expected) != P2_SOURCE_FILE_COUNT:
        raise Stage1Error("p2_source_manifest_unique_count_mismatch")
    return expected


def verify_p3a_report(report: dict) -> dict[str, str]:
    if report.get("passed") is not True:
        raise Stage1Error("p3a_report_not_passed")
    if report.get("code_dirty") is not False:
        raise Stage1Error("p3a_report_code_dirty")
    expected: dict[str, str] = {}
    for bucket in ("code_files_sha256", "test_files_sha256"):
        mapping = report.get(bucket)
        if not isinstance(mapping, dict) or not mapping:
            raise Stage1Error(f"p3a_report_missing_{bucket}")
        for rel, digest in mapping.items():
            if type(rel) is not str or type(digest) is not str or len(digest) != 64:
                raise Stage1Error(f"p3a_report_invalid_hash:{rel}")
            expected[rel] = digest
    return expected


def verify_manifest_file(rel: str, expected: dict[str, str], root: Path = ROOT, *, check_data_allowlist: bool = True) -> str:
    p = Path(root) / rel
    if check_data_allowlist:
        assert_allowed_path(p, root)
    else:
        relpath(p, root)
    if rel not in expected:
        raise Stage1Error(f"file_absent_from_manifest:{rel}")
    actual = sha256_file(p)
    if actual != expected[rel]:
        raise Stage1Error(f"manifest_file_hash_mismatch:{rel}")
    return actual


def stage1_binding(entries: list[dict], p2_digest: str, p3a_sha: str) -> str:
    payload = {
        "p2_source_digest_sha256": p2_digest,
        "p3a_report_sha256": p3a_sha,
        "stage1_files": sorted(entries, key=lambda x: x["path"]),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256_bytes(raw)


def detector_baseline_action(rec: dict) -> str:
    """Frozen detector latched-trigger 2-arm baseline per Spec v1 Section G.1."""
    if rec["t_phys"] == g2.EP_LEN:
        return "direct_handoff"
    summary = g2.prefix_summaries(rec)
    current = float(rec["prefix_blocks"][-1]["detector_score"])
    if not math.isfinite(current):
        raise Stage1Error("non_finite_detector_score")
    return "direct_handoff" if (summary["triggered_before_t0"] or current >= g2.TRIGGER_TAU) else "direct_continue"


def _same_array_or_none(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    return arr_a.dtype == arr_b.dtype and arr_a.shape == arr_b.shape and np.array_equal(arr_a, arr_b)


def inspect_raw_contract(rec: dict, group: str) -> dict:
    if group not in EXPECTED_GROUP_KEYS:
        raise Stage1Error(f"unknown_group:{group}")
    g2.validate_record(rec, group)
    restricted = g2.restrict(rec, group)
    g2.validate_record(restricted, group)
    if set(restricted) != EXPECTED_GROUP_KEYS[group]:
        raise Stage1Error(f"restricted_keys_mismatch:{group}:{sorted(restricted)}")
    blocks = restricted["prefix_blocks"]
    if not blocks or int(blocks[-1]["t_phys"]) != int(restricted["t_phys"]):
        raise Stage1Error(f"prefix_last_block_t_phys_mismatch:{group}")
    last_score = float(blocks[-1]["detector_score"])
    if not math.isfinite(last_score):
        raise Stage1Error(f"prefix_last_detector_score_non_finite:{group}")
    summary = g2.prefix_summaries(restricted)
    raw = g2._raw_blocks(restricted)
    dims = {k: len(raw[k]) for k in EXPECTED_RAW_DIMS}
    if dims != EXPECTED_RAW_DIMS:
        raise Stage1Error(f"raw_dimensions_mismatch:{group}:{dims}")
    for key in ("history_continuous", "prefix_summary_continuous",
                "prefix_summary_counts_continuous", "budget_continuous"):
        vals = raw[key]
        miss = raw[f"{key}_missing"]
        if len(vals) != len(miss):
            raise Stage1Error(f"raw_missing_mask_len_mismatch:{group}:{key}")
        for v, is_miss in zip(vals, miss):
            if not is_miss and not math.isfinite(float(v)):
                raise Stage1Error(f"raw_non_finite_value:{group}:{key}")
    for v in raw["binary"]:
        if float(v) not in (0.0, 1.0):
            raise Stage1Error(f"raw_non_binary_value:{group}:{v}")
    return {
        "group": group,
        "keys": sorted(restricted),
        "prefix_blocks": len(blocks),
        "triggered_before_t0": bool(summary["triggered_before_t0"]),
        "raw_dimensions": dims,
        "legal_missing_cells": sum(
            bool(x)
            for k in (
                "history_continuous_missing",
                "prefix_summary_continuous_missing",
                "prefix_summary_counts_continuous_missing",
                "budget_continuous_missing",
            )
            for x in raw[k]
        ),
    }


def assert_blind_informed_return_parity(informed: dict, blind: dict, key: str) -> None:
    if any(k in blind for k in PEEK_KEYS):
        raise Stage1Error(f"blind_contains_peek_keys:{key}")
    if informed["task_name"] != blind["task_name"] or informed["prefix_blocks"] != blind["prefix_blocks"]:
        raise Stage1Error(f"blind_informed_public_mismatch:{key}")
    for rk in RETURN_KEYS:
        if not _same_array_or_none(informed.get(rk), blind.get(rk)):
            raise Stage1Error(f"blind_informed_return_mismatch:{key}:{rk}")


def fold_report(config_sets: dict, main_rows: list[dict], all_rows: list[dict]) -> dict:
    outer = g2.build_outer_folds(config_sets["natural_ids"], config_sets["directed_ids"])
    if outer["totals"] != EXPECTED_FOLD_COUNTS:
        raise Stage1Error(f"outer_fold_counts_mismatch:{outer['totals']}")
    inner = {}
    for fold in range(g2.N_OUTER):
        split = g2.build_inner_folds(outer, fold)
        validation = {cid for cid, k in outer["fold_of"].items() if k == fold}
        if set(split["fold_of"]) & validation:
            raise Stage1Error(f"inner_fold_contains_outer_validation:{fold}")
        inner[str(fold)] = {
            "training_chains": len(split["fold_of"]),
            "inner_totals": split["totals"],
            "validation_chain_overlap": 0,
        }
    natural_by_fold = {}
    directed_by_fold = {}
    union_main_by_fold = {}
    in_fold_fixed_arm_structure = {}
    for fold in range(g2.N_OUTER):
        nat_rows = [r for r in main_rows if r["in_natural"] and outer["fold_of"].get(r["chain_id"]) == fold]
        dir_rows = [r for r in main_rows if r["in_directed_nonoverlap"] and outer["fold_of"].get(r["chain_id"]) == fold]
        u_main_val = [r for r in main_rows if outer["fold_of"].get(r["chain_id"]) == fold]
        u_main_tr = [r for r in main_rows if outer["fold_of"].get(r["chain_id"]) != fold]
        u_sens_val = [r for r in all_rows if outer["fold_of"].get(r["chain_id"]) == fold]
        u_sens_tr = [r for r in all_rows if outer["fold_of"].get(r["chain_id"]) != fold]
        if not u_main_tr or not u_main_val or not u_sens_tr or not u_sens_val:
            raise Stage1Error(f"empty_outer_fold_split:{fold}")
        natural_by_fold[str(fold)] = {
            "candidate_rows": len(nat_rows),
            "unique_chains": len({r["chain_id"] for r in nat_rows}),
        }
        directed_by_fold[str(fold)] = {
            "candidate_rows": len(dir_rows),
            "unique_chains": len({r["chain_id"] for r in dir_rows}),
        }
        union_main_by_fold[str(fold)] = {
            "candidate_rows": len(u_main_val),
            "unique_chains": len({r["chain_id"] for r in u_main_val}),
        }
        in_fold_fixed_arm_structure[str(fold)] = {
            "main_871_train_rows": len(u_main_tr),
            "main_871_val_rows": len(u_main_val),
            "sensitivity_874_train_rows": len(u_sens_tr),
            "sensitivity_874_val_rows": len(u_sens_val),
            "sensitivity_874_train_t360_fallback_rows": sum(1 for r in u_sens_tr if int(r["t_phys"]) == g2.EP_LEN),
            "sensitivity_874_val_t360_fallback_rows": sum(1 for r in u_sens_val if int(r["t_phys"]) == g2.EP_LEN),
        }
    return {
        "stratum_sizes": outer["stratum_sizes"],
        "outer_chain_counts": outer["totals"],
        "outer_counts_by_stratum": outer["counts_by_stratum"],
        "union_871_by_outer_fold": union_main_by_fold,
        "natural_282_by_outer_fold": natural_by_fold,
        "directed_589_by_outer_fold": directed_by_fold,
        "in_fold_fixed_arm_structure_only": in_fold_fixed_arm_structure,
        "inner_splits": inner,
    }


def canonical_key_sort(candidates: dict[str, dict]) -> list[str]:
    ordered = sorted(
        candidates,
        key=lambda k: (candidates[k]["chain_id"], int(candidates[k]["subtask_index"]), int(candidates[k]["t_phys"]), k),
    )
    if len(ordered) != len(set(ordered)):
        raise Stage1Error("duplicate_candidate_keys")
    return ordered


def run_stage1(root: Path = ROOT, *, require_clean_git: bool = True) -> dict:
    root = Path(root).resolve()
    reasons: list[str] = []
    used_file_hashes: dict[str, str] = {}

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise Stage1Error("cuda_visible_devices_must_be_empty")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise Stage1Error("pythondontwritebytecode_must_be_one")
    if any(os.environ.get(v) != "1" for v in THREAD_VARS):
        raise Stage1Error("numeric_thread_env_not_one")
    threads = g2.thread_audit()
    if not threads.get("passed"):
        raise Stage1Error(f"thread_audit_failed:{threads}")

    # 1. Verify P2 v2 report (data-asset manifest) & P3-A report (current selector code/tests).
    p2_path = root / P2_REPORT_PATH
    assert_allowed_path(p2_path, root)
    if sha256_file(p2_path) != P2_REPORT_SHA256:
        raise Stage1Error("p2_report_sha256_mismatch")
    p2_report = json.loads(p2_path.read_text(encoding="utf-8"))
    p2_manifest = verify_p2_manifest(p2_report)

    p3a_path = root / P3A_REPORT_PATH
    assert_allowed_path(p3a_path, root)
    if sha256_file(p3a_path) != P3A_REPORT_SHA256:
        raise Stage1Error("p3a_report_sha256_mismatch")
    p3a_report = json.loads(p3a_path.read_text(encoding="utf-8"))
    p3a_manifest = verify_p3a_report(p3a_report)

    for rel in (CONFIG_PATH, ASSET_INDEX_PATH, CHAIN_INDEX_PATH, LABEL_CSV_PATH):
        used_file_hashes[rel] = verify_manifest_file(rel, p2_manifest, root, check_data_allowlist=True)
    for rel in ("scripts/gate2_real_interface_audit.py", "tests/test_gate2_real_interface.py"):
        verify_manifest_file(rel, p2_manifest, root, check_data_allowlist=False)
    for rel in ("scripts/gate2_offline_selector.py", "tests/test_gate2_offline_selector.py"):
        verify_manifest_file(rel, p3a_manifest, root, check_data_allowlist=False)

    spec_path = root / SPEC_PATH
    assert_allowed_path(spec_path, root)
    if sha256_file(spec_path) != SPEC_SHA256:
        raise Stage1Error("frozen_stage1_spec_sha256_mismatch")

    protected_audit = None
    if root == ROOT.resolve():
        protected_audit = g2.protected_artifact_audit()
        if not protected_audit.get("passed"):
            raise Stage1Error(f"protected_artifact_audit_failed:{protected_audit}")

    # 2. Validate workset & atoms against P2 manifest.
    cfg = json.loads((root / CONFIG_PATH).read_text(encoding="utf-8"))
    config_sets = cfg.get("sets")
    if not isinstance(config_sets, dict):
        raise Stage1Error("config_sets_missing")
    workset_rep, candidates, disk_atoms, sets_meta = p2.audit_workset(root, p2.EXPECTED_REAL_COUNTS)
    if not workset_rep["passed"]:
        raise Stage1Error("p2_workset_audit_failed")
    for key, disk in disk_atoms.items():
        rel = disk["atom_path"]
        assert_allowed_path(root / rel, root)
        if rel not in p2_manifest or disk["atom_sha256"] != p2_manifest[rel]:
            raise Stage1Error(f"atom_p2_manifest_hash_mismatch:{key}")
        used_file_hashes[rel] = disk["atom_sha256"]
    if len(candidates) != 874 or len(disk_atoms) != 874:
        raise Stage1Error("candidate_universe_not_874")

    # 3. Validate all 287 Train chains (including 6 zero-candidate chains).
    chain_ids = set(sets_meta["union"])
    if len(chain_ids) != 287:
        raise Stage1Error("train_union_chain_count_not_287")
    chain_cache: dict[str, dict] = {}
    for cid in sorted(chain_ids):
        rel = f"{CHAIN_DIR}/{cid}.json"
        assert_allowed_path(root / rel, root)
        raw = (root / rel).read_bytes()
        digest = sha256_bytes(raw)
        if p2_manifest.get(rel) != digest:
            raise Stage1Error(f"chain_p2_manifest_hash_mismatch:{cid}")
        sealed = json.loads(raw.decode("utf-8"))
        if sealed.get("chain_id") != cid:
            raise Stage1Error(f"chain_id_mismatch:{cid}")
        seq = sealed.get("sequence")
        subs = sealed.get("subtasks")
        if not isinstance(seq, list) or not seq or not isinstance(subs, list):
            raise Stage1Error(f"chain_structure_invalid:{cid}")
        chain_cache[cid] = sealed
        used_file_hashes[rel] = digest
    zero_candidate_ids = sorted(chain_ids - {r["chain_id"] for r in candidates.values()})
    if len(zero_candidate_ids) != 6:
        raise Stage1Error(f"zero_candidate_chain_count_mismatch:{len(zero_candidate_ids)}")

    # 4. Canonical key ordering & support counts.
    ordered_keys = canonical_key_sort(candidates)
    ordered_candidates = [candidates[k] for k in ordered_keys]
    support = g2.support_sets(ordered_candidates)
    if support["counts"] != EXPECTED_SUPPORT:
        raise Stage1Error(f"support_counts_mismatch:{support['counts']}")
    main_key_set = {r["key"] for r in support["main"]}

    # 5. Exercise real P3 entry path: build_record, load_obs_npz, validate_record, restrict,
    #    prefix_summaries, _raw_blocks, and latched tau=0.88 baseline action mapping (ZERO outcome rates).
    records_nopeek: list[dict] = []
    records_blind: list[dict] = []
    records_informed: list[dict] = []
    action_counts = {
        "union_874": Counter(),
        "main_871": Counter(),
        "main_natural_282": Counter(),
        "main_directed_nonoverlap_589": Counter(),
    }
    trigger_counts = {
        "union_874": 0,
        "main_871": 0,
        "main_natural_282": 0,
        "main_directed_nonoverlap_589": 0,
    }
    prefix_rows = 0
    raw_rows: Counter = Counter()
    missing_cells: Counter = Counter()
    npz_used: set[str] = set()

    for key in ordered_keys:
        cand = candidates[key]
        cid, si, t0 = cand["chain_id"], int(cand["subtask_index"]), int(cand["t_phys"])
        sealed = chain_cache[cid]
        no = g2.build_record(sealed, si, t0, "nopeek")
        if no["task_name"] != cand.get("task"):
            raise Stage1Error(f"candidate_chain_task_mismatch:{key}")
        no_info = inspect_raw_contract(no, "nopeek")
        records_nopeek.append(no)
        raw_rows["nopeek"] += 1
        missing_cells["nopeek"] += no_info["legal_missing_cells"]
        prefix_rows += 1

        trig = int(no_info["triggered_before_t0"])
        act = detector_baseline_action(no)
        trigger_counts["union_874"] += trig
        action_counts["union_874"][act] += 1
        if key in main_key_set:
            trigger_counts["main_871"] += trig
            action_counts["main_871"][act] += 1
            if cand.get("in_natural"):
                trigger_counts["main_natural_282"] += trig
                action_counts["main_natural_282"][act] += 1
            if cand.get("in_directed_nonoverlap"):
                trigger_counts["main_directed_nonoverlap_589"] += trig
                action_counts["main_directed_nonoverlap_589"][act] += 1

        atom = disk_atoms[key]["atom"]
        sp = atom.get("expansion", {}).get("arms", {}).get("shared_peek_prefix", {})
        if t0 == g2.EP_LEN:
            if sp.get("skipped") is not True or sp.get("peek_obs_files") is not None:
                raise Stage1Error(f"t360_peek_state_invalid:{key}")
            continue
        obs_files = sp.get("peek_obs_files")
        if not isinstance(obs_files, dict) or type(obs_files.get("npz")) is not str:
            raise Stage1Error(f"npz_reference_missing:{key}")
        npz_path = Path(obs_files["npz"])
        if not npz_path.is_absolute():
            npz_path = root / npz_path
        rel = assert_allowed_path(npz_path, root)
        expected_dir = NAT_PEEK_DIR if disk_atoms[key]["source"] == "natural" else DIR_PEEK_DIR
        if rel != f"{expected_dir}/{key}_return.npz" or rel in npz_used:
            raise Stage1Error(f"npz_path_binding_invalid:{key}")
        expected_npz_hash = p2_manifest.get(rel)
        if expected_npz_hash is None:
            raise Stage1Error(f"npz_not_in_p2_manifest:{key}")
        npz_hash = sha256_file(root / rel)
        if npz_hash != expected_npz_hash:
            raise Stage1Error(f"npz_p2_manifest_hash_mismatch:{key}")

        informed = g2.build_record(sealed, si, t0, "informed", root / rel)
        if informed["task_name"] != no["task_name"] or informed["prefix_blocks"] != no["prefix_blocks"]:
            raise Stage1Error(f"peek_public_record_mismatch:{key}")
        blind = g2.restrict(informed, "blind")
        assert_blind_informed_return_parity(informed, blind, key)
        inf_info = inspect_raw_contract(informed, "informed")
        blind_info = inspect_raw_contract(blind, "blind")
        records_informed.append(informed)
        records_blind.append(blind)
        raw_rows["informed"] += 1
        raw_rows["blind"] += 1
        missing_cells["informed"] += inf_info["legal_missing_cells"]
        missing_cells["blind"] += blind_info["legal_missing_cells"]
        npz_used.add(rel)
        used_file_hashes[rel] = npz_hash

    if len(records_nopeek) != 874 or len(records_informed) != 872 or len(records_blind) != 872 or len(npz_used) != 872:
        raise Stage1Error("real_interface_record_or_npz_count_mismatch")

    # 6. Validate label CSV schema, 1-to-1 universe alignment, and public-budget masks.
    #    ZERO per-arm success rates or OOF/baseline scores are computed or emitted.
    label_path = root / LABEL_CSV_PATH
    labels = g2.load_label_csv_universe(label_path, ordered_keys, selected_actions=g2.KNOWN_ACTIONS)
    used_file_hashes[LABEL_CSV_PATH] = verify_manifest_file(LABEL_CSV_PATH, p2_manifest, root, check_data_allowlist=True)
    direct_mask, direct_mask_audit = g2.mask_action_labels(records_nopeek, labels, "direct")
    peek_mask, peek_mask_audit = g2.mask_action_labels(records_nopeek, labels, "peek")
    masked_count = {
        "direct": {a: direct_mask_audit[a]["n_masked"] for a in g2.DIRECT_ACTIONS},
        "peek": {a: peek_mask_audit[a]["n_masked"] for a in g2.PEEK_ACTIONS},
    }
    if masked_count["direct"] != EXPECTED_DIRECT_MASKED:
        raise Stage1Error(f"direct_mask_t360_mismatch:{masked_count['direct']}")
    if masked_count["peek"] != EXPECTED_PEEK_MASKED:
        raise Stage1Error(f"peek_mask_budget_mismatch:{masked_count['peek']}")

    main_keys = [r["key"] for r in support["main"]]
    if len(main_keys) != 871:
        raise Stage1Error("main_support_keys_not_871")
    idx = {key: i for i, key in enumerate(ordered_keys)}
    main_records = [records_nopeek[idx[key]] for key in main_keys]
    main_labels = {a: [labels[a][idx[key]] for key in main_keys] for a in g2.KNOWN_ACTIONS}
    main_direct, main_direct_audit = g2.mask_action_labels(main_records, main_labels, "direct")
    main_peek, main_peek_audit = g2.mask_action_labels(main_records, main_labels, "peek")
    if any(main_direct_audit[a]["n_masked"] != 0 for a in g2.DIRECT_ACTIONS):
        raise Stage1Error("main_direct_has_masked_labels")
    if any(main_peek_audit[a]["n_masked"] != 0 for a in g2.PEEK_ACTIONS):
        raise Stage1Error("main_peek_has_masked_labels")
    del direct_mask, peek_mask, main_direct, main_peek, labels, main_labels

    # 7. Budget & fold structure audits.
    budget_rep = p2.audit_budget_and_masks(candidates, disk_atoms, p2.EXPECTED_REAL_COUNTS)
    if not budget_rep["passed"]:
        raise Stage1Error("budget_mask_audit_failed")
    folds = fold_report(config_sets, list(support["main"]), ordered_candidates)
    if sum(v["candidate_rows"] for v in folds["natural_282_by_outer_fold"].values()) != 282:
        raise Stage1Error("natural_282_fold_rows_do_not_sum")
    if sum(v["candidate_rows"] for v in folds["directed_589_by_outer_fold"].values()) != 589:
        raise Stage1Error("directed_589_fold_rows_do_not_sum")
    if sum(v["candidate_rows"] for v in folds["union_871_by_outer_fold"].values()) != 871:
        raise Stage1Error("union_871_fold_rows_do_not_sum")

    # 8. Path isolation, source bindings, git cleanliness, and zero-fit runtime hygiene.
    accessed_paths = sorted(used_file_hashes)
    forbidden_paths = [rel for rel in accessed_paths if any(tok in rel.lower() for tok in FORBIDDEN_PATH_TOKENS)]
    if forbidden_paths:
        raise Stage1Error(f"protected_evaluation_path_access:{forbidden_paths[:3]}")
    manifest_entries = [{"path": rel, "sha256": used_file_hashes[rel]} for rel in accessed_paths]
    p2_used_binding = sha256_bytes(
        json.dumps(manifest_entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    stage1_files = []
    for rel in (SPEC_PATH, *CODE_PATHS):
        p = root / rel
        if rel == SPEC_PATH:
            assert_allowed_path(p, root)
        else:
            relpath(p, root)
        stage1_files.append({"path": rel, "sha256": sha256_file(p)})
    binding = stage1_binding(stage1_files, P2_SOURCE_DIGEST_SHA256, P3A_REPORT_SHA256)

    git_revision = None
    dirty: list[str] = []
    if require_clean_git:
        dirty_paths = [*CODE_PATHS, SPEC_PATH, CONFIG_PATH]
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", *dirty_paths],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        dirty = [line for line in dirty if line.strip()]
        if dirty:
            raise Stage1Error(f"code_dirty:{dirty}")
        git_revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
        ).stdout.strip()

    modules = current_forbidden_modules()
    if modules:
        raise Stage1Error(f"forbidden_runtime_modules:{modules}")

    return {
        "protocol": PROTOCOL,
        "stage": "stage1_zero_fit_real_interface_audit",
        "stop_point": STOP_POINT,
        "passed": not reasons,
        "fail_closed_reasons": reasons,
        "git_revision": git_revision,
        "code_dirty": bool(dirty),
        "spec_path": SPEC_PATH,
        "spec_sha256": SPEC_SHA256,
        "source_binding_sha256": binding,
        "stage1_source_files": stage1_files,
        "p2_source_reuse": {
            "report_path": P2_REPORT_PATH,
            "report_sha256": P2_REPORT_SHA256,
            "source_digest_sha256": P2_SOURCE_DIGEST_SHA256,
            "source_manifest_file_count": P2_SOURCE_FILE_COUNT,
            "consumed_data_files_verified_against_p2_manifest": len(used_file_hashes),
            "consumed_manifest_entries_sha256": p2_used_binding,
            "full_2102_file_digest_rescanned": False,
            "mismatches": 0,
        },
        "p3a_binding": {
            "report_path": P3A_REPORT_PATH,
            "report_sha256": P3A_REPORT_SHA256,
            "p3a_git_revision": p3a_report.get("git_revision"),
            "p3a_source_digest_sha256": p3a_report.get("source_digest_sha256"),
            "selector_code_and_test_verified": True,
        },
        "protected_artifact_audit": protected_audit,
        "workset": {
            "candidate_count": len(candidates),
            "unique_key_count": len(candidates),
            "canonical_order": "(chain_id, subtask_index, t_phys)",
            "sensitivity_874": support["counts"]["sensitivity"],
            "valid_peek_872": len(records_informed),
            "peek_infeasible_excluded_n": len(candidates) - len(records_informed),
            "main_871": support["counts"]["main"],
            "main_natural_282": support["counts"]["main_natural"],
            "main_directed_nonoverlap_589": support["counts"]["main_directed_nonoverlap"],
            "train_chains": len(chain_ids),
            "zero_candidate_chains": len(zero_candidate_ids),
        },
        "records": {
            "nopeek": len(records_nopeek),
            "blind": len(records_blind),
            "informed": len(records_informed),
            "npz_loaded_via_build_record": len(npz_used),
            "npz_allow_pickle": False,
            "blind_informed_return_bitwise_parity_verified": len(records_informed),
            "blind_peek_keys_absent_verified": len(records_blind),
        },
        "labels": {
            "csv_path": LABEL_CSV_PATH,
            "fields_read": list(g2.CSV_LABEL_COLUMNS),
            "universe_keys": len(ordered_keys),
            "actions_validated": list(g2.KNOWN_ACTIONS),
            "label_values_parsed_for_schema_and_mask_validation": True,
            "label_values_used_for_scoring_or_rate_reporting": False,
            "per_arm_success_rates_emitted": False,
            "sensitivity_public_budget_masked_cells": masked_count,
            "main_871_masked_cells": {"direct": 0, "peek": 0},
        },
        "folds": folds,
        "detector_baseline": {
            "tau_final": g2.TRIGGER_TAU,
            "rule": "t_phys==360 -> direct_handoff; else triggered_before_t0 or detector_score>=0.88 -> direct_handoff; else direct_continue",
            "triggered_before_t0_definition": "any prefix block with t_phys < t0 and detector_score >= 0.88",
            "triggered_before_t0_counts": trigger_counts,
            "action_counts_structure_only": {k: dict(sorted(v.items())) for k, v in action_counts.items()},
            "baseline_success_rates_emitted": False,
        },
        "feature_structure_only": {
            "prefix_summary_rows": prefix_rows,
            "raw_block_rows": dict(sorted(raw_rows.items())),
            "raw_dimensions_per_group_verified": dict(EXPECTED_RAW_DIMS),
            "legal_missing_cells_by_group": dict(sorted(missing_cells.items())),
            "non_missing_values_all_finite": True,
            "scaler_constructed": False,
            "pca_constructed": False,
            "model_matrix_constructed": False,
        },
        "budget_masks": {
            "t350_count": budget_rep["counts"]["t_eq_350"],
            "t360_count": budget_rep["counts"]["t_eq_360"],
            "t360_legal_actions": g2.legal_actions(360, "six"),
            "t350_legal_actions": g2.legal_actions(350, "six"),
            "source_fields": ["t_phys"],
        },
        "protected_evaluation_isolation": {
            "gate_dev_locked_test_files_opened": 0,
            "forbidden_path_matches": forbidden_paths,
            "strict_path_allowlist_passed": True,
            "chain_id_set_intersection": "not_computed_protected_id_inventories_not_opened",
        },
        "runtime": {
            "startup_env": STARTUP_ENV,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "pythondontwritebytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "thread_env": {k: os.environ.get(k) for k in THREAD_VARS},
            "thread_audit": threads,
            "forbidden_modules": modules,
            "sklearn_imported": False,
        },
        "flags": {
            "real_data_fit": False,
            "real_data_pca": False,
            "real_data_oof": False,
            "real_data_scoring": False,
            "real_label_analysis": False,
            "real_label_values_parsed": True,
            "real_observation_npz_read": True,
            "gpu_touched": False,
            "cuda_initialized": False,
            "simulator_started": False,
            "gate2_started": False,
            "stage1_started": True,
        },
        "checks": {
            "p2_manifest_binding": True,
            "p3a_code_binding": True,
            "protected_artifact_audit": True if protected_audit is None else bool(protected_audit.get("passed")),
            "workset_874_872_871_282_589": True,
            "folds_59_58_57_57_56": True,
            "all_287_chains_and_zero_candidate_six": True,
            "record_build_validate_restrict": True,
            "blind_informed_return_parity": True,
            "npz_872_strict_loader": True,
            "labels_schema_and_budget_masks": True,
            "raw_blocks_and_prefix_summaries": True,
            "detector_tau_0_88_latched": True,
            "path_isolation": True,
            "zero_fit_runtime": True,
            "code_dirty_false": not dirty,
        },
    }


def synthetic_self_test() -> dict:
    rec = g2.synthetic_boundary_record(350, "informed")
    g2.validate_record(rec, "informed")
    rec_info = inspect_raw_contract(rec, "informed")
    blind = g2.restrict(rec, "blind")
    assert_blind_informed_return_parity(rec, blind, "synthetic_t350")
    inspect_raw_contract(blind, "blind")
    if rec_info["raw_dimensions"] != EXPECTED_RAW_DIMS or detector_baseline_action(rec) not in ("direct_continue", "direct_handoff"):
        raise Stage1Error("synthetic_contract_failed")
    t360 = g2.synthetic_boundary_record(360, "nopeek")
    if detector_baseline_action(t360) != "direct_handoff" or g2.legal_actions(360, "six") != ["direct_handoff"]:
        raise Stage1Error("synthetic_t360_mask_failed")
    latched = g2.synthetic_boundary_record(30, "nopeek")
    latched["prefix_blocks"][0]["detector_score"] = 0.90
    latched["prefix_blocks"][-1]["detector_score"] = 0.10
    if detector_baseline_action(latched) != "direct_handoff":
        raise Stage1Error("synthetic_latched_trigger_failed")
    return {
        "passed": True,
        "synthetic_only": True,
        "t350": rec_info,
        "t360_action": "direct_handoff",
        "latched_trigger_action": "direct_handoff",
    }


def atomic_write_new(path: Path, payload: dict) -> None:
    path = Path(path)
    if path.exists():
        raise Stage1Error(f"refusing_to_overwrite_stage1_report:{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--zero-fit-precheck", action="store_true")
    args = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        print("refusing: CUDA_VISIBLE_DEVICES must be empty", file=sys.stderr)
        return 2
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        print("refusing: PYTHONDONTWRITEBYTECODE must be 1", file=sys.stderr)
        return 2
    for var in THREAD_VARS:
        os.environ[var] = "1"
    if args.self_test:
        try:
            report = synthetic_self_test()
            report["forbidden_modules"] = current_forbidden_modules()
            report["passed"] = report["passed"] and not report["forbidden_modules"]
        except Exception as exc:
            report = {"passed": False, "synthetic_only": True, "error": f"{type(exc).__name__}:{exc}"}
        print(json.dumps(report, indent=1, sort_keys=True, default=str))
        return 0 if report.get("passed") else 1
    try:
        report = run_stage1()
        atomic_write_new(ROOT / OUT_PATH, report)
    except Exception as exc:
        print(f"stage1 aborted before report: {type(exc).__name__}:{exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "out": OUT_PATH,
                "stop_point": report["stop_point"],
                "git_revision": report["git_revision"],
                "fail_closed_reasons": report["fail_closed_reasons"],
            },
            indent=1,
        )
    )
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
