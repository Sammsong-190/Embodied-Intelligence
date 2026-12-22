#!/usr/bin/env python3
"""Gate 2 P2 real-data read-only interface precheck (pure CPU, zero fitting/PCA/scoring).

Strictly implements P2 read-only structural and integrity checks over approved Gate 1A/1B/M1
assets without calling StandardScaler.fit, PCA.fit, any model fitting, prediction, scoring,
OOF, CV, bootstrap, calibration, new feature extraction, GPU/CUDA, simulator, or FLOWER.

Never imports sklearn, torch, pybullet, calvin_env, calvin_agent, or flower.
Never modifies real atoms, NPZ files, M1 outputs, frozen spec, protocol docs, logs, or
archived cpu_precheck.json / p1_cpu_precheck.json reports.
"""
from __future__ import annotations

import os

# Capture startup environment BEFORE any adjustment.
STARTUP_ENV = {
    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
    "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
}

# Force single-threaded numeric libraries BEFORE numpy import (never touch CUDA_VISIBLE_DEVICES).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import gate2_offline_selector as g2  # noqa: E402

PROTOCOL = "gate2-real-interface-precheck-p2"
STOP_POINT = "gate2_real_interface_precheck_complete_awaiting_review"

P1_SOURCE_COMMIT = "9ffa38daa27d3442226de76030f491882155e00c"
P1_REPORT_COMMIT = "68ab73dc2858c54ef062b59c65a6e58c4d40bc26"
FROZEN_SPEC_COMMIT = "88f3c9200e3d48f7f3d9722313e08be3b52d1456"

P2_SCRIPT_PATH = "scripts/gate2_real_interface_audit.py"
P2_TEST_PATH = "tests/test_gate2_real_interface.py"
P1_SCRIPT_PATH = "scripts/gate2_offline_selector.py"
P1_TEST_PATH = "tests/test_gate2_offline_selector.py"
SPEC_PATH = g2.SPEC_PATH
SPEC_SHA256 = g2.SPEC_SHA256
CONFIG_PATH = g2.CONFIG_PATH
CONFIG_SHA256 = g2.CONFIG_SHA256
ASSET_INDEX_PATH = g2.ASSET_INDEX_PATH
ASSET_INDEX_SHA256 = g2.ASSET_INDEX_SHA256
CSV_OUTCOMES_PATH = "outputs/gate1b_m1_analysis/candidate_arm_outcomes.csv"
CHAIN_INDEX_PATH = "outputs/gate1b_m1_analysis/chain_index.csv"
REVIEW_MANIFEST_PATH = "outputs/gate1b_m1_review/review_manifest.json"
OLD_PRECHECK_PATH = g2.OLD_PRECHECK_PATH
OLD_PRECHECK_SHA256 = g2.OLD_PRECHECK_SHA256
P1_PRECHECK_PATH = "outputs/gate2_selector_cpu_prep/p1_cpu_precheck.json"
P1_PRECHECK_SHA256 = "b5aad5f9dcdb024c8fc017319715c7135f7f695de93c871a123564d9664f3b1c"
LEGACY_P2_OUT_PATH = "outputs/gate2_selector_cpu_prep/p2_real_interface_precheck.json"
P2_OUT_PATH = "outputs/gate2_selector_cpu_prep/p2_real_interface_precheck_v2.json"

NAT_CAND_DIR = "outputs/gate1b_natural_100/candidates"
DIR_CAND_DIR = "outputs/gate1b_directed_187/candidates"
NAT_PEEK_DIR = "outputs/gate1b_natural_100/peek_obs"
DIR_PEEK_DIR = "outputs/gate1b_directed_187/peek_obs"
GATE1A_CHAINS_DIR = "outputs/gate1a_287/chains"

SOURCE_DIGEST_STATIC_FILES = tuple(sorted((
    CONFIG_PATH,
    SPEC_PATH,
    ASSET_INDEX_PATH,
    CSV_OUTCOMES_PATH,
    CHAIN_INDEX_PATH,
    P2_SCRIPT_PATH,
    P1_SCRIPT_PATH,
    P1_TEST_PATH,
    P2_TEST_PATH,
)))
# Kept as a public compatibility name for synthetic callers. Real runs use the
# discovered input manifest below so every file actually read or scanned is bound.
SOURCE_DIGEST_FILES = SOURCE_DIGEST_STATIC_FILES

SOURCE_DIGEST_DATA_GLOBS = (
    GATE1A_CHAINS_DIR + "/*.json",
    NAT_CAND_DIR + "/*.json",
    DIR_CAND_DIR + "/*.json",
    NAT_PEEK_DIR + "/*.npz",
    DIR_PEEK_DIR + "/*.npz",
)

EXPECTED_PROTECTED_EXTRA = {
    "docs/gate1_4_protocol_v1.md": "0a4da34090c161d44a4983506e1bb4f400c791632e86a42203dfb3fb58b42311",
    "docs/gate1b_execution_spec_v1.md": "9f70a4eb03c4c4575baf2561f4531edfb48857bef0bb318331db837a2fb7132c",
    "docs/gate1b_m1_analysis_errata_v1.md": "1b5b4c29ecf5fdb737c0017813c4ff15b3a6ffac795f758323fd057a8b2e29ad",
    "docs/gate2_offline_selector_spec_draft_v1.md": SPEC_SHA256,
    "configs/gate1_train_287.json": CONFIG_SHA256,
    "outputs/gate1b_m1_review/review_manifest.json": "37e4315935491685feee502b14f17db02fea7d12db6aaed92ebcdf1c081636bc",
    "outputs/gate1b_m1_review/stay_npz_schema_audit.json": "fb9cd5e3fbf78fb895d678372bae9e91c252103ed2ba625d2512b02fb94bf932",
    "outputs/gate2_selector_cpu_prep/cpu_precheck.json": OLD_PRECHECK_SHA256,
    "outputs/gate2_selector_cpu_prep/p1_cpu_precheck.json": P1_PRECHECK_SHA256,
    "scripts/gate2_offline_selector.py": "b643c940521bd9d14139dbb258eb293ebc269e896225ac1f6ed9725091782c0d",
    "tests/test_gate2_offline_selector.py": "56aba659225d3379afeda58955490126dfc3129b557726215a40d499e913f66a",
}

EXPECTED_REAL_COUNTS = {
    "union_chains": 287,
    "natural_chains": 100,
    "directed_full_chains": 213,
    "directed_nonoverlap_chains": 187,
    "natural_only_chains": 74,
    "overlap_chains": 26,
    "directed_only_chains": 187,
    "unique_candidates": 874,
    "natural_candidates": 283,
    "directed_nonoverlap_candidates": 591,
    "main_support": 871,
    "sensitivity_support": 874,
    "main_natural": 282,
    "main_directed_nonoverlap": 589,
    "arm_outcome_rows": 5244,
    "t_eq_350": 1,
    "t_eq_360": 2,
    "expected_valid_peek": 872,
}

SELECTOR_NPZ_KEYS = tuple(g2.RETURN_KEYS + g2.PEEK_KEYS)
FORBIDDEN_SELECTOR_SAMPLE_KEYS = (
    "oracle_last", "oracle_steps", "oracle_before_peek", "oracle_at_apex", "oracle_after_return",
    "failure_mode", "first_failure_subtask", "ff_stratum", "candidate_after_first_failure",
    "local_joint_ok", "cur_ok_at_handoff", "next_ok_at_handoff", "arm_status",
    "cost_arm_total_steps", "cost_peek_steps", "wall_seconds", "collection_wall_seconds",
    "I_peek_robot_obs", "I_peek.ee_pos", "I_return.ee_pos", "ee_pos",
    "tcp_return_error_mm", "tcp_return_orn_error_rad",
    "max_block_drift_mm", "max_block_orn_drift_rad",
    "contact_changed", "grasp_retained",
    "rgb_static_sha256", "rgb_gripper_sha256", "rgb_static", "rgb_gripper",
    "history_rgb", "history_visual_tensor", "flower_hidden_state", "hidden_state",
    "command_bits", "command_bits_sha256",
    "chain_id", "atom_path", "atom_sha256", "gate1a_sha256", "lineage_group",
)

FORBIDDEN_PATH_TOKENS = (
    "gate_dev",
    "locked_test",
    "calib_100_199",
    "calib_200_299",
    "calib_300_359",
    "calib_360",
    "calib_160",
)

FORBIDDEN_P2_MODULES = (
    "torch",
    "pybullet",
    "calvin_env",
    "calvin_agent",
    "flower",
    "pycuda",
    "cupy",
    "sklearn",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_sha(path: Path) -> str | None:
    try:
        return _sha256(path)
    except Exception:
        return None


def _git(*args, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _rel_str(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _assert_approved_data_path(path: Path, root: Path, allowed_prefixes: tuple[str, ...]) -> Path:
    resolved_root = root.resolve()
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise g2.FailClosed(f"path_outside_root:{path}") from exc
    low = rel.lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise g2.FailClosed(f"forbidden_path_token:{tok}:{rel}")
    if low.startswith("logs/") or "/logs/" in low:
        raise g2.FailClosed(f"forbidden_log_input:{rel}")
    if not any(rel == pref or rel.startswith(pref + "/") for pref in allowed_prefixes):
        raise g2.FailClosed(f"unapproved_read_path:{rel}")
    return resolved


def _resolve_repo_or_abs_path(raw: str, root: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return root / p


def _strict_int_str(raw: str, name: str) -> int:
    if not isinstance(raw, str) or raw == "" or raw.strip() != raw:
        raise g2.FailClosed(f"invalid_int_text:{name}:{raw!r}")
    try:
        val = int(raw)
    except ValueError as exc:
        raise g2.FailClosed(f"invalid_int_text:{name}:{raw!r}") from exc
    if str(val) != raw:
        raise g2.FailClosed(f"non_canonical_int_text:{name}:{raw!r}")
    return val


def _strict_bool_str(raw: str, name: str) -> bool:
    if raw == "True":
        return True
    if raw == "False":
        return False
    raise g2.FailClosed(f"invalid_bool_text:{name}:{raw!r}")


def _forbidden_p2_runtime_modules() -> list[str]:
    return sorted(m for m in sys.modules if m.split(".")[0] in FORBIDDEN_P2_MODULES)


def _p2_base_flags() -> dict:
    return {
        "stage": "gate2_real_interface_precheck_p2",
        "protocol": PROTOCOL,
        "stop_point": STOP_POINT,
        "real_data_fit": False,
        "real_data_pca": False,
        "real_data_oof": False,
        "real_data_scoring": False,
        "scaler_constructed": False,
        "pca_constructed": False,
        "model_matrix_constructed": False,
        "new_feature_extraction": False,
        "calibration_run": False,
        "bootstrap_run": False,
        "simulator_started": False,
        "gpu_touched": False,
        "cuda_initialized": False,
        "gate2_started": False,
        "p2_started": True,
    }


def discover_source_digest_files(root: Path = ROOT) -> tuple[str, ...]:
    """Return a deterministic manifest of code and every P2 data file read or scanned."""
    root = Path(root)
    files = set(SOURCE_DIGEST_STATIC_FILES)
    for pattern in SOURCE_DIGEST_DATA_GLOBS:
        matches = sorted(root.glob(pattern))
        directory = pattern.rsplit("/", 1)[0]
        parent = (root / directory).resolve()
        if not parent.is_dir():
            raise g2.FailClosed(f"source_digest_input_dir_missing:{directory}")
        for path in matches:
            if not path.is_file():
                raise g2.FailClosed(f"source_digest_input_not_file:{_rel_str(path, root)}")
            files.add(_rel_str(path, root))
    return tuple(sorted(files))


def compute_source_digest(root: Path = ROOT, files: tuple[str, ...] | None = None) -> dict:
    root = Path(root)
    resolved_files = discover_source_digest_files(root) if files is None else tuple(files)
    sorted_files = sorted(set(resolved_files))
    entries = []
    for rel in sorted_files:
        p = root / rel
        if not p.is_file():
            raise g2.FailClosed(f"source_digest_file_missing:{rel}")
        entries.append({"path": rel, "sha256": _sha256(p)})
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {
        "algorithm": "sha256(utf8(json.dumps([{path, sha256}, ...], sort_keys=True, separators=(',', ':'))))",
        "files": entries,
        "source_digest_sha256": digest,
        "excluded": [P2_OUT_PATH, LEGACY_P2_OUT_PATH, P1_PRECHECK_PATH, OLD_PRECHECK_PATH],
    }


def build_expected_protected_map(root: Path = ROOT) -> dict[str, str]:
    root = Path(root)
    expected: dict[str, str] = {}
    rm_path = root / REVIEW_MANIFEST_PATH
    if not rm_path.is_file():
        raise g2.FailClosed(f"review_manifest_missing:{REVIEW_MANIFEST_PATH}")
    rm = json.loads(rm_path.read_text(encoding="utf-8"))
    after = rm.get("protected_files_sha256", {}).get("after")
    if not isinstance(after, dict) or not after:
        raise g2.FailClosed("review_manifest_protected_after_missing")
    for rel, sha in after.items():
        expected[rel] = sha
    for rel, sha in EXPECTED_PROTECTED_EXTRA.items():
        if rel in expected and expected[rel] != sha:
            raise g2.FailClosed(f"protected_baseline_conflict:{rel}")
        expected[rel] = sha
    return dict(sorted(expected.items()))


def snapshot_protected_assets(root: Path, expected_map: dict[str, str]) -> dict:
    root = Path(root)
    actual: dict[str, str | None] = {}
    missing: list[str] = []
    mismatches: list[dict] = []
    for rel in sorted(expected_map):
        p = root / rel
        if not p.is_file():
            actual[rel] = None
            missing.append(rel)
            continue
        h = _sha256(p)
        actual[rel] = h
        if h != expected_map[rel]:
            mismatches.append({"path": rel, "expected": expected_map[rel], "actual": h})
    return {
        "count": len(expected_map),
        "hashes": actual,
        "missing": missing,
        "mismatches": mismatches,
        "passed": (not missing and not mismatches),
    }


def code_dirty_report(root: Path = ROOT) -> dict:
    root = Path(root)
    watched = sorted(set((
        P2_SCRIPT_PATH,
        P2_TEST_PATH,
        P1_SCRIPT_PATH,
        P1_TEST_PATH,
        SPEC_PATH,
        CONFIG_PATH,
    )))
    porcelain = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *watched],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    extra = subprocess.run(
        [
            "git", "status", "--porcelain", "--untracked-files=all", "--",
            "scripts/*gate2*.py", "tests/*gate2*.py",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    ).stdout
    lines = sorted({ln for ln in (porcelain + "\n" + extra).splitlines() if ln.strip()})
    return {"code_dirty": bool(lines), "detail": lines, "watched": watched}


def atomic_write_p2_report(
    path: Path,
    payload: dict,
    root: Path = ROOT,
    protected_rel_paths: tuple[str, ...] = (OLD_PRECHECK_PATH, P1_PRECHECK_PATH, LEGACY_P2_OUT_PATH),
) -> None:
    path = Path(path)
    resolved = path.resolve()
    for rel in protected_rel_paths:
        if resolved == (Path(root) / rel).resolve():
            raise g2.FailClosed(f"refusing_to_overwrite_protected_report:{rel}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------- Section 4: Workset

def _pop_count_entry(recs: list[dict]) -> dict:
    tuples = {(r["chain_id"], r["subtask_index"], r["t_phys"]) for r in recs}
    chains = {r["chain_id"] for r in recs}
    return {
        "candidate_count": len(recs),
        "unique_key_count": len(tuples),
        "chain_count": len(chains),
    }


def audit_workset(root: Path, expected_counts: dict | None = EXPECTED_REAL_COUNTS) -> tuple[dict, dict, dict, dict]:
    """Validate config sets, chain_index.csv, asset_index.jsonl, and disk atom files."""
    root = Path(root)
    anomalies: dict[str, list] = defaultdict(list)
    read_counts: Counter = Counter()

    cfg_path = _assert_approved_data_path(root / CONFIG_PATH, root, (CONFIG_PATH,))
    if not cfg_path.is_file():
        raise g2.FailClosed(f"missing_file:{CONFIG_PATH}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    read_counts["config"] += 1

    sets_obj = cfg.get("sets")
    if not isinstance(sets_obj, dict):
        raise g2.FailClosed("config_sets_missing")
    nat_ids = sets_obj.get("natural_ids")
    dir_ids = sets_obj.get("directed_ids")
    union_ids = sets_obj.get("union_ids")
    if not (isinstance(nat_ids, list) and isinstance(dir_ids, list) and isinstance(union_ids, list)):
        raise g2.FailClosed("config_id_lists_invalid")

    if len(nat_ids) != len(set(nat_ids)):
        anomalies["config_duplicate_natural_ids"].append(len(nat_ids) - len(set(nat_ids)))
    if len(dir_ids) != len(set(dir_ids)):
        anomalies["config_duplicate_directed_ids"].append(len(dir_ids) - len(set(dir_ids)))
    if len(union_ids) != len(set(union_ids)):
        anomalies["config_duplicate_union_ids"].append(len(union_ids) - len(set(union_ids)))

    nat_set = set(nat_ids)
    dir_set = set(dir_ids)
    union_set = set(union_ids)
    if (nat_set | dir_set) != union_set:
        anomalies["config_union_mismatch"].append({
            "union_minus_nat_or_dir": sorted(union_set - (nat_set | dir_set))[:10],
            "nat_or_dir_minus_union": sorted((nat_set | dir_set) - union_set)[:10],
        })

    nat_only_set = nat_set - dir_set
    overlap_set = nat_set & dir_set
    dir_only_set = dir_set - nat_set  # directed non-overlap

    # Scan disk atom files in natural_100 and directed_187
    nat_dir = _assert_approved_data_path(root / NAT_CAND_DIR, root, (NAT_CAND_DIR,))
    dir_dir = _assert_approved_data_path(root / DIR_CAND_DIR, root, (DIR_CAND_DIR,))
    if not nat_dir.is_dir():
        raise g2.FailClosed(f"missing_dir:{NAT_CAND_DIR}")
    if not dir_dir.is_dir():
        raise g2.FailClosed(f"missing_dir:{DIR_CAND_DIR}")

    disk_atoms_by_key: dict[str, dict] = {}
    disk_tuple_to_paths: dict[tuple, list[str]] = defaultdict(list)
    nat_indices: list[int] = []
    dir_indices: list[int] = []
    atom_metadata_presence: dict[str, Counter] = {
        "natural": Counter(),
        "directed_nonoverlap": Counter(),
    }

    for source_tag, cand_dir in (("natural", nat_dir), ("directed_nonoverlap", dir_dir)):
        for fp in sorted(cand_dir.glob("*.json")):
            _assert_approved_data_path(fp, root, (NAT_CAND_DIR, DIR_CAND_DIR))
            rel = _rel_str(fp, root)
            raw_bytes = fp.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            atom = json.loads(raw_bytes.decode("utf-8"))
            read_counts["natural_atoms" if source_tag == "natural" else "directed_atoms"] += 1

            cand = atom.get("candidate")
            if not isinstance(cand, dict):
                anomalies["atom_missing_candidate_dict"].append(rel)
                continue
            cid_top = atom.get("chain_id")
            cid = cand.get("chain_id")
            si = cand.get("subtask_index")
            t_phys = cand.get("t_phys")
            if cid_top != cid or type(cid) is not str or not cid:
                anomalies["atom_chain_id_mismatch"].append(rel)
                continue
            if type(si) is not int or type(t_phys) is not int:
                anomalies["atom_invalid_subtask_or_t_phys"].append(rel)
                continue

            if "t_det" not in cand or type(cand.get("t_det")) is not int or cand.get("t_det") != t_phys:
                anomalies["atom_t_det_mismatch"].append({
                    "key": f"{cid}_s{si}_t{t_phys}",
                    "t_phys": t_phys,
                    "t_det": cand.get("t_det"),
                    "path": rel,
                })

            key = f"{cid}_s{si}_t{t_phys}"
            tup = (cid, si, t_phys)
            if fp.name != f"{key}.json":
                anomalies["atom_filename_key_mismatch"].append({"path": rel, "expected_name": f"{key}.json"})

            if cid not in union_set:
                anomalies["chain_id_not_in_config"].append({"key": key, "chain_id": cid, "path": rel})

            if source_tag == "natural":
                if cid not in nat_set:
                    anomalies["natural_directed_cross_contamination"].append({
                        "source": "natural_dir", "key": key, "chain_id": cid, "path": rel,
                    })
                n_idx = cand.get("natural_candidate_index")
                if type(n_idx) is not int or n_idx < 0:
                    anomalies["missing_or_invalid_natural_index"].append({"key": key, "value": n_idx})
                else:
                    nat_indices.append(n_idx)
                if "directed_candidate_index" in cand and cand["directed_candidate_index"] is not None:
                    anomalies["natural_directed_cross_contamination"].append({
                        "source": "natural_has_directed_index", "key": key,
                    })
                if "directed_candidate_index" in atom and atom["directed_candidate_index"] is not None:
                    anomalies["natural_directed_cross_contamination"].append({
                        "source": "natural_top_has_directed_index", "key": key,
                    })
            else:
                if cid not in dir_only_set:
                    anomalies["natural_directed_cross_contamination"].append({
                        "source": "directed_nonoverlap_dir", "key": key, "chain_id": cid, "path": rel,
                    })
                d_idx_cand = cand.get("directed_candidate_index")
                d_idx_top = atom.get("directed_candidate_index")
                if type(d_idx_cand) is not int or d_idx_cand < 0:
                    anomalies["missing_or_invalid_directed_index"].append({"key": key, "value": d_idx_cand})
                elif d_idx_top is not None and d_idx_top != d_idx_cand:
                    anomalies["directed_index_top_cand_mismatch"].append({
                        "key": key, "top": d_idx_top, "cand": d_idx_cand,
                    })
                else:
                    dir_indices.append(d_idx_cand)
                if "natural_candidate_index" in cand and cand["natural_candidate_index"] is not None:
                    anomalies["natural_directed_cross_contamination"].append({
                        "source": "directed_has_natural_index", "key": key,
                    })

            disk_tuple_to_paths[tup].append(rel)
            if len(disk_tuple_to_paths[tup]) > 1:
                anomalies["multiple_atom_files_per_candidate"].append({
                    "key": key, "paths": list(disk_tuple_to_paths[tup]),
                })
                continue

            if key in disk_atoms_by_key:
                anomalies["duplicate_disk_candidate_key"].append(key)
                continue

            disk_atoms_by_key[key] = {
                "key": key,
                "tuple": tup,
                "source": source_tag,
                "atom_path": rel,
                "atom_sha256": sha,
                "atom": atom,
            }

    # Candidate index continuity checks (0..N-1 without gaps or duplicates)
    if sorted(nat_indices) != list(range(len(nat_indices))):
        anomalies["non_continuous_natural_candidate_index"].append({
            "count": len(nat_indices),
            "unique": len(set(nat_indices)),
            "min": min(nat_indices) if nat_indices else None,
            "max": max(nat_indices) if nat_indices else None,
        })
    if sorted(dir_indices) != list(range(len(dir_indices))):
        anomalies["non_continuous_directed_candidate_index"].append({
            "count": len(dir_indices),
            "unique": len(set(dir_indices)),
            "min": min(dir_indices) if dir_indices else None,
            "max": max(dir_indices) if dir_indices else None,
        })

    # Load asset_index.jsonl
    idx_path = _assert_approved_data_path(root / ASSET_INDEX_PATH, root, (ASSET_INDEX_PATH,))
    if not idx_path.is_file():
        raise g2.FailClosed(f"missing_file:{ASSET_INDEX_PATH}")
    read_counts["asset_index"] += 1

    candidates_by_key: dict[str, dict] = {}
    seen_index_tuples: set[tuple] = set()
    idx_nat_indices: list[int] = []
    idx_dir_indices: list[int] = []

    for line_no, raw_line in enumerate(idx_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        key = row.get("key")
        cid = row.get("chain_id")
        si = row.get("subtask_index")
        t_phys = row.get("t_phys")
        if type(key) is not str or type(cid) is not str or type(si) is not int or type(t_phys) is not int:
            anomalies["asset_index_invalid_key_fields"].append({"line": line_no, "key": key})
            continue
        canonical = f"{cid}_s{si}_t{t_phys}"
        if key != canonical:
            anomalies["asset_index_non_canonical_key"].append({"line": line_no, "key": key, "canonical": canonical})
        tup = (cid, si, t_phys)
        if key in candidates_by_key or tup in seen_index_tuples:
            anomalies["duplicate_candidate_key"].append(key)
            continue
        seen_index_tuples.add(tup)

        if cid not in union_set:
            anomalies["asset_index_chain_not_in_config"].append({"key": key, "chain_id": cid})

        exp_in_union = cid in union_set
        exp_in_nat = cid in nat_set
        exp_in_dir_full = cid in dir_set
        exp_in_dir_nonov = cid in dir_only_set
        exp_in_overlap = cid in overlap_set
        for fname, exp_val in (
            ("in_union", exp_in_union),
            ("in_natural", exp_in_nat),
            ("in_directed_full", exp_in_dir_full),
            ("in_directed_nonoverlap", exp_in_dir_nonov),
            ("in_overlap", exp_in_overlap),
        ):
            if row.get(fname) is not exp_val:
                anomalies["asset_index_membership_mismatch"].append({
                    "key": key, "field": fname, "expected": exp_val, "actual": row.get(fname),
                })
        if row.get("in_natural") and row.get("in_directed_nonoverlap"):
            anomalies["natural_directed_cross_contamination"].append({
                "source": "asset_index_both_flags", "key": key,
            })

        disk = disk_atoms_by_key.get(key)
        if disk is None:
            anomalies["missing_disk_atom_for_index_key"].append(key)
        else:
            if row.get("atom_path") != disk["atom_path"]:
                anomalies["asset_index_atom_path_mismatch"].append({
                    "key": key, "index": row.get("atom_path"), "disk": disk["atom_path"],
                })
            if row.get("atom_sha256") != disk["atom_sha256"]:
                anomalies["asset_index_atom_sha256_mismatch"].append({
                    "key": key, "index": row.get("atom_sha256"), "disk": disk["atom_sha256"],
                })
            expected_source = "natural" if exp_in_nat else "directed_nonoverlap"
            if disk["source"] != expected_source:
                anomalies["natural_directed_cross_contamination"].append({
                    "source": "disk_vs_config_mismatch", "key": key,
                    "disk_source": disk["source"], "expected_source": expected_source,
                })
            if exp_in_nat:
                ni = row.get("natural_candidate_index")
                if type(ni) is not int or ni != disk["atom"]["candidate"].get("natural_candidate_index"):
                    anomalies["asset_index_natural_index_mismatch"].append({"key": key, "index": ni})
                else:
                    idx_nat_indices.append(ni)
                if row.get("directed_candidate_index") is not None:
                    anomalies["natural_directed_cross_contamination"].append({
                        "source": "asset_index_nat_has_dir_idx", "key": key,
                    })
            else:
                di = row.get("directed_candidate_index")
                if type(di) is not int or di != disk["atom"]["candidate"].get("directed_candidate_index"):
                    anomalies["asset_index_directed_index_mismatch"].append({"key": key, "index": di})
                else:
                    idx_dir_indices.append(di)
                if row.get("natural_candidate_index") is not None:
                    anomalies["natural_directed_cross_contamination"].append({
                        "source": "asset_index_dir_has_nat_idx", "key": key,
                    })

            atom_cand = disk["atom"].get("candidate", {})
            # These fields are present in the sealed atom schema and are also
            # copied into asset_index.jsonl. Keep the check strict. Fields
            # derived from chain JSON are reported explicitly below because
            # they are not stored in Natural atoms.
            for field in (
                "candidate_after_first_failure",
                "peek_and_stay_selected",
            ):
                if field not in atom_cand:
                    anomalies["atom_required_metadata_missing"].append({
                        "key": key, "field": field, "path": disk["atom_path"],
                    })
                else:
                    atom_metadata_presence[disk["source"]][field] += 1
                    if type(atom_cand[field]) is not type(row.get(field)) or atom_cand[field] != row.get(field):
                        anomalies["atom_asset_metadata_mismatch"].append({
                            "key": key, "field": field,
                            "atom": atom_cand[field], "asset_index": row.get(field),
                        })

            if disk["source"] == "directed_nonoverlap":
                for field in (
                    "n_sequence",
                    "n_sealed_subtasks",
                    "truncated_sequence_last_executed",
                ):
                    if field in atom_cand:
                        atom_metadata_presence[disk["source"]][field] += 1
                        if type(atom_cand[field]) is not type(row.get(field)) or atom_cand[field] != row.get(field):
                            anomalies["atom_asset_metadata_mismatch"].append({
                                "key": key, "field": field,
                                "atom": atom_cand[field], "asset_index": row.get(field),
                            })

        candidates_by_key[key] = row

    for key in sorted(set(disk_atoms_by_key) - set(candidates_by_key)):
        anomalies["missing_asset_index_key_for_disk_atom"].append(key)

    if sorted(idx_nat_indices) != list(range(len(idx_nat_indices))):
        anomalies["non_continuous_asset_index_natural_idx"].append({
            "count": len(idx_nat_indices), "unique": len(set(idx_nat_indices)),
        })
    if sorted(idx_dir_indices) != list(range(len(idx_dir_indices))):
        anomalies["non_continuous_asset_index_directed_idx"].append({
            "count": len(idx_dir_indices), "unique": len(set(idx_dir_indices)),
        })

    # Verify chain_index.csv against config and candidates_by_key
    ci_path = _assert_approved_data_path(root / CHAIN_INDEX_PATH, root, (CHAIN_INDEX_PATH,))
    if not ci_path.is_file():
        raise g2.FailClosed(f"missing_file:{CHAIN_INDEX_PATH}")
    read_counts["chain_index_csv"] += 1
    cand_count_per_chain = Counter(r["chain_id"] for r in candidates_by_key.values())
    seen_ci_chains: set[str] = set()
    chain_index_rows: dict[str, dict] = {}
    with ci_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, crow in enumerate(reader):
            cid = crow.get("chain_id")
            if not cid:
                anomalies["chain_index_missing_chain_id"].append(i)
                continue
            if cid in seen_ci_chains:
                anomalies["chain_index_duplicate_chain_id"].append(cid)
                continue
            seen_ci_chains.add(cid)
            chain_index_rows[cid] = dict(crow)
            if cid not in union_set:
                anomalies["chain_index_chain_not_in_config"].append(cid)
                continue
            for fname, exp_val in (
                ("in_natural", cid in nat_set),
                ("in_directed_full", cid in dir_set),
                ("in_directed_nonoverlap", cid in dir_only_set),
                ("in_overlap", cid in overlap_set),
            ):
                try:
                    val = _strict_bool_str(crow.get(fname, ""), f"chain_index.{fname}")
                except g2.FailClosed:
                    anomalies["chain_index_invalid_bool"].append({"chain_id": cid, "field": fname, "raw": crow.get(fname)})
                    continue
                if val is not exp_val:
                    anomalies["chain_index_membership_mismatch"].append({
                        "chain_id": cid, "field": fname, "expected": exp_val, "actual": val,
                    })
            try:
                nc = _strict_int_str(crow.get("n_candidates", ""), "chain_index.n_candidates")
                if nc != cand_count_per_chain[cid]:
                    anomalies["chain_index_n_candidates_mismatch"].append({
                        "chain_id": cid, "csv": nc, "actual": cand_count_per_chain[cid],
                    })
            except g2.FailClosed:
                anomalies["chain_index_invalid_n_candidates"].append({"chain_id": cid, "raw": crow.get("n_candidates")})

    if seen_ci_chains != union_set:
        anomalies["chain_index_chain_set_mismatch"].append({
            "missing": sorted(union_set - seen_ci_chains)[:10],
            "extra": sorted(seen_ci_chains - union_set)[:10],
        })

    # Compute support sets via P1 helper
    cand_list = [candidates_by_key[k] for k in sorted(candidates_by_key)]
    sup = g2.support_sets(cand_list)

    populations = {
        "union": _pop_count_entry(cand_list),
        "natural": _pop_count_entry([r for r in cand_list if r["chain_id"] in nat_set]),
        "natural_only": _pop_count_entry([r for r in cand_list if r["chain_id"] in nat_only_set]),
        "overlap": _pop_count_entry([r for r in cand_list if r["chain_id"] in overlap_set]),
        "directed_nonoverlap": _pop_count_entry([r for r in cand_list if r["chain_id"] in dir_only_set]),
        "directed_full": _pop_count_entry([r for r in cand_list if r["chain_id"] in dir_set]),
        "main_support": _pop_count_entry(sup["main"]),
        "sensitivity_support": _pop_count_entry(sup["sensitivity"]),
        "main_natural": _pop_count_entry([r for r in sup["main"] if r["chain_id"] in nat_set]),
        "main_directed_nonoverlap": _pop_count_entry([r for r in sup["main"] if r["chain_id"] in dir_only_set]),
    }

    observed_counts = {
        "union_chains": len(union_set),
        "natural_chains": len(nat_set),
        "directed_full_chains": len(dir_set),
        "directed_nonoverlap_chains": len(dir_only_set),
        "natural_only_chains": len(nat_only_set),
        "overlap_chains": len(overlap_set),
        "directed_only_chains": len(dir_only_set),
        "unique_candidates": len(candidates_by_key),
        "natural_candidates": len(idx_nat_indices),
        "directed_nonoverlap_candidates": len(idx_dir_indices),
        "main_support": sup["counts"]["main"],
        "sensitivity_support": sup["counts"]["sensitivity"],
        "main_natural": sup["counts"]["main_natural"],
        "main_directed_nonoverlap": sup["counts"]["main_directed_nonoverlap"],
    }

    if expected_counts is not None:
        for k, exp_v in expected_counts.items():
            if k in observed_counts and observed_counts[k] != exp_v:
                anomalies["workset_count_mismatch"].append({
                    "metric": k, "expected": exp_v, "actual": observed_counts[k],
                })

    anomaly_counts = {k: len(v) for k, v in sorted(anomalies.items())}
    report = {
        "passed": len(anomalies) == 0,
        "chain_counts": {
            "union": len(union_set),
            "natural": len(nat_set),
            "directed_full": len(dir_set),
            "directed_nonoverlap": len(dir_only_set),
            "natural_only": len(nat_only_set),
            "overlap": len(overlap_set),
            "directed_only": len(dir_only_set),
        },
        "support_counts": sup["counts"],
        "observed_counts": observed_counts,
        "populations": populations,
        "disk_atom_counts": {
            "natural_100": read_counts["natural_atoms"],
            "directed_187": read_counts["directed_atoms"],
            "total": len(disk_atoms_by_key),
        },
        "candidate_index_continuity": {
            "natural_count": len(nat_indices),
            "natural_continuous_0_to_n_minus_1": sorted(nat_indices) == list(range(len(nat_indices))),
            "directed_nonoverlap_count": len(dir_indices),
            "directed_nonoverlap_continuous_0_to_n_minus_1": sorted(dir_indices) == list(range(len(dir_indices))),
        },
        "anomaly_counts": anomaly_counts,
        "anomalies": {k: v[:25] for k, v in sorted(anomalies.items())},
        "read_counts": dict(read_counts),
        "atom_metadata_contract": {
            "required_and_checked": [
                "candidate.chain_id",
                "candidate.subtask_index",
                "candidate.t_phys",
                "candidate.t_det",
                "candidate_after_first_failure",
                "peek_and_stay_selected",
                "natural_candidate_index_or_directed_candidate_index",
            ],
            "derived_from_chain_or_asset_index": [
                "task",
                "n_sequence",
                "n_sealed_subtasks",
                "is_last_subtask",
                "truncated_sequence_last_executed",
                "valid_peek",
                "gate1a_sha256",
            ],
            "presence_by_source": {
                source: dict(sorted(counter.items()))
                for source, counter in atom_metadata_presence.items()
            },
        },
    }
    sets_meta = {
        "union": union_set,
        "natural": nat_set,
        "natural_only": nat_only_set,
        "overlap": overlap_set,
        "directed_nonoverlap": dir_only_set,
        "directed_full": dir_set,
        "chain_index_rows": chain_index_rows,
    }
    return report, candidates_by_key, disk_atoms_by_key, sets_meta


# ---------------------------------------------------------------- Section 5: Arm Records & Labels

def _new_label_bucket() -> dict:
    return {
        "input_rows": 0,
        "valid_labels": 0,
        "missing_labels": 0,
        "pos_labels": 0,
        "neg_labels": 0,
        "illegal_labels": 0,
        "duplicate_keys": 0,
        "missing_actions": 0,
    }


def _candidate_populations(cand: dict, sets_meta: dict) -> tuple[str, ...]:
    cid = cand["chain_id"]
    t_phys = cand["t_phys"]
    pops = ["union", "sensitivity_874"]
    if cid in sets_meta["natural"]:
        pops.append("natural")
    if cid in sets_meta["natural_only"]:
        pops.append("natural_only")
    if cid in sets_meta["overlap"]:
        pops.append("overlap")
    if cid in sets_meta["directed_nonoverlap"]:
        pops.append("directed_nonoverlap")
    if cid in sets_meta["directed_full"]:
        pops.append("directed_full")
    if t_phys <= g2.EP_LEN - 2 * g2.PEEK_STEPS:
        pops.append("main_871")
        if cid in sets_meta["natural"]:
            pops.append("main_natural_282")
        if cid in sets_meta["directed_nonoverlap"]:
            pops.append("main_directed_nonoverlap_589")
    return tuple(pops)


def audit_arm_outcomes_and_labels(
    root: Path,
    candidates_by_key: dict[str, dict],
    sets_meta: dict,
    expected_total_rows: int | None = None,
) -> tuple[dict, dict[str, dict[str, dict]]]:
    """Validate candidate_arm_outcomes.csv structure, alignment, and strict P1 label parsing."""
    root = Path(root)
    csv_path = _assert_approved_data_path(root / CSV_OUTCOMES_PATH, root, (CSV_OUTCOMES_PATH,))
    if not csv_path.is_file():
        raise g2.FailClosed(f"missing_file:{CSV_OUTCOMES_PATH}")

    anomalies: dict[str, list] = defaultdict(list)
    pop_names = (
        "union", "natural", "natural_only", "overlap",
        "directed_nonoverlap", "directed_full",
        "main_871", "main_natural_282", "main_directed_nonoverlap_589", "sensitivity_874",
    )
    by_action: dict[str, dict] = {a: _new_label_bucket() for a in g2.KNOWN_ACTIONS}
    by_pop_action: dict[str, dict[str, dict]] = {
        p: {a: _new_label_bucket() for a in g2.KNOWN_ACTIONS} for p in pop_names
    }

    seen_pairs: set[tuple[str, str]] = set()
    rows_by_key: dict[str, dict[str, dict]] = defaultdict(dict)
    total_rows = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise g2.FailClosed("csv_missing_header")
        required_cols = ("key", "arm", "local_joint_ok", "chain_id", "subtask_index", "t_phys", "task")
        missing_cols = [c for c in required_cols if c not in reader.fieldnames]
        if missing_cols:
            joined = ",".join(missing_cols)
            raise g2.FailClosed(f"csv_missing_columns:{joined}")

        for row_idx, row in enumerate(reader, start=1):
            total_rows += 1
            key = row.get("key")
            arm = row.get("arm")
            if not key or not arm:
                anomalies["csv_missing_key_or_arm"].append({"row": row_idx, "key": key, "arm": arm})
                continue
            if arm not in g2.KNOWN_ACTIONS:
                anomalies["unknown_arm"].append({"row": row_idx, "key": key, "arm": arm})
                continue

            cand = candidates_by_key.get(key)
            if cand is None:
                anomalies["unexpected_candidate_key"].append({"row": row_idx, "key": key, "arm": arm})
                continue

            pops = _candidate_populations(cand, sets_meta)
            by_action[arm]["input_rows"] += 1
            for p in pops:
                by_pop_action[p][arm]["input_rows"] += 1

            row_cid = row.get("chain_id")
            row_task = row.get("task")
            try:
                row_si = _strict_int_str(row.get("subtask_index", ""), "csv.subtask_index")
                row_tp = _strict_int_str(row.get("t_phys", ""), "csv.t_phys")
            except g2.FailClosed as exc:
                anomalies["label_key_metadata_mismatch"].append({
                    "row": row_idx, "key": key, "arm": arm, "reason": exc.reason,
                })
                continue

            if (
                row_cid != cand["chain_id"]
                or row_si != cand["subtask_index"]
                or row_tp != cand["t_phys"]
                or row_task != cand.get("task")
                or key != f"{row_cid}_s{row_si}_t{row_tp}"
            ):
                anomalies["label_key_metadata_mismatch"].append({
                    "row": row_idx,
                    "key": key,
                    "arm": arm,
                    "csv": {"chain_id": row_cid, "subtask_index": row_si, "t_phys": row_tp, "task": row_task},
                    "expected": {
                        "chain_id": cand["chain_id"],
                        "subtask_index": cand["subtask_index"],
                        "t_phys": cand["t_phys"],
                        "task": cand.get("task"),
                    },
                })

            pair = (key, arm)
            if pair in seen_pairs:
                by_action[arm]["duplicate_keys"] += 1
                for p in pops:
                    by_pop_action[p][arm]["duplicate_keys"] += 1
                anomalies["duplicate_arm_record"].append({"row": row_idx, "key": key, "arm": arm})
                continue
            seen_pairs.add(pair)

            raw_label = row.get("local_joint_ok")
            try:
                parsed = g2.normalize_binary_label(raw_label)
            except g2.FailClosed as exc:
                by_action[arm]["illegal_labels"] += 1
                for p in pops:
                    by_pop_action[p][arm]["illegal_labels"] += 1
                anomalies["illegal_label"].append({
                    "row": row_idx, "key": key, "arm": arm, "raw": raw_label, "reason": exc.reason,
                })
                continue

            if parsed is None:
                by_action[arm]["missing_labels"] += 1
                for p in pops:
                    by_pop_action[p][arm]["missing_labels"] += 1
            elif parsed is True:
                by_action[arm]["valid_labels"] += 1
                by_action[arm]["pos_labels"] += 1
                for p in pops:
                    by_pop_action[p][arm]["valid_labels"] += 1
                    by_pop_action[p][arm]["pos_labels"] += 1
            else:
                by_action[arm]["valid_labels"] += 1
                by_action[arm]["neg_labels"] += 1
                for p in pops:
                    by_pop_action[p][arm]["valid_labels"] += 1
                    by_pop_action[p][arm]["neg_labels"] += 1

            rows_by_key[key][arm] = {
                "local_joint_ok": parsed,
                "arm_status": row.get("arm_status"),
                "t_phys": row_tp,
            }

    main_expected_labels = 0
    main_valid_labels = 0
    main_missing_labels = 0
    for key in sorted(candidates_by_key):
        cand = candidates_by_key[key]
        pops = _candidate_populations(cand, sets_meta)
        t_phys = cand["t_phys"]
        is_main = t_phys <= g2.EP_LEN - 2 * g2.PEEK_STEPS
        legal_six = set(g2.legal_actions(t_phys, "six"))
        if key not in rows_by_key:
            anomalies["missing_candidate_in_csv"].append(key)
        for arm in g2.KNOWN_ACTIONS:
            if (key, arm) not in seen_pairs:
                by_action[arm]["missing_actions"] += 1
                for p in pops:
                    by_pop_action[p][arm]["missing_actions"] += 1
                anomalies["missing_arm_record"].append({"key": key, "arm": arm})
                if is_main:
                    main_expected_labels += 1
                    main_missing_labels += 1
                continue

            entry = rows_by_key[key].get(arm)
            if entry is None:
                if is_main:
                    main_expected_labels += 1
                continue
            val = entry["local_joint_ok"]
            if is_main:
                main_expected_labels += 1
                if val is None:
                    main_missing_labels += 1
                    anomalies["main_support_missing_label"].append({"key": key, "arm": arm})
                else:
                    main_valid_labels += 1
            else:
                if arm in legal_six and val is None:
                    anomalies["legal_action_missing_label"].append({"key": key, "arm": arm, "t_phys": t_phys})
                if t_phys == g2.EP_LEN and arm in ("direct_continue", "direct_repair", "peek_continue", "peek_repair"):
                    if val is not None:
                        anomalies["t360_non_executable_has_non_null_label"].append({
                            "key": key, "arm": arm, "value": val,
                        })

    exp_rows = expected_total_rows if expected_total_rows is not None else len(candidates_by_key) * len(g2.KNOWN_ACTIONS)
    if total_rows != exp_rows:
        anomalies["arm_row_count_mismatch"].append({"expected": exp_rows, "actual": total_rows})

    anomaly_counts = {k: len(v) for k, v in sorted(anomalies.items())}
    main_illegal = sum(by_pop_action["main_871"][a]["illegal_labels"] for a in g2.KNOWN_ACTIONS)
    report = {
        "passed": len(anomalies) == 0,
        "csv_path": CSV_OUTCOMES_PATH,
        "csv_sha256": _sha256(csv_path),
        "total_rows": total_rows,
        "expected_rows": exp_rows,
        "unique_candidate_action_pairs": len(seen_pairs),
        "main_support_label_completeness": {
            "expected_executable_labels": main_expected_labels,
            "valid_labels": main_valid_labels,
            "missing_labels": main_missing_labels,
            "illegal_labels": main_illegal,
            "complete": (main_valid_labels == main_expected_labels and main_missing_labels == 0 and main_illegal == 0),
        },
        "by_action": by_action,
        "by_population_and_action": by_pop_action,
        "anomaly_counts": anomaly_counts,
        "anomalies": {k: v[:25] for k, v in sorted(anomalies.items())},
        "read_counts": {"candidate_arm_outcomes_csv": 1},
    }
    return report, rows_by_key


# ---------------------------------------------------------------- Section 6: History Chain Interface

def audit_history_chains(
    root: Path,
    candidates_by_key: dict[str, dict],
    expected_chain_ids: set[str] | None = None,
    chain_index_rows: dict[str, dict] | None = None,
) -> tuple[dict, dict[str, list[dict]], dict[str, dict]]:
    """Verify all expected Gate 1A chains and candidate prefixes 10..t_phys."""
    root = Path(root)
    anomalies: dict[str, list] = defaultdict(list)
    chain_cache: dict[str, dict] = {}
    projected_prefixes: dict[str, list[dict]] = {}
    chain_meta: dict[str, dict] = {}
    chain_file_consistency_checked: set[str] = set()

    candidate_chain_ids = {r["chain_id"] for r in candidates_by_key.values()}
    chain_ids_to_read = set(expected_chain_ids or candidate_chain_ids)
    chain_index_rows = chain_index_rows or {}

    def load_chain(cid: str, context_key: str | None = None) -> dict | None:
        if cid in chain_cache:
            return chain_cache[cid]
        cpath = _assert_approved_data_path(
            root / GATE1A_CHAINS_DIR / f"{cid}.json",
            root,
            (GATE1A_CHAINS_DIR,),
        )
        if not cpath.is_file():
            anomalies["chain_file_missing"].append({
                "key": context_key, "chain_id": cid,
            })
            return None
        raw_bytes = cpath.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        chain_obj = json.loads(raw_bytes.decode("utf-8"))
        chain_cache[cid] = {"obj": chain_obj, "sha256": sha}
        return chain_cache[cid]

    def check_chain_file_binding(cid: str, context_key: str | None = None) -> None:
        if cid in chain_file_consistency_checked or cid not in chain_cache:
            return
        entry = chain_cache[cid]
        chain_obj = entry["obj"]
        sha = entry["sha256"]
        if chain_obj.get("chain_id") != cid:
            anomalies["chain_file_top_chain_id_mismatch"].append({
                "key": context_key, "chain_id": cid,
                "file_chain_id": chain_obj.get("chain_id"),
            })
        ci = chain_index_rows.get(cid)
        if ci is not None:
            expected_sha = ci.get("gate1a_sha256")
            if expected_sha and expected_sha != sha:
                anomalies["chain_index_gate1a_sha256_mismatch"].append({
                    "chain_id": cid, "index": expected_sha, "disk": sha,
                })
            for field, actual in (
                ("n_sequence", len(chain_obj.get("sequence", [])) if isinstance(chain_obj.get("sequence"), list) else None),
                ("n_sealed_subtasks", len(chain_obj.get("subtasks", [])) if isinstance(chain_obj.get("subtasks"), list) else None),
            ):
                raw_expected = ci.get(field)
                if raw_expected not in (None, ""):
                    try:
                        expected = _strict_int_str(raw_expected, f"chain_index.{field}")
                    except g2.FailClosed:
                        anomalies["chain_index_invalid_count"].append({
                            "chain_id": cid, "field": field, "raw": raw_expected,
                        })
                    else:
                        if actual != expected:
                            anomalies["chain_index_chain_structure_mismatch"].append({
                                "chain_id": cid, "field": field,
                                "index": expected, "disk": actual,
                            })
        chain_file_consistency_checked.add(cid)

    # Explicitly inspect chains that have no candidate atom. They participate
    # in the fixed fold universe and must not disappear from the P2 audit.
    zero_candidate_chain_ids = sorted(chain_ids_to_read - candidate_chain_ids)
    for cid in zero_candidate_chain_ids:
        entry = load_chain(cid)
        if entry is None:
            continue
        check_chain_file_binding(cid)
        chain_obj = entry["obj"]
        seq = chain_obj.get("sequence")
        subtasks = chain_obj.get("subtasks")
        if not isinstance(seq, list) or not seq or any(type(n) is not str or not n for n in seq):
            anomalies["zero_candidate_chain_invalid_sequence"].append(cid)
            continue
        if not isinstance(subtasks, list) or not subtasks:
            anomalies["zero_candidate_chain_invalid_subtasks"].append(cid)
            continue
        if len(subtasks) > len(seq):
            anomalies["zero_candidate_chain_subtasks_longer_than_sequence"].append(cid)
        for idx, sub in enumerate(subtasks):
            if not isinstance(sub, dict):
                anomalies["zero_candidate_chain_subtask_not_dict"].append({"chain_id": cid, "idx": idx})
                continue
            if idx < len(seq) and sub.get("name") != seq[idx]:
                anomalies["zero_candidate_chain_subtask_name_mismatch"].append({
                    "chain_id": cid, "idx": idx,
                    "subtask_name": sub.get("name"), "sequence_name": seq[idx],
                })
            if "index" in sub and sub["index"] != idx:
                anomalies["zero_candidate_chain_subtask_index_mismatch"].append({
                    "chain_id": cid, "idx": idx, "subtask_index": sub["index"],
                })
        ci = chain_index_rows.get(cid)
        if ci is not None:
            try:
                n_candidates = _strict_int_str(ci.get("n_candidates", ""), "chain_index.n_candidates")
            except g2.FailClosed:
                n_candidates = None
            if n_candidates != 0:
                anomalies["zero_candidate_chain_count_mismatch"].append({
                    "chain_id": cid, "n_candidates": ci.get("n_candidates"),
                })

    truncated_last_executed_keys: list[str] = []
    full_seq_last_subtask_keys: list[str] = []

    for key in sorted(candidates_by_key):
        cand = candidates_by_key[key]
        cid = cand["chain_id"]
        si = cand["subtask_index"]
        t_phys = cand["t_phys"]
        cand_task = cand.get("task")

        if cid not in chain_cache and load_chain(cid, context_key=key) is None:
            continue
        check_chain_file_binding(cid, context_key=key)

        sealed = chain_cache[cid]["obj"]
        sha = chain_cache[cid]["sha256"]
        if cand.get("gate1a_sha256") and cand["gate1a_sha256"] != sha:
            anomalies["gate1a_sha256_mismatch"].append({"key": key, "chain_id": cid})

        seq = sealed.get("sequence")
        if not isinstance(seq, list) or not seq or any(type(n) is not str or not n for n in seq):
            anomalies["missing_or_invalid_sequence"].append(key)
            continue
        subtasks = sealed.get("subtasks")
        if not isinstance(subtasks, list) or not subtasks:
            anomalies["missing_or_invalid_subtasks"].append(key)
            continue
        if len(subtasks) > len(seq):
            anomalies["subtasks_longer_than_sequence"].append({
                "key": key, "len_subtasks": len(subtasks), "len_sequence": len(seq),
            })

        sub_mismatch = False
        for idx, sub in enumerate(subtasks):
            if not isinstance(sub, dict):
                anomalies["subtask_not_dict"].append({"key": key, "idx": idx})
                sub_mismatch = True
                continue
            if idx < len(seq) and sub.get("name") != seq[idx]:
                anomalies["subtasks_sequence_name_mismatch"].append({
                    "key": key, "idx": idx, "subtask_name": sub.get("name"), "sequence_name": seq[idx],
                })
                sub_mismatch = True
            if "index" in sub and sub["index"] != idx:
                anomalies["subtask_internal_index_mismatch"].append({
                    "key": key, "idx": idx, "subtask_index": sub["index"],
                })
                sub_mismatch = True

        if type(si) is not int or si < 0 or si >= len(seq):
            anomalies["subtask_index_out_of_sequence_range"].append({
                "key": key, "subtask_index": si, "len_sequence": len(seq),
            })
            continue
        if si >= len(subtasks):
            anomalies["candidate_subtask_missing"].append({
                "key": key, "subtask_index": si, "len_subtasks": len(subtasks),
            })
            continue

        sub = subtasks[si]
        seq_task = seq[si]
        if sub.get("name") != seq_task or (cand_task is not None and cand_task != seq_task):
            anomalies["task_name_mismatch"].append({
                "key": key, "cand_task": cand_task, "subtask_name": sub.get("name"), "sequence_name": seq_task,
            })

        is_last_subtask = (si == len(seq) - 1)
        is_truncated_last_exec = (si == len(subtasks) - 1 and len(subtasks) < len(seq))
        if is_truncated_last_exec:
            truncated_last_executed_keys.append(key)
            if is_last_subtask:
                anomalies["is_last_subtask_mismatch"].append(key)
        if is_last_subtask:
            full_seq_last_subtask_keys.append(key)

        if "n_sequence" in cand and cand["n_sequence"] != len(seq):
            anomalies["n_sequence_mismatch"].append({"key": key, "index": cand["n_sequence"], "chain": len(seq)})
        if "n_sealed_subtasks" in cand and cand["n_sealed_subtasks"] != len(subtasks):
            anomalies["n_sealed_subtasks_mismatch"].append({
                "key": key, "index": cand["n_sealed_subtasks"], "chain": len(subtasks),
            })
        if "is_last_subtask" in cand and cand["is_last_subtask"] is not is_last_subtask:
            anomalies["is_last_subtask_mismatch"].append({
                "key": key, "index": cand["is_last_subtask"], "computed": is_last_subtask,
            })
        if "truncated_sequence_last_executed" in cand and cand["truncated_sequence_last_executed"] is not is_truncated_last_exec:
            anomalies["truncated_sequence_flag_mismatch"].append({
                "key": key, "index": cand["truncated_sequence_last_executed"], "computed": is_truncated_last_exec,
            })

        try:
            t0 = g2.require_candidate_time(t_phys)
        except g2.FailClosed as exc:
            anomalies["invalid_t_phys_grid"].append({"key": key, "t_phys": t_phys, "reason": exc.reason})
            continue

        blocks = sub.get("blocks")
        if not isinstance(blocks, list) or not blocks:
            anomalies["missing_first_block"].append(key)
            continue

        expect_times = g2.expected_prefix_times(t0)
        raw_prefix_times: list[int] = []
        seen_t: set[int] = set()
        saw_future = False
        prefix_struct_bad = False

        for b_idx, blk in enumerate(blocks):
            if not isinstance(blk, dict) or "t_phys" not in blk:
                anomalies["block_missing_t_phys"].append({"key": key, "block_idx": b_idx})
                prefix_struct_bad = True
                break
            bt = blk["t_phys"]
            if type(bt) is not int:
                anomalies["invalid_t_phys_grid"].append({"key": key, "block_idx": b_idx, "t_phys": bt})
                prefix_struct_bad = True
                break
            if bt > t0:
                saw_future = True
                continue
            if saw_future and bt <= t0:
                anomalies["out_of_order_block"].append({"key": key, "block_idx": b_idx, "t_phys": bt})
                prefix_struct_bad = True
                break
            if bt in seen_t:
                anomalies["duplicate_block"].append({"key": key, "t_phys": bt})
                prefix_struct_bad = True
                break
            if raw_prefix_times and bt < raw_prefix_times[-1]:
                anomalies["out_of_order_block"].append({
                    "key": key, "prev": raw_prefix_times[-1], "curr": bt,
                })
                prefix_struct_bad = True
                break
            seen_t.add(bt)
            raw_prefix_times.append(bt)

            b_tdet = blk.get("t_det")
            if type(b_tdet) is not int or b_tdet != bt:
                anomalies["t_det_ne_t_phys"].append({"key": key, "t_phys": bt, "t_det": b_tdet})
                prefix_struct_bad = True

        if not prefix_struct_bad:
            if not raw_prefix_times or raw_prefix_times[0] != g2.BLOCK_STRIDE:
                anomalies["missing_first_block"].append(key)
                prefix_struct_bad = True
            elif t0 not in seen_t:
                anomalies["missing_candidate_block"].append(key)
                prefix_struct_bad = True
            elif raw_prefix_times != expect_times:
                missing_mid = sorted(set(expect_times) - set(raw_prefix_times))
                anomalies["missing_middle_block"].append({"key": key, "missing_times": missing_mid})
                prefix_struct_bad = True

        if not prefix_struct_bad and not sub_mismatch:
            try:
                proj = g2.public_prefix_blocks(sealed, si, t0)
            except g2.FailClosed as exc:
                anomalies["p1_prefix_validation_error"].append({"key": key, "reason": exc.reason})
                continue
            proj_times = [b["t_phys"] for b in proj]
            if any(t > t0 for t in proj_times):
                anomalies["future_block_in_projection"].append(key)
                continue
            if proj_times != expect_times:
                anomalies["incomplete_prefix_projection"].append(key)
                continue
            projected_prefixes[key] = proj
            chain_meta[key] = {
                "task_name": seq_task,
                "subtask_index": si,
                "is_last_subtask": is_last_subtask,
                "t_phys": t0,
                "n_sequence": len(seq),
                "n_sealed_subtasks": len(subtasks),
                "truncated_sequence_last_executed": is_truncated_last_exec,
                "prefix_len": len(proj),
            }

    anomaly_counts = {k: len(v) for k, v in sorted(anomalies.items())}
    report = {
        "passed": len(anomalies) == 0 and len(projected_prefixes) == len(candidates_by_key),
        "unique_chains_read": len(chain_cache),
        "candidates_checked": len(candidates_by_key),
        "candidates_valid_prefix": len(projected_prefixes),
        "truncated_sequence_last_executed_count": len(truncated_last_executed_keys),
        "truncated_sequence_is_last_subtask_all_false": all(
            chain_meta[k]["is_last_subtask"] is False for k in truncated_last_executed_keys if k in chain_meta
        ),
        "full_sequence_last_subtask_count": len(full_seq_last_subtask_keys),
        "expected_chain_count": len(chain_ids_to_read),
        "zero_candidate_chain_count": len(zero_candidate_chain_ids),
        "zero_candidate_chains_checked": len([cid for cid in zero_candidate_chain_ids if cid in chain_cache]),
        "anomaly_counts": anomaly_counts,
        "anomalies": {k: v[:25] for k, v in sorted(anomalies.items())},
        "read_counts": {"gate1a_chains": len(chain_cache)},
    }
    return report, projected_prefixes, chain_meta


# ---------------------------------------------------------------- Section 7: Peek NPZ Interface

def _validate_selector_npz(npz_path: Path) -> tuple[dict[str, np.ndarray] | None, list[tuple[str, str]]]:
    """Read ONLY the 7 selector NPZ keys with allow_pickle=False, verifying raw dtype/shape/finite."""
    errs: list[tuple[str, str]] = []
    if not npz_path.is_file():
        return None, [("missing_file", str(npz_path))]
    try:
        loaded = np.load(npz_path, allow_pickle=False)
    except ValueError as exc:
        return None, [("pickle_or_object", f"{type(exc).__name__}:{exc}")]
    except Exception as exc:
        return None, [("unreadable_file", f"{type(exc).__name__}:{exc}")]

    arrays: dict[str, np.ndarray] = {}
    try:
        with loaded as d:
            available = set(d.files)
            for k in SELECTOR_NPZ_KEYS:
                if k not in available:
                    errs.append(("missing_key", k))
                    continue
                try:
                    arr = d[k]
                except ValueError as exc:
                    errs.append(("pickle_or_object", f"{k}:{exc}"))
                    continue
                except Exception as exc:
                    errs.append(("unreadable_file", f"{k}:{type(exc).__name__}:{exc}"))
                    continue
                if not isinstance(arr, np.ndarray) or arr.dtype == object or arr.dtype.hasobject:
                    errs.append(("pickle_or_object", f"{k}:dtype={getattr(arr, 'dtype', None)}"))
                    continue
                if arr.dtype != np.float64:
                    errs.append(("dtype_error", f"{k}:{arr.dtype}"))
                    continue
                field = k.split("_", 2)[2]
                exp_shape = g2.VISUAL_SHAPES[field]
                if tuple(arr.shape) != exp_shape:
                    errs.append(("shape_error", f"{k}:{list(arr.shape)}!=expected:{list(exp_shape)}"))
                    continue
                if not np.all(np.isfinite(arr)):
                    errs.append(("non_finite", k))
                    continue
                arrays[k] = np.array(arr, dtype=np.float64, copy=True)
    except Exception as exc:
        return None, [("unreadable_file", f"{type(exc).__name__}:{exc}")]

    if errs:
        return None, errs
    return arrays, []


def audit_peek_npz(
    root: Path,
    candidates_by_key: dict[str, dict],
    disk_atoms_by_key: dict[str, dict],
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """Verify explicitly referenced Peek NPZ files without opening unreferenced or stay NPZs."""
    root = Path(root)
    anomalies: dict[str, list] = defaultdict(list)
    counts: Counter = Counter()

    budget_skipped_peek: list[dict] = []
    referenced_return_paths: dict[str, str] = {}
    referenced_stay_paths: set[str] = set()
    validated_arrays: dict[str, dict[str, np.ndarray]] = {}
    npz_opened = 0

    for key in sorted(candidates_by_key):
        cand = candidates_by_key[key]
        t_phys = cand["t_phys"]
        disk = disk_atoms_by_key.get(key)
        if disk is None:
            anomalies["missing_atom_for_npz_audit"].append(key)
            continue
        arms = disk["atom"].get("expansion", {}).get("arms", {})
        sp = arms.get("shared_peek_prefix")
        if not isinstance(sp, dict):
            anomalies["missing_shared_peek_prefix"].append(key)
            continue

        # Record diagnostic peek_and_stay NPZ reference path WITHOUT opening it
        ps = arms.get("peek_and_stay")
        if isinstance(ps, dict) and isinstance(ps.get("peek_obs_files"), dict):
            stay_raw = ps["peek_obs_files"].get("npz")
            if isinstance(stay_raw, str) and stay_raw:
                stay_resolved = _assert_approved_data_path(
                    _resolve_repo_or_abs_path(stay_raw, root),
                    root,
                    (NAT_PEEK_DIR, DIR_PEEK_DIR),
                )
                referenced_stay_paths.add(str(stay_resolved))

        if t_phys == g2.EP_LEN:
            skipped = sp.get("skipped")
            obs_files = sp.get("peek_obs_files")
            term_reason = (sp.get("termination") or {}).get("termination_reason")
            if skipped is not True or obs_files is not None or cand.get("valid_peek") is not False:
                anomalies["t360_peek_state_inconsistent"].append({
                    "key": key, "skipped": skipped, "has_obs_files": obs_files is not None,
                    "valid_peek": cand.get("valid_peek"), "termination_reason": term_reason,
                })
            else:
                budget_skipped_peek.append({
                    "key": key,
                    "t_phys": t_phys,
                    "status": "peek_not_executed_insufficient_budget",
                    "termination_reason": term_reason,
                    "valid_peek": False,
                })
            continue

        counts["expected_valid_peek"] += 1
        if sp.get("skipped") is True:
            anomalies["unexpected_skipped_peek"].append({"key": key, "t_phys": t_phys})
            continue
        obs_files = sp.get("peek_obs_files")
        if not isinstance(obs_files, dict) or not isinstance(obs_files.get("npz"), str) or not obs_files["npz"]:
            counts["missing_file"] += 1
            anomalies["missing_npz_reference"].append(key)
            continue

        try:
            npz_path = _assert_approved_data_path(
                _resolve_repo_or_abs_path(obs_files["npz"], root),
                root,
                (NAT_PEEK_DIR, DIR_PEEK_DIR),
            )
        except g2.FailClosed as exc:
            anomalies["unapproved_npz_path"].append({"key": key, "reason": exc.reason})
            continue

        expected_peek_dir = root / (NAT_PEEK_DIR if disk["source"] == "natural" else DIR_PEEK_DIR)
        if npz_path.parent != expected_peek_dir.resolve():
            anomalies["npz_source_directory_mismatch"].append({
                "key": key,
                "path": _rel_str(npz_path, root),
                "expected_directory": expected_peek_dir.relative_to(root).as_posix(),
            })
        expected_name = f"{key}_return.npz"
        if npz_path.name != expected_name:
            anomalies["npz_filename_mismatch"].append({
                "key": key,
                "path": _rel_str(npz_path, root),
                "expected_name": expected_name,
            })

        res_str = str(npz_path)
        if res_str in referenced_return_paths:
            counts["duplicate_reference"] += 1
            anomalies["duplicate_npz_reference"].append({
                "key": key, "first_key": referenced_return_paths[res_str], "path": _rel_str(npz_path, root),
            })
            continue
        referenced_return_paths[res_str] = key

        if not npz_path.is_file():
            counts["missing_file"] += 1
            anomalies["missing_file"].append({"key": key, "path": _rel_str(npz_path, root)})
            continue

        npz_opened += 1
        arrays, errs = _validate_selector_npz(npz_path)
        if errs:
            for etype, detail in errs:
                counts[etype] += 1
                anomalies[etype].append({"key": key, "detail": detail})
            continue

        counts["actual_valid_peek"] += 1
        validated_arrays[key] = arrays

    disk_all_npzs: set[str] = set()
    disk_return_npzs: set[str] = set()
    for pdir_rel in (NAT_PEEK_DIR, DIR_PEEK_DIR):
        pdir = _assert_approved_data_path(root / pdir_rel, root, (NAT_PEEK_DIR, DIR_PEEK_DIR))
        if pdir.is_dir():
            for fp in sorted(pdir.glob("*.npz")):
                rstr = str(fp.resolve())
                disk_all_npzs.add(rstr)
                if fp.name.endswith("_return.npz"):
                    disk_return_npzs.add(rstr)

    referenced_return_set = set(referenced_return_paths.keys())
    orphan_return = sorted(_rel_str(Path(p), root) for p in (disk_return_npzs - referenced_return_set))
    unreferenced_any = sorted(
        _rel_str(Path(p), root) for p in (disk_all_npzs - referenced_return_set - referenced_stay_paths)
    )
    if orphan_return:
        counts["orphan_file"] = len(orphan_return)
        anomalies["orphan_return_npz"].extend(orphan_return)
    if unreferenced_any:
        counts["unreferenced_file"] = len(unreferenced_any)
        anomalies["unreferenced_npz"].extend(unreferenced_any)

    anomaly_counts = {k: len(v) for k, v in sorted(anomalies.items())}
    report = {
        "passed": len(anomalies) == 0 and counts["actual_valid_peek"] == counts["expected_valid_peek"],
        "expected_valid_peek": counts["expected_valid_peek"],
        "actual_valid_peek": counts["actual_valid_peek"],
        "budget_skipped_peek_count": len(budget_skipped_peek),
        "budget_skipped_peek": budget_skipped_peek,
        "missing_file_count": counts["missing_file"],
        "orphan_file_count": len(orphan_return),
        "unreferenced_file_count": len(unreferenced_any),
        "diagnostic_stay_npz_referenced_not_opened_count": len(referenced_stay_paths),
        "missing_key_count": counts["missing_key"],
        "dtype_error_count": counts["dtype_error"],
        "shape_error_count": counts["shape_error"],
        "non_finite_count": counts["non_finite"],
        "pickle_or_object_count": counts["pickle_or_object"],
        "unreadable_file_count": counts["unreadable_file"],
        "duplicate_reference_count": counts["duplicate_reference"],
        "source_directory_binding_checked": True,
        "filename_binding_checked": True,
        "selector_keys_verified": list(SELECTOR_NPZ_KEYS),
        "i_peek_robot_obs_excluded_from_selector_load": True,
        "allow_pickle": False,
        "required_dtype": "float64",
        "required_shapes": {k: list(v) for k, v in g2.VISUAL_SHAPES.items()},
        "anomaly_counts": anomaly_counts,
        "anomalies": {k: v[:25] for k, v in sorted(anomalies.items())},
        "read_counts": {"peek_npz_opened": npz_opened},
    }
    return report, validated_arrays


# ---------------------------------------------------------------- Section 8: Budget & Boundary Masks

def audit_budget_and_masks(
    candidates_by_key: dict[str, dict],
    disk_atoms_by_key: dict[str, dict],
    expected_counts: dict | None = EXPECTED_REAL_COUNTS,
) -> dict:
    """Recompute public budget action masks purely from t_phys and verify index consistency."""
    anomalies: dict[str, list] = defaultdict(list)
    buckets: dict[str, list[str]] = {"t_le_340": [], "t_eq_350": [], "t_eq_360": []}
    legal_by_bucket: dict[str, dict] = {}

    for key in sorted(candidates_by_key):
        cand = candidates_by_key[key]
        t_phys = cand["t_phys"]
        legal_six = g2.legal_actions(t_phys, "six")
        legal_direct = g2.legal_actions(t_phys, "direct")
        legal_peek = g2.legal_actions(t_phys, "peek")

        if t_phys == g2.EP_LEN:
            bname = "t_eq_360"
            if legal_six != ["direct_handoff"] or legal_direct != ["direct_handoff"] or legal_peek != []:
                anomalies["t360_mask_mismatch"].append({"key": key, "six": legal_six, "peek": legal_peek})
        elif t_phys == g2.EP_LEN - g2.PEEK_STEPS:
            bname = "t_eq_350"
            exp_six = list(g2.DIRECT_ACTIONS) + ["peek_handoff"]
            if (
                legal_six != exp_six
                or "peek_continue" in legal_six
                or "peek_repair" in legal_six
                or legal_direct != list(g2.DIRECT_ACTIONS)
                or legal_peek != ["peek_handoff"]
            ):
                anomalies["t350_mask_mismatch"].append({"key": key, "six": legal_six, "peek": legal_peek})
        else:
            bname = "t_le_340"
            if (
                legal_six != list(g2.KNOWN_ACTIONS)
                or legal_direct != list(g2.DIRECT_ACTIONS)
                or legal_peek != list(g2.PEEK_ACTIONS)
            ):
                anomalies["t_le_340_mask_mismatch"].append({"key": key, "t_phys": t_phys, "six": legal_six})

        buckets[bname].append(key)
        legal_by_bucket.setdefault(bname, {"six": legal_six, "direct": legal_direct, "peek": legal_peek})

        exp_valid_peek = len(legal_peek) > 0
        if cand.get("valid_peek") is not exp_valid_peek:
            anomalies["valid_peek_index_mismatch"].append({
                "key": key, "t_phys": t_phys, "index": cand.get("valid_peek"), "expected": exp_valid_peek,
            })
        disk = disk_atoms_by_key.get(key)
        if disk is not None:
            sp_skipped = disk["atom"].get("expansion", {}).get("arms", {}).get("shared_peek_prefix", {}).get("skipped")
            if bool(sp_skipped) != (not exp_valid_peek):
                anomalies["atom_peek_skipped_budget_mismatch"].append({
                    "key": key, "t_phys": t_phys, "skipped": sp_skipped, "expected_skipped": not exp_valid_peek,
                })

    if expected_counts is not None:
        if "t_eq_350" in expected_counts and len(buckets["t_eq_350"]) != expected_counts["t_eq_350"]:
            anomalies["t350_count_mismatch"].append({
                "expected": expected_counts["t_eq_350"], "actual": len(buckets["t_eq_350"]),
            })
        if "t_eq_360" in expected_counts and len(buckets["t_eq_360"]) != expected_counts["t_eq_360"]:
            anomalies["t360_count_mismatch"].append({
                "expected": expected_counts["t_eq_360"], "actual": len(buckets["t_eq_360"]),
            })

    anomaly_counts = {k: len(v) for k, v in sorted(anomalies.items())}
    return {
        "passed": len(anomalies) == 0,
        "mask_inputs_only": ["t_phys"],
        "mask_excluded_sources": ["oracle", "branch_outcomes", "failure_labels", "cost_labels", "future_tasks"],
        "counts": {
            "t_le_340": len(buckets["t_le_340"]),
            "t_eq_350": len(buckets["t_eq_350"]),
            "t_eq_360": len(buckets["t_eq_360"]),
        },
        "t_eq_350_keys": buckets["t_eq_350"],
        "t_eq_360_keys": buckets["t_eq_360"],
        "legal_actions_by_budget_bucket": legal_by_bucket,
        "asset_index_valid_peek_consistent": "valid_peek_index_mismatch" not in anomalies,
        "anomaly_counts": anomaly_counts,
        "anomalies": {k: v[:25] for k, v in sorted(anomalies.items())},
    }


# ---------------------------------------------------------------- Section 9: Whitelist Projection Audit

def audit_whitelist_projection(
    candidates_by_key: dict[str, dict],
    projected_prefixes: dict[str, list[dict]],
    chain_meta: dict[str, dict],
    validated_arrays: dict[str, dict[str, np.ndarray]],
) -> dict:
    """Validate whitelisted record projection for nopeek/blind/informed without building scalers/PCA/matrices."""
    anomalies: dict[str, list] = defaultdict(list)
    observed_keys: dict[str, set[str]] = {"nopeek": set(), "blind": set(), "informed": set()}
    observed_block_keys: set[str] = set()
    projected_counts: Counter = Counter()
    history_window_lengths: Counter = Counter()
    prefix_summary_struct_ok = 0

    for key in sorted(candidates_by_key):
        if key not in projected_prefixes or key not in chain_meta:
            anomalies["missing_prefix_for_projection"].append(key)
            continue
        meta = chain_meta[key]
        prefix_blocks = projected_prefixes[key]
        t_phys = meta["t_phys"]
        remaining = g2.EP_LEN - t_phys
        if remaining < 0 or remaining > g2.EP_LEN - g2.BLOCK_STRIDE:
            anomalies["invalid_remaining_budget"].append({"key": key, "remaining": remaining})
            continue

        win_len = min(len(prefix_blocks), g2.HISTORY_L)
        history_window_lengths[str(win_len)] += 1
        if len(prefix_blocks) != t_phys // g2.BLOCK_STRIDE:
            anomalies["prefix_length_mismatch"].append({"key": key, "len": len(prefix_blocks), "t_phys": t_phys})
            continue

        for blk in prefix_blocks:
            observed_block_keys.update(blk.keys())

        base_rec = {
            "task_name": meta["task_name"],
            "subtask_index": meta["subtask_index"],
            "is_last_subtask": meta["is_last_subtask"],
            "t_phys": t_phys,
            "prefix_blocks": prefix_blocks,
        }
        try:
            g2.validate_record(base_rec, "nopeek")
        except g2.FailClosed as exc:
            anomalies["nopeek_projection_invalid"].append({"key": key, "reason": exc.reason})
            continue
        observed_keys["nopeek"].update(base_rec.keys())
        projected_counts["nopeek"] += 1
        prefix_summary_struct_ok += 1

        if key in validated_arrays:
            arrs = validated_arrays[key]
            blind_rec = dict(base_rec)
            for rk in g2.RETURN_KEYS:
                blind_rec[rk] = arrs[rk]
            try:
                g2.validate_record(blind_rec, "blind")
            except g2.FailClosed as exc:
                anomalies["blind_projection_invalid"].append({"key": key, "reason": exc.reason})
                continue
            observed_keys["blind"].update(blind_rec.keys())
            projected_counts["blind"] += 1

            inf_rec = dict(blind_rec)
            for pk in g2.PEEK_KEYS:
                inf_rec[pk] = arrs[pk]
            try:
                g2.validate_record(inf_rec, "informed")
            except g2.FailClosed as exc:
                anomalies["informed_projection_invalid"].append({"key": key, "reason": exc.reason})
                continue
            observed_keys["informed"].update(inf_rec.keys())
            projected_counts["informed"] += 1

    for group in ("nopeek", "blind", "informed"):
        expected = set(g2.GROUP_KEYS[group])
        if projected_counts[group] > 0 and observed_keys[group] != expected:
            anomalies[f"whitelist_key_set_mismatch_{group}"].append({
                "expected": sorted(expected), "observed": sorted(observed_keys[group]),
            })
    if observed_block_keys and observed_block_keys != set(g2.BLOCK_FIELDS):
        anomalies["whitelist_block_keys_mismatch"].append({
            "expected": sorted(g2.BLOCK_FIELDS), "observed": sorted(observed_block_keys),
        })

    all_observed_keys = observed_keys["nopeek"] | observed_keys["blind"] | observed_keys["informed"] | observed_block_keys
    forbidden_present = sorted(k for k in FORBIDDEN_SELECTOR_SAMPLE_KEYS if k in all_observed_keys)
    if forbidden_present:
        anomalies["forbidden_fields_leaked_into_projection"].extend(forbidden_present)

    forbidden_guard_rejections = {}
    if projected_prefixes:
        sample_key = next(iter(sorted(projected_prefixes)))
        meta = chain_meta[sample_key]
        sample_base = {
            "task_name": meta["task_name"],
            "subtask_index": meta["subtask_index"],
            "is_last_subtask": meta["is_last_subtask"],
            "t_phys": meta["t_phys"],
            "prefix_blocks": projected_prefixes[sample_key],
        }
        probe_keys = (
            "oracle_last", "failure_mode", "local_joint_ok", "cost_arm_total_steps",
            "I_peek_robot_obs", "I_peek_ee_pos", "tcp_return_error_mm", "max_block_drift_mm",
            "contact_changed", "rgb_static", "history_visual_grid", "flower_hidden_state",
            "command_bits", "chain_id",
        )
        for fk in probe_keys:
            bad = dict(sample_base)
            bad[fk] = 0.0
            try:
                g2.validate_record(bad, "nopeek")
                anomalies["forbidden_guard_failed_to_reject"].append(fk)
                forbidden_guard_rejections[fk] = False
            except g2.FailClosed:
                forbidden_guard_rejections[fk] = True

    anomaly_counts = {k: len(v) for k, v in sorted(anomalies.items())}
    return {
        "passed": len(anomalies) == 0 and prefix_summary_struct_ok == len(candidates_by_key),
        "projected_counts": dict(projected_counts),
        "prefix_summary_structural_available_count": prefix_summary_struct_ok,
        "history_window_lengths": dict(sorted(history_window_lengths.items())),
        "observed_keys": {g: sorted(v) for g, v in observed_keys.items()},
        "observed_block_keys": sorted(observed_block_keys),
        "expected_keys": {g: list(g2.GROUP_KEYS[g]) for g in ("nopeek", "blind", "informed")},
        "expected_block_keys": list(g2.BLOCK_FIELDS),
        "forbidden_fields_present": forbidden_present,
        "forbidden_guard_all_rejected": bool(forbidden_guard_rejections) and all(forbidden_guard_rejections.values()),
        "forbidden_guard_probes": forbidden_guard_rejections,
        "scaler_constructed": False,
        "pca_constructed": False,
        "model_matrix_constructed": False,
        "anomaly_counts": anomaly_counts,
        "anomalies": {k: v[:25] for k, v in sorted(anomalies.items())},
    }


# ---------------------------------------------------------------- Orchestrator & Failure Handling

def _build_failure_report(
    *,
    root: Path,
    stage: str,
    ftype: str,
    reason: str,
    reasons: list[str],
    checks: dict,
    source_digest_obj: dict | None = None,
    protected_before: dict | None = None,
    read_file_counts: dict | None = None,
    dirty_report: dict | None = None,
) -> dict:
    rev = None
    try:
        rev = _git("rev-parse", "HEAD", cwd=root)
    except Exception:
        rev = None
    return {
        **_p2_base_flags(),
        "passed": False,
        "failure_stage": stage,
        "failure_type": ftype,
        "failure_reason": reason,
        "fail_closed_reasons": list(dict.fromkeys(reasons)),
        "git_revision": rev,
        "p1_source_commit": P1_SOURCE_COMMIT,
        "p1_report_commit": P1_REPORT_COMMIT,
        "frozen_spec_commit": FROZEN_SPEC_COMMIT,
        "code_dirty": None if dirty_report is None else dirty_report.get("code_dirty"),
        "code_dirty_detail": None if dirty_report is None else dirty_report.get("detail"),
        "source_digest": source_digest_obj,
        "source_digest_sha256": None if source_digest_obj is None else source_digest_obj.get("source_digest_sha256"),
        "spec_sha256": _safe_sha(root / SPEC_PATH),
        "config_sha256": _safe_sha(root / CONFIG_PATH),
        "asset_index_sha256": _safe_sha(root / ASSET_INDEX_PATH),
        "p1_report_sha256": _safe_sha(root / P1_PRECHECK_PATH),
        "old_cpu_precheck_sha256": _safe_sha(root / OLD_PRECHECK_PATH),
        "protected_before": protected_before,
        "read_file_counts": read_file_counts or {},
        "environment": {
            "startup_env": STARTUP_ENV,
            "current_CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "current_PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "forbidden_runtime_modules": _forbidden_p2_runtime_modules(),
            "sklearn_imported": any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "checks": checks,
    }


def run_p2_audit(
    *,
    root: Path = ROOT,
    out_path: Path | None = None,
    expected_source_digest: str | None = None,
    source_files: tuple[str, ...] | None = None,
    expected_protected_map: dict[str, str] | None = None,
    expected_counts: dict | None = EXPECTED_REAL_COUNTS,
    check_git_dirty: bool = True,
    require_startup_env: bool = True,
    fail_hook=None,
) -> dict:
    """Run full P2 real-data read-only interface audit; always emit structured JSON on failure."""
    root = Path(root)
    checks: dict[str, dict] = {}
    reasons: list[str] = []
    stage = "init"
    sd_before: dict | None = None
    prot_before: dict | None = None
    dirty: dict | None = None
    read_counts: Counter = Counter()

    def _note_fail(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    def _maybe_hook(st: str) -> None:
        if fail_hook is not None:
            fail_hook(st)

    try:
        stage = "env_and_runtime"
        _maybe_hook(stage)
        cuda_empty = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        no_pyc = os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
        threads = g2.thread_audit()
        forb_mods = _forbidden_p2_runtime_modules()
        sklearn_imp = any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules)
        env_ok = bool(cuda_empty and threads["passed"] and not forb_mods and not sklearn_imp)
        if require_startup_env:
            env_ok = bool(env_ok and no_pyc)
        checks["env_and_runtime"] = {
            "passed": env_ok,
            "cuda_visible_devices_empty": cuda_empty,
            "pythondontwritebytecode_one": no_pyc,
            "threads": threads,
            "forbidden_runtime_modules": forb_mods,
            "sklearn_imported": sklearn_imp,
        }
        if not cuda_empty:
            raise g2.FailClosed("cuda_visible_devices_not_empty")
        if require_startup_env and not no_pyc:
            raise g2.FailClosed("pythondontwritebytecode_not_one")
        if not threads["passed"]:
            _note_fail("threads_not_single")
        if forb_mods:
            joined = ",".join(forb_mods)
            raise g2.FailClosed(f"forbidden_runtime_modules:{joined}")
        if sklearn_imp:
            raise g2.FailClosed("sklearn_imported_in_p2")

        stage = "protected_before"
        _maybe_hook(stage)
        exp_prot = expected_protected_map if expected_protected_map is not None else build_expected_protected_map(root)
        prot_before = snapshot_protected_assets(root, exp_prot)
        read_counts["protected_hashed_before"] = prot_before["count"]
        checks["protected_before"] = {
            "passed": prot_before["passed"],
            "count": prot_before["count"],
            "missing": prot_before["missing"],
            "mismatches": prot_before["mismatches"],
        }
        if not prot_before["passed"]:
            _note_fail("protected_file_hash_mismatch_before")

        stage = "source_digest_before"
        _maybe_hook(stage)
        sd_before = compute_source_digest(root, source_files)
        sd_expected_ok = (expected_source_digest is None or sd_before["source_digest_sha256"] == expected_source_digest)
        checks["source_digest_before"] = {
            "passed": sd_expected_ok,
            "source_digest_sha256": sd_before["source_digest_sha256"],
            "expected_source_digest": expected_source_digest,
            "file_count": len(sd_before["files"]),
        }
        if not sd_expected_ok:
            _note_fail("source_digest_mismatch")

        stage = "workset"
        _maybe_hook(stage)
        workset_rep, candidates_by_key, disk_atoms_by_key, sets_meta = audit_workset(root, expected_counts)
        checks["workset"] = workset_rep
        for k, v in workset_rep["read_counts"].items():
            read_counts[k] += v
        if not workset_rep["passed"]:
            for ak in workset_rep["anomaly_counts"]:
                _note_fail(f"workset:{ak}")

        stage = "arm_outcomes_and_labels"
        _maybe_hook(stage)
        exp_arm_rows = expected_counts.get("arm_outcome_rows") if expected_counts else None
        labels_rep, _ = audit_arm_outcomes_and_labels(root, candidates_by_key, sets_meta, exp_arm_rows)
        checks["arm_outcomes_and_labels"] = labels_rep
        for k, v in labels_rep["read_counts"].items():
            read_counts[k] += v
        if not labels_rep["passed"]:
            for ak in labels_rep["anomaly_counts"]:
                _note_fail(f"labels:{ak}")

        stage = "history_chains"
        _maybe_hook(stage)
        chains_rep, projected_prefixes, chain_meta = audit_history_chains(
            root,
            candidates_by_key,
            expected_chain_ids=sets_meta.get("union", set()),
            chain_index_rows=sets_meta.get("chain_index_rows", {}),
        )
        checks["history_chains"] = chains_rep
        for k, v in chains_rep["read_counts"].items():
            read_counts[k] += v
        if not chains_rep["passed"]:
            for ak in chains_rep["anomaly_counts"]:
                _note_fail(f"chains:{ak}")

        stage = "peek_npz"
        _maybe_hook(stage)
        npz_rep, validated_arrays = audit_peek_npz(root, candidates_by_key, disk_atoms_by_key)
        checks["peek_npz"] = npz_rep
        for k, v in npz_rep["read_counts"].items():
            read_counts[k] += v
        if not npz_rep["passed"]:
            for ak in npz_rep["anomaly_counts"]:
                _note_fail(f"npz:{ak}")
            if npz_rep["actual_valid_peek"] != npz_rep["expected_valid_peek"]:
                _note_fail("npz:valid_peek_count_mismatch")

        stage = "budget_and_masks"
        _maybe_hook(stage)
        budget_rep = audit_budget_and_masks(candidates_by_key, disk_atoms_by_key, expected_counts)
        checks["budget_and_masks"] = budget_rep
        if not budget_rep["passed"]:
            for ak in budget_rep["anomaly_counts"]:
                _note_fail(f"budget:{ak}")

        stage = "whitelist_projection"
        _maybe_hook(stage)
        proj_rep = audit_whitelist_projection(candidates_by_key, projected_prefixes, chain_meta, validated_arrays)
        checks["whitelist_projection"] = proj_rep
        if not proj_rep["passed"]:
            for ak in proj_rep["anomaly_counts"]:
                _note_fail(f"projection:{ak}")

        stage = "protected_after"
        _maybe_hook(stage)
        prot_after = snapshot_protected_assets(root, exp_prot)
        read_counts["protected_hashed_after"] = prot_after["count"]
        prot_unchanged = prot_after["passed"] and (prot_after["hashes"] == prot_before["hashes"])
        checks["protected_after"] = {
            "passed": prot_unchanged,
            "count": prot_after["count"],
            "unchanged_vs_before": prot_after["hashes"] == prot_before["hashes"],
            "missing": prot_after["missing"],
            "mismatches": prot_after["mismatches"],
        }
        if not prot_unchanged:
            _note_fail("protected_file_hash_changed")

        stage = "source_digest_after"
        _maybe_hook(stage)
        sd_after = compute_source_digest(root, source_files)
        sd_consistent = (
            sd_after["source_digest_sha256"] == sd_before["source_digest_sha256"]
            and (expected_source_digest is None or sd_after["source_digest_sha256"] == expected_source_digest)
        )
        checks["source_digest_after"] = {
            "passed": sd_consistent,
            "source_digest_sha256": sd_after["source_digest_sha256"],
            "unchanged_vs_before": sd_after["source_digest_sha256"] == sd_before["source_digest_sha256"],
        }
        if not sd_consistent:
            _note_fail("source_digest_mismatch")

        stage = "code_dirty_and_runtime_final"
        _maybe_hook(stage)
        if check_git_dirty:
            dirty = code_dirty_report(root)
            checks["code_dirty"] = {"passed": not dirty["code_dirty"], **dirty}
            if dirty["code_dirty"]:
                _note_fail("code_dirty_true")
        else:
            dirty = {"code_dirty": False, "detail": [], "watched": [], "skipped_for_synthetic_root": True}
            checks["code_dirty"] = {"passed": True, **dirty}

        forb_final = _forbidden_p2_runtime_modules()
        sklearn_final = any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules)
        checks["runtime_final"] = {
            "passed": (not forb_final and not sklearn_final),
            "forbidden_runtime_modules": forb_final,
            "sklearn_imported": sklearn_final,
            "zero_fit_pca_scoring_calls_proven_by_no_sklearn_import": not sklearn_final,
        }
        if forb_final:
            joined = ",".join(forb_final)
            _note_fail(f"forbidden_runtime_modules_final:{joined}")
        if sklearn_final:
            _note_fail("sklearn_imported_final")

        rev = None
        if check_git_dirty:
            try:
                rev = _git("rev-parse", "HEAD", cwd=root)
            except Exception:
                rev = None

        data_read_keys = (
            "config", "asset_index", "chain_index_csv", "candidate_arm_outcomes_csv",
            "natural_atoms", "directed_atoms", "gate1a_chains", "peek_npz_opened",
        )
        total_data_files_read = sum(read_counts[k] for k in data_read_keys)
        read_summary = {
            "total_data_files_read": total_data_files_read,
            "by_category": {k: read_counts[k] for k in data_read_keys},
            "protected_files_hashed_each_pass": prot_before["count"],
        }

        passed = len(reasons) == 0 and all(bool(v.get("passed")) for v in checks.values())
        report = {
            **_p2_base_flags(),
            "passed": passed,
            "failure_stage": None if passed else "check_assertions",
            "failure_type": None if passed else "PrecheckAssertionFailed",
            "failure_reason": None if passed else "; ".join(reasons[:10]),
            "fail_closed_reasons": reasons,
            "git_revision": rev,
            "p1_source_commit": P1_SOURCE_COMMIT,
            "p1_report_commit": P1_REPORT_COMMIT,
            "frozen_spec_commit": FROZEN_SPEC_COMMIT,
            "code_dirty": dirty["code_dirty"],
            "code_dirty_detail": dirty["detail"],
            "source_digest": sd_after,
            "source_digest_sha256": sd_after["source_digest_sha256"],
            "spec_sha256": _safe_sha(root / SPEC_PATH),
            "config_sha256": _safe_sha(root / CONFIG_PATH),
            "asset_index_sha256": _safe_sha(root / ASSET_INDEX_PATH),
            "candidate_arm_outcomes_sha256": _safe_sha(root / CSV_OUTCOMES_PATH),
            "chain_index_sha256": _safe_sha(root / CHAIN_INDEX_PATH),
            "p1_report_sha256": _safe_sha(root / P1_PRECHECK_PATH),
            "old_cpu_precheck_sha256": _safe_sha(root / OLD_PRECHECK_PATH),
            "protected_files_sha256": {
                "count": prot_after["count"],
                "unchanged": prot_unchanged,
                "before": prot_before["hashes"],
                "after": prot_after["hashes"],
            },
            "read_file_counts": read_summary,
            "environment": {
                "startup_env": STARTUP_ENV,
                "current_CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "current_PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
                "threads": threads,
                "forbidden_runtime_modules": forb_final,
                "sklearn_imported": sklearn_final,
                "python": sys.version.split()[0],
                "numpy": np.__version__,
            },
            "checks": checks,
        }
    except g2.FailClosed as exc:
        _note_fail(exc.reason)
        report = _build_failure_report(
            root=root,
            stage=stage,
            ftype="FailClosed",
            reason=exc.reason,
            reasons=reasons,
            checks=checks,
            source_digest_obj=sd_before,
            protected_before=prot_before,
            read_file_counts=dict(read_counts),
            dirty_report=dirty,
        )
    except Exception as exc:
        _note_fail(f"{type(exc).__name__}:{exc}")
        report = _build_failure_report(
            root=root,
            stage=stage,
            ftype=type(exc).__name__,
            reason=str(exc),
            reasons=reasons,
            checks=checks,
            source_digest_obj=sd_before,
            protected_before=prot_before,
            read_file_counts=dict(read_counts),
            dirty_report=dirty,
        )

    if out_path is not None:
        atomic_write_p2_report(Path(out_path), report, root=root)
    return report


# ---------------------------------------------------------------- Synthetic Self-Test Fixture

def build_synthetic_fixture(root: Path) -> dict:
    """Build a minimal valid synthetic repo tree under root for --self-test and unit tests."""
    root = Path(root)
    for rel in (
        "configs", "docs", "scripts", "tests",
        "outputs/gate1b_m1_analysis",
        "outputs/gate1b_m1_review",
        "outputs/gate2_selector_cpu_prep",
        GATE1A_CHAINS_DIR,
        NAT_CAND_DIR,
        DIR_CAND_DIR,
        NAT_PEEK_DIR,
        DIR_PEEK_DIR,
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)

    for rel, content in (
        (SPEC_PATH, "synthetic frozen spec v1\n"),
        (P2_SCRIPT_PATH, "# synthetic p2 script\n"),
        (P1_SCRIPT_PATH, "# synthetic p1 script\n"),
        (P1_TEST_PATH, "# synthetic p1 test\n"),
        (P2_TEST_PATH, "# synthetic p2 test\n"),
        (OLD_PRECHECK_PATH, '{"archived": true}\n'),
        (P1_PRECHECK_PATH, '{"p1": true}\n'),
    ):
        (root / rel).write_text(content, encoding="utf-8")

    c_nat, c_ov, c_dir, c_zero = (
        "chain_nat_000", "chain_ov_001", "chain_dir_002", "chain_zero_003",
    )
    cfg = {
        "sets": {
            "natural_ids": [c_nat, c_ov, c_zero],
            "directed_ids": [c_ov, c_dir],
            "union_ids": [c_nat, c_ov, c_dir, c_zero],
        }
    }
    (root / CONFIG_PATH).write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    seq = [
        "lift_blue_block_table",
        "place_in_slider",
        "rotate_pink_block_right",
        "push_blue_block_left",
        "stack_block",
    ]

    def make_blocks(max_t: int) -> list[dict]:
        blks = []
        for idx, t in enumerate(range(10, max_t + 1, 10)):
            blks.append({
                "t_phys": t,
                "t_det": t,
                "detector_score": min(0.95, 0.05 * (idx + 1)),
                "detector_first_trigger": idx == 2,
                "tcp_pos": [0.1, -0.1, 0.5],
                "tcp_orn": [3.0, 0.0, 1.0],
                "delta_tcp_pos_prev_m": None if idx == 0 else [0.01, 0.0, 0.0],
                "delta_tcp_orn_prev_rad": None if idx == 0 else [0.0, 0.01, 0.0],
                "gripper_cmd_last": 1.0,
                "static_grid_l1_start": 0.05,
                "static_grid_l1_prev": None if idx == 0 else 0.02,
                "gripper_grid_l1_start": 0.06,
                "gripper_grid_l1_prev": None if idx == 0 else 0.03,
                "oracle_last": False,
                "oracle_steps": [False] * 10,
                "command_bits": [[0] * 7] * 10,
                "rgb_static_sha256": "deadbeef",
                "rgb_gripper_sha256": "cafebabe",
            })
        return blks

    chain_specs = {
        c_nat: (5, {0: 60, 1: 40, 2: 30, 3: 30, 4: 40}),
        c_ov: (3, {0: 40, 1: 40, 2: 350}),
        c_dir: (4, {0: 40, 1: 40, 2: 40, 3: 360}),
        c_zero: (1, {0: 40}),
    }
    chain_shas = {}
    for cid, (n_sub, max_ts) in chain_specs.items():
        obj = {
            "chain_id": cid,
            "sequence": seq,
            "subtasks": [
                {"index": i, "name": seq[i], "blocks": make_blocks(max_ts[i])}
                for i in range(n_sub)
            ],
        }
        cp = root / GATE1A_CHAINS_DIR / f"{cid}.json"
        cp.write_text(json.dumps(obj), encoding="utf-8")
        chain_shas[cid] = _sha256(cp)

    cand_defs = [
        {"cid": c_nat, "si": 0, "t": 30, "src": "natural", "idx": 0, "stay": True},
        {"cid": c_nat, "si": 4, "t": 20, "src": "natural", "idx": 1, "stay": False},
        {"cid": c_ov, "si": 2, "t": 350, "src": "natural", "idx": 2, "stay": False},
        {"cid": c_dir, "si": 0, "t": 20, "src": "directed_nonoverlap", "idx": 0, "stay": False},
        {"cid": c_dir, "si": 3, "t": 360, "src": "directed_nonoverlap", "idx": 1, "stay": False},
    ]

    def write_valid_npz(path: Path) -> None:
        np.savez(
            path,
            I_return_static_grid=np.zeros((8, 8, 3), dtype=np.float64),
            I_return_gripper_grid=np.zeros((4, 4, 3), dtype=np.float64),
            I_return_valid_token_mean=np.zeros((1024,), dtype=np.float64),
            I_return_robot_obs=np.zeros((15,), dtype=np.float64),
            I_peek_static_grid=np.ones((8, 8, 3), dtype=np.float64) * 0.2,
            I_peek_gripper_grid=np.ones((4, 4, 3), dtype=np.float64) * 0.3,
            I_peek_valid_token_mean=np.ones((1024,), dtype=np.float64) * 0.1,
            I_peek_robot_obs=np.ones((15,), dtype=np.float64) * 9.9,
        )

    asset_rows = []
    csv_rows = []
    cand_count_chain: Counter = Counter()
    for cd in cand_defs:
        cid, si, t_phys, src, cidx = cd["cid"], cd["si"], cd["t"], cd["src"], cd["idx"]
        key = f"{cid}_s{si}_t{t_phys}"
        cand_count_chain[cid] += 1
        cdir = NAT_CAND_DIR if src == "natural" else DIR_CAND_DIR
        pdir = NAT_PEEK_DIR if src == "natural" else DIR_PEEK_DIR
        valid_peek = t_phys <= 350

        if valid_peek:
            npz_path = (root / pdir / f"{key}_return.npz").resolve()
            write_valid_npz(npz_path)
            sp = {
                "skipped": False,
                "peek_obs_files": {"npz": str(npz_path)},
                "I_peek": {"ee_pos": [0.1, 0.2, 0.3]},
                "I_return": {"ee_pos": [0.1, 0.2, 0.3]},
                "tcp_return_error_mm": 12.3,
                "max_block_drift_mm": 4.5,
                "contact_changed": False,
                "grasp_retained": True,
                "oracle_before_peek": False,
            }
        else:
            sp = {
                "skipped": True,
                "peek_obs_files": None,
                "termination": {"termination_reason": "peek_skipped_insufficient_budget"},
            }

        arms = {"shared_peek_prefix": sp}
        if cd["stay"]:
            stay_npz = (root / pdir / f"{key}_stay.npz").resolve()
            write_valid_npz(stay_npz)
            arms["peek_and_stay"] = {"peek_obs_files": {"npz": str(stay_npz)}}

        cand_obj = {
            "chain_id": cid,
            "subtask_index": si,
            "t_phys": t_phys,
            "t_det": t_phys,
            "candidate_after_first_failure": False,
            "peek_and_stay_selected": bool(cd["stay"]),
        }
        atom_obj = {"chain_id": cid, "candidate": cand_obj, "expansion": {"arms": arms}}
        if src == "natural":
            cand_obj["natural_candidate_index"] = cidx
        else:
            cand_obj["directed_candidate_index"] = cidx
            atom_obj["directed_candidate_index"] = cidx

        ap = root / cdir / f"{key}.json"
        ap.write_text(json.dumps(atom_obj), encoding="utf-8")
        asha = _sha256(ap)

        n_sub = chain_specs[cid][0]
        asset_rows.append({
            "key": key,
            "chain_id": cid,
            "subtask_index": si,
            "t_phys": t_phys,
            "task": seq[si],
            "atom_path": f"{cdir}/{key}.json",
            "atom_sha256": asha,
            "gate1a_file": f"{GATE1A_CHAINS_DIR}/{cid}.json",
            "gate1a_sha256": chain_shas[cid],
            "in_union": True,
            "in_natural": cid in (c_nat, c_ov),
            "in_directed_full": cid in (c_ov, c_dir),
            "in_directed_nonoverlap": cid == c_dir,
            "in_overlap": cid == c_ov,
            "natural_candidate_index": cidx if src == "natural" else None,
            "directed_candidate_index": cidx if src == "directed_nonoverlap" else None,
            "n_sequence": len(seq),
            "n_sealed_subtasks": n_sub,
            "truncated_sequence_last_executed": (si == n_sub - 1 and n_sub < len(seq)),
            "valid_peek": valid_peek,
            "candidate_after_first_failure": False,
            "peek_and_stay_selected": bool(cd["stay"]),
        })

        for arm in g2.KNOWN_ACTIONS:
            if t_phys == 360 and arm in ("direct_continue", "direct_repair", "peek_continue", "peek_repair"):
                lbl = ""
                status = "not_executable"
            elif t_phys == 360 and arm == "peek_handoff":
                lbl = "True"
                status = "handoff_without_peek_insufficient_budget"
            elif t_phys == 350 and arm in ("peek_continue", "peek_repair"):
                lbl = "False"
                status = "executed_budget_exhausted_after_peek"
            else:
                lbl = "True" if arm.endswith("handoff") else "False"
                status = "executed"
            csv_rows.append({
                "key": key,
                "arm": arm,
                "chain_id": cid,
                "subtask_index": str(si),
                "t_phys": str(t_phys),
                "task": seq[si],
                "arm_status": status,
                "local_joint_ok": lbl,
            })

    (root / ASSET_INDEX_PATH).write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in asset_rows) + "\n",
        encoding="utf-8",
    )

    with (root / CSV_OUTCOMES_PATH).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    with (root / CHAIN_INDEX_PATH).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "chain_id", "in_natural", "in_directed_full",
                "in_directed_nonoverlap", "in_overlap", "n_candidates",
            ],
        )
        w.writeheader()
        for cid in (c_nat, c_ov, c_dir, c_zero):
            w.writerow({
                "chain_id": cid,
                "in_natural": str(cid in (c_nat, c_ov, c_zero)),
                "in_directed_full": str(cid in (c_ov, c_dir)),
                "in_directed_nonoverlap": str(cid == c_dir),
                "in_overlap": str(cid == c_ov),
                "n_candidates": str(cand_count_chain[cid]),
            })

    protected_map = {
        SPEC_PATH: _sha256(root / SPEC_PATH),
        CONFIG_PATH: _sha256(root / CONFIG_PATH),
        ASSET_INDEX_PATH: _sha256(root / ASSET_INDEX_PATH),
        CSV_OUTCOMES_PATH: _sha256(root / CSV_OUTCOMES_PATH),
        CHAIN_INDEX_PATH: _sha256(root / CHAIN_INDEX_PATH),
        OLD_PRECHECK_PATH: _sha256(root / OLD_PRECHECK_PATH),
        P1_PRECHECK_PATH: _sha256(root / P1_PRECHECK_PATH),
    }
    expected_counts = {
        "union_chains": 4,
        "natural_chains": 3,
        "directed_full_chains": 2,
        "directed_nonoverlap_chains": 1,
        "natural_only_chains": 2,
        "overlap_chains": 1,
        "directed_only_chains": 1,
        "unique_candidates": 5,
        "natural_candidates": 3,
        "directed_nonoverlap_candidates": 2,
        "main_support": 3,
        "sensitivity_support": 5,
        "main_natural": 2,
        "main_directed_nonoverlap": 1,
        "arm_outcome_rows": 30,
        "t_eq_350": 1,
        "t_eq_360": 1,
        "expected_valid_peek": 4,
    }
    return {
        "expected_protected_map": protected_map,
        "expected_counts": expected_counts,
        "source_files": discover_source_digest_files(root),
        "chains": {"nat": c_nat, "ov": c_ov, "dir": c_dir},
    }


def self_test() -> dict:
    """Synthetic-only self-test; never reads real Gate 1B data."""
    with tempfile.TemporaryDirectory(prefix="p2_self_test_") as td:
        troot = Path(td)
        fx = build_synthetic_fixture(troot)
        out_ok = troot / P2_OUT_PATH
        sd = compute_source_digest(troot, fx["source_files"])["source_digest_sha256"]
        rep_ok = run_p2_audit(
            root=troot,
            out_path=out_ok,
            expected_source_digest=sd,
            source_files=fx["source_files"],
            expected_protected_map=fx["expected_protected_map"],
            expected_counts=fx["expected_counts"],
            check_git_dirty=False,
            require_startup_env=False,
        )
        out_bad = troot / "outputs/gate2_selector_cpu_prep/bad.json"
        rep_bad = run_p2_audit(
            root=troot,
            out_path=out_bad,
            expected_source_digest="0" * 64,
            source_files=fx["source_files"],
            expected_protected_map=fx["expected_protected_map"],
            expected_counts=fx["expected_counts"],
            check_git_dirty=False,
            require_startup_env=False,
        )
        forb = _forbidden_p2_runtime_modules()
        passed = bool(
            rep_ok["passed"] is True
            and out_ok.is_file()
            and rep_bad["passed"] is False
            and "source_digest_mismatch" in rep_bad["fail_closed_reasons"]
            and out_bad.is_file()
            and not forb
        )
        return {
            "passed": passed,
            "synthetic_only": True,
            "positive_passed": rep_ok["passed"],
            "negative_source_digest_rejected": not rep_bad["passed"],
            "forbidden_runtime_modules": forb,
            "sklearn_imported": any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules),
        }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Gate 2 P2 real-data read-only interface precheck")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true", help="Run synthetic-only self-test")
    g.add_argument("--run-p2", action="store_true", help="Run real-data read-only P2 interface precheck")
    ap.add_argument("--out", type=str, default=P2_OUT_PATH, help="Report output path (relative to repo root or absolute)")
    ap.add_argument("--expected-source-digest", type=str, default=None, help="Optional expected source digest SHA256")
    args = ap.parse_args(argv)

    if args.self_test:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            print("refusing: CUDA_VISIBLE_DEVICES must be empty", file=sys.stderr)
            return 2
        rep = self_test()
        print(json.dumps(rep, indent=1, sort_keys=True))
        return 0 if rep["passed"] else 1

    out_path = _resolve_repo_or_abs_path(args.out, ROOT)
    rep = run_p2_audit(
        root=ROOT,
        out_path=out_path,
        expected_source_digest=args.expected_source_digest,
        check_git_dirty=True,
        require_startup_env=True,
    )
    summary = {
        "passed": rep["passed"],
        "stop_point": rep.get("stop_point"),
        "out": str(out_path),
        "git_revision": rep.get("git_revision"),
        "code_dirty": rep.get("code_dirty"),
        "source_digest_sha256": rep.get("source_digest_sha256"),
        "fail_closed_reasons": rep.get("fail_closed_reasons"),
        "failure_stage": rep.get("failure_stage"),
        "failure_type": rep.get("failure_type"),
        "real_data_fit": rep.get("real_data_fit"),
        "real_data_pca": rep.get("real_data_pca"),
        "real_data_oof": rep.get("real_data_oof"),
        "real_data_scoring": rep.get("real_data_scoring"),
        "gpu_touched": rep.get("gpu_touched"),
        "cuda_initialized": rep.get("cuda_initialized"),
        "gate2_started": rep.get("gate2_started"),
        "p2_started": rep.get("p2_started"),
    }
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
