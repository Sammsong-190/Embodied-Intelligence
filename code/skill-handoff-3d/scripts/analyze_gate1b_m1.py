#!/usr/bin/env python3
"""Gate 1B M1 pure-CPU analysis over the sealed Natural 100 and Directed non-overlap 187 assets.

Reads only. Never starts WorkerSession / PyBullet / Mesa / FLOWER / detector inference and never
initialises CUDA. Writes only under outputs/gate1b_m1_analysis/. Definitions follow
docs/gate1b_m1_analysis_spec_v1.md.

Usage:
  CUDA_VISIBLE_DEVICES="" python scripts/analyze_gate1b_m1.py [--out DIR] [--bootstrap B]
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as _dt
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
REPO = ROOT.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

import m1_outcomes as mo  # noqa: E402
import m1_stats as ms  # noqa: E402

PROTOCOL = "gate1b-m1-cpu-analysis-v1"
STOP_POINT = "m1_cpu_analysis_complete_awaiting_review"
DEFAULT_OUT = ROOT / "outputs/gate1b_m1_analysis"
SPEC = ROOT / "docs/gate1b_m1_analysis_spec_v1.md"
ANALYSIS_SOURCES = ("scripts/analyze_gate1b_m1.py", "scripts/m1_outcomes.py", "scripts/m1_stats.py")
TEST_SOURCES = ("tests/test_gate1b_m1_analysis.py",)

CFG = ROOT / "configs/gate1_train_287.json"
FROZEN = ROOT / "configs/gate1b_frozen_spec.json"
CHAINS = ROOT / "outputs/gate1a_287/chains"
CHAIN_MANIFEST = ROOT / "outputs/gate1a_287/chain_sha256_manifest.json"
NAT = ROOT / "outputs/gate1b_natural_100"
DIR = ROOT / "outputs/gate1b_directed_187"
NAT_RUN_LOG = ROOT / "logs/gate1b_natural_100_run.log"

CORE_FILES = (
    "scripts/gate1b_4chain_gpu_batch.py",
    "scripts/gate1b_real_loop.py",
    "scripts/gate1b_4chain_gpu_prep.py",
    "scripts/gate1b_engineering_batch.py",
    "scripts/bullet_worker.py",
    "src/skill_handoff_3d/worker_session.py",
)
RUNNER_FILES = ("scripts/gate1b_natural_100.py", "scripts/gate1b_directed_187.py")
LINEAGE_COMMITS = {
    "8995dfd": "early Natural launch source binding (precheck git_revision)",
    "769036b": "HEAD at first Natural launch (2 atoms kept)",
    "4444969": "Natural resumed run HEAD (244 kept atoms)",
    "3f895a4": "Natural repair-37 run source",
    "a32587c": "Directed 187 source code revision",
    "c8c2e1e": "Directed 187 run HEAD",
}
PROTECTED_CONTENT = (
    "outputs/gate1b_natural_100",
    "outputs/gate1b_directed_187",
    "outputs/gate1b_4chain_gpu",
    "outputs/gate1a_287",
    "configs",
    "docs/gate1_4_protocol_v1.md",
    "docs/gate1_execution_spec_v1.md",
    "docs/gate1b_execution_spec_v1.md",
    "logs/gate1b_natural_100_run.log",
    *CORE_FILES,
    *RUNNER_FILES,
    "scripts/audit_gate1b_natural_100.py",
    "scripts/audit_gate1b_directed_187.py",
    "scripts/smoke_flower_calvin.py",
)
PROTECTED_METADATA_ONLY = (
    "outputs/calib_200_299/detector_v2",
    "outputs/calib_300_359",
    "outputs/calib_100_199",
    "outputs/manifests/gate_dev.json",
    "outputs/manifests/locked_test.json",
)
EXPECTED = {
    "natural": {"chains": 100, "with": 96, "zero": 4, "candidates": 283, "valid_peek": 283},
    "directed_nonoverlap": {"chains": 187, "with": 185, "zero": 2, "candidates": 591, "valid_peek": 589},
    "overlap": {"chains": 26, "with": 24, "zero": 2, "candidates": 78, "valid_peek": 78},
    "directed_full": {"chains": 213, "with": 209, "zero": 4, "candidates": 669, "valid_peek": 667},
    "union": {"chains": 287, "with": 281, "zero": 6, "candidates": 874, "valid_peek": 872},
}
EXPECTED_DENOMS = {
    "direct_handoff_recorded": 874,
    "direct_continue_repair_current_budget": 872,
    "valid_peek": 872,
    "peek_continue_repair_post_peek_budget": 871,
    "peek_reference_valid": 2616,
    "peek_and_stay_chains": 60,
}
NATURAL_T350 = "a34fb5fbf5a674f15efc5416b0ac8d34886ac49bf39e17002bd171bf8b2a83c5_s2_t350.json"
DIRECTED_T360_INDICES = (180, 243)
EXPECTED_FLIPS = {"natural": {"F_to_T": 12, "T_to_F": 3}, "directed_nonoverlap": {"F_to_T": 39, "T_to_F": 4}}
POPULATIONS = ("natural", "directed_nonoverlap", "overlap", "directed_full", "union")
REPORT_POPS = ("natural", "directed_nonoverlap", "directed_full", "union")
OUTCOMES = ("cur_handed_off", "cur_ok_at_handoff", "local_joint_ok")
COST_FIELDS = (
    "cost_peek_steps", "cost_repair_retreat_steps", "cost_repair_recovery_steps",
    "cost_current_normal_steps", "cost_next_steps", "cost_arm_total_steps",
    "compute_flower_calls_recorded", "compute_detector_calls", "compute_peek_feature_extractions_present",
    "collection_wall_seconds",
)


# ---------------------------------------------------------------- helpers

def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, tuple)):
        return sorted(o)
    raise TypeError(type(o))


def git(*args) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def git_blob_sha(commit: str, rel: str) -> str | None:
    try:
        data = subprocess.check_output(["git", "-C", str(REPO), "show", f"{commit}:code/skill-handoff-3d/{rel}"], stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return None
    return sha256_bytes(data)


def analysis_source_digest() -> dict:
    files = {rel: sha256_file(ROOT / rel) for rel in ANALYSIS_SOURCES}
    material = "\n".join(f"{k}={files[k]}" for k in sorted(files)) + "\n"
    return {"files_sha256": files, "analysis_source_digest_sha256": sha256_bytes(material.encode())}


def _walk(rel: str):
    p = ROOT / rel
    if p.is_file():
        yield p
    elif p.is_dir():
        for q in sorted(p.rglob("*")):
            if q.is_file():
                yield q


def snapshot_protected() -> dict:
    content = {}
    for rel in PROTECTED_CONTENT:
        for p in _walk(rel):
            content[str(p.relative_to(ROOT))] = sha256_file(p)
    meta = {}
    for rel in PROTECTED_METADATA_ONLY:
        for p in _walk(rel):
            st = p.stat()
            meta[str(p.relative_to(ROOT))] = [st.st_size, st.st_mtime_ns]
    digest = sha256_bytes("\n".join(f"{k}={v}" for k, v in sorted(content.items())).encode())
    return {"content_sha256": content, "metadata_size_mtime_ns": meta, "content_digest_sha256": digest}


def compare_snapshots(a: dict, b: dict) -> dict:
    out = {}
    for sec in ("content_sha256", "metadata_size_mtime_ns"):
        x, y = a[sec], b[sec]
        out[sec] = {
            "added": sorted(set(y) - set(x)),
            "removed": sorted(set(x) - set(y)),
            "changed": sorted(k for k in set(x) & set(y) if x[k] != y[k]),
        }
    out["unchanged"] = all(not v for s in ("content_sha256", "metadata_size_mtime_ns") for v in out[s].values())
    return out


def task_family(name: str) -> str:
    return name.split("_", 1)[0]


def ff_stratum(first_failure, si: int) -> str:
    if first_failure is None:
        return "chain_without_failure"
    if si < int(first_failure):
        return "before_first_failure"
    if si == int(first_failure):
        return "first_failure_subtask"
    return "after_first_failure"


def atom_name(cid: str, si: int, t: int) -> str:
    return f"{cid}_s{int(si)}_t{int(t)}.json"


# ---------------------------------------------------------------- workset + index

def recompute_worksets(sealed: dict, cfg: dict, frozen: dict) -> dict:
    from gate1b_4chain_gpu_batch import is_truncated_sequence_last_executed, list_rule_a_candidates

    params = frozen["candidate_rule"]
    nat_ids = list(cfg["sets"]["natural_ids"])
    dir_ids = list(cfg["sets"]["directed_ids"])
    nat_set = set(nat_ids)
    nonover = [c for c in dir_ids if c not in nat_set]
    overlap = [c for c in dir_ids if c in nat_set]
    union = list(cfg["sets"]["union_ids"])

    def emit(ids):
        out = []
        for cid in ids:
            for c in list_rule_a_candidates(sealed[cid], params):
                out.append({
                    "chain_id": cid,
                    "subtask_index": int(c["subtask_index"]),
                    "t_phys": int(c["t_phys"]),
                    "truncated": bool(is_truncated_sequence_last_executed(sealed[cid], int(c["subtask_index"]))),
                })
        order = {cid: i for i, cid in enumerate(ids)}
        out.sort(key=lambda r: (order[r["chain_id"]], r["subtask_index"], r["t_phys"]))
        return out

    nat = emit(nat_ids)
    for i, r in enumerate(nat):
        r["natural_candidate_index"] = i
    dno = emit(nonover)
    for i, r in enumerate(dno):
        r["directed_candidate_index"] = i
    return {
        "natural_ids": nat_ids, "directed_ids": dir_ids, "nonoverlap_ids": nonover,
        "overlap_ids": overlap, "union_ids": union, "natural": nat, "directed_nonoverlap": dno,
    }


def parse_early_natural_atoms(log_text: str) -> list[dict]:
    """Atoms completed by the first Natural launch, i.e. before the RESUME marker."""
    head = log_text.split("===== RESUME", 1)[0]
    out = []
    for m in re.finditer(r"nat100_done (\d+)/283 chain=([0-9a-f]{12}) s(\d+) t(\d+)", head):
        out.append({"order": int(m.group(1)), "chain_prefix": m.group(2), "subtask_index": int(m.group(3)), "t_phys": int(m.group(4))})
    resume = re.search(r"===== RESUME after n_sub hotfix HEAD=([0-9a-f]+) (\S+) =====", log_text)
    return out, (resume.group(1), resume.group(2)) if resume else (None, None)


# ---------------------------------------------------------------- observation checks

def check_peek_files(atom: dict, aname: str, valid_peek: bool, issues: mo.Issues) -> dict:
    import numpy as np
    from PIL import Image

    arms = atom["expansion"]["arms"]
    res = {"npz_checked": 0, "png_checked": 0, "vtm_present": 0, "vtm_missing": 0}
    if not valid_peek:
        for a in ("shared_peek_prefix", "peek_continue", "peek_handoff", "peek_repair"):
            rec = arms[a] if a == "shared_peek_prefix" else (arms[a].get("peek") or {})
            if rec.get("peek_obs_files"):
                issues.add(aname, "unavailable_peek_has_files", arm=a)
        return res
    last = arms["peek_repair"]["peek"]
    files = arms["shared_peek_prefix"].get("peek_obs_files") or {}
    npz_path = Path(files.get("npz") or "")
    stay = arms.get("peek_and_stay")
    stay_exec = stay is not None and mo.peek_executed(stay, mo.STAY_STEPS)
    if not npz_path.is_file():
        issues.add(aname, "return_npz_missing")
    else:
        with np.load(npz_path) as d:
            # The collector saves np.asarray(list_of_python_floats), so every field is float64 on disk.
            spec = {
                "static_grid": ((8, 8, 3), np.float64),
                "gripper_grid": ((4, 4, 3), np.float64),
                "robot_obs": ((15,), np.float64),
                "valid_token_mean": ((1024,), np.float64),
            }
            for side in ("I_peek", "I_return"):
                for field, (shape, dtype) in spec.items():
                    key = f"{side}_{field}"
                    ref = last[side].get(field)
                    if key not in d.files:
                        if ref is not None:
                            issues.add(aname, "npz_key_missing", key=key)
                        if field == "valid_token_mean":
                            res["vtm_missing"] += 1
                        continue
                    arr = d[key]
                    if tuple(arr.shape) != shape:
                        issues.add(aname, "npz_shape", key=key, shape=list(arr.shape))
                    if arr.dtype != dtype:
                        issues.add(aname, "npz_dtype", key=key, dtype=str(arr.dtype))
                    if not np.all(np.isfinite(arr)):
                        issues.add(aname, "npz_non_finite", key=key)
                    if ref is None or not np.array_equal(arr.astype(dtype), np.asarray(ref, dtype=dtype)):
                        issues.add(aname, "npz_vs_record", key=key)
                    if field == "valid_token_mean":
                        res["vtm_present"] += 1
        res["npz_checked"] += 1
    for side, cam in (("I_peek", "static"), ("I_peek", "gripper"), ("I_return", "static"), ("I_return", "gripper")):
        p = Path(files.get(f"{side}_{cam}") or "")
        ref_rec = stay if (side == "I_peek" and stay_exec) else last
        ref = (ref_rec.get(side) or {}).get(f"rgb_{cam}_sha256")
        if not p.is_file():
            issues.add(aname, "png_missing", file=f"{side}_{cam}")
            continue
        with Image.open(p) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if sha256_bytes(np.ascontiguousarray(arr).tobytes()) != ref:
            issues.add(aname, "png_pixel_vs_record", file=f"{side}_{cam}")
        res["png_checked"] += 1
    if stay_exec:
        sp = Path((stay.get("peek_obs_files") or {}).get("npz") or "")
        if not sp.is_file():
            issues.add(aname, "stay_npz_missing")
        else:
            with np.load(sp) as d:
                for field in ("static_grid", "gripper_grid", "robot_obs", "valid_token_mean"):
                    dtype = np.float64
                    key = f"I_peek_{field}"
                    ref = stay["I_peek"].get(field)
                    if key in d.files and (ref is None or not np.array_equal(d[key].astype(dtype), np.asarray(ref, dtype=dtype))):
                        issues.add(aname, "stay_npz_vs_record", key=key)
                    if key in d.files and not np.all(np.isfinite(d[key])):
                        issues.add(aname, "stay_npz_non_finite", key=key)
            res["npz_checked"] += 1
    return res


def minimal_sealed(sealed: dict) -> dict:
    return {
        "chain_id": sealed["chain_id"],
        "sequence": list(sealed["sequence"]),
        "subtasks": [
            {"blocks": [{k: b[k] for k in ("t_phys", "oracle_steps", "oracle_last", "rgb_static_sha256")} for b in sub["blocks"]]}
            for sub in sealed["subtasks"]
        ],
    }


def future_mutated(ms_: dict, si: int, t0: int) -> dict:
    """Flip every Oracle label outside the current subtask prefix (later blocks and other subtasks)."""
    m = copy.deepcopy(ms_)
    for k, sub in enumerate(m["subtasks"]):
        for b in sub["blocks"]:
            if k != si or int(b["t_phys"]) > t0:
                b["oracle_steps"] = [not x for x in b["oracle_steps"]]
                if int(b["t_phys"]) != t0 or k != si:
                    b["oracle_last"] = not b["oracle_last"]
    return m


# ---------------------------------------------------------------- summaries

def main_row(r: dict) -> bool:
    """Main-table row: Direct arms when executed; Peek arms only on valid-Peek candidates."""
    if r["arm"] in mo.PEEK_ARMS:
        return bool(r["valid_peek_candidate"])
    return bool(r["arm_executed"])


class Pop:
    def __init__(self, name: str, chains: list[str], keys: set):
        self.name = name
        self.chains = chains
        self.ci = {c: i for i, c in enumerate(chains)}
        self.keys = keys


def summarize_arm(rows: list[dict], pop: Pop, W, arm: str, support_keys: set | None = None) -> dict:
    sel = [r for r in rows if r["arm"] == arm and r["key"] in pop.keys and (support_keys is None or r["key"] in support_keys)]
    main = [r for r in sel if main_row(r)] if support_keys is None else sel
    out = {
        "rows_total_scheduled": len(sel),
        "rows_main": len(main),
        "status_counts": dict(Counter(r["arm_status"] for r in sel)),
        "event_counts_main": dict(Counter(r["cur_event"] for r in main)),
        "next_status_counts_main": dict(Counter(r["next_status"] for r in main)),
        "chains_main": len({r["chain_id"] for r in main}),
    }
    n = len(pop.chains)
    ci = np.array([pop.ci[r["chain_id"]] for r in main], dtype=np.int64)

    def metric(vals, mask):
        vals = np.array([1.0 if v is True else 0.0 for v in vals])
        mask = np.array(mask, dtype=bool)
        num, den = ms.chain_sums(ci, vals, mask, n) if len(main) else (np.zeros(n), np.zeros(n))
        return {"candidate_weighted": ms.ratio_with_ci(num, den, W), "chain_equal": ms.chain_equal_with_ci(num, den, W)}

    for f in OUTCOMES:
        vals = [r[f] for r in main]
        res = metric(vals, [v is not None for v in vals])
        res["unknown"] = sum(1 for v in vals if v is None)
        out[f] = res
    cond_mask = [r["next_status"] == "ran_next" and r["next_ok_at_handoff"] is not None for r in main]
    out["next_ok_conditional_on_ran_next"] = metric([r["next_ok_at_handoff"] for r in main], cond_mask)
    out["next_ok_conditional_on_ran_next"]["denominator_rule"] = "rows that ran the next task"
    out["next_ok_conditional_on_ran_next"]["unknown"] = sum(1 for r in main if r["next_status"] == "ran_next" and r["next_ok_at_handoff"] is None)
    unc = [r["next_event_unconditional"] for r in main]
    out["next_entered_and_ok_unconditional"] = metric(unc, [r["has_next_task"] and v is not None for r, v in zip(main, unc)])
    out["next_entered_and_ok_unconditional"]["denominator_rule"] = "executed non-last-task rows"
    out["costs_mean"] = {f: ms.stats_summary([r[f] for r in main]) for f in COST_FIELDS}
    return out


def paired_contrast(rows_by_key: dict, keys: list, pop: Pop, W, kind: str, outcome: str) -> dict:
    d_arm, p_arm = f"direct_{kind}", f"peek_{kind}"
    pairs = []
    for k in keys:
        a, b = rows_by_key[k][p_arm], rows_by_key[k][d_arm]
        if a[outcome] is None or b[outcome] is None:
            continue
        pairs.append((pop.ci[a["chain_id"]], 1.0 if a[outcome] else 0.0, 1.0 if b[outcome] else 0.0, a, b))
    n = len(pop.chains)
    if not pairs:
        return {"pairs": 0}
    ci = np.array([p[0] for p in pairs])
    pv = np.array([p[1] for p in pairs])
    dv = np.array([p[2] for p in pairs])
    num_d, den = ms.chain_sums(ci, pv - dv, np.ones(len(pairs), bool), n)
    num_p, _ = ms.chain_sums(ci, pv, np.ones(len(pairs), bool), n)
    num_q, _ = ms.chain_sums(ci, dv, np.ones(len(pairs), bool), n)
    cost_diff = [p[3]["cost_arm_total_steps"] - p[4]["cost_arm_total_steps"] for p in pairs]
    return {
        "arms": [p_arm, d_arm],
        "outcome": outcome,
        "pairs": len(pairs),
        "chains": len(set(ci.tolist())),
        "peek_rate": ms.ratio_with_ci(num_p, den, W),
        "direct_rate": ms.ratio_with_ci(num_q, den, W),
        "difference_peek_minus_direct": ms.ratio_with_ci(num_d, den, W),
        "discordant_peek1_direct0": int(((pv == 1) & (dv == 0)).sum()),
        "discordant_peek0_direct1": int(((pv == 0) & (dv == 1)).sum()),
        "concordant_both1": int(((pv == 1) & (dv == 1)).sum()),
        "concordant_both0": int(((pv == 0) & (dv == 0)).sum()),
        "arm_total_steps_difference": ms.stats_summary(cost_diff),
        "interpretation": "total intervention difference of the current implementation (lift, return, time, budget, re-observation, cache reset); not a value of visual information",
    }


def upper_bounds(rows_by_key: dict, keys: list, pop: Pop, W, outcome: str, common: set) -> dict:
    n = len(pop.chains)
    # (i) available-action sets with unknowns kept
    avail = {"best_direct3": Counter(), "best_peek3": Counter(), "best_all6": Counter()}
    patterns_d, patterns_p = Counter(), Counter()
    only = Counter()
    per_key = {}
    for k in keys:
        rr = rows_by_key[k]
        dv = [rr[a][outcome] for a in mo.DIRECT_ARMS if main_row(rr[a])]
        pv = [rr[a][outcome] for a in mo.PEEK_ARMS if main_row(rr[a])]
        bd = ms.best_of(dv) if dv else None
        bp = ms.best_of(pv) if pv else None
        ba = ms.best_of(dv + pv)
        avail["best_direct3"]["na" if not dv else bd] += 1
        avail["best_peek3"]["na_no_valid_peek" if not pv else bp] += 1
        avail["best_all6"][ba] += 1
        per_key[k] = ba
    out_i = {name: {str(kk): v for kk, v in c.items()} for name, c in avail.items()}
    # (ii) fixed common action set
    sup = [k for k in keys if k in common and all(rows_by_key[k][a][outcome] is not None for a in mo.DECISION_ARMS)]
    excl_unknown = sum(1 for k in keys if k in common and k not in sup)
    if not sup:
        return {"available_action_sets": out_i, "common_action_set": {"support": 0}}
    ci = np.array([pop.ci[rows_by_key[k]["direct_handoff"]["chain_id"]] for k in sup])
    Y = np.array([[1.0 if rows_by_key[k][a][outcome] else 0.0 for a in mo.DECISION_ARMS] for k in sup])
    for row in Y:
        patterns_d["".join(str(int(x)) for x in row[:3])] += 1
        patterns_p["".join(str(int(x)) for x in row[3:])] += 1
        d1, p1 = row[:3].max() > 0, row[3:].max() > 0
        only["at_least_one_success"] += int(d1 or p1)
        only["all_fail"] += int(not (d1 or p1))
        only["only_direct_success"] += int(d1 and not p1)
        only["only_peek_success"] += int(p1 and not d1)
        only["both_families_success"] += int(d1 and p1)
    ones = np.ones(len(sup), bool)
    _, den = ms.chain_sums(ci, Y[:, 0], ones, n)
    res = {}
    for name, cols in (("direct3", [0, 1, 2]), ("peek3", [3, 4, 5]), ("all6", [0, 1, 2, 3, 4, 5])):
        mx, _ = ms.chain_sums(ci, Y[:, cols].max(axis=1), ones, n)
        arms = np.vstack([ms.chain_sums(ci, Y[:, c], ones, n)[0] for c in cols])
        g = ms.gap_with_ci(mx, arms, den, W)
        g["arms"] = [mo.DECISION_ARMS[c] for c in cols]
        g["upper_bound_ci95"] = ms.ratio_with_ci(mx, den, W)["ci95"]
        res[name] = g
    ub_ok = all(res[nm]["upper_bound_mean_of_per_candidate_max"] + 1e-12 >= m for nm in res for m in res[nm]["fixed_arm_means"])
    return {
        "outcome": outcome,
        "available_action_sets": out_i,
        "available_action_sets_note": "per-candidate available actions; unknown kept as its own category, never counted as failure or dropped",
        "common_action_set": {
            "support_rows": len(sup),
            "support_chains": len(set(ci.tolist())),
            "excluded_unknown_outcome_rows": excl_unknown,
            "selection_gap": res,
            "direct3_bit_patterns": dict(patterns_d),
            "peek3_bit_patterns": dict(patterns_p),
            "family_success_counts": dict(only),
            "upper_bound_not_less_than_any_fixed_arm": ub_ok,
        },
        "per_key_best_all6": per_key,
        "caveat": "omniscient post-hoc local upper bound on this cache; not a deployable policy, not realised information gain, not whole-chain gain; never triggers Proceed",
    }


def perturbation(shared_rows: list[dict]) -> dict:
    def flips(rows):
        c = Counter()
        for r in rows:
            b, e = r["oracle_before_peek"], r["oracle_after_return"]
            if b is False and e is True:
                c["F_to_T"] += 1
            elif b is True and e is False:
                c["T_to_F"] += 1
            elif b is None or e is None:
                c["unknown"] += 1
            else:
                c["unchanged"] += 1
        return dict(c)

    def block(rows):
        return {
            "n": len(rows),
            "tcp_return_error_mm": ms.stats_summary([r["tcp_return_error_mm"] for r in rows]),
            "tcp_return_orn_error_rad": ms.stats_summary([r["tcp_return_orn_error_rad"] for r in rows]),
            "max_block_drift_mm": ms.stats_summary([r["max_block_drift_mm"] for r in rows]),
            "max_block_orn_drift_rad": ms.stats_summary([r["max_block_orn_drift_rad"] for r in rows]),
            "contact_changed_true": sum(1 for r in rows if r["contact_changed"] is True),
            "grasp_retained_true": sum(1 for r in rows if r["grasp_retained"] is True),
            "grasp_retained_false": sum(1 for r in rows if r["grasp_retained"] is False),
            "oracle_patterns_before_apex_return": dict(Counter(
                "".join("T" if r[f] is True else "F" if r[f] is False else "?" for f in ("oracle_before_peek", "oracle_at_apex", "oracle_after_return"))
                for r in rows)),
            "oracle_flip_before_to_return": flips(rows),
        }

    by_stratum = defaultdict(list)
    by_family = defaultdict(list)
    for r in shared_rows:
        by_stratum[r["ff_stratum"]].append(r)
        by_family[r["task_family"]].append(r)
    top = sorted(shared_rows, key=lambda r: -(r["tcp_return_error_mm"] or 0))[:10]
    return {
        **block(shared_rows),
        "by_first_failure_stratum": {k: block(v) for k, v in sorted(by_stratum.items())},
        "by_task_family": {k: block(v) for k, v in sorted(by_family.items())},
        "top10_tcp_return_error": [{k: r[k] for k in ("key", "task", "tcp_return_error_mm", "max_block_drift_mm", "contact_changed", "oracle_before_peek", "oracle_after_return")} for r in top],
        "posthoc_descriptive_tcp_ge_80mm": {
            "n": sum(1 for r in shared_rows if (r["tcp_return_error_mm"] or 0) >= 80),
            "note": "threshold added after viewing data; descriptive only, never an exclusion or acceptance gate",
        },
    }


# ---------------------------------------------------------------- main

def run(out: Path, B: int) -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        print("refusing: CUDA_VISIBLE_DEVICES must be empty", file=sys.stderr)
        return 2
    started = utc_now()
    out.mkdir(parents=True, exist_ok=True)
    failed_path = out / "validation_failed.json"
    snap_before = snapshot_protected()
    checks: dict[str, dict] = {}
    fatal_issues: list[dict] = []
    unknown_issues: list[dict] = []

    def check(name, ok, **detail):
        checks[name] = {"passed": bool(ok), **detail}

    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    cman = {c["chain_id"]: c["sha256"] for c in json.loads(CHAIN_MANIFEST.read_text())["chains"]}
    sealed, sealed_sha = {}, {}
    for cid in cfg["sets"]["union_ids"]:
        p = CHAINS / f"{cid}.json"
        sealed_sha[cid] = sha256_file(p)
        sealed[cid] = json.loads(p.read_text(encoding="utf-8"))
    check("gate1a_chain_sha_vs_manifest", all(sealed_sha[c] == cman.get(c) for c in sealed_sha), n=len(sealed_sha))
    ws = recompute_worksets(sealed, cfg, frozen)

    # Atom directories
    nat_files = {p.name: p for p in sorted((NAT / "candidates").glob("*.json"))}
    dir_files = {p.name: p for p in sorted((DIR / "candidates").glob("*.json"))}
    nat_keys = {atom_name(r["chain_id"], r["subtask_index"], r["t_phys"]): r for r in ws["natural"]}
    dir_keys = {atom_name(r["chain_id"], r["subtask_index"], r["t_phys"]): r for r in ws["directed_nonoverlap"]}
    check("natural_keys_recomputed_eq_disk", set(nat_keys) == set(nat_files), recomputed=len(nat_keys), disk=len(nat_files))
    check("directed_keys_recomputed_eq_disk", set(dir_keys) == set(dir_files), recomputed=len(dir_keys), disk=len(dir_files))
    check("natural_directed_disjoint", not (set(nat_files) & set(dir_files)))
    dws = json.loads((DIR / "workset.json").read_text())
    dws_idx = {atom_name(c["chain_id"], c["subtask_index"], c["t_phys"]): c["directed_candidate_index"] for c in dws["candidates"]}
    check("directed_index_recomputed_eq_workset", all(dws_idx.get(k) == r["directed_candidate_index"] for k, r in dir_keys.items()))

    sha_nat_now = json.loads((NAT / "candidate_sha256_manifest.json").read_text())["files"]
    pre = json.loads((NAT / "legacy_7b579d1_atoms/candidate_sha256_manifest_pre_repair.json").read_text())
    sha_nat_pre = {Path(a["atom_path"]).name: a["sha256"] for a in pre["atoms"]}
    rman = json.loads((NAT / "repair_7b579d1_manifest.json").read_text())
    repair_set = {Path(c["atom_path"]).name: c for c in rman["candidates"]}
    sha_dir = json.loads((DIR / "candidate_sha256_manifest.json").read_text())["atoms_sha256"]
    log_text = NAT_RUN_LOG.read_text(encoding="utf-8", errors="replace")
    early, (resume_head, resume_ts) = parse_early_natural_atoms(log_text)
    early_names = set()
    for e in early:
        m = [k for k, r in nat_keys.items() if r["chain_id"].startswith(e["chain_prefix"]) and r["subtask_index"] == e["subtask_index"] and r["t_phys"] == e["t_phys"]]
        if len(m) == 1:
            early_names.add(m[0])
    pre_summary = json.loads((NAT / "legacy_7b579d1_atoms/summary_pre_repair.json").read_text())
    check("early_natural_atoms_identified", len(early_names) == 2 and pre_summary.get("skipped_existing") == 2,
          atoms=sorted(early_names), resume_head=resume_head, resume_utc=resume_ts)

    from smoke_flower_calvin import load_annotations
    annotations = load_annotations()

    # ---- per-atom derivation
    asset_rows, outcome_rows, stay_rows, shared_rows = [], [], [], []
    rows_by_key: dict = {}
    meta_by_key: dict = {}
    obs_totals = Counter()
    leak_checked = 0
    lineage_counts = Counter()
    camera_inventory = Counter()
    nat_ff_index = {}
    directed_prov = Counter()
    for src, files in (("natural", nat_files), ("directed", dir_files)):
        for name, path in files.items():
            raw = path.read_bytes()
            sha = sha256_bytes(raw)
            atom = json.loads(raw)
            cand = atom["candidate"]
            cid, si, t0 = cand["chain_id"], int(cand["subtask_index"]), int(cand["t_phys"])
            s = sealed[cid]
            rows, meta, iss = mo.derive_candidate(atom, s, name)
            for it in iss.items:
                (unknown_issues if it["check"] == "oracle_unknown" else fatal_issues).append(it)
            # leakage mutation test: flipping labels outside the current prefix must not change outcomes
            msd = minimal_sealed(s)
            rows_m, _, _ = mo.derive_candidate(atom, future_mutated(msd, si, t0), name)
            if [{k: v for k, v in r.items()} for r in rows] != rows_m:
                fatal_issues.append({"where": name, "check": "future_label_leakage"})
            leak_checked += 1
            if src == "natural":
                if name in repair_set:
                    lineage, sub = "natural_repair_37", "natural_repair_3f895a4"
                elif name in early_names:
                    lineage, sub = "natural_kept_246", "natural_kept_early_769036b"
                else:
                    lineage, sub = "natural_kept_246", "natural_kept_4444969"
            else:
                lineage, sub = "directed_591", "directed_c8c2e1e"
            lineage_counts[sub] += 1
            membership = {
                "in_natural": src == "natural",
                "in_directed_nonoverlap": src == "directed",
                "in_overlap": src == "natural" and cid in set(ws["overlap_ids"]),
            }
            membership["in_directed_full"] = membership["in_directed_nonoverlap"] or membership["in_overlap"]
            membership["in_union"] = True
            seq = s["sequence"]
            fam = task_family(seq[si])
            ff = s.get("first_failure_subtask")
            strat = ff_stratum(ff, si)
            prov = atom.get("run_provenance")
            if src == "directed":
                directed_prov[(prov.get("run_head_revision"), prov.get("source_code_revision"), prov.get("source_digest_sha256"))] += 1
                identity = {
                    "evidence_level": "atom_level_run_provenance",
                    "run_id": prov.get("run_id"),
                    "run_head_revision": prov.get("run_head_revision"),
                    "source_code_revision": prov.get("source_code_revision"),
                    "source_digest_sha256": prov.get("source_digest_sha256"),
                    "evidence_paths": [str(path.relative_to(ROOT))],
                }
            elif sub == "natural_repair_3f895a4":
                identity = {
                    "evidence_level": "atom_level_repair_fields",
                    "run_head_revision": atom.get("repair_source_git_revision"),
                    "source_digest_sha256": atom.get("repair_source_digest_sha256"),
                    "evidence_paths": [str(path.relative_to(ROOT)), "outputs/gate1b_natural_100/summary.json", "outputs/gate1b_natural_100/repair_7b579d1_manifest.json"],
                }
            elif sub == "natural_kept_early_769036b":
                identity = {
                    "evidence_level": "linked_by_run_level_evidence",
                    "run_head_revision": "769036bce2e044d509053bc49fe20bb09cdecdb1",
                    "source_binding_revision": "8995dfd66f89f3127842d51fdf7e223284ca97ca",
                    "source_digest_sha256": "101d3a7d606c6ae840aed35327a80b947206f55b75454d640e84753819a4c6b7",
                    "evidence_paths": ["logs/gate1b_natural_100_run.log (lines before RESUME marker)",
                                       "outputs/gate1b_natural_100/legacy_7b579d1_atoms/summary_pre_repair.json (skipped_existing=2)",
                                       "git show 769036b:code/skill-handoff-3d/outputs/gate1b_natural_100/cpu_precheck.json"],
                }
            else:
                identity = {
                    "evidence_level": "linked_by_run_level_evidence",
                    "run_head_revision": pre.get("original_run_git_revision"),
                    "source_digest_sha256": pre.get("original_source_digest_sha256"),
                    "evidence_paths": ["outputs/gate1b_natural_100/legacy_7b579d1_atoms/candidate_sha256_manifest_pre_repair.json",
                                       "outputs/gate1b_natural_100/legacy_7b579d1_atoms/summary_pre_repair.json",
                                       "logs/gate1b_natural_100_run.log (RESUME marker HEAD=4444969)"],
                }
            missing = []
            if src == "natural":
                missing += ["run_provenance (not stored in Natural atoms)", "session_evidence (not stored in Natural atoms)"]
            arms = atom["expansion"]["arms"]
            for a in arms.values():
                camera_inventory["prefix_rgb_static_sha256_present"] += int("prefix_rgb_static_sha256" in a)
                camera_inventory["prefix_rgb_gripper_sha256_present"] += int("prefix_rgb_gripper_sha256" in a)
            stay_sel = "peek_and_stay" in arms
            asset = {
                "key": name[:-5],
                "chain_id": cid,
                "subtask_index": si,
                "t_phys": t0,
                "task": seq[si],
                "task_family": fam,
                "atom_path": str(path.relative_to(ROOT)),
                "atom_sha256": sha,
                **membership,
                "natural_candidate_index": cand.get("natural_candidate_index"),
                "directed_candidate_index": cand.get("directed_candidate_index"),
                "lineage_group": lineage,
                "lineage_subgroup": sub,
                "run_identity": identity,
                "is_natural_repair_37": name in repair_set,
                "gate1a_file": f"outputs/gate1a_287/chains/{cid}.json",
                "gate1a_sha256": sealed_sha[cid],
                "peek_and_stay_selected": stay_sel,
                "truncated_sequence_last_executed": si + 1 == len(s["subtasks"]) and si + 1 < len(seq),
                "n_sequence": len(seq),
                "n_sealed_subtasks": len(s["subtasks"]),
                "first_failure_subtask": ff,
                "failure_mode": s.get("failure_mode"),
                "candidate_after_first_failure": cand.get("candidate_after_first_failure"),
                "ff_stratum": strat,
                "valid_peek": meta["valid_peek"],
                "missing_fields": missing,
            }
            # index identity
            if src == "natural" and cand.get("natural_candidate_index") != nat_keys[name]["natural_candidate_index"]:
                fatal_issues.append({"where": name, "check": "natural_index_mismatch"})
            if src == "directed" and cand.get("directed_candidate_index") != dir_keys[name]["directed_candidate_index"]:
                fatal_issues.append({"where": name, "check": "directed_index_mismatch"})
            # sha linkage
            if src == "natural":
                if sha_nat_now.get(name) != sha:
                    fatal_issues.append({"where": name, "check": "natural_sha_vs_current_manifest"})
                if name in repair_set:
                    leg = NAT / "legacy_7b579d1_atoms/candidates" / name
                    if not leg.is_file() or sha256_file(leg) != repair_set[name]["legacy_atom_sha256"] or sha_nat_pre.get(name) != repair_set[name]["legacy_atom_sha256"]:
                        fatal_issues.append({"where": name, "check": "repair_legacy_sha_linkage"})
                    if not atom.get("repair_mode"):
                        fatal_issues.append({"where": name, "check": "repair_marker_missing"})
                elif sha_nat_pre.get(name) != sha:
                    fatal_issues.append({"where": name, "check": "kept_atom_changed_since_original_run"})
            elif sha_dir.get(name) != sha:
                fatal_issues.append({"where": name, "check": "directed_sha_vs_manifest"})
            asset_rows.append(asset)
            obs_issues = mo.Issues()
            obs = check_peek_files(atom, name, meta["valid_peek"], obs_issues)
            fatal_issues.extend(obs_issues.items)
            obs_totals.update(obs)
            rows_by_key[asset["key"]] = {}
            for r in rows:
                r.update({"key": asset["key"], "chain_id": cid, "subtask_index": si, "t_phys": t0, "task": seq[si],
                          "task_family": fam, "ff_stratum": strat, "failure_mode": s.get("failure_mode"),
                          "lineage_subgroup": sub})
                outcome_rows.append(r)
                rows_by_key[asset["key"]][r["arm"]] = r
            meta_by_key[asset["key"]] = {**meta, "src": src, "membership": membership, "stay": stay_sel}
            if meta["valid_peek"]:
                sh = arms["shared_peek_prefix"]
                shared_rows.append({"key": asset["key"], "chain_id": cid, "task": seq[si], "task_family": fam, "ff_stratum": strat,
                                    "membership": membership,
                                    **{k: sh.get(k) for k in ("tcp_return_error_mm", "tcp_return_orn_error_rad", "max_block_drift_mm",
                                                              "max_block_orn_drift_rad", "contact_changed", "grasp_retained",
                                                              "oracle_before_peek", "oracle_at_apex", "oracle_after_return")}})
            if stay_sel:
                st_iss = mo.Issues()
                st = mo.derive_stay(atom, name, st_iss)
                fatal_issues.extend(i for i in st_iss.items if i["check"] != "oracle_unknown")
                pc = rows_by_key[asset["key"]]["peek_continue"]
                sh = arms["shared_peek_prefix"]
                stay_rows.append({"key": asset["key"], "chain_id": cid, "population": src, "t_phys": t0, "task": seq[si],
                                  "stay": st,
                                  "return": {"executed": pc["peek_executed"], "remaining_budget_after_peek": pc["current_budget_after_entry"],
                                             "cur_handed_off": pc["cur_handed_off"], "cur_ok_at_handoff": pc["cur_ok_at_handoff"],
                                             "current_steps": pc["cost_peek_steps"] + pc["current_continuation_steps"],
                                             "continuation_steps": pc["current_continuation_steps"],
                                             "oracle_before_peek": sh.get("oracle_before_peek"), "oracle_at_apex": sh.get("oracle_at_apex"),
                                             "oracle_after_return": sh.get("oracle_after_return"),
                                             "grasp_retained_at_return": sh.get("grasp_retained"), "contact_changed_at_return": sh.get("contact_changed"),
                                             "tcp_return_error_mm": sh.get("tcp_return_error_mm"), "max_block_drift_mm": sh.get("max_block_drift_mm")}})

    # ---- populations
    nat_set = set(ws["natural_ids"])
    keys_all = set(rows_by_key)
    km = lambda f: {a["key"] for a in asset_rows if a[f]}
    pops = {
        "natural": Pop("natural", ws["natural_ids"], km("in_natural")),
        "directed_nonoverlap": Pop("directed_nonoverlap", ws["nonoverlap_ids"], km("in_directed_nonoverlap")),
        "overlap": Pop("overlap", ws["overlap_ids"], km("in_overlap")),
        "directed_full": Pop("directed_full", ws["directed_ids"], km("in_directed_full")),
        "union": Pop("union", ws["union_ids"], keys_all),
    }
    counts = {}
    for name, p in pops.items():
        with_c = {k.rsplit("_s", 1)[0] for k in p.keys}
        counts[name] = {
            "chains": len(p.chains),
            "with": len(with_c & set(p.chains)),
            "zero": len(set(p.chains) - with_c),
            "candidates": len(p.keys),
            "valid_peek": sum(1 for k in p.keys if meta_by_key[k]["valid_peek"]),
            "zero_candidate_chains": sorted(set(p.chains) - with_c),
        }
        if with_c - set(p.chains):
            fatal_issues.append({"where": name, "check": "candidate_outside_population_frame"})
    check("population_counts", all(all(counts[n][k] == v for k, v in EXPECTED[n].items()) for n in EXPECTED),
          observed={n: {k: counts[n][k] for k in EXPECTED[n]} for n in EXPECTED}, expected=EXPECTED)
    stay_chains = {r["chain_id"] for r in stay_rows}
    denoms = {
        "direct_handoff_recorded": sum(1 for r in outcome_rows if r["arm"] == "direct_handoff" and r["arm_status"] == "executed"),
        "direct_continue_repair_current_budget": min(
            sum(1 for r in outcome_rows if r["arm"] == a and r["arm_status"] == "executed") for a in ("direct_continue", "direct_repair")),
        "valid_peek": sum(1 for m in meta_by_key.values() if m["valid_peek"]),
        "peek_continue_repair_post_peek_budget": min(
            sum(1 for r in outcome_rows if r["arm"] == a and r["arm_status"] == "executed") for a in ("peek_continue", "peek_repair")),
        "peek_reference_valid": sum(1 for r in outcome_rows if r["arm"] in mo.PEEK_ARMS and r["peek_executed"]),
        "peek_and_stay_chains": len(stay_chains),
    }
    check("pre_declared_denominators", denoms == EXPECTED_DENOMS, observed=denoms, expected=EXPECTED_DENOMS)

    # ---- budget boundaries
    t360 = [k for k in keys_all if rows_by_key[k]["direct_handoff"]["t_phys"] == 360]
    t360_info = []
    b_ok = len(t360) == 2
    for k in sorted(t360):
        rr = rows_by_key[k]
        a = next(x for x in asset_rows if x["key"] == k)
        info = {
            "key": k, "directed_candidate_index": a["directed_candidate_index"],
            "sealed_oracle_last": meta_by_key[k]["sealed_oracle_last_at_t"],
            "valid_peek": meta_by_key[k]["valid_peek"],
            "statuses": {arm: rr[arm]["arm_status"] for arm in mo.DECISION_ARMS},
            "direct_handoff_cur_ok": rr["direct_handoff"]["cur_ok_at_handoff"],
            "direct_handoff_source": rr["direct_handoff"]["cur_ok_source"],
            "peek_handoff_peek_executed": rr["peek_handoff"]["peek_executed"],
            "peek_handoff_ran_next": rr["peek_handoff"]["ran_next_subtask"],
            "peek_handoff_cur_ok_no_peek": rr["peek_handoff"]["cur_ok_at_handoff"],
        }
        b_ok &= (a["directed_candidate_index"] in DIRECTED_T360_INDICES and info["sealed_oracle_last"] is True
                 and info["valid_peek"] is False and info["direct_handoff_cur_ok"] is True
                 and rr["direct_handoff"]["arm_status"] == "executed"
                 and rr["peek_handoff"]["arm_status"] == "handoff_without_peek_insufficient_budget"
                 and info["peek_handoff_ran_next"] is True
                 and rr["direct_continue"]["arm_status"] == "not_executable_no_current_budget"
                 and rr["direct_repair"]["arm_status"] == "not_executable_no_current_budget"
                 and rr["peek_continue"]["arm_status"] == "not_executable_peek_insufficient_budget"
                 and rr["peek_repair"]["arm_status"] == "not_executable_peek_insufficient_budget")
        oracle_before = json.loads((DIR / "candidates" / f"{k}.json").read_text())["expansion"]["arms"]["shared_peek_prefix"].get("oracle_before_peek")
        info["shared_oracle_before_peek"] = oracle_before
        b_ok &= oracle_before is None
        t360_info.append(info)
    k350 = NATURAL_T350[:-5]
    r350 = rows_by_key.get(k350, {})
    n350 = {
        "key": k350,
        "valid_peek": meta_by_key.get(k350, {}).get("valid_peek"),
        "statuses": {arm: r350[arm]["arm_status"] for arm in mo.DECISION_ARMS} if r350 else None,
        "peek_continue": {f: r350["peek_continue"][f] for f in ("cur_ok_at_handoff", "cur_reached_phys_limit", "current_continuation_steps", "cur_event")} if r350 else None,
        "peek_repair_blocked": r350["peek_repair"]["repair_blocked_at_limit"] if r350 else None,
        "peek_handoff_t_end": r350["peek_handoff"]["cur_t_phys_end"] if r350 else None,
    }
    b_ok &= bool(r350) and n350["valid_peek"] is True and r350["peek_continue"]["arm_status"] == "executed_budget_exhausted_after_peek" \
        and r350["peek_repair"]["arm_status"] == "executed_budget_exhausted_after_peek" and r350["peek_repair"]["repair_blocked_at_limit"] is True \
        and r350["peek_continue"]["current_continuation_steps"] == 0 and r350["peek_continue"]["cur_ok_at_handoff"] is False \
        and r350["direct_continue"]["arm_status"] == "executed"
    other_bound = [k for k in keys_all if 340 < rows_by_key[k]["direct_handoff"]["t_phys"] < 360]
    check("budget_boundaries", b_ok and other_bound == [k350], t360=t360_info, natural_t350=n350, candidates_in_350_359=other_bound)

    # ---- common executable subset
    common = {k for k in keys_all if all(rows_by_key[k][a]["arm_status"] == "executed" for a in mo.DECISION_ARMS)}
    check("common_executable_subset_871", len(common) == 871, n=len(common))

    # ---- lineage evidence
    commit_hashes = {c: {f: git_blob_sha(c, f) for f in (*CORE_FILES, *RUNNER_FILES)} for c in LINEAGE_COMMITS}
    def differs(a, b):
        return [f for f in CORE_FILES if commit_hashes[a][f] != commit_hashes[b][f]]
    affected = set()
    kept_violation = []
    name_lang = {"checked": 0, "mismatch": []}
    for k, r in nat_keys.items():
        s = sealed[r["chain_id"]]
        si = r["subtask_index"]
        cond = si + 1 == len(s["subtasks"]) and si + 1 < len(s["sequence"])
        if cond:
            affected.add(k)
        elif k in repair_set:
            kept_violation.append(k)
        if not cond and si + 1 < len(s["sequence"]):
            nx = s["subtasks"][si + 1]
            name_lang["checked"] += 1
            if nx["name"] != s["sequence"][si + 1] or nx["lang"] != annotations[nx["name"]][0]:
                name_lang["mismatch"].append(k)
    dir_session_ok = 0
    dir_session_bad = []
    for name in dir_files:
        atom = json.loads((DIR / "candidates" / name).read_text())
        cand = atom["candidate"]
        s = sealed[cand["chain_id"]]
        si = int(cand["subtask_index"])
        for arm, log in atom["session_evidence"].items():
            bt = log["begin_task"]
            if len(bt) == si + 2:
                exp_name = s["sequence"][si + 1]
                if bt[-1]["name"] == exp_name and bt[-1]["lang"] == annotations[exp_name][0]:
                    dir_session_ok += 1
                else:
                    dir_session_bad.append(f"{name}:{arm}")
    lineage_ok = (affected == set(repair_set) and not kept_violation and not name_lang["mismatch"]
                  and lineage_counts == Counter({"natural_kept_4444969": 244, "natural_kept_early_769036b": 2,
                                                 "natural_repair_3f895a4": 37, "directed_c8c2e1e": 591})
                  and len(directed_prov) == 1 and not dir_session_bad)
    provenance = {
        "lineage_counts": dict(lineage_counts),
        "three_groups": {"natural_kept_246": 246, "natural_repair_37": 37, "directed_591": 591},
        "natural_kept_246_subgroups": {
            "natural_kept_4444969": 244,
            "natural_kept_early_769036b": sorted(early_names),
            "note": "first launch at HEAD 769036b completed 2 atoms before exit 143; the resumed 4444969 run reported skipped_existing=2. Both are non-truncated, so their next-task decision equals the repaired logic; name/lang comparability is checked below.",
        },
        "commit_roles": LINEAGE_COMMITS,
        "core_and_runner_sha256_by_commit": commit_hashes,
        "core_files_differing": {
            "769036b_vs_4444969": differs("769036b", "4444969"),
            "4444969_vs_3f895a4": differs("4444969", "3f895a4"),
            "3f895a4_vs_c8c2e1e": differs("3f895a4", "c8c2e1e"),
            "8995dfd_vs_769036b": differs("8995dfd", "769036b"),
        },
        "behavioural_difference": {
            "file": "scripts/gate1b_4chain_gpu_batch.py",
            "769036b": "n_sub=len(sequence); next task from subtasks[si+1] (raises for truncated candidates; such candidates errored in the first launch and were not kept)",
            "4444969": "n_sub=len(subtasks); next task from subtasks[si+1] (truncated candidates silently stop: the 37-atom defect)",
            "3f895a4+": "n_sub=len(sequence); next task from sequence[si+1] with annotations[name][0]",
            "affected_condition": "subtask_index+1 == len(subtasks) < len(sequence)",
        },
        "affected_set_equals_repair_manifest": affected == set(repair_set),
        "affected_n": len(affected),
        "retained_atoms_satisfying_condition": kept_violation,
        "retained_next_task_name_lang_comparability": name_lang,
        "directed_session_next_task_name_lang_ok": dir_session_ok,
        "directed_session_next_task_mismatch": dir_session_bad,
        "directed_atom_provenance_tuples": {"|".join(map(str, k)): v for k, v in directed_prov.items()},
        "natural_atom_level_provenance": "absent; Natural identities are linked by run-level evidence (pre-repair manifest, run log, repair fields)",
        "uniform_source_digest_for_all_874": "not constructed (would misstate history)",
        "statement": "core files are NOT byte-identical across the three data batches: gate1b_4chain_gpu_batch.py differs between 769036b/4444969 and 3f895a4; the other five core files are identical across all listed commits",
    }
    check("lineage", lineage_ok, affected=len(affected), kept_violation=len(kept_violation),
          name_lang_mismatch=len(name_lang["mismatch"]), directed_session_bad=len(dir_session_bad))
    others_same = all(len({commit_hashes[c][f] for c in LINEAGE_COMMITS}) == 1 for f in CORE_FILES if f != "scripts/gate1b_4chain_gpu_batch.py")
    check("five_other_core_files_identical_across_commits", others_same)

    # ---- observation and camera checks
    check("peek_npz_png_vs_records", obs_totals["npz_checked"] == 872 + 60 and obs_totals["png_checked"] == 4 * 872
          and not any(i["check"].startswith(("npz", "png", "stay_npz", "return_npz", "unavailable_peek")) for i in fatal_issues),
          totals=dict(obs_totals))
    check("camera_inventory", True, inventory=dict(camera_inventory),
          note="per-arm prefix stores only the static-camera hash; Peek and continuation blocks store both cameras; gripper prefix alignment was asserted in-run but cannot be re-verified from atoms")
    prefix_bad = [i for i in fatal_issues if i["check"] == "prefix_rgb_vs_gate1a"]
    check("prefix_rgb_static_vs_gate1a_all_arms", not prefix_bad, mismatches=len(prefix_bad))
    check("no_future_label_leakage_mutation", leak_checked == 874 and not any(i["check"] == "future_label_leakage" for i in fatal_issues), checked=leak_checked)
    check("repair_alias_counted_once", not any(i["check"] in ("repair_alias_differs", "arm_costs_vs_ledger_total") for i in fatal_issues))
    last_vs_not_run = Counter(r["next_status"] for r in outcome_rows)
    check("last_task_vs_next_not_run_distinct", "next_not_run_unexplained" not in last_vs_not_run, counts=dict(last_vs_not_run))
    raw_missing = Counter(i["field"] for i in unknown_issues)
    check("missing_raw_fields_not_coerced", True, unknown_oracle_fields=dict(raw_missing),
          note="unknown Oracle values stay None in outcome rows; required-field absences are fatal issues")

    # ---- summaries with bootstrap
    Ws = {name: ms.resample_weights(len(p.chains), B, ms.SEED_DEFAULT) for name, p in pops.items()}
    fixed = {}
    for name, p in pops.items():
        fixed[name] = {
            "population_counts": counts[name],
            "main_table": {arm: summarize_arm(outcome_rows, p, Ws[name], arm) for arm in mo.DECISION_ARMS},
            "common_executable_subset": {arm: summarize_arm(outcome_rows, p, Ws[name], arm, common & p.keys) for arm in mo.DECISION_ARMS},
            "peek_handoff_without_peek_rows": [
                {k: r[k] for k in ("key", "arm_status", "cur_ok_at_handoff", "cur_ok_source", "ran_next_subtask", "next_ok_at_handoff", "local_joint_ok")}
                for r in outcome_rows if r["arm"] == "peek_handoff" and r["key"] in p.keys and r["arm_status"] == "handoff_without_peek_insufficient_budget"],
        }
    contrasts = {}
    for name, p in pops.items():
        keys = sorted(p.keys)
        s1 = [k for k in keys if meta_by_key[k]["valid_peek"]]
        s2 = [k for k in keys if k in common]
        contrasts[name] = {
            kind: {
                "S1_valid_peek_both_defined": {o: paired_contrast(rows_by_key, s1, p, Ws[name], kind, o) for o in ("cur_ok_at_handoff", "local_joint_ok")},
                "S2_common_executable": {o: paired_contrast(rows_by_key, s2, p, Ws[name], kind, o) for o in ("cur_ok_at_handoff", "local_joint_ok")},
            } for kind in ("continue", "handoff", "repair")
        }
    ubs = {}
    for name, p in pops.items():
        keys = sorted(p.keys)
        ubs[name] = {o: upper_bounds(rows_by_key, keys, p, Ws[name], o, common) for o in ("local_joint_ok", "cur_ok_at_handoff")}
    ub_ok = all(ubs[n][o]["common_action_set"].get("upper_bound_not_less_than_any_fixed_arm", False) for n in ubs for o in ubs[n])
    check("upper_bound_ge_fixed_arms_same_support", ub_ok)
    per_key_best = ubs["union"]["local_joint_ok"].pop("per_key_best_all6")
    for n in ubs:
        for o in ubs[n]:
            ubs[n][o].pop("per_key_best_all6", None)

    # chain opportunity table and first-failure local opportunities
    chain_rows = []
    for cid in ws["union_ids"]:
        ks = [k for k in keys_all if k.rsplit("_s", 1)[0] == cid]
        bests = [per_key_best[k] for k in ks]
        choice = 0
        for k in ks:
            vals = {rows_by_key[k][a]["local_joint_ok"] for a in mo.DECISION_ARMS if main_row(rows_by_key[k][a]) and rows_by_key[k][a]["local_joint_ok"] is not None}
            choice += int(len(vals) > 1)
        if not ks:
            cat = "no_candidate_emitted"
        elif any(b == 1 for b in bests):
            cat = "has_local_opportunity_best6_joint_ok"
        elif any(b is None for b in bests):
            cat = "candidates_no_known_opportunity_some_unknown"
        else:
            cat = "candidates_no_local_opportunity"
        s = sealed[cid]
        chain_rows.append({
            "chain_id": cid,
            "in_natural": cid in nat_set,
            "in_directed_full": cid in set(ws["directed_ids"]),
            "in_directed_nonoverlap": cid in set(ws["nonoverlap_ids"]),
            "in_overlap": cid in set(ws["overlap_ids"]),
            "n_candidates": len(ks),
            "zero_candidate_chain": not ks,
            "n_sequence": len(s["sequence"]),
            "n_sealed_subtasks": len(s["subtasks"]),
            "failure_mode": s.get("failure_mode"),
            "first_failure_subtask": s.get("first_failure_subtask"),
            "gate1a_sha256": sealed_sha[cid],
            "peek_and_stay_selected": cid in stay_chains,
            "candidates_where_action_choice_changes_joint_outcome": choice,
            "opportunity_category": cat,
        })
    opp = {}
    for name, p in pops.items():
        cr = [c for c in chain_rows if c["chain_id"] in set(p.chains)]
        opp[name] = {"chains": len(cr), **dict(Counter(c["opportunity_category"] for c in cr)),
                     "chains_with_choice_changing_candidate": sum(1 for c in cr if c["candidates_where_action_choice_changes_joint_outcome"] > 0),
                     "note": "zero-candidate chains mean rule A emitted no candidate; they are neither local success nor failure"}
    ffo = {}
    for name, p in pops.items():
        ks = [k for k in p.keys if rows_by_key[k]["direct_handoff"]["ff_stratum"] == "first_failure_subtask"]
        ffo[name] = {
            "first_failure_subtask_candidates": len(ks),
            "chains": len({rows_by_key[k]["direct_handoff"]["chain_id"] for k in ks}),
            "best6_local_joint_ok": dict(Counter(str(per_key_best[k]) for k in ks)),
            "best6_cur_ok": dict(Counter(str(ms.best_of([rows_by_key[k][a]["cur_ok_at_handoff"] for a in mo.DECISION_ARMS if main_row(rows_by_key[k][a])])) for k in ks)),
            "wording": "local opportunity at the first-failure subtask; not a rescued chain",
        }

    # strata (numerators/denominators only)
    strata = {}
    for name in REPORT_POPS:
        p = pops[name]
        st = {}
        for dim in ("task_family", "ff_stratum", "failure_mode"):
            d = defaultdict(lambda: defaultdict(lambda: {"cur_ok_at_handoff": [0, 0], "local_joint_ok": [0, 0]}))
            for r in outcome_rows:
                if r["key"] not in p.keys or not main_row(r):
                    continue
                for o in ("cur_ok_at_handoff", "local_joint_ok"):
                    if r[o] is not None:
                        cell = d[str(r[dim])][r["arm"]][o]
                        cell[0] += int(r[o] is True)
                        cell[1] += 1
            st[dim] = {k: {a: {o: {"numerator": v[o][0], "denominator": v[o][1]} for o in v} for a, v in arms.items()} for k, arms in sorted(d.items())}
        strata[name] = st

    # perturbation
    pert = {}
    for name, p in pops.items():
        pert[name] = perturbation([r for r in shared_rows if r["key"] in p.keys])
    flips_obs = {n: {k: pert[n]["oracle_flip_before_to_return"].get(k, 0) for k in ("F_to_T", "T_to_F")} for n in EXPECTED_FLIPS}
    flips_match = flips_obs == EXPECTED_FLIPS
    pert_meta = {
        "expected_flips_independent_check": {"expected": EXPECTED_FLIPS, "observed": flips_obs, "match": flips_match},
        "field_meanings": {
            "grasp_retained": "gripper logic label equal before/after only",
            "contact_changed": "contact count changed only",
            "max_block_drift_mm": "max over blocks of start-to-end displacement",
            "return": "return motion does not imply full physical state restoration",
            "flips": "Oracle start->return flips are not visual information gain or recovery gain",
            "strata": "contact/flip/family strata are post-treatment or post-hoc; filtered differences are not purified visual effects",
        },
    }

    # stay/return
    def sr_block(rows):
        st = [r["stay"] for r in rows]
        rt = [r["return"] for r in rows]
        disc = Counter()
        for a, b in zip(st, rt):
            if a["cur_ok_at_handoff"] is None or b["cur_ok_at_handoff"] is None:
                disc["unknown"] += 1
            else:
                disc[f"stay{int(a['cur_ok_at_handoff'])}_return{int(b['cur_ok_at_handoff'])}"] += 1
        return {
            "pairs": len(rows),
            "chains": len({r["chain_id"] for r in rows}),
            "stay_executed": sum(1 for a in st if a["executed"]),
            "return_executed": sum(1 for b in rt if b["executed"]),
            "stay_cur_handed_off": sum(1 for a in st if a["cur_handed_off"] is True),
            "return_cur_handed_off": sum(1 for b in rt if b["cur_handed_off"] is True),
            "stay_cur_ok_at_handoff": sum(1 for a in st if a["cur_ok_at_handoff"] is True),
            "return_cur_ok_at_handoff": sum(1 for b in rt if b["cur_ok_at_handoff"] is True),
            "paired_cur_ok": dict(disc),
            "stay_current_steps": ms.stats_summary([a["current_steps"] for a in st]),
            "return_current_steps": ms.stats_summary([b["current_steps"] for b in rt]),
            "remaining_budget_after_entry": {"stay": ms.stats_summary([a["remaining_budget_after_stay"] for a in st]),
                                             "return": ms.stats_summary([b["remaining_budget_after_peek"] for b in rt])},
            "stay_oracle_at_apex_true": sum(1 for a in st if a["oracle_at_apex"] is True),
            "return_oracle_after_return_true": sum(1 for b in rt if b["oracle_after_return"] is True),
            "stay_grasp_retained_at_apex_true": sum(1 for a in st if a["grasp_retained_at_apex"] is True),
            "return_grasp_retained_true": sum(1 for b in rt if b["grasp_retained_at_return"] is True),
            "stay_contact_changed_at_apex_true": sum(1 for a in st if a["contact_changed_at_apex"] is True),
            "return_contact_changed_true": sum(1 for b in rt if b["contact_changed_at_return"] is True),
            "stay_return_error_fields_missing": sum(1 for a in st if a["tcp_return_error_mm"] is None and a["max_block_drift_mm"] is None),
        }
    stay_return = {
        "all_60": sr_block(stay_rows),
        "natural_30": sr_block([r for r in stay_rows if r["population"] == "natural"]),
        "directed_nonoverlap_30": sr_block([r for r in stay_rows if r["population"] == "directed"]),
        "pairs": stay_rows,
        "disclosures": [
            "Stay = 5 steps out to the apex then continue; Return = 10 steps out and back then continue",
            "remaining budget and physical state differ between the two",
            "Stay has no next-task stage: no two-stage joint outcome is computed",
            "Stay does not save return-error fields; they stay missing (never zero)",
            "no generalisation to Stay-Handoff or Stay-Repair",
        ],
    }
    check("stay_return_60_pairs", len(stay_rows) == 60 and len(stay_chains) == 60, pairs=len(stay_rows))

    # ---- bootstrap structural self-checks
    Wt = np.array([[2, 0, 1]])
    r1 = ms.ratio_with_ci(np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0]), Wt)
    r0 = ms.ratio_with_ci(np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([[3, 0, 0]]))
    check("bootstrap_multiplicity_and_zero_denominator",
          abs(r1["ci95"][0] - 2 / 3) < 1e-12 and r0["bootstrap_invalid_zero_denominator"] == 1 and r0["ci95"] is None)

    # ---- CPU-only and protection
    torch_imported = "torch" in sys.modules
    cuda_init = bool(sys.modules["torch"].cuda.is_initialized()) if torch_imported else False
    sim_modules = sorted(m for m in sys.modules if m.split(".")[0] in ("pybullet", "pybullet_data", "calvin_env"))
    check("cpu_only", not cuda_init and not sim_modules and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
          torch_imported=torch_imported, cuda_initialized=cuda_init, simulator_modules=sim_modules)
    snap_after = snapshot_protected()
    diff = compare_snapshots(snap_before, snap_after)
    check("protected_inputs_unchanged", diff["unchanged"], files=len(snap_after["content_sha256"]), diff=diff)
    check("no_fatal_issues", not fatal_issues, n=len(fatal_issues), sample=fatal_issues[:50])

    passed = all(c["passed"] for c in checks.values())
    src = analysis_source_digest()
    validation = {
        "protocol": PROTOCOL,
        "passed": passed,
        "checks": checks,
        "unknown_oracle_issue_count": len(unknown_issues),
        "unknown_oracle_issue_sample": unknown_issues[:50],
        "analysis_source": src,
        "cuda_initialized": cuda_init,
        "simulator_started": False,
    }
    if not passed:
        write_json(failed_path, validation)
        print(json.dumps({"passed": False, "failed_checks": [k for k, v in checks.items() if not v["passed"]], "path": str(failed_path)}, indent=2))
        return 1
    if failed_path.exists():
        os.replace(failed_path, out / "validation_failed.superseded.json")

    # ---- write artifacts
    files = {}

    def emit(name, payload):
        write_json(out / name, payload)
        files[name] = out / name

    with (out / "asset_index.jsonl").open("w", encoding="utf-8") as f:
        for a in sorted(asset_rows, key=lambda x: x["key"]):
            f.write(json.dumps(a, sort_keys=True) + "\n")
    files["asset_index.jsonl"] = out / "asset_index.jsonl"
    with (out / "chain_index.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chain_rows[0]))
        w.writeheader()
        w.writerows(chain_rows)
    files["chain_index.csv"] = out / "chain_index.csv"
    cols = list(outcome_rows[0])
    with (out / "candidate_arm_outcomes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(outcome_rows, key=lambda x: (x["key"], mo.DECISION_ARMS.index(x["arm"]))):
            w.writerow({k: ("" if r[k] is None else r[k]) for k in cols})
    files["candidate_arm_outcomes.csv"] = out / "candidate_arm_outcomes.csv"
    emit("provenance.json", provenance)
    emit("fixed_arm_summary.json", {"protocol": PROTOCOL, "bootstrap": {"B": B, "seed": ms.SEED_DEFAULT, "cluster": "chain_id", "interval": "percentile 95%", "new_in_this_round": True},
                                    "denominators": denoms, "populations": fixed,
                                    "chain_opportunity": opp, "first_failure_local_opportunity": ffo, "strata": strata})
    emit("paired_contrasts.json", {"protocol": PROTOCOL, "supports": {"S1": "valid Peek and both arms defined (includes Natural t=350 budget exhaustion)", "S2": "all six arms executed (common executable subset)"},
                                   "populations": contrasts,
                                   "interpretation": "total intervention difference of the current implementation; no information-restricted selector exists, so the value of visual information is not identified"})
    emit("oracle_upper_bounds.json", {"protocol": PROTOCOL, "populations": ubs})
    emit("peek_perturbation.json", {"protocol": PROTOCOL, "populations": pert, **pert_meta})
    emit("stay_return.json", {"protocol": PROTOCOL, **stay_return})
    emit("validation.json", validation)
    dictionary = data_dictionary()
    emit("data_dictionary.json", dictionary)
    report = render_report(counts, denoms, provenance, fixed, contrasts, ubs, pert, pert_meta, stay_return, opp, ffo, checks, t360_info, n350, B, src)
    (out / "report.md").write_text(report, encoding="utf-8")
    files["report.md"] = out / "report.md"
    manifest = {
        "protocol": PROTOCOL,
        "started_utc": started,
        "finished_utc": utc_now(),
        "analysis_head_revision": git("rev-parse", "HEAD"),
        "analysis_source": src,
        "spec_sha256": sha256_file(SPEC),
        "test_files_sha256": {rel: sha256_file(ROOT / rel) for rel in TEST_SOURCES if (ROOT / rel).is_file()},
        "protected_input_content_digest_sha256": snap_after["content_digest_sha256"],
        "protected_input_files": len(snap_after["content_sha256"]),
        "outputs": {n: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for n, p in sorted(files.items())},
        "rebuild_command": 'cd code/skill-handoff-3d && CUDA_VISIBLE_DEVICES="" /home/songhaoxuan/envs/flower_calvin/bin/python scripts/analyze_gate1b_m1.py',
        "gpu_recovery_evidence": "not re-queried; see outputs/gate1b_directed_187/runs/run20261218T075814Z_wrapper_evidence.json. Container PIDs (hold_gpu.py) and NVML compute-app PIDs live in different PID namespaces, so they are linked by memory/UUID, not by PID equality.",
        "flags": {"gate2_started": False, "selector_trained": False, "cross_fitted_policy_estimated": False,
                  "new_closed_loop_experiment": False, "simulator_started": False, "cuda_initialized": cuda_init,
                  "historical_stage_flags_modified": False},
        "stop_point": STOP_POINT,
    }
    write_json(out / "analysis_manifest.json", manifest)
    print(json.dumps({"passed": True, "out": str(out), "analysis_source_digest": src["analysis_source_digest_sha256"],
                      "counts": {n: counts[n]["candidates"] for n in counts}, "denominators": denoms}, indent=2))
    return 0


def data_dictionary() -> dict:
    return {
        "protocol": "gate1b-m1-data-dictionary-v1",
        "spec": "docs/gate1b_m1_analysis_spec_v1.md",
        "candidate_arm_outcomes.csv": {
            "key": "chain_id_s{subtask_index}_t{t_phys}",
            "arm": "one of six decision arms; shared_peek_prefix is not a decision arm",
            "remaining_budget_at_candidate": "360 - t_phys",
            "peek_budget_available": "Peek arms: remaining >= 10; Direct arms empty",
            "peek_executed": "arm's own Peek record physical_steps==10 and I_peek present",
            "valid_peek_candidate": "shared_peek_prefix executed (candidate-level)",
            "current_budget_after_entry": "remaining - peek steps",
            "arm_status": "executed | executed_budget_exhausted_after_peek | handoff_without_peek_insufficient_budget | not_executable_no_current_budget | not_executable_peek_insufficient_budget | unidentifiable",
            "arm_executed": "status is one of the executed variants",
            "post_peek_current_budget_available": "Peek Continue/Repair with executed Peek: remaining-10 > 0",
            "repair_started": "repair_used_after == 1",
            "repair_blocked_at_limit": "raw repair_skipped_at_limit",
            "current_continuation_steps": "continuation (or repair_recovery) env_steps; 0 for Handoff arms",
            "repair_retreat_steps": "raw repair_retreat_steps",
            "repair_recovery_steps": "min(repair_recovery.env_steps, 30) when not blocked",
            "cur_handed_off": "Handoff arms True when executed; Continue/Repair: continuation.handoff present",
            "cur_ok_at_handoff": "see cur_ok_source; None when not executable or Oracle unknown",
            "cur_ok_source": "gate1a_block_at_t_cand.oracle_last | branch_peek.oracle_after_return | branch_continuation.oracle_at_handoff | executed_no_handoff | budget_exhausted_after_peek_no_handoff",
            "cur_t_phys_end": "arm record t_phys (current-task clock)",
            "cur_reached_phys_limit": "cur_t_phys_end == 360",
            "cur_handoff_at_phys_limit": "handed off at current-task t_phys 360",
            "recorded_truncated_by_360": "raw continuation.truncated_by_360 (empty for Handoff arms)",
            "cur_observed_ever_oracle": "any True on the true path (sealed current prefix <= t_cand, own Peek observations, own continuation blocks)",
            "cur_ever_oracle_observation_complete": "every current-task physical step on the path had an Oracle observation",
            "cur_event": "mutually exclusive event, spec section 5.1",
            "has_next_task": "subtask_index+1 < len(sequence)",
            "ran_next_subtask": "raw termination.ran_next_subtask (verified against next_subtask presence)",
            "next_status": "no_next_task_last_in_sequence | ran_next | next_not_run_no_current_handoff | next_not_run_truncated_at_360 | not_executable",
            "next_handed_off": "next_subtask.handoff present",
            "next_ok_at_handoff": "next_subtask.oracle_at_handoff if handed off; False if ran without handoff; empty if not run",
            "next_event_unconditional": "executed non-last rows: ran_next and next_ok_at_handoff",
            "local_joint_ok": "last task: cur_ok; else cur_ok and ran_next and next_ok; empty if unknown or not executable",
            "cost_*": "per-arm physical steps; each arm carries only its own Peek; ledger_quarters never used",
            "compute_flower_calls_recorded": "sum of recorded flower_inferences (mix of encode-only and encode+sample)",
            "compute_detector_calls": "sum of detector_inferences",
            "compute_peek_feature_extractions_present": "count of valid_token_mean present on apex/return (not in ledger)",
            "collection_wall_seconds": "collection overhead including replay/reset/simulation; not deployment latency",
        },
        "asset_index.jsonl": "one row per physical atom; membership flags; lineage_subgroup; run_identity.evidence_level distinguishes atom-level from run-level linkage; missing_fields lists unrecorded items",
        "chain_index.csv": "one row per union chain; opportunity_category uses Best-of-6 local_joint_ok over available actions",
        "empty_cell": "None/unknown or not applicable; never coerced to False or 0",
    }


def _fmt(x, nd=3):
    if x is None:
        return "NA"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _ci(r):
    c = r.get("ci95")
    return "NA" if not c else f"[{c[0]:.3f}, {c[1]:.3f}]"


def render_report(counts, denoms, prov, fixed, contrasts, ubs, pert, pert_meta, sr, opp, ffo, checks, t360, n350, B, src) -> str:
    L = []
    a = L.append
    a("# Gate 1B M1 CPU analysis report\n")
    a(f"Stop point: `{STOP_POINT}`. Analysis source digest `{src['analysis_source_digest_sha256']}`. "
      "All results are development-side exploratory, single-point local counterfactual cache results. They are not whole-chain or autonomous-policy success rates. "
      "No selector was trained, no cross-fitted policy was estimated, no simulator or CUDA was used, and `gate2_started=false`.\n")
    a("## 1. Populations\n")
    a("| Population | Chains | With candidates | Zero | Candidates | Valid Peek |\n|---|---:|---:|---:|---:|---:|")
    for n, c in counts.items():
        a(f"| {n} | {c['chains']} | {c['with']} | {c['zero']} | {c['candidates']} | {c['valid_peek']} |")
    a("\nDenominators: " + ", ".join(f"`{k}`={v}" for k, v in denoms.items()) + ".\n")
    a("## 2. Lineage\n")
    a(f"Lineage counts: {prov['lineage_counts']}. Core files differing: {prov['core_files_differing']}. "
      f"The affected set equals the repair manifest: {prov['affected_set_equals_repair_manifest']} (n={prov['affected_n']}). "
      f"Retained next-task name and language comparability: {prov['retained_next_task_name_lang_comparability']['checked']} checked, "
      f"{len(prov['retained_next_task_name_lang_comparability']['mismatch'])} mismatches. "
      f"Directed session next-task name and language checks passed: {prov['directed_session_next_task_name_lang_ok']}.\n")
    a(prov["statement"] + ". " + prov["natural_kept_246_subgroups"]["note"] + "\n")
    a("## 3. Budget boundaries\n")
    for t in t360:
        a(f"- Directed index {t['directed_candidate_index']} (`{t['key'][:12]}…`, t=360): sealed `oracle_last`={t['sealed_oracle_last']}, "
          f"shared `oracle_before_peek`={t['shared_oracle_before_peek']}, `direct_handoff` OK={t['direct_handoff_cur_ok']}, "
          f"`peek_handoff` without Peek ran the next task={t['peek_handoff_ran_next']}; statuses {t['statuses']}.")
    a(f"- Natural `{n350['key'][:12]}…_s2_t350`: valid Peek={n350['valid_peek']}; `peek_continue` {n350['peek_continue']}; "
      f"`peek_repair` blocked={n350['peek_repair_blocked']}; statuses {n350['statuses']}.\n")
    for pop in REPORT_POPS:
        a(f"### 4. Fixed arms: {pop} (main table; candidate-weighted rate [95% chain-cluster CI])\n")
        a("| Arm | Rows | Handed off | OK at handoff | Next OK given ran next | Entered next and OK (non-last) | Local joint OK | Mean steps | Chain-equal joint |")
        a("|---|---:|---|---|---|---|---|---:|---|")
        for arm, s in fixed[pop]["main_table"].items():
            def cw(f):
                r = s[f]["candidate_weighted"]
                return f"{_fmt(r['estimate'])} {_ci(r)} ({int(r['numerator'])}/{int(r['denominator'])})"
            a(f"| {arm} | {s['rows_main']} | {cw('cur_handed_off')} | {cw('cur_ok_at_handoff')} | {cw('next_ok_conditional_on_ran_next')} | "
              f"{cw('next_entered_and_ok_unconditional')} | {cw('local_joint_ok')} | {_fmt(s['costs_mean']['cost_arm_total_steps']['mean'],1)} | "
              f"{_fmt(s['local_joint_ok']['chain_equal']['estimate'])} {_ci(s['local_joint_ok']['chain_equal'])} |")
        a("")
        a(f"Common executable subset ({fixed[pop]['common_executable_subset']['direct_handoff']['rows_main']} rows), local joint OK: " + ", ".join(
            f"{arm}={_fmt(s['local_joint_ok']['candidate_weighted']['estimate'])}" for arm, s in fixed[pop]["common_executable_subset"].items()) + ".")
        noph = fixed[pop]["peek_handoff_without_peek_rows"]
        if noph:
            a(f"\n`peek_handoff` rows without a Peek, reported separately: {noph}.")
        a("")
    a("## 5. Paired contrasts (Peek minus Direct)\n")
    a("| Population | Kind | Support | Outcome | Pairs | Chains | Difference [CI] | P1/D0 | P0/D1 | Mean extra steps |\n|---|---|---|---|---:|---:|---|---:|---:|---:|")
    for pop in REPORT_POPS:
        for kind, d in contrasts[pop].items():
            for sup, dd in d.items():
                for o, c in dd.items():
                    if not c.get("pairs"):
                        continue
                    r = c["difference_peek_minus_direct"]
                    a(f"| {pop} | {kind} | {sup.split('_')[0]} | {o} | {c['pairs']} | {c['chains']} | {_fmt(r['estimate'])} {_ci(r)} | "
                      f"{c['discordant_peek1_direct0']} | {c['discordant_peek0_direct1']} | {_fmt(c['arm_total_steps_difference']['mean'],1)} |")
    a("\nThese are total intervention differences of the current implementation: lift, return, time advance, budget use, re-observation and action-cache reset. No information-restricted selector exists, so they do not identify a value of visual information.\n")
    a("## 6. Omniscient post-hoc upper bounds (common action set; outcome = local joint OK)\n")
    a("| Population | Set | Support | Upper bound | Best fixed arm | Selection gap [CI] |\n|---|---|---:|---:|---:|---|")
    for pop in REPORT_POPS:
        ca = ubs[pop]["local_joint_ok"]["common_action_set"]
        for nm, g in ca["selection_gap"].items():
            a(f"| {pop} | {nm} | {ca['support_rows']} | {_fmt(g['upper_bound_mean_of_per_candidate_max'])} | {_fmt(g['best_fixed_arm_mean'])} | {_fmt(g['estimate'])} {_ci(g)} |")
    for pop in ("natural", "directed_nonoverlap", "union"):
        ca = ubs[pop]["local_joint_ok"]["common_action_set"]
        a(f"\n{pop}: family success counts {ca['family_success_counts']}; Direct 3-bit patterns {ca['direct3_bit_patterns']}; "
          f"Peek 3-bit patterns {ca['peek3_bit_patterns']}; available-action-set Best-of-6 {ubs[pop]['local_joint_ok']['available_action_sets']['best_all6']}.")
    a("\nThe upper bound is an omniscient post-hoc local quantity on this cache. It does not trigger Proceed and is not realised information gain or whole-chain gain. Peek arms having different outcomes shows only a potential action-selection space; it does not show that new images can predict that difference.\n")
    a("Chain opportunity (Best-of-6 local joint OK over available actions): " + "; ".join(f"{p}: {opp[p]}" for p in REPORT_POPS) + ".\n")
    a("First-failure-subtask local opportunities: " + "; ".join(f"{p}: {ffo[p]}" for p in ("natural", "directed_nonoverlap", "directed_full")) + ".\n")
    a("## 7. Peek perturbation (valid Peeks, `shared_peek_prefix`)\n")
    a("| Population | n | TCP return error mm (mean / median / P90 / max) | Block drift mm (mean / median / P90 / max) | Contact changed | Grasp label kept | Flips F to T / T to F |\n|---|---:|---|---|---:|---:|---|")
    for pop in POPULATIONS:
        p = pert[pop]
        t, b = p["tcp_return_error_mm"], p["max_block_drift_mm"]
        fl = p["oracle_flip_before_to_return"]
        a(f"| {pop} | {p['n']} | {_fmt(t['mean'],2)} / {_fmt(t['median'],2)} / {_fmt(t['p90'],2)} / {_fmt(t['max'],2)} | "
          f"{_fmt(b['mean'],2)} / {_fmt(b['median'],2)} / {_fmt(b['p90'],2)} / {_fmt(b['max'],2)} | {p['contact_changed_true']} | {p['grasp_retained_true']} | "
          f"{fl.get('F_to_T',0)} / {fl.get('T_to_F',0)} |")
    a(f"\nIndependent flip check: {pert_meta['expected_flips_independent_check']}. Field meanings: {pert_meta['field_meanings']}.\n")
    a("## 8. Stay versus Return (60 pre-selected candidates)\n")
    for k in ("all_60", "natural_30", "directed_nonoverlap_30"):
        s = sr[k]
        a(f"- {k}: Stay OK at handoff {s['stay_cur_ok_at_handoff']}/{s['pairs']} versus Return {s['return_cur_ok_at_handoff']}/{s['pairs']}; paired {s['paired_cur_ok']}; "
          f"handed off {s['stay_cur_handed_off']} versus {s['return_cur_handed_off']}; mean current steps {_fmt(s['stay_current_steps']['mean'],1)} versus {_fmt(s['return_current_steps']['mean'],1)}; "
          f"apex Oracle True {s['stay_oracle_at_apex_true']} versus return Oracle True {s['return_oracle_after_return_true']}; Stay return-error fields missing {s['stay_return_error_fields_missing']}.")
    a("\n" + "; ".join(sr["disclosures"]) + ".\n")
    a("## 8b. Cost breakdown per arm (main-table rows, mean environment steps)\n")
    cost_cols = ("cost_peek_steps", "cost_repair_retreat_steps", "cost_repair_recovery_steps", "cost_current_normal_steps",
                 "cost_next_steps", "cost_arm_total_steps", "compute_flower_calls_recorded", "compute_detector_calls")
    a("| Population | Arm | Peek | Retreat | Recovery | Normal | Next | Total | FLOWER calls | Detector calls |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for pop in ("natural", "directed_nonoverlap", "union"):
        for arm, s in fixed[pop]["main_table"].items():
            a(f"| {pop} | {arm} | " + " | ".join(_fmt(s["costs_mean"][c]["mean"], 1) for c in cost_cols) + " |")
    a("\nEach arm carries only its own Peek; the shared Peek prefix is counted once in the ledger and never added to Direct arms. "
      "No weighted cost is formed. FLOWER calls are recorded policy invocations, not a count of diffusion samples, and collection wall time includes "
      "replay, reset and simulation, so it is not deployment latency.\n")
    a("GPU recovery evidence for the Directed run is cited, not re-queried: `outputs/gate1b_directed_187/runs/run20261218T075814Z_wrapper_evidence.json`. "
      "Container PIDs (holder) and NVML compute-app PIDs live in different PID namespaces, so they are linked by memory and UUID, not by PID equality.\n")
    a("## 9. Uncertainty and limits\n")
    a(f"Chain-clustered percentile bootstrap, B={B}, seed 0. These settings are new in this round. Sampled chains are weighted by multiplicity, and zero-denominator replicates are reported as invalid. "
      "No cross-population difference interval is computed, because Natural and full Directed share 26 chains. Strata report numerators and denominators only. "
      "Chain-equal rates are restricted to chains with comparable rows. Zero-candidate chains are neither local success nor failure.\n")
    a("## 10. Validation\n")
    a("| Check | Passed |\n|---|---|")
    for k, v in checks.items():
        a(f"| {k} | {v['passed']} |")
    a("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--bootstrap", type=int, default=ms.B_DEFAULT)
    args = ap.parse_args(argv)
    return run(args.out, args.bootstrap)


if __name__ == "__main__":
    raise SystemExit(main())
