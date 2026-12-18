#!/usr/bin/env python3
"""Pure-CPU audit / impact scan for Gate 1B Natural 100 atoms.

Modes:
  --self-test          synthetic fixtures (no disk Natural atoms required for core checks)
  --scan-impact        scan Gate 1A sealed chains + Natural atoms → impact_scan.json
  --write-summary-audited  full summary_audited.json + candidate_sha256_manifest.json

Never loads FLOWER, never inits CUDA, never starts WorkerSession/Mesa.
Never overwrites summary.json or atom JSON files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
OUT = ROOT / "outputs/gate1b_natural_100"
CAND_OUT = OUT / "candidates"
SUMMARY_ORIG = OUT / "summary.json"
SUMMARY_AUDITED = OUT / "summary_audited.json"
MANIFEST = OUT / "candidate_sha256_manifest.json"
IMPACT = OUT / "impact_scan.json"
REPAIR_MANIFEST = OUT / "repair_7b579d1_manifest.json"
GATE1_CONFIG = ROOT / "configs/gate1_train_287.json"
FROZEN_SPEC = ROOT / "configs/gate1b_frozen_spec.json"
SEVEN = (
    "direct_continue", "direct_handoff", "direct_repair",
    "shared_peek_prefix", "peek_continue", "peek_handoff", "peek_repair",
)
DIAG = "peek_and_stay"
PEEK_ARMS = ("peek_continue", "peek_handoff", "peek_repair")


def force_cpu_env() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def repo_git_revision() -> str:
    return subprocess.check_output(["git", "-C", "/home/songhaoxuan/embodied-nav", "rev-parse", "HEAD"], text=True).strip()


def assert_no_cuda() -> None:
    import torch
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be empty for audit")
    if torch.cuda.is_initialized():
        raise RuntimeError("torch.cuda initialized during audit")


def is_affected(sealed: dict, subtask_index: int) -> bool:
    si = int(subtask_index)
    return si + 1 == len(sealed["subtasks"]) and si + 1 < len(sealed["sequence"])


def candidate_key(chain_id: str, sub_i: int, t_phys: int) -> str:
    return f"{chain_id}|s{int(sub_i)}|t{int(t_phys)}"


def load_worklist_candidates():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    from gate1b_4chain_gpu_batch import list_rule_a_candidates

    cfg = json.loads(GATE1_CONFIG.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_SPEC.read_text(encoding="utf-8"))
    params = frozen["candidate_rule"]
    natural_ids = list(cfg["sets"]["natural_ids"])
    work = []
    for chain_id in natural_ids:
        sealed = json.loads((ROOT / "outputs/gate1a_287/chains" / f"{chain_id}.json").read_text(encoding="utf-8"))
        for cand in list_rule_a_candidates(sealed, params):
            item = dict(cand)
            item["chain_id"] = chain_id
            item["n_subtasks"] = len(sealed["subtasks"])
            item["n_sequence"] = len(sealed["sequence"])
            item["affected_truncated_sequence"] = is_affected(sealed, int(cand["subtask_index"]))
            work.append(item)
    work.sort(key=lambda c: (natural_ids.index(c["chain_id"]), int(c["subtask_index"]), int(c["t_phys"])))
    for i, item in enumerate(work):
        item["natural_candidate_index"] = i
    return cfg, work, natural_ids


def scan_impact() -> dict:
    force_cpu_env()
    assert_no_cuda()
    cfg, work, natural_ids = load_worklist_candidates()
    if len(work) != 283:
        raise RuntimeError(f"Natural candidate count {len(work)} != 283")
    affected = [c for c in work if c["affected_truncated_sequence"]]
    atom_paths = sorted(CAND_OUT.glob("*.json"))
    atom_by_key = {}
    for path in atom_paths:
        rec = json.loads(path.read_text(encoding="utf-8"))
        cand = rec["candidate"]
        key = candidate_key(rec["chain_id"], cand["subtask_index"], cand["t_phys"])
        atom_by_key[key] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256_file(path),
            "natural_candidate_index": cand.get("natural_candidate_index"),
        }
    missing_atoms = []
    repair_rows = []
    for cand in affected:
        key = candidate_key(cand["chain_id"], cand["subtask_index"], cand["t_phys"])
        atom = atom_by_key.get(key)
        if atom is None:
            missing_atoms.append(key)
            continue
        repair_rows.append({
            "chain_id": cand["chain_id"],
            "subtask_index": int(cand["subtask_index"]),
            "t_phys": int(cand["t_phys"]),
            "natural_candidate_index": int(cand["natural_candidate_index"]),
            "n_subtasks": int(cand["n_subtasks"]),
            "n_sequence": int(cand["n_sequence"]),
            "atom_path": atom["path"],
            "legacy_atom_sha256": atom["sha256"],
            "reason": "truncated_sequence_last_executed_subtask",
        })
    if len(affected) != 37:
        raise RuntimeError(f"expected 37 affected candidates, got {len(affected)}")
    if missing_atoms:
        raise RuntimeError(f"affected atoms missing on disk: {missing_atoms[:5]}")
    if len(repair_rows) != 37:
        raise RuntimeError(f"repair rows {len(repair_rows)} != 37")

    payload = {
        "protocol": "gate1b-natural-100-impact-scan-v1",
        "git_revision": repo_git_revision(),
        "natural_candidate_count": 283,
        "atoms_on_disk": len(atom_paths),
        "affected_count": 37,
        "unaffected_count": 283 - 37,
        "affected_candidates": repair_rows,
        "repair_manifest_path": str(REPAIR_MANIFEST.relative_to(ROOT)),
        "note": (
            "Affected iff subtask_index+1 == len(sealed.subtasks) "
            "and subtask_index+1 < len(sealed.sequence). "
            "GPU repair must only rewrite these 37 atoms."
        ),
        "gate1b_directed_remaining_started": False,
        "gpu_authorized": False,
    }
    write_json(IMPACT, payload)
    write_json(REPAIR_MANIFEST, {
        "protocol": "gate1b-natural-100-repair-7b579d1-manifest-v1",
        "bug": "n_sub used len(subtasks) so truncated-sequence last executed tasks never ran next sequence skill",
        "fix_commit_pending": True,
        "affected_count": 37,
        "candidates": repair_rows,
        "do_not_rerun_unaffected": True,
        "archive_legacy_atoms": True,
        "archive_legacy_peek_obs": True,
        "gate1b_directed_remaining_started": False,
    })
    print(json.dumps({
        "passed": True,
        "affected_count": 37,
        "atoms_on_disk": len(atom_paths),
        "impact": str(IMPACT),
        "repair_manifest": str(REPAIR_MANIFEST),
    }, indent=2))
    return payload


def _peek_metrics(arm_rec: dict) -> dict | None:
    if not isinstance(arm_rec, dict):
        return None
    peek = arm_rec.get("peek") if isinstance(arm_rec.get("peek"), dict) else arm_rec
    if not isinstance(peek, dict):
        return None
    if peek.get("tcp_return_error_mm") is None and not peek.get("skipped"):
        # stay arm has null tcp
        if peek.get("stay"):
            return None
    if peek.get("skipped"):
        return None
    if peek.get("tcp_return_error_mm") is None:
        return None
    return peek


def write_summary_audited() -> dict:
    force_cpu_env()
    assert_no_cuda()
    if not SUMMARY_ORIG.is_file():
        raise RuntimeError(f"missing original {SUMMARY_ORIG}")
    cfg, work, natural_ids = load_worklist_candidates()
    natural_set = set(natural_ids)
    atom_paths = sorted(CAND_OUT.glob("*.json"))
    if len(atom_paths) != 283:
        raise RuntimeError(f"atoms_on_disk={len(atom_paths)} != 283")

    file_sha = {p.name: sha256_file(p) for p in atom_paths}
    write_json(MANIFEST, {
        "protocol": "gate1b-natural-100-candidate-sha256-manifest-v1",
        "n": 283,
        "files": file_sha,
        "git_revision": repo_git_revision(),
    })

    idxs = []
    keys = []
    missing_arms = []
    extra_arms = []
    blind_issues = []
    peek_shared = []
    peek_refs = {a: 0 for a in PEEK_ARMS}
    peek_hash_mismatch = 0
    peek_tcp_mismatch = 0
    stay_n = 0
    stay_chains = set()
    after_failure = 0
    non_natural = 0
    local_two = 0
    full_chain = 0
    outliers = []

    for path in atom_paths:
        rec = json.loads(path.read_text(encoding="utf-8"))
        cand = rec["candidate"]
        cid = rec["chain_id"]
        if cid not in natural_set:
            non_natural += 1
        idxs.append(int(cand.get("natural_candidate_index", -1)))
        keys.append(candidate_key(cid, cand["subtask_index"], cand["t_phys"]))
        if cand.get("candidate_after_first_failure"):
            after_failure += 1
        exp = rec.get("expansion") or {}
        arms = exp.get("arms") or {}
        for arm in SEVEN:
            if arm not in arms:
                missing_arms.append({"atom": path.name, "arm": arm})
        for arm in arms:
            if arm not in SEVEN and arm != DIAG:
                extra_arms.append({"atom": path.name, "arm": arm})
        if DIAG in arms:
            stay = arms[DIAG]
            stay_n += 1
            stay_chains.add(cid)
            if int(stay.get("physical_steps") or 0) != 5 and not stay.get("skipped"):
                blind_issues.append({"atom": path.name, "issue": "peek_and_stay_steps", "steps": stay.get("physical_steps")})
        blind = exp.get("blind_audit") or {}
        if float(blind.get("max_abs_diff", 0)) != 0.0:
            blind_issues.append({"atom": path.name, "issue": "max_abs_diff", "v": blind.get("max_abs_diff")})
        if blind.get("decision_used_oracle") not in (False, None):
            blind_issues.append({"atom": path.name, "issue": "decision_used_oracle"})
        if blind.get("nested_peek") not in (False, None):
            blind_issues.append({"atom": path.name, "issue": "nested_peek"})
        for arm_name, arm_rec in arms.items():
            peek = arm_rec.get("peek") if isinstance(arm_rec, dict) else None
            channel = None
            if isinstance(peek, dict):
                channel = peek.get("blind")
            elif isinstance(arm_rec, dict):
                channel = arm_rec.get("blind")
            if isinstance(channel, dict):
                if channel.get("I_peek") is not None or channel.get("I_peek_derivatives") is not None:
                    blind_issues.append({"atom": path.name, "arm": arm_name, "issue": "blind_i_peek_leak"})

        shared = _peek_metrics(arms.get("shared_peek_prefix") or {})
        if shared is not None:
            peek_shared.append({
                "chain_id": cid,
                "subtask_index": int(cand["subtask_index"]),
                "t_phys": int(cand["t_phys"]),
                "tcp_return_error_mm": float(shared["tcp_return_error_mm"]),
                "tcp_return_orn_error_rad": None if shared.get("tcp_return_orn_error_rad") is None else float(shared["tcp_return_orn_error_rad"]),
                "max_block_drift_mm": None if shared.get("max_block_drift_mm") is None else float(shared["max_block_drift_mm"]),
                "max_block_orn_drift_rad": None if shared.get("max_block_orn_drift_rad") is None else float(shared["max_block_orn_drift_rad"]),
                "grasp_retained": bool(shared.get("grasp_retained")),
                "contact_changed": bool(shared.get("contact_changed")),
                "oracle_before_peek": bool(shared.get("oracle_before_peek")),
                "oracle_at_apex": shared.get("oracle_at_apex"),
                "oracle_after_return": shared.get("oracle_after_return"),
                "rgb_static": (shared.get("I_return") or {}).get("rgb_static_sha256") if isinstance(shared.get("I_return"), dict) else None,
            })
            if float(shared["tcp_return_error_mm"]) >= 80.0:
                outliers.append(peek_shared[-1])
        for arm in PEEK_ARMS:
            ref = _peek_metrics(arms.get(arm) or {})
            if ref is not None:
                peek_refs[arm] += 1
                if shared is not None:
                    if abs(float(ref["tcp_return_error_mm"]) - float(shared["tcp_return_error_mm"])) > 1e-6:
                        peek_tcp_mismatch += 1
                    s_ret = shared.get("I_return") if isinstance(shared.get("I_return"), dict) else {}
                    r_ret = ref.get("I_return") if isinstance(ref.get("I_return"), dict) else {}
                    if s_ret and r_ret and s_ret.get("rgb_static_sha256") != r_ret.get("rgb_static_sha256"):
                        peek_hash_mismatch += 1
        if exp.get("full_chain_to_end") is None:
            local_two += 1
        else:
            full_chain += 1

    missing_idx = sorted(set(range(283)) - set(idxs))
    tcp_vals = [p["tcp_return_error_mm"] for p in peek_shared]
    audited = {
        "protocol": "gate1b-natural-100-summary-audited-v1",
        "git_revision": repo_git_revision(),
        "original_summary_preserved": str(SUMMARY_ORIG),
        "original_summary_sha256": sha256_file(SUMMARY_ORIG),
        "candidate_manifest": str(MANIFEST),
        "provenance": {
            "note": (
                "Atoms currently on disk were produced under 7b579d1 truncated-sequence semantics. "
                "A subsequent directed repair will rewrite only the affected set; "
                "do not claim a single source digest for a mixed tree until repair completes."
            ),
            "legacy_bug_commit": "7b579d1",
            "impact_scan": str(IMPACT) if IMPACT.is_file() else None,
        },
        "counts": {
            "natural_chains": 100,
            "candidates": 283,
            "unique_keys": len(set(keys)),
            "candidate_index_min": min(idxs) if idxs else None,
            "candidate_index_max": max(idxs) if idxs else None,
            "candidate_index_missing": missing_idx,
            "non_natural_atoms": non_natural,
            "candidate_after_first_failure": after_failure,
            "local_two_stage_atoms": local_two,
            "full_chain_to_end_atoms": full_chain,
        },
        "seven_arms": {
            "missing": missing_arms,
            "extra": extra_arms,
            "primary_seven": list(SEVEN),
            "diagnostic": DIAG,
            "peek_and_stay_n": stay_n,
            "peek_and_stay_distinct_chains": len(stay_chains),
        },
        "blind_oracle": {
            "issues_n": len(blind_issues),
            "issues_sample": blind_issues[:20],
        },
        "peek_dedupe": {
            "independent_shared_peek_prefix_n": len(peek_shared),
            "peek_continue_refs": peek_refs["peek_continue"],
            "peek_handoff_refs": peek_refs["peek_handoff"],
            "peek_repair_refs": peek_refs["peek_repair"],
            "total_refs": sum(peek_refs.values()),
            "rgb_hash_mismatch_n": peek_hash_mismatch,
            "tcp_mismatch_n": peek_tcp_mismatch,
            "note": "283 independent physical peeks; 849 = 283 x 3 subsequent-arm references when complete.",
        },
        "peek_perturbation": {
            "n": len(peek_shared),
            "tcp_return_error_mm": {
                "mean": float(statistics.mean(tcp_vals)) if tcp_vals else None,
                "median": float(statistics.median(tcp_vals)) if tcp_vals else None,
                "min": float(min(tcp_vals)) if tcp_vals else None,
                "max": float(max(tcp_vals)) if tcp_vals else None,
            },
            "grasp_retained": f"{sum(1 for p in peek_shared if p['grasp_retained'])}/{len(peek_shared)}",
            "contact_changed": f"{sum(1 for p in peek_shared if p['contact_changed'])}/{len(peek_shared)}",
            "high_tcp_outliers_mm_ge_80": outliers,
            "no_reject_threshold": True,
        },
        "stop_point": "natural100_audited_cpu_only",
        "gate1b_directed_remaining_started": False,
    }
    # Hard fails for integrity that must already hold
    if missing_idx:
        raise RuntimeError(f"missing candidate indices: {missing_idx}")
    if non_natural:
        raise RuntimeError("non-natural atoms present")
    if full_chain != 0:
        raise RuntimeError(f"full_chain_to_end atoms={full_chain} expected 0")
    if missing_arms:
        raise RuntimeError(f"missing primary arms: {missing_arms[:5]}")
    if len(blind_issues):
        raise RuntimeError(f"blind/oracle issues: {blind_issues[:5]}")
    write_json(SUMMARY_AUDITED, audited)
    print(json.dumps({
        "passed": True,
        "path": str(SUMMARY_AUDITED),
        "manifest": str(MANIFEST),
        "shared_peek_n": len(peek_shared),
        "stay_n": stay_n,
        "stay_chains": len(stay_chains),
    }, indent=2))
    return audited


def self_test() -> int:
    force_cpu_env()
    assert_no_cuda()
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    from gate1b_4chain_gpu_batch import (
        is_truncated_sequence_last_executed,
        sequence_task_spec,
    )
    sealed = {
        "chain_id": "x",
        "sequence": ["a", "b", "c", "d", "e"],
        "subtasks": [{"index": i, "name": n} for i, n in enumerate(["a", "b", "c", "d"])],
    }
    assert is_truncated_sequence_last_executed(sealed, 3)
    assert not is_truncated_sequence_last_executed(sealed, 2)
    ann = {n: [f"lang-{n}"] for n in sealed["sequence"]}
    spec = sequence_task_spec(sealed, ann, 4)
    assert spec["name"] == "e" and spec["lang"] == "lang-e"
    try:
        sequence_task_spec(sealed, ann, 5)
        raise AssertionError("expected OOR")
    except RuntimeError:
        pass
    # Impact formula on live Natural worklist without writing.
    _, work, _ = load_worklist_candidates()
    n_aff = sum(1 for c in work if c["affected_truncated_sequence"])
    if n_aff != 37:
        raise RuntimeError(f"self-test affected={n_aff} != 37")
    if len(work) != 283:
        raise RuntimeError(f"self-test work={len(work)} != 283")
    print(json.dumps({"passed": True, "affected": 37, "candidates": 283, "cuda_initialized": False}, indent=2))
    return 0


def main() -> int:
    force_cpu_env()
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--scan-impact", action="store_true")
    g.add_argument("--write-summary-audited", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.scan_impact:
        scan_impact()
        return 0
    write_summary_audited()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
