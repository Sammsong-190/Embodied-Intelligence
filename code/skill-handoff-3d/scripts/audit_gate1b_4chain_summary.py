#!/usr/bin/env python3
"""Read-only audit of Gate 1B four-chain GPU pilot ledgers.

Writes outputs/gate1b_4chain_gpu/summary_audited.json without modifying summary.json.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
OUT = ROOT / "outputs/gate1b_4chain_gpu"
CHAINS = OUT / "chains"
SEALED_GATE = OUT / "sealed_match_gate.json"
SUMMARY_ORIG = OUT / "summary.json"
SUMMARY_AUDITED = OUT / "summary_audited.json"
SEVEN = (
    "direct_continue", "direct_handoff", "direct_repair",
    "shared_peek_prefix", "peek_continue", "peek_handoff", "peek_repair",
)
DIAG = "peek_and_stay"
CONTINUE_ARMS = ("direct_continue", "peek_continue", "direct_repair", "peek_repair", DIAG)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def peek_snapshot_key(chain_id: str, cand: dict) -> tuple:
    return (chain_id, int(cand["subtask_index"]), int(cand["t_phys"]))


def main() -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    chain_paths = sorted(CHAINS.glob("*.json"))
    if len(chain_paths) != 4:
        raise SystemExit(f"expected 4 chain JSON files, found {len(chain_paths)}")
    if not SEALED_GATE.is_file():
        raise SystemExit(f"missing {SEALED_GATE}")
    if not SUMMARY_ORIG.is_file():
        raise SystemExit(f"missing original {SUMMARY_ORIG} (must remain untouched)")

    sealed_gate = json.loads(SEALED_GATE.read_text(encoding="utf-8"))
    expansions = []
    for path in chain_paths:
        rec = json.loads(path.read_text(encoding="utf-8"))
        for exp in rec.get("expansions") or []:
            expansions.append({"chain_id": rec["chain_id"], "role": rec.get("role"), "path": str(path), **exp})

    if len(expansions) != 12:
        raise SystemExit(f"expected 12 candidate expansions, found {len(expansions)}")

    # --- hard: each candidate has 7 primary + peek_and_stay ---
    peek_and_stay_n = 0
    for exp in expansions:
        arms = exp.get("arms") or {}
        missing = [a for a in SEVEN if a not in arms]
        if missing:
            raise SystemExit(f"missing primary arms {missing} on {exp['chain_id'][:8]} t={exp['candidate'].get('t_phys')}")
        if DIAG not in arms:
            raise SystemExit(f"missing peek_and_stay on {exp['chain_id'][:8]}")
        peek_and_stay_n += 1
    if peek_and_stay_n != 12:
        raise SystemExit(f"peek_and_stay_n={peek_and_stay_n} != 12")

    # --- blind audits: 12/12 ---
    blind_audits = []
    for exp in expansions:
        blind = exp.get("blind_audit")
        if not isinstance(blind, dict):
            raise SystemExit(f"missing blind_audit on {exp['chain_id'][:8]}")
        if float(blind.get("max_abs_diff", 1)) != 0.0:
            raise SystemExit(f"blind max_abs_diff != 0 on {exp['chain_id'][:8]}")
        if blind.get("decision_used_oracle") is not False:
            raise SystemExit(f"decision_used_oracle not False on {exp['chain_id'][:8]}")
        if blind.get("nested_peek") is not False:
            raise SystemExit(f"nested_peek not False on {exp['chain_id'][:8]}")
        blind_audits.append({
            "chain_id": exp["chain_id"],
            "subtask_index": exp["candidate"]["subtask_index"],
            "t_cand": exp["candidate"]["t_phys"],
            **blind,
        })
    if len(blind_audits) != 12:
        raise SystemExit(f"blind_audits={len(blind_audits)} != 12")

    # --- Peek physical perturbation: dedupe by candidate snapshot (not per-arm) ---
    peek_by_cand: dict[tuple, dict] = {}
    for exp in expansions:
        key = peek_snapshot_key(exp["chain_id"], exp["candidate"])
        if key in peek_by_cand:
            continue
        arms = exp["arms"]
        # Prefer shared_peek_prefix / peek_continue return metrics for the snapshot.
        source = None
        for arm in ("shared_peek_prefix", "peek_continue", "peek_handoff", "peek_repair"):
            rec = arms.get(arm) or {}
            peek = rec.get("peek") if isinstance(rec.get("peek"), dict) else rec
            if isinstance(peek, dict) and peek.get("tcp_return_error_mm") is not None:
                source = (arm, peek)
                break
        if source is None:
            raise SystemExit(f"no peek return metrics for candidate {key}")
        arm, peek = source
        before = bool(peek.get("oracle_before_peek"))
        apex = bool(peek.get("oracle_at_apex")) if peek.get("oracle_at_apex") is not None else before
        after = bool(peek.get("oracle_after_return")) if peek.get("oracle_after_return") is not None else before
        flip = (before != apex) or (before != after)
        peek_by_cand[key] = {
            "chain_id": exp["chain_id"],
            "subtask_index": int(exp["candidate"]["subtask_index"]),
            "t_cand": int(exp["candidate"]["t_phys"]),
            "source_arm": arm,
            "tcp_return_error_mm": float(peek["tcp_return_error_mm"]),
            "max_block_drift_mm": None if peek.get("max_block_drift_mm") is None else float(peek["max_block_drift_mm"]),
            "grasp_retained": bool(peek.get("grasp_retained")),
            "contact_changed": bool(peek.get("contact_changed")),
            "oracle_before_peek": before,
            "oracle_at_apex": apex,
            "oracle_after_return": after,
            "oracle_flip_during_peek": bool(flip),
        }
    if len(peek_by_cand) != 12:
        raise SystemExit(f"deduped peek snapshots={len(peek_by_cand)} != 12")

    peeks = list(peek_by_cand.values())
    tcp_vals = [p["tcp_return_error_mm"] for p in peeks]
    drift_vals = [p["max_block_drift_mm"] for p in peeks if p["max_block_drift_mm"] is not None]
    grasp_ok = sum(1 for p in peeks if p["grasp_retained"])
    contact_n = sum(1 for p in peeks if p["contact_changed"])
    flip_rows = [p for p in peeks if p["oracle_flip_during_peek"]]
    if grasp_ok != 12:
        raise SystemExit(f"grasp_retained={grasp_ok}/12")

    # --- forced_handoff triggered-latch baseline (pre-fix historical) ---
    forced_baseline = []
    for exp in expansions:
        cand = exp["candidate"]
        if not cand.get("forced_handoff"):
            continue
        arm_outcomes = {}
        locked_to_360 = []
        for arm in CONTINUE_ARMS:
            rec = exp["arms"][arm]
            t_phys = rec.get("t_phys")
            term = (rec.get("termination") or {}).get("termination_reason")
            cont = rec.get("continuation") or rec.get("repair_recovery") or rec.get("repair_continuation") or {}
            handoff = cont.get("handoff") if isinstance(cont, dict) else None
            if arm == DIAG:
                cont = rec.get("continuation") or {}
                handoff = cont.get("handoff")
            timed_out = int(t_phys or 0) >= 360 or term in {"truncated_at_360", "current_subtask_finished"} and handoff is None
            arm_outcomes[arm] = {
                "t_phys": t_phys,
                "termination_reason": term,
                "handoff": handoff,
                "timed_out_without_handoff": bool(timed_out and handoff is None),
            }
            if arm_outcomes[arm]["timed_out_without_handoff"]:
                locked_to_360.append(arm)
        forced_baseline.append({
            "chain_id": exp["chain_id"],
            "subtask_index": cand["subtask_index"],
            "t_cand": cand["t_phys"],
            "reason": cand.get("reason"),
            "forced_handoff": True,
            "historical_bug": (
                "detector.triggered=True was cloned into continue/repair/stay branches at t_cand, "
                "so fire=score>=tau and not triggered stayed False even for scores ~0.99; "
                "branches ran to t=360 without handoff."
            ),
            "arms_timed_out_without_handoff": locked_to_360,
            "arm_outcomes": arm_outcomes,
        })

    audited = {
        "protocol": "gate1b-4chain-gpu-pilot-summary-audited-v1",
        "gate1_started": False,
        "gate1a_started": False,
        "gate1b_started": False,
        "four_chain_pilot_only": True,
        "git_revision": git_revision(),
        "original_summary_preserved": str(SUMMARY_ORIG),
        "original_summary_sha256": sha256_file(SUMMARY_ORIG),
        "provenance": {
            "audit_script": str(Path(__file__).resolve()),
            "audit_script_sha256": sha256_file(Path(__file__).resolve()),
            "sealed_match_gate_sha256": sha256_file(SEALED_GATE),
            "chain_files_sha256": {p.name: sha256_file(p) for p in chain_paths},
        },
        "sealed_match_gate": {
            "passed": sealed_gate.get("passed"),
            "candidate_count": sealed_gate.get("candidate_count"),
            "expand_calls_during_gate": sealed_gate.get("expand_calls_during_gate"),
        },
        "counts": {
            "independent_candidates": 12,
            "peek_and_stay_n": peek_and_stay_n,
            "blind_audits_n": len(blind_audits),
            "peek_snapshots_deduped_n": len(peeks),
            "forced_handoff_candidates_n": len(forced_baseline),
            "note_on_prior_summary_bugs": (
                "Original summary.json pilot_metrics incorrectly reported peek_and_stay_n=0 "
                "(filtered on tcp_return_error_mm which is null for stay), blind_audits=[], "
                "and counted peek rows 48 times (12 candidates x 4 peek arms) instead of 12 snapshots."
            ),
        },
        "blind_audits": blind_audits,
        "peek_perturbation_deduped": {
            "n": 12,
            "tcp_return_error_mm": {
                "mean": float(statistics.mean(tcp_vals)),
                "median": float(statistics.median(tcp_vals)),
                "min": float(min(tcp_vals)),
                "max": float(max(tcp_vals)),
            },
            "max_block_drift_mm": {
                "mean": float(statistics.mean(drift_vals)) if drift_vals else None,
                "median": float(statistics.median(drift_vals)) if drift_vals else None,
                "min": float(min(drift_vals)) if drift_vals else None,
                "max": float(max(drift_vals)) if drift_vals else None,
            },
            "grasp_retained": f"{grasp_ok}/12",
            "contact_changed": f"{contact_n}/12",
            "oracle_flip_during_peek": {
                "count": f"{len(flip_rows)}/12",
                "rows": flip_rows,
                "note": (
                    "Active peek incurs real physical disturbance (TCP return residual and optional "
                    "contact/oracle flips). Peek-and-Return is NOT lossless physical restore."
                ),
            },
            "rows": peeks,
        },
        "forced_handoff_triggered_latch_baseline": {
            "count": f"{len(forced_baseline)}/12",
            "rows": forced_baseline,
            "fix_required": (
                "Continue/Repair/Peek-and-Stay must keep detector.rows prefix but rearm "
                "triggered=False after overriding a baseline handoff at t_cand."
            ),
        },
        "stop_point": "four_chain_summary_audited_only",
    }
    write_json(SUMMARY_AUDITED, audited)
    print(json.dumps({
        "passed": True,
        "path": str(SUMMARY_AUDITED),
        "peek_and_stay_n": peek_and_stay_n,
        "blind_audits_n": len(blind_audits),
        "peek_deduped_n": len(peeks),
        "forced_handoff_n": len(forced_baseline),
        "contact_changed": f"{contact_n}/12",
        "oracle_flip": f"{len(flip_rows)}/12",
        "original_summary_untouched": SUMMARY_ORIG.is_file(),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
