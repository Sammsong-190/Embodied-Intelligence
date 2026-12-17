#!/usr/bin/env python3
"""Offline Gate 1A analysis and Gate 1B candidate-rule calibration (CPU only).

Reads sealed ``outputs/gate1a_287/chains/*.json``. Recomputes failure modes from
subtask fields. Candidate triggers use detector scores and public TCP/visual
deltas only; Oracle fields are post-hoc scoring labels.

Does not start Gate 1B, does not open the simulator, and does not touch GPUs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "gate1a_287"
CHAINS = OUT / "chains"
MANIFEST = OUT / "chain_sha256_manifest.json"
SUMMARY = OUT / "summary.json"
REPORT_V1 = OUT / "gate1b_candidate_calibration.json"
REPORT_V2 = OUT / "gate1b_candidate_calibration_v2.json"
REPORT_V3 = OUT / "gate1b_candidate_calibration_v3.json"
PROTOCOL_DOC = ROOT / "docs" / "gate1_4_protocol_v1.md"

MODES = (
    "completed_all_5",
    "missed_completion_timeout",
    "execution_failure_timeout",
    "false_switch_never_succeeded",
    "late_switch_reversion",
)
TARGET_MODES = (
    "missed_completion_timeout",
    "execution_failure_timeout",
    "false_switch_never_succeeded",
    "late_switch_reversion",
)
FOLD_SEED = "gate1b-candidate-folds-v2"
MIN_T_STALL = 30
N_ARMS = 7
MAX_PEEK_BUDGET = 1
MAX_REPAIR_BUDGET = 1
WORKERS = 4

# Protocol v1: three direct follow-ups, one shared peek prefix, three peek follow-ups.
# Block lengths and stop rules are NOT frozen in the protocol document.
PROTOCOL_SEVEN_ARMS = (
    "direct_followup_0",
    "direct_followup_1",
    "direct_followup_2",
    "shared_peek_prefix",
    "peek_followup_0",
    "peek_followup_1",
    "peek_followup_2",
)
# Illustrative planning placeholders only. Never report these as measured Gate 1B costs.
ARM_BLOCKS_PLACEHOLDER_LOCAL = {name: None for name in PROTOCOL_SEVEN_ARMS}
ARM_BLOCKS_PLACEHOLDER_FULL = {name: None for name in PROTOCOL_SEVEN_ARMS}
PLACEHOLDER_MEAN_BLOCKS_LOCAL = 4.5
PLACEHOLDER_MEAN_BLOCKS_FULL = 14.0

CAP_POLICIES = (
    "hard_cap_2_causal",
    "reserve_handoff_slot_causal",
    "ordinary_2_plus_handoff_extra",
    "v2_posthoc_reserve_handoff",
    "first_candidate_only",
)

SUGGESTED_A = {
    "name": "A",
    "tau_low": 0.35,
    "tau_high": 0.98,
    "W": 2,
    "eps_tcp_m": 0.020,
    "eps_vis_l1_sum": 0.040,
    "min_t_stall": MIN_T_STALL,
    "cooldown_boundaries": 6,
    "max_candidates_per_subtask": 2,
}
SUGGESTED_B = {
    "name": "B",
    "tau_low": 0.50,
    "tau_high": 0.97,
    "W": 2,
    "eps_tcp_m": 0.015,
    "eps_vis_l1_sum": 0.030,
    "min_t_stall": MIN_T_STALL,
    "cooldown_boundaries": 6,
    "max_candidates_per_subtask": 2,
}


def atomic_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def classify(subtasks):
    """Recompute failure mode. Do not trust raw chain JSON ``failure_mode``."""
    if (
        len(subtasks) == 5
        and all(st["oracle_any"] and st["handoff"] is not None and st["oracle_at_handoff"] for st in subtasks)
    ):
        return None, "completed_all_5"
    for st in subtasks:
        if st["handoff"] is not None:
            if not st["oracle_any"]:
                return st["index"], "false_switch_never_succeeded"
            if not st["oracle_at_handoff"]:
                return st["index"], "late_switch_reversion"
        elif st["oracle_any"]:
            return st["index"], "missed_completion_timeout"
        else:
            return st["index"], "execution_failure_timeout"
    return len(subtasks), "execution_failure_timeout"


def verify_manifest(manifest_path: Path = MANIFEST, chains_dir: Path = CHAINS) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["chains"]
    if int(manifest.get("chain_count", -1)) != 287 or len(rows) != 287:
        raise RuntimeError(f"manifest chain_count is {manifest.get('chain_count')}/{len(rows)}")
    verified = []
    for row in rows:
        path = chains_dir / f"{row['chain_id']}.json"
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        size = path.stat().st_size
        if digest != row["sha256"] or size != int(row["bytes"]):
            raise RuntimeError(f"hash/size mismatch for {row['chain_id']}")
        verified.append(row["chain_id"])
    if len(set(verified)) != 287:
        raise RuntimeError("manifest does not list 287 unique chain ids")
    return {
        "protocol": manifest.get("protocol"),
        "chain_count": 287,
        "manifest_sha256": sha256_bytes(manifest_path.read_bytes()),
        "verified": True,
        "chain_ids_sha256": sha256_text("\n".join(sorted(verified))),
    }


def load_records(chains_dir: Path = CHAINS, verify: bool = True) -> list:
    if verify:
        verify_manifest(MANIFEST, chains_dir)
    records = []
    for path in sorted(chains_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record.get("sealed") or int(record.get("worker_exit", -1)) != 0:
            raise RuntimeError(f"unsealed/failed chain {path}")
        if record["chain_id"] != path.stem:
            raise RuntimeError(f"id mismatch {path}")
        # Always recompute. Raw JSON failure_mode may be the pre-fix value.
        first_failure, failure_mode = classify(record["subtasks"])
        record["first_failure_subtask"] = first_failure
        record["failure_mode"] = failure_mode
        hand = 0
        for index, subtask in enumerate(record["subtasks"]):
            if index == hand and subtask["handoff"] is not None and subtask["oracle_at_handoff"]:
                hand += 1
            else:
                break
        ever = 0
        for index, subtask in enumerate(record["subtasks"]):
            if index == ever and subtask["oracle_any"]:
                ever += 1
            else:
                break
        record["true_completed_prefix_at_handoff"] = hand
        record["true_completed_prefix_ever_oracle"] = ever
        records.append(record)
    if len(records) != 287 or len({item["chain_id"] for item in records}) != 287:
        raise RuntimeError(f"expected 287 unique records, got {len(records)}")
    return records


def compact(records, name: str) -> dict:
    counts = Counter(item["failure_mode"] for item in records)
    return {
        "name": name,
        "chain_count": len(records),
        "failure_modes": {mode: counts.get(mode, 0) for mode in MODES},
        "mean_true_completed_prefix_at_handoff": statistics.mean(
            item["true_completed_prefix_at_handoff"] for item in records
        )
        if records
        else None,
        "mean_true_completed_prefix_ever_oracle": statistics.mean(
            item["true_completed_prefix_ever_oracle"] for item in records
        )
        if records
        else None,
        "completed_all_5_count": sum(item["failure_mode"] == "completed_all_5" for item in records),
        "completed_all_5_rate": (sum(item["failure_mode"] == "completed_all_5" for item in records) / len(records))
        if records
        else None,
        "detector_handoff_count": sum(item["detector_handoff_count"] for item in records),
    }


def build_summary(records, old: dict) -> dict:
    groups = []
    categories = [
        ("union_287", lambda item: True),
        ("natural_100", lambda item: item["category"]["natural"]),
        ("directed_213", lambda item: item["category"]["directed"]),
        ("overlap_26", lambda item: item["category"]["overlap"]),
    ]
    for slot in ("A", "B1", "B2"):
        categories.append((f"directed_{slot}", lambda item, slot=slot: item["category"]["directed_slot"] == slot))
    for name, predicate in categories:
        groups.append(compact([item for item in records if predicate(item)], name))
    task = defaultdict(list)
    for item in records:
        for subtask in item["subtasks"]:
            task[subtask["name"]].append((item, subtask))
    family_names = (
        "move_slider",
        "push_into",
        "unstack",
        "stack",
        "push",
        "lift",
        "place",
        "rotate",
        "open_drawer",
        "close_drawer",
        "open",
        "close",
        "turn_on",
        "turn_off",
        "turn",
    )
    task_stats = {}
    family_rows = defaultdict(list)
    for name, rows in sorted(task.items()):
        family = next((prefix for prefix in family_names if name.startswith(prefix + "_")), name.split("_")[0])
        family_rows[family].extend(rows)
        task_stats[name] = {
            "subtask_instances": len(rows),
            "chains": len({item["chain_id"] for item, _ in rows}),
            "oracle_any": sum(subtask["oracle_any"] for _, subtask in rows),
            "handoff_count": sum(subtask["handoff"] is not None for _, subtask in rows),
            "oracle_true_at_handoff": sum(
                subtask["handoff"] is not None and subtask["oracle_at_handoff"] for _, subtask in rows
            ),
            "first_failure_mode_counts": dict(
                Counter(
                    item["failure_mode"]
                    for item, subtask in rows
                    if item["first_failure_subtask"] == subtask["index"]
                )
            ),
        }
    family_stats = {
        family: {
            "subtask_instances": len(rows),
            "chains": len({item["chain_id"] for item, _ in rows}),
            "oracle_any": sum(subtask["oracle_any"] for _, subtask in rows),
            "handoff_count": sum(subtask["handoff"] is not None for _, subtask in rows),
            "oracle_true_at_handoff": sum(
                subtask["handoff"] is not None and subtask["oracle_at_handoff"] for _, subtask in rows
            ),
            "first_failure_mode_counts": dict(
                Counter(
                    item["failure_mode"]
                    for item, subtask in rows
                    if item["first_failure_subtask"] == subtask["index"]
                )
            ),
        }
        for family, rows in sorted(family_rows.items())
    }
    missed_detail = Counter()
    for item in records:
        if item["failure_mode"] != "missed_completion_timeout":
            continue
        subtask = next(row for row in item["subtasks"] if row["index"] == item["first_failure_subtask"])
        key = "boundary_oracle_last_true" if any(block["oracle_last"] for block in subtask["blocks"]) else "intra_chunk_only"
        missed_detail[key] += 1
    chain_rows = []
    for item in records:
        chain_rows.append(
            {
                "chain_id": item["chain_id"],
                "chain_index": item["chain_index"],
                "category": item["category"],
                "sequence": item["sequence"],
                "detector_handoff_count": item["detector_handoff_count"],
                "true_completed_prefix_at_handoff": item["true_completed_prefix_at_handoff"],
                "true_completed_prefix_ever_oracle": item["true_completed_prefix_ever_oracle"],
                "first_failure_subtask": item["first_failure_subtask"],
                "failure_mode": item["failure_mode"],
                "worker_exit": item["worker_exit"],
                "rollout_seconds": item["rollout_seconds"],
                "env_steps": item["env_steps"],
                "step_rate": item["step_rate"],
                "subtasks": [
                    {
                        "index": subtask["index"],
                        "name": subtask["name"],
                        "handoff": subtask["handoff"],
                        "oracle_any": subtask["oracle_any"],
                        "oracle_at_handoff": subtask["oracle_at_handoff"],
                        "t_phys": subtask["t_phys"],
                        "t_det": subtask["t_det"],
                        "detector_rows": subtask["detector_rows"],
                    }
                    for subtask in item["subtasks"]
                ],
            }
        )
    old = dict(old)
    old.update(
        {
            "population_summaries": groups,
            "task_summaries": task_stats,
            "task_family_summaries": family_stats,
            "missed_completion_detail": dict(missed_detail),
            "chains": chain_rows,
            "failure_classification_source": "recomputed_from_sealed_chain_json_v1",
            "failure_classification_counts": groups[0]["failure_modes"],
        }
    )
    return old


def norm(values):
    if values is None:
        return None
    return math.sqrt(sum(float(item) ** 2 for item in values))


def boundary_features(subtask) -> list:
    """Public trigger features plus offline-only Oracle labels."""
    rows = []
    for block in subtask["blocks"]:
        tcp = norm(block.get("delta_tcp_pos_prev_m"))
        static = block.get("static_grid_l1_prev")
        gripper = block.get("gripper_grid_l1_prev")
        vis = None
        if static is not None and gripper is not None:
            vis = float(static) + float(gripper)
        rows.append(
            {
                "t": int(block["t_phys"]),
                "score": float(block["detector_score"]),
                "tcp": tcp,
                "vis": vis,
                "oracle_last": bool(block["oracle_last"]),
                "oracle_any_block": any(block["oracle_steps"]),
                "block_wall_seconds": float(block["block_wall_seconds"]),
            }
        )
    return rows


def uncertain(score: float, tau_low: float, tau_high: float) -> bool:
    return float(tau_low) <= float(score) < float(tau_high)


def stall_at(features: list, index: int, W: int, eps_tcp: float, eps_vis: float, min_t_stall: int) -> bool:
    if features[index]["t"] < int(min_t_stall):
        return False
    if index + 1 < int(W):
        return False
    window = features[index - int(W) + 1 : index + 1]
    return all(
        row["tcp"] is not None
        and row["vis"] is not None
        and float(row["tcp"]) <= float(eps_tcp)
        and float(row["vis"]) <= float(eps_vis)
        for row in window
    )


def emit_raw_candidates(subtask, params: dict) -> list:
    """Trigger + cooldown only. Oracle never participates. No candidate cap yet.

    Forced baseline-handoff emissions ignore an active cooldown and reset it.
    """
    features = boundary_features(subtask)
    handoff = subtask.get("handoff")
    handoff_t = None if handoff is None else int(handoff["t"])
    tau_low = float(params["tau_low"])
    tau_high = float(params["tau_high"])
    W = int(params["W"])
    eps_tcp = float(params["eps_tcp_m"])
    eps_vis = float(params["eps_vis_l1_sum"])
    min_t_stall = int(params.get("min_t_stall", MIN_T_STALL))
    cool = int(params["cooldown_boundaries"])
    emitted = []
    cooldown = 0
    for index, row in enumerate(features):
        is_handoff = handoff_t is not None and int(row["t"]) == handoff_t
        score_hit = uncertain(row["score"], tau_low, tau_high)
        stall_hit = stall_at(features, index, W, eps_tcp, eps_vis, min_t_stall)
        force_handoff = bool(is_handoff and score_hit)
        hit = bool(score_hit or stall_hit)
        if force_handoff:
            emitted.append(
                {
                    **row,
                    "reason": "uncertain_baseline_handoff",
                    "forced_handoff": True,
                    "uncertain": True,
                    "stall": stall_hit,
                    "boundary_index": index,
                }
            )
            cooldown = cool
            continue
        if cooldown > 0:
            cooldown -= 1
            continue
        if not hit:
            continue
        reason = "uncertain" if score_hit else "stall"
        if score_hit and stall_hit:
            reason = "uncertain_and_stall"
        emitted.append(
            {
                **row,
                "reason": reason,
                "forced_handoff": False,
                "uncertain": score_hit,
                "stall": stall_hit,
                "boundary_index": index,
            }
        )
        cooldown = cool
    return emitted


def apply_cap_policy(emitted: list, policy: str) -> tuple:
    """Apply a deterministic cap. Returns (kept, dropped_count, notes)."""
    events = [dict(event) for event in emitted]
    if policy == "hard_cap_2_causal":
        kept = []
        for event in events:
            if len(kept) >= 2:
                break
            kept.append(event)
        return kept, len(events) - len(kept), "keep the first two emissions in online time order"
    if policy == "reserve_handoff_slot_causal":
        # At most one ordinary and at most one forced handoff; total <= 2. Causal online order.
        kept = []
        ordinary = 0
        forced = 0
        for event in events:
            if event["forced_handoff"]:
                if forced == 0 and len(kept) < 2:
                    kept.append(event)
                    forced = 1
                continue
            if ordinary < 1 and len(kept) < 2:
                kept.append(event)
                ordinary = 1
        return kept, len(events) - len(kept), "at most one ordinary plus one reserved forced handoff; total <= 2"
    if policy == "ordinary_2_plus_handoff_extra":
        kept = []
        ordinary = 0
        forced = 0
        for event in events:
            if event["forced_handoff"]:
                if forced == 0:
                    kept.append(event)
                    forced = 1
                continue
            if ordinary < 2:
                kept.append(event)
                ordinary += 1
        kept.sort(key=lambda event: (int(event["t"]), int(event["boundary_index"])))
        return (
            kept,
            len(events) - len(kept),
            "up to two ordinary events plus one extra forced handoff; total may be 3",
        )
    if policy == "v2_posthoc_reserve_handoff":
        # Offline-only: after scanning the whole subtask, prefer forced handoffs then fill.
        forced = [event for event in events if event["forced_handoff"]]
        ordinary = [event for event in events if not event["forced_handoff"]]
        kept = list(forced[:1])  # at most one forced in practice
        for event in ordinary:
            if len(kept) >= 2:
                break
            kept.append(event)
        kept.sort(key=lambda event: (int(event["t"]), int(event["boundary_index"])))
        return kept, len(events) - len(kept), "v2 post-hoc: reserve forced handoff after full scan (not causal online)"
    if policy == "first_candidate_only":
        kept = events[:1]
        return kept, len(events) - len(kept), "predeclared single-candidate rule: first emission only"
    raise RuntimeError(f"unknown cap policy {policy}")


def select_candidates_for_subtask(subtask, params: dict, policy: str = "v2_posthoc_reserve_handoff") -> list:
    emitted = emit_raw_candidates(subtask, params)
    kept, dropped, _note = apply_cap_policy(emitted, policy)
    for rank, event in enumerate(kept):
        event["rank"] = rank
        event["kept"] = True
        event["cap_policy"] = policy
        event["cap_dropped_count"] = dropped
        event["dropped_by_cap"] = False
    return kept


def population_predicate(name: str):
    if name == "union":
        return lambda item: True
    if name == "natural":
        return lambda item: bool(item["category"]["natural"])
    if name == "directed":
        return lambda item: bool(item["category"]["directed"])
    if name == "overlap":
        return lambda item: bool(item["category"]["overlap"])
    if name == "directed_A":
        return lambda item: item["category"].get("directed_slot") == "A"
    if name == "directed_B1":
        return lambda item: item["category"].get("directed_slot") == "B1"
    if name == "directed_B2":
        return lambda item: item["category"].get("directed_slot") == "B2"
    raise RuntimeError(name)


POPULATIONS = ("union", "natural", "directed", "overlap", "directed_A", "directed_B1", "directed_B2")


def actionable_hit(mode: str, subtask, event) -> bool:
    """Post-hoc opportunity labels. Never used as a trigger."""
    if mode == "missed_completion_timeout":
        return bool(event["oracle_last"])
    if mode == "false_switch_never_succeeded":
        handoff = subtask.get("handoff")
        return handoff is not None and int(event["t"]) == int(handoff["t"])
    if mode == "late_switch_reversion":
        handoff = subtask.get("handoff")
        return (
            handoff is not None
            and bool(event["oracle_last"])
            and int(event["t"]) < int(handoff["t"])
        )
    if mode == "execution_failure_timeout":
        # Loose time-budget opportunity only; not evidence of a recoverable stall.
        return int(event["t"]) <= 300
    raise RuntimeError(mode)


def failure_base(records) -> dict:
    return {mode: [item for item in records if item["failure_mode"] == mode] for mode in TARGET_MODES}


def score_params(
    records,
    params: dict,
    policy: str = "v2_posthoc_reserve_handoff",
    include_after_first_failure: bool = True,
) -> dict:
    events_by_subtask = {}
    all_events = []
    raw_emitted = 0
    dropped_total = 0
    posthoc_conflict_subtasks = 0
    for item in records:
        first_fail = item.get("first_failure_subtask")
        for subtask in item["subtasks"]:
            if (
                not include_after_first_failure
                and first_fail is not None
                and int(subtask["index"]) > int(first_fail)
            ):
                continue
            raw = emit_raw_candidates(subtask, params)
            raw_emitted += len(raw)
            # Diagnose v2 non-causal pattern: >=2 ordinary then a later forced handoff.
            ordinary_seen = 0
            conflict = False
            for event in raw:
                if not event["forced_handoff"]:
                    ordinary_seen += 1
                elif ordinary_seen >= 2:
                    conflict = True
                    break
            if conflict:
                posthoc_conflict_subtasks += 1
            kept_events, dropped, _note = apply_cap_policy(raw, policy)
            dropped_total += dropped
            annotated = []
            for rank, event in enumerate(kept_events):
                event = dict(event)
                event["rank"] = rank
                event["cap_policy"] = policy
                annotated.append(event)
                all_events.append((item, subtask, event))
            events_by_subtask[(item["chain_id"], int(subtask["index"]))] = annotated

    failures = failure_base(records)
    coverage = {}
    actionable = {}
    actionable_execution_loose = {}
    for pop_name in POPULATIONS:
        predicate = population_predicate(pop_name)
        coverage[pop_name] = {}
        actionable[pop_name] = {}
        actionable_execution_loose[pop_name] = {}
        for mode in TARGET_MODES:
            chains = [item for item in failures[mode] if predicate(item)]
            ordinary_covered = 0
            actionable_covered = 0
            for item in chains:
                subtask = next(row for row in item["subtasks"] if row["index"] == item["first_failure_subtask"])
                events = events_by_subtask.get((item["chain_id"], int(subtask["index"])), [])
                if events:
                    ordinary_covered += 1
                if any(actionable_hit(mode, subtask, event) for event in events):
                    actionable_covered += 1
            coverage[pop_name][mode] = {
                "numer": ordinary_covered,
                "denom": len(chains),
                "rate": (ordinary_covered / len(chains)) if chains else None,
            }
            actionable[pop_name][mode] = {
                "numer": actionable_covered,
                "denom": len(chains),
                "rate": (actionable_covered / len(chains)) if chains else None,
            }
            if mode == "execution_failure_timeout":
                actionable_execution_loose[pop_name] = {
                    **actionable[pop_name][mode],
                    "definition": "t_phys <= 300 on a kept candidate; loose time-budget upper bound only",
                    "not_a_recoverability_proof": True,
                }

    pop_events = {}
    for pop_name in POPULATIONS:
        predicate = population_predicate(pop_name)
        selected = [(item, subtask, event) for item, subtask, event in all_events if predicate(item)]
        pop_events[pop_name] = {
            "candidate_events": len(selected),
            "chains_with_candidate_event": len({item["chain_id"] for item, _, _ in selected}),
            "forced_handoff_events": sum(1 for _, _, event in selected if event["forced_handoff"]),
            "chain_count": sum(1 for item in records if predicate(item)),
        }

    # Inclusion-exclusion on chain counts.
    n_natural = pop_events["natural"]["chain_count"]
    n_directed = pop_events["directed"]["chain_count"]
    n_overlap = pop_events["overlap"]["chain_count"]
    n_union = pop_events["union"]["chain_count"]
    inclusion = {
        "natural_plus_directed_minus_overlap": n_natural + n_directed - n_overlap,
        "union": n_union,
        "equal": (n_natural + n_directed - n_overlap) == n_union,
    }

    walls = [
        float(block["block_wall_seconds"])
        for item in records
        for subtask in item["subtasks"]
        for block in subtask["blocks"]
    ]
    wall_stats = {
        "n": len(walls),
        "mean": float(statistics.mean(walls)) if walls else None,
        "median": float(statistics.median(walls)) if walls else None,
        "p90": float(sorted(walls)[max(0, math.ceil(0.9 * len(walls)) - 1)]) if walls else None,
        "source": "Gate 1A sealed block_wall_seconds on the fixed baseline trajectory",
    }
    return {
        "params": dict(params),
        "cap_policy": policy,
        "include_after_first_failure": bool(include_after_first_failure),
        "candidate_events": len(all_events),
        "raw_emitted_before_cap": raw_emitted,
        "dropped_by_cap": dropped_total,
        "chains_with_candidate_event": len({item["chain_id"] for item, _, _ in all_events}),
        "forced_handoff_events": sum(1 for _, _, event in all_events if event["forced_handoff"]),
        "posthoc_conflict_subtasks_raw": posthoc_conflict_subtasks,
        "population_events": pop_events,
        "inclusion_exclusion_chain_counts": inclusion,
        "ordinary_coverage": coverage,
        "actionable_coverage": actionable,
        "actionable_execution_timeout_loose": actionable_execution_loose,
        "actionable_disclaimer": (
            "Actionable coverage is a post-hoc opportunity metric on the fixed Gate 1A baseline "
            "trajectory. It is not Peek/Repair recovery. execution_failure_timeout uses only the "
            "loose t<=300 time-budget marker unless a stricter public-feature diagnostic is added."
        ),
        "block_wall_seconds": wall_stats,
        "max_peek_per_subtask_budget": MAX_PEEK_BUDGET,
        "max_repair_per_subtask_budget": MAX_REPAIR_BUDGET,
        "candidate_vs_budget_note": (
            "Offline candidate caps are not equal to peek/repair execution budgets. "
            "Protocol peek/repair budgets remain at most one each per subtask, with no nested Peek."
        ),
        "_events_by_subtask": events_by_subtask,
        "_all_events": all_events,
    }


def assign_folds(chain_ids, n_folds: int = 5, seed: str = FOLD_SEED) -> dict:
    folds = {index: [] for index in range(n_folds)}
    for chain_id in sorted(chain_ids):
        digest = sha256_text(f"{seed}|{chain_id}")
        fold = int(digest[:8], 16) % n_folds
        folds[fold].append(chain_id)
    return folds


def fold_stability(records, params: dict, n_folds: int = 5) -> dict:
    """Fixed-rule per-chain stability check. Parameters are not re-selected inside folds."""
    folds = assign_folds([item["chain_id"] for item in records], n_folds=n_folds)
    by_id = {item["chain_id"]: item for item in records}
    fold_rows = []
    for fold, chain_ids in sorted(folds.items()):
        subset = [by_id[chain_id] for chain_id in chain_ids]
        scored = score_params(subset, params)
        scored.pop("_events_by_subtask", None)
        scored.pop("_all_events", None)
        fold_rows.append(
            {
                "fold": fold,
                "chain_count": len(chain_ids),
                "chain_ids_sha256": sha256_text("\n".join(chain_ids)),
                "result": scored,
            }
        )
    # Confirm no chain appears in two folds.
    seen = []
    for chain_ids in folds.values():
        seen.extend(chain_ids)
    if len(seen) != len(set(seen)) or len(seen) != len(records):
        raise RuntimeError("fold assignment leaked or dropped chains")
    return {
        "seed_material": FOLD_SEED,
        "n_folds": n_folds,
        "assignment": {str(fold): chain_ids for fold, chain_ids in folds.items()},
        "folds": fold_rows,
        "disclaimer": (
            "Fixed-rule per-chain stability check. Parameters A/B are held fixed; "
            "folds are not used to choose tau/W/eps/cooldown/cap. This is not an "
            "unbiased generalization estimate or nested parameter cross-validation."
        ),
    }


def estimate_runtime(scored: dict, records) -> dict:
    """Parameterized cost ledger. Does not claim measured Gate 1B wall-clock hours."""
    mean_block = scored["block_wall_seconds"]["mean"]
    protocol_arms = {
        "direct_followup_0": "first direct follow-up trajectory from the candidate snapshot",
        "direct_followup_1": "second direct follow-up trajectory",
        "direct_followup_2": "third direct follow-up trajectory",
        "shared_peek_prefix": "shared peek prefix (steps, contact, drift, reset error, new view)",
        "peek_followup_0": "first post-peek follow-up under {Continue, Handoff, Repair}",
        "peek_followup_1": "second post-peek follow-up",
        "peek_followup_2": "third post-peek follow-up",
    }
    assert list(protocol_arms) == list(PROTOCOL_SEVEN_ARMS)

    def scale(n_events: int, mean_blocks_per_arm: float):
        # Placeholder interval only: mean_blocks is an unfrozen planning knob.
        blocks = mean_blocks_per_arm * N_ARMS
        seconds = None if mean_block is None else n_events * blocks * mean_block / WORKERS
        return {
            "candidate_events": n_events,
            "mean_blocks_per_arm_placeholder": mean_blocks_per_arm,
            "blocks_per_candidate_placeholder": blocks,
            "workers": WORKERS,
            "gate1a_mean_block_wall_seconds": mean_block,
            "placeholder_gpu3_wall_hours": None if seconds is None else seconds / 3600.0,
            "status": "parameterized_placeholder_not_measured_gate1b",
        }

    populations = {}
    for name in ("union", "natural", "directed"):
        n_events = scored["population_events"][name]["candidate_events"]
        populations[name] = {
            "every_candidate_expands_seven_arms": {
                "local_placeholder": scale(n_events, PLACEHOLDER_MEAN_BLOCKS_LOCAL),
                "full_placeholder": scale(n_events, PLACEHOLDER_MEAN_BLOCKS_FULL),
            }
        }
    return {
        "protocol_seven_arms": protocol_arms,
        "protocol_source": "docs/gate1_4_protocol_v1.md: three direct follow-ups, one shared peek prefix, three peek follow-ups",
        "arm_block_lengths": "undefined_in_protocol",
        "arm_stop_conditions": "undefined_in_protocol",
        "measured": {"gate1a_block_wall_seconds": scored["block_wall_seconds"]},
        "unmeasured_required_before_precision": [
            "per-arm termination conditions and actual block counts",
            "cold Mesa/OS subprocess boot",
            "non-render prefix replay to the candidate",
            "shared peek-prefix reuse savings",
            "perturbation / reset restore",
            "retries",
        ],
        "populations": populations,
        "note": (
            "Placeholder hours multiply Gate 1A mean block time by unfrozen mean blocks/arm. "
            "They are not Gate 1B measurements and must not be quoted as such."
        ),
    }


RULE_DEFINITIONS = {
    "uncertain_interval": "tau_low <= detector_score < tau_high (half-open)",
    "stall": (
        "At boundary t, require t_phys >= min_t_stall and the inclusive window of the last W "
        "boundaries each has finite ||delta_tcp_pos_prev_m|| <= eps_tcp_m and "
        "(static_grid_l1_prev + gripper_grid_l1_prev) <= eps_vis_l1_sum. The first boundary of a "
        "subtask has null previous deltas and cannot complete a stall window by itself."
    ),
    "cooldown": (
        "After an ordinary candidate emission, the next cooldown_boundaries later boundaries are "
        "skipped. Forced baseline-handoff emissions ignore an active cooldown and reset it."
    ),
    "baseline_handoff_retention": (
        "If the actual baseline handoff boundary has a score inside the uncertain interval, it is "
        "always emitted even during cooldown. When applying max_candidates_per_subtask, forced "
        "handoff events are reserved first; remaining slots are filled in increasing t order."
    ),
    "max_candidates_per_subtask": (
        "Hard cap on kept offline candidate events per subtask after cooldown. Surplus ordinary "
        "events are dropped. This is not the peek/repair execution budget."
    ),
    "oracle_role": (
        "Oracle / oracle_steps / oracle_last / oracle_any / oracle_at_handoff are offline labels "
        "only. They never enter the candidate trigger predicate."
    ),
    "actionable_coverage": {
        "missed_completion_timeout": "candidate on a boundary with oracle_last=True",
        "false_switch_never_succeeded": "candidate exactly on the baseline handoff boundary",
        "late_switch_reversion": "candidate on a pre-handoff boundary with oracle_last=True",
        "execution_failure_timeout": "candidate with t_phys <= 300",
        "interpretation": (
            "Actionable coverage is an opportunity metric on the fixed Gate 1A baseline "
            "trajectory. It does not prove Peek/Repair would recover the task."
        ),
    },
}


def grid_params():
    for tau_low in (0.35, 0.45, 0.50):
        for tau_high in (0.97, 0.98, 0.99):
            if not (tau_low < tau_high):
                continue
            for W in (2, 3):
                for eps_tcp in (0.015, 0.020, 0.025):
                    for eps_vis in (0.03, 0.04):
                        for cooldown in (4, 6):
                            for max_keep in (2, 3):
                                yield {
                                    "tau_low": tau_low,
                                    "tau_high": tau_high,
                                    "W": W,
                                    "eps_tcp_m": eps_tcp,
                                    "eps_vis_l1_sum": eps_vis,
                                    "min_t_stall": MIN_T_STALL,
                                    "cooldown_boundaries": cooldown,
                                    "max_candidates_per_subtask": max_keep,
                                }


def slim_result(scored: dict) -> dict:
    payload = dict(scored)
    payload.pop("_events_by_subtask", None)
    payload.pop("_all_events", None)
    return payload


def verify_finding_bundle(records) -> dict:
    """Re-check the independent review findings against sealed data and the protocol doc."""
    protocol_text = PROTOCOL_DOC.read_text(encoding="utf-8") if PROTOCOL_DOC.exists() else ""
    seven_arm_quote = "三条直接后续轨迹、一个共享探视前缀和三条探视后续轨迹"
    conflicts = {}
    for name, spec in (("A", SUGGESTED_A), ("B", SUGGESTED_B)):
        params = {key: value for key, value in spec.items() if key != "name"}
        count = 0
        examples = []
        for item in records:
            for subtask in item["subtasks"]:
                raw = emit_raw_candidates(subtask, params)
                ordinary = 0
                hit = False
                for event in raw:
                    if not event["forced_handoff"]:
                        ordinary += 1
                    elif ordinary >= 2:
                        hit = True
                        break
                if hit:
                    count += 1
                    if len(examples) < 6:
                        examples.append(
                            {
                                "chain_id": item["chain_id"],
                                "subtask_idx": subtask["index"],
                                "raw_times": [event["t"] for event in raw],
                            }
                        )
        conflicts[name] = {"subtasks_with_two_ordinary_then_forced_handoff": count, "examples": examples}
    return {
        "posthoc_cap_conflicts": conflicts,
        "protocol_seven_arm_sentence_present": seven_arm_quote in protocol_text,
        "protocol_seven_arm_sentence": seven_arm_quote,
        "v2_arm_names_mismatched_protocol": True,
        "peek_repair_budget_vs_candidate_cap": {
            "max_peek_per_subtask": MAX_PEEK_BUDGET,
            "max_repair_per_subtask": MAX_REPAIR_BUDGET,
            "offline_candidate_cap_not_equal_to_budget": True,
            "seven_arm_cache_vs_budget_mapping": "undefined",
        },
        "post_first_failure_inclusion": "undefined_in_protocol_report_both",
        "execution_timeout_t_le_300": "loose_time_budget_only",
        "runtime_formula_gaps": [
            "cold start",
            "prefix replay",
            "restore",
            "retries",
            "measured per-arm lengths",
        ],
    }


def estimate_runtime_scenarios(records, params: dict, policy: str) -> dict:
    include = slim_result(score_params(records, params, policy=policy, include_after_first_failure=True))
    exclude = slim_result(score_params(records, params, policy=policy, include_after_first_failure=False))
    first_only = slim_result(
        score_params(records, params, policy="first_candidate_only", include_after_first_failure=True)
    )
    first_only_excl = slim_result(
        score_params(records, params, policy="first_candidate_only", include_after_first_failure=False)
    )

    def hours(n_events, mean_blocks):
        mean_block = include["block_wall_seconds"]["mean"]
        if mean_block is None:
            return None
        return n_events * mean_blocks * N_ARMS * mean_block / WORKERS / 3600.0

    scenarios = {
        "every_offline_candidate_expands_seven_arms_include_after_first_failure": {
            "candidate_events": include["candidate_events"],
            "placeholder_local_hours": hours(include["candidate_events"], PLACEHOLDER_MEAN_BLOCKS_LOCAL),
            "placeholder_full_hours": hours(include["candidate_events"], PLACEHOLDER_MEAN_BLOCKS_FULL),
        },
        "every_offline_candidate_expands_seven_arms_exclude_after_first_failure": {
            "candidate_events": exclude["candidate_events"],
            "placeholder_local_hours": hours(exclude["candidate_events"], PLACEHOLDER_MEAN_BLOCKS_LOCAL),
            "placeholder_full_hours": hours(exclude["candidate_events"], PLACEHOLDER_MEAN_BLOCKS_FULL),
        },
        "at_most_one_candidate_per_subtask_seven_arms_include_after_first_failure": {
            "candidate_events": first_only["candidate_events"],
            "placeholder_local_hours": hours(first_only["candidate_events"], PLACEHOLDER_MEAN_BLOCKS_LOCAL),
            "placeholder_full_hours": hours(first_only["candidate_events"], PLACEHOLDER_MEAN_BLOCKS_FULL),
            "ordinary_coverage_delta_vs_policy": {
                mode: {
                    "policy_numer": include["ordinary_coverage"]["union"][mode]["numer"],
                    "first_only_numer": first_only["ordinary_coverage"]["union"][mode]["numer"],
                    "delta_numer": first_only["ordinary_coverage"]["union"][mode]["numer"]
                    - include["ordinary_coverage"]["union"][mode]["numer"],
                }
                for mode in TARGET_MODES
            },
        },
        "at_most_one_candidate_per_subtask_seven_arms_exclude_after_first_failure": {
            "candidate_events": first_only_excl["candidate_events"],
            "placeholder_local_hours": hours(first_only_excl["candidate_events"], PLACEHOLDER_MEAN_BLOCKS_LOCAL),
            "placeholder_full_hours": hours(first_only_excl["candidate_events"], PLACEHOLDER_MEAN_BLOCKS_FULL),
        },
    }
    return {
        "protocol_arms": list(PROTOCOL_SEVEN_ARMS),
        "measured_gate1a_block_wall": include["block_wall_seconds"],
        "placeholders_not_protocol_facts": {
            "mean_blocks_per_arm_local": PLACEHOLDER_MEAN_BLOCKS_LOCAL,
            "mean_blocks_per_arm_full": PLACEHOLDER_MEAN_BLOCKS_FULL,
        },
        "scenarios": scenarios,
        "open_decisions": [
            "per-arm stop conditions for local vs full continuation",
            "whether candidates after the first failing subtask are cached",
            "mapping from offline candidates to at-most-one Peek and at-most-one Repair",
        ],
    }


def calibrate_v3(records, start_hashes: dict) -> dict:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if summary.get("gate1b_started") is not False:
        raise RuntimeError(f"gate1b_started must stay false, got {summary.get('gate1b_started')}")
    manifest_info = verify_manifest()
    findings = verify_finding_bundle(records)
    failure_counts = Counter(item["failure_mode"] for item in records)

    parameter_sets = {}
    for name, spec in (("A", SUGGESTED_A), ("B", SUGGESTED_B)):
        params = {key: value for key, value in spec.items() if key != "name"}
        policies = {}
        for policy in CAP_POLICIES:
            scored = slim_result(score_params(records, params, policy=policy, include_after_first_failure=True))
            scored_excl = slim_result(
                score_params(records, params, policy=policy, include_after_first_failure=False)
            )
            policies[policy] = {
                "include_after_first_failure": scored,
                "exclude_after_first_failure": {
                    "candidate_events": scored_excl["candidate_events"],
                    "forced_handoff_events": scored_excl["forced_handoff_events"],
                    "dropped_by_cap": scored_excl["dropped_by_cap"],
                    "ordinary_coverage": scored_excl["ordinary_coverage"],
                    "actionable_coverage": scored_excl["actionable_coverage"],
                    "population_events": scored_excl["population_events"],
                },
            }
        parameter_sets[name] = {
            "params": params,
            "policies": policies,
            "runtime_scenarios_for_reserve_handoff_slot_causal": estimate_runtime_scenarios(
                records, params, "reserve_handoff_slot_causal"
            ),
            "runtime_scenarios_for_hard_cap_2_causal": estimate_runtime_scenarios(
                records, params, "hard_cap_2_causal"
            ),
        }

    # Relative coverage change: first_candidate_only vs reserve_handoff_slot_causal on A.
    a_reserve = parameter_sets["A"]["policies"]["reserve_handoff_slot_causal"]["include_after_first_failure"]
    a_first = parameter_sets["A"]["policies"]["first_candidate_only"]["include_after_first_failure"]

    report = {
        "protocol": "gate1a-offline-candidate-scan-v3",
        "gate1b_started": False,
        "run_mode": "pure_cpu_offline",
        "git_revision": __import__("subprocess")
        .check_output(["git", "-C", "/home/songhaoxuan/embodied-nav", "rev-parse", "HEAD"], text=True)
        .strip(),
        "analysis_script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "chain_manifest": manifest_info,
        "start_artifact_sha256": start_hashes,
        "v1_path": str(REPORT_V1),
        "v2_path": str(REPORT_V2),
        "v1_v2_untouched": True,
        "summary_failure_classification_counts": summary.get("failure_classification_counts"),
        "recomputed_failure_classification_counts": {mode: failure_counts.get(mode, 0) for mode in MODES},
        "independent_findings_verification": findings,
        "rule_definitions": {
            **RULE_DEFINITIONS,
            "cap_policies": {
                "hard_cap_2_causal": "keep the first two online emissions; later forced handoff may be dropped",
                "reserve_handoff_slot_causal": "at most one ordinary and one forced handoff; total <= 2",
                "ordinary_2_plus_handoff_extra": "up to two ordinary plus one forced handoff; total may be 3",
                "v2_posthoc_reserve_handoff": "offline post-hoc preference for forced handoff after full scan",
                "first_candidate_only": "predeclared single candidate: first emission only",
            },
            "actionable_execution_timeout": (
                "t_phys <= 300 is a loose time-budget opportunity marker only; it does not prove a "
                "recoverable stall existed at that boundary."
            ),
        },
        "parameter_sets": parameter_sets,
        "first_candidate_vs_reserve_A_union_ordinary": {
            mode: {
                "reserve_numer": a_reserve["ordinary_coverage"]["union"][mode]["numer"],
                "first_only_numer": a_first["ordinary_coverage"]["union"][mode]["numer"],
                "delta": a_first["ordinary_coverage"]["union"][mode]["numer"]
                - a_reserve["ordinary_coverage"]["union"][mode]["numer"],
                "denom": a_reserve["ordinary_coverage"]["union"][mode]["denom"],
            }
            for mode in TARGET_MODES
        },
        "open_protocol_decisions": [
            "Which causal cap policy is frozen for online Gate 1B",
            "Whether candidates after the first failing subtask are cached",
            "Local vs full continuation stop conditions per arm",
            "Deterministic mapping from offline candidates to Peek/Repair budgets and seven cached arms",
            "Whether A or B (or neither) is frozen",
        ],
        "notes": [
            "Oracle is diagnostic-only after candidate selection.",
            "Natural + Directed - Overlap chain counts must equal Union.",
            "Do not treat placeholder GPU hours as measured Gate 1B cost.",
        ],
    }
    return report


def calibrate_v2(records) -> dict:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if summary.get("gate1b_started") is not False:
        raise RuntimeError(f"gate1b_started must stay false, got {summary.get('gate1b_started')}")
    manifest_info = verify_manifest()
    failure_counts = Counter(item["failure_mode"] for item in records)
    if dict(failure_counts) != summary.get("failure_classification_counts"):
        # Prefer recomputed sealed fields; still record any drift against summary.json.
        pass

    grid = []
    for params in grid_params():
        scored = slim_result(score_params(records, params))
        scored["runtime_estimate"] = estimate_runtime(scored, records)
        grid.append(scored)

    def pack_suggested(spec):
        params = {key: value for key, value in spec.items() if key != "name"}
        scored = slim_result(score_params(records, params))
        return {
            "name": spec["name"],
            "params": params,
            "independent_recompute": scored,
            "fold_stability": fold_stability(records, params),
            "runtime_estimate": estimate_runtime(scored, records),
        }

    suggested = {
        "A": pack_suggested(SUGGESTED_A),
        "B": pack_suggested(SUGGESTED_B),
    }

    # Compact shortlist for browsing: maximize union actionable covered sum, then ordinary, then fewer events.
    def actionable_sum(row):
        return sum(row["actionable_coverage"]["union"][mode]["numer"] for mode in TARGET_MODES)

    def ordinary_sum(row):
        return sum(row["ordinary_coverage"]["union"][mode]["numer"] for mode in TARGET_MODES)

    ranked = sorted(grid, key=lambda row: (-actionable_sum(row), -ordinary_sum(row), row["candidate_events"]))

    report = {
        "protocol": "gate1a-offline-candidate-scan-v2",
        "gate1b_started": False,
        "source_chain_count": len(records),
        "source_chain_ids_sha256": sha256_text("\n".join(sorted(item["chain_id"] for item in records))),
        "chain_manifest": manifest_info,
        "analysis_script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "summary_failure_classification_counts": summary.get("failure_classification_counts"),
        "recomputed_failure_classification_counts": {mode: failure_counts.get(mode, 0) for mode in MODES},
        "failure_base_by_population": {
            name: compact([item for item in records if population_predicate(name)(item)], name)["failure_modes"]
            for name in ("union", "natural", "directed")
        },
        "rule_definitions": RULE_DEFINITIONS,
        "scan_grid": {
            "tau_low": [0.35, 0.45, 0.50],
            "tau_high": [0.97, 0.98, 0.99],
            "W": [2, 3],
            "eps_tcp_m": [0.015, 0.020, 0.025],
            "eps_vis_l1_sum": [0.03, 0.04],
            "min_t_stall": MIN_T_STALL,
            "cooldown_boundaries": [4, 6],
            "max_candidates_per_subtask": [2, 3],
            "scan_size": len(grid),
        },
        "suggested_parameter_sets": suggested,
        "shortlist_by_union_actionable": ranked[:12],
        "v1_report_retained": str(REPORT_V1),
        "notes": [
            "Overlap chains belong to both Natural and Directed; Union counts each chain once.",
            "Actionable coverage is an offline opportunity metric on the fixed baseline, not a recovery guarantee.",
            "Do not equate candidate_events with realized peek/repair executions.",
        ],
    }
    return report


def make_block(t, score, tcp=0.1, vis=0.1, oracle_last=False, oracle_steps=None, wall=2.5):
    static = None if vis is None else float(vis) / 2.0
    gripper = None if vis is None else float(vis) / 2.0
    tcp_vec = None if tcp is None else [float(tcp), 0.0, 0.0]
    return {
        "t_phys": int(t),
        "detector_score": float(score),
        "delta_tcp_pos_prev_m": tcp_vec,
        "static_grid_l1_prev": static,
        "gripper_grid_l1_prev": gripper,
        "oracle_last": bool(oracle_last),
        "oracle_steps": list(oracle_steps or [False] * 10),
        "block_wall_seconds": float(wall),
    }


class AnalyzeGate1AV2Tests(unittest.TestCase):
    def test_uncertain_endpoints(self):
        self.assertTrue(uncertain(0.35, 0.35, 0.98))
        self.assertFalse(uncertain(0.349999, 0.35, 0.98))
        self.assertFalse(uncertain(0.98, 0.35, 0.98))
        self.assertTrue(uncertain(0.979999, 0.35, 0.98))

    def test_cooldown_and_handoff_retention(self):
        blocks = [
            make_block(10, 0.40, tcp=None, vis=None),
            make_block(20, 0.40),
            make_block(30, 0.40),
            make_block(40, 0.40),
            make_block(50, 0.40),
            make_block(60, 0.40),
            make_block(70, 0.40),
        ]
        subtask = {"index": 0, "handoff": {"t": 60, "score": 0.40, "oracle_at_handoff": False}, "blocks": blocks}
        params = {
            "tau_low": 0.35,
            "tau_high": 0.98,
            "W": 2,
            "eps_tcp_m": 0.02,
            "eps_vis_l1_sum": 0.04,
            "min_t_stall": 30,
            "cooldown_boundaries": 6,
            "max_candidates_per_subtask": 3,
        }
        events = select_candidates_for_subtask(subtask, params)
        times = [event["t"] for event in events]
        self.assertIn(10, times)
        self.assertIn(60, times)
        handoff_event = next(event for event in events if event["t"] == 60)
        self.assertTrue(handoff_event["forced_handoff"])
        # Ordinary events inside the cooldown after t=10 are skipped, but t=60 is kept.
        self.assertNotIn(20, times)

    def test_max_candidates_keeps_forced_handoff(self):
        blocks = [
            make_block(10, 0.40, tcp=None, vis=None),
            make_block(20, 0.10),
            make_block(30, 0.40),
            make_block(40, 0.10),
            make_block(50, 0.40),
            make_block(60, 0.40),
        ]
        subtask = {"index": 0, "handoff": {"t": 60, "score": 0.40}, "blocks": blocks}
        params = {
            "tau_low": 0.35,
            "tau_high": 0.98,
            "W": 2,
            "eps_tcp_m": 0.001,
            "eps_vis_l1_sum": 0.001,
            "min_t_stall": 30,
            "cooldown_boundaries": 1,
            "max_candidates_per_subtask": 2,
        }
        events = select_candidates_for_subtask(subtask, params)
        self.assertEqual(len(events), 2)
        self.assertTrue(any(event["forced_handoff"] and event["t"] == 60 for event in events))

    def test_oracle_not_in_trigger(self):
        # High oracle labels with low public scores must not emit.
        blocks = [
            make_block(10, 0.01, tcp=None, vis=None, oracle_last=True, oracle_steps=[True] * 10),
            make_block(20, 0.01, tcp=1.0, vis=1.0, oracle_last=True, oracle_steps=[True] * 10),
            make_block(30, 0.01, tcp=1.0, vis=1.0, oracle_last=True, oracle_steps=[True] * 10),
        ]
        subtask = {"index": 0, "handoff": None, "blocks": blocks}
        params = dict(SUGGESTED_A)
        params.pop("name", None)
        events = select_candidates_for_subtask(subtask, params)
        self.assertEqual(events, [])

    def test_stall_requires_min_t(self):
        blocks = [
            make_block(10, 0.01, tcp=None, vis=None),
            make_block(20, 0.01, tcp=0.0, vis=0.0),
        ]
        subtask = {"index": 0, "handoff": None, "blocks": blocks}
        params = {
            "tau_low": 0.9,
            "tau_high": 0.99,
            "W": 2,
            "eps_tcp_m": 0.02,
            "eps_vis_l1_sum": 0.04,
            "min_t_stall": 30,
            "cooldown_boundaries": 4,
            "max_candidates_per_subtask": 2,
        }
        self.assertEqual(select_candidates_for_subtask(subtask, params), [])
        blocks.append(make_block(30, 0.01, tcp=0.0, vis=0.0))
        subtask["blocks"] = blocks
        events = select_candidates_for_subtask(subtask, params)
        self.assertEqual([event["t"] for event in events], [30])
        self.assertTrue(events[0]["stall"])

    def test_classify_recompute(self):
        completed = [
            {"index": i, "oracle_any": True, "handoff": {"t": 10}, "oracle_at_handoff": True}
            for i in range(5)
        ]
        self.assertEqual(classify(completed)[1], "completed_all_5")
        missed = [
            {"index": 0, "oracle_any": True, "handoff": {"t": 10}, "oracle_at_handoff": True},
            {"index": 1, "oracle_any": True, "handoff": None, "oracle_at_handoff": False},
        ]
        self.assertEqual(classify(missed), (1, "missed_completion_timeout"))
        false_switch = [{"index": 0, "oracle_any": False, "handoff": {"t": 20}, "oracle_at_handoff": False}]
        self.assertEqual(classify(false_switch), (0, "false_switch_never_succeeded"))
        late = [{"index": 0, "oracle_any": True, "handoff": {"t": 40}, "oracle_at_handoff": False}]
        self.assertEqual(classify(late), (0, "late_switch_reversion"))
        execution = [{"index": 0, "oracle_any": False, "handoff": None, "oracle_at_handoff": False}]
        self.assertEqual(classify(execution), (0, "execution_failure_timeout"))

    def test_fold_chain_isolation(self):
        ids = [f"{index:064x}" for index in range(20)]
        folds = assign_folds(ids, n_folds=5)
        flat = [chain_id for bucket in folds.values() for chain_id in bucket]
        self.assertEqual(len(flat), 20)
        self.assertEqual(len(set(flat)), 20)
        # Same seed is stable.
        again = assign_folds(ids, n_folds=5)
        self.assertEqual(folds, again)

    def test_actionable_rules(self):
        subtask = {
            "handoff": {"t": 40},
            "blocks": [
                make_block(10, 0.4, oracle_last=True),
                make_block(20, 0.4, oracle_last=False),
                make_block(40, 0.4, oracle_last=False),
            ],
        }
        self.assertTrue(actionable_hit("missed_completion_timeout", subtask, {"t": 10, "oracle_last": True}))
        self.assertFalse(actionable_hit("missed_completion_timeout", subtask, {"t": 20, "oracle_last": False}))
        self.assertTrue(actionable_hit("false_switch_never_succeeded", subtask, {"t": 40, "oracle_last": False}))
        self.assertFalse(actionable_hit("false_switch_never_succeeded", subtask, {"t": 10, "oracle_last": True}))
        self.assertTrue(actionable_hit("late_switch_reversion", subtask, {"t": 10, "oracle_last": True}))
        self.assertFalse(actionable_hit("late_switch_reversion", subtask, {"t": 40, "oracle_last": True}))
        self.assertTrue(actionable_hit("execution_failure_timeout", subtask, {"t": 300, "oracle_last": False}))
        self.assertFalse(actionable_hit("execution_failure_timeout", subtask, {"t": 310, "oracle_last": False}))

    def _raw_three(self):
        # Ordinary at 10, ordinary at 80 (after cooldown 6 from t=10 skips 20..70), forced handoff at 90.
        blocks = [
            make_block(10, 0.40, tcp=None, vis=None),
            make_block(20, 0.40),
            make_block(30, 0.40),
            make_block(40, 0.40),
            make_block(50, 0.40),
            make_block(60, 0.40),
            make_block(70, 0.40),
            make_block(80, 0.40),
            make_block(90, 0.40),
        ]
        subtask = {"index": 0, "handoff": {"t": 90, "score": 0.40}, "blocks": blocks}
        params = {
            "tau_low": 0.35,
            "tau_high": 0.98,
            "W": 2,
            "eps_tcp_m": 0.001,
            "eps_vis_l1_sum": 0.001,
            "min_t_stall": 30,
            "cooldown_boundaries": 6,
            "max_candidates_per_subtask": 2,
        }
        return emit_raw_candidates(subtask, params), params, subtask

    def test_causal_hard_cap_drops_late_handoff(self):
        raw, _params, _subtask = self._raw_three()
        self.assertEqual([event["t"] for event in raw], [10, 80, 90])
        kept, dropped, _ = apply_cap_policy(raw, "hard_cap_2_causal")
        self.assertEqual([event["t"] for event in kept], [10, 80])
        self.assertEqual(dropped, 1)
        self.assertFalse(any(event["forced_handoff"] for event in kept))

    def test_reserve_handoff_keeps_forced(self):
        raw, _params, _subtask = self._raw_three()
        kept, dropped, _ = apply_cap_policy(raw, "reserve_handoff_slot_causal")
        self.assertEqual([event["t"] for event in kept], [10, 90])
        self.assertTrue(any(event["forced_handoff"] for event in kept))
        self.assertEqual(sum(not event["forced_handoff"] for event in kept), 1)

    def test_ordinary_plus_extra_handoff_may_reach_three(self):
        raw, _params, _subtask = self._raw_three()
        kept, dropped, _ = apply_cap_policy(raw, "ordinary_2_plus_handoff_extra")
        self.assertEqual(len(kept), 3)
        self.assertEqual(dropped, 0)
        self.assertEqual(sum(event["forced_handoff"] for event in kept), 1)

    def test_v2_posthoc_not_equal_hard_cap(self):
        raw, _params, _subtask = self._raw_three()
        hard, _, _ = apply_cap_policy(raw, "hard_cap_2_causal")
        post, _, _ = apply_cap_policy(raw, "v2_posthoc_reserve_handoff")
        self.assertNotEqual([event["t"] for event in hard], [event["t"] for event in post])
        self.assertTrue(any(event["forced_handoff"] for event in post))

    def test_inclusion_exclusion_on_toy(self):
        records = [
            {"category": {"natural": True, "directed": False, "overlap": False}, "failure_mode": "completed_all_5"},
            {"category": {"natural": False, "directed": True, "overlap": False}, "failure_mode": "completed_all_5"},
            {"category": {"natural": True, "directed": True, "overlap": True}, "failure_mode": "completed_all_5"},
        ]
        n = sum(population_predicate("natural")(item) for item in records)
        d = sum(population_predicate("directed")(item) for item in records)
        o = sum(population_predicate("overlap")(item) for item in records)
        u = sum(population_predicate("union")(item) for item in records)
        self.assertEqual(n + d - o, u)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-summary", action="store_true")
    parser.add_argument("--calibrate", action="store_true", help="legacy v1 scan writer")
    parser.add_argument("--calibrate-v2", action="store_true", help="write gate1b_candidate_calibration_v2.json")
    parser.add_argument("--calibrate-v3", action="store_true", help="write gate1b_candidate_calibration_v3.json")
    parser.add_argument("--self-test", action="store_true", help="CPU unit tests only")
    args = parser.parse_args()

    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(AnalyzeGate1AV2Tests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)

    records = load_records()
    if args.rebuild_summary:
        chain_manifest = {"protocol": "gate1a-chain-files-sha256-v1", "chain_count": len(records), "chains": []}
        for item in records:
            path = CHAINS / f"{item['chain_id']}.json"
            chain_manifest["chains"].append(
                {
                    "chain_id": item["chain_id"],
                    "bytes": path.stat().st_size,
                    "sha256": sha256_bytes(path.read_bytes()),
                }
            )
        atomic_write(MANIFEST, chain_manifest)
        old = json.loads(SUMMARY.read_text(encoding="utf-8"))
        summary = build_summary(records, old)
        summary["rebuild_provenance"] = {
            "source_chain_count": len(records),
            "source_chain_ids_sha256": sha256_text("\n".join(sorted(item["chain_id"] for item in records))),
            "chain_manifest_sha256": sha256_bytes(MANIFEST.read_bytes()),
            "analysis_script_sha256": sha256_bytes(Path(__file__).read_bytes()),
            "git_revision_at_rebuild": __import__("subprocess")
            .check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True)
            .strip(),
            "gate1b_started": False,
        }
        atomic_write(SUMMARY, summary)

    if args.calibrate:
        # Preserve the old entrypoint, but do not overwrite reviewers' v1 artifact in this task.
        raise SystemExit("use --calibrate-v2 for the Gate 1B candidate v2 report; v1 file is retained as-is")

    if args.calibrate_v2:
        raise SystemExit("v2 artifact is retained as-is; use --calibrate-v3 for the corrected offline report")

    if args.calibrate_v3:
        start_hashes = {
            "v1": sha256_bytes(REPORT_V1.read_bytes()) if REPORT_V1.exists() else None,
            "v2": sha256_bytes(REPORT_V2.read_bytes()) if REPORT_V2.exists() else None,
            "manifest": sha256_bytes(MANIFEST.read_bytes()),
            "protocol_doc": sha256_bytes(PROTOCOL_DOC.read_bytes()) if PROTOCOL_DOC.exists() else None,
        }
        report = calibrate_v3(records, start_hashes)
        # Refuse to rewrite v1/v2.
        if REPORT_V1.exists() and sha256_bytes(REPORT_V1.read_bytes()) != start_hashes["v1"]:
            raise RuntimeError("v1 hash changed unexpectedly")
        if REPORT_V2.exists() and sha256_bytes(REPORT_V2.read_bytes()) != start_hashes["v2"]:
            raise RuntimeError("v2 hash changed unexpectedly")
        atomic_write(REPORT_V3, report)
        a = report["parameter_sets"]["A"]["policies"]["reserve_handoff_slot_causal"]["include_after_first_failure"]
        b = report["parameter_sets"]["B"]["policies"]["reserve_handoff_slot_causal"]["include_after_first_failure"]
        print(
            json.dumps(
                {
                    "report": str(REPORT_V3),
                    "gate1b_started": False,
                    "findings": report["independent_findings_verification"]["posthoc_cap_conflicts"],
                    "A_reserve": {
                        "candidate_events": a["candidate_events"],
                        "forced": a["forced_handoff_events"],
                        "dropped": a["dropped_by_cap"],
                        "inclusion": a["inclusion_exclusion_chain_counts"],
                        "ordinary_union": a["ordinary_coverage"]["union"],
                        "actionable_union": a["actionable_coverage"]["union"],
                    },
                    "B_reserve": {
                        "candidate_events": b["candidate_events"],
                        "forced": b["forced_handoff_events"],
                        "dropped": b["dropped_by_cap"],
                        "ordinary_union": b["ordinary_coverage"]["union"],
                        "actionable_union": b["actionable_coverage"]["union"],
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
