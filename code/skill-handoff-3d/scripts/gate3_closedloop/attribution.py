"""Four-way failure attribution. Oracle values are read only after the subtask ends."""
from __future__ import annotations


def attribute_subtask(item: dict) -> dict:
    handoff = item.get("handoff")
    cur_ok = bool(item.get("oracle_at_handoff")) if handoff else False
    premature = bool(handoff) and not cur_ok
    deferred = bool(item.get("deferred_high_score")) and handoff is None and int(item.get("t_phys", 0)) >= 360
    repair_events = item.get("repair_events") or []
    repair_hurt = bool(repair_events) and not bool(item.get("completed_ok_final"))
    repair_detail = []
    for event in repair_events:
        before = bool(event.get("oracle_at_trigger"))
        repair_detail.append({
            "t_phys": event.get("t_phys"),
            "oracle_at_trigger": before,
            "kind": "broke_already_complete" if before else "failed_to_rescue_incomplete",
        })
    return {
        "premature_handoff": premature,
        "deferred_timeout": deferred,
        "post_handoff_next_fail": False,
        "repair_hurt_cur": repair_hurt,
        "repair_detail": repair_detail,
        "subtask_idx": item.get("index"),
    }


def attribute_chain(subtasks: list) -> dict:
    rows = [attribute_subtask(item) for item in subtasks]
    for i, item in enumerate(subtasks[:-1]):
        nxt = subtasks[i + 1]
        handed_ok = bool(item.get("handoff")) and bool(item.get("oracle_at_handoff"))
        next_failed = not bool(nxt.get("completed_ok_final"))
        rows[i]["post_handoff_next_fail"] = bool(handed_ok and next_failed)
    tail = [row for row in rows if row["subtask_idx"] == 4]
    return {
        "subtasks": rows,
        "chain_tail_subtask_4": tail,
        "counts": {
            "premature_handoff": sum(int(r["premature_handoff"]) for r in rows),
            "deferred_timeout": sum(int(r["deferred_timeout"]) for r in rows),
            "post_handoff_next_fail": sum(int(r["post_handoff_next_fail"]) for r in rows),
            "repair_hurt_cur": sum(int(r["repair_hurt_cur"]) for r in rows),
        },
    }
