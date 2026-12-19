"""Per-candidate, per-arm local outcome and cost derivation for Gate 1B M1 (pure, no I/O).

Definitions follow docs/gate1b_m1_analysis_spec_v1.md. Raw Oracle fields are never passed
through bool(); missing values stay None and are reported as issues.
"""
from __future__ import annotations

EP_LEN = 360
PEEK_STEPS = 10
STAY_STEPS = 5
REPAIR_RECOVER_BUDGET = 30
DECISION_ARMS = (
    "direct_continue", "direct_handoff", "direct_repair",
    "peek_continue", "peek_handoff", "peek_repair",
)
DIRECT_ARMS = DECISION_ARMS[:3]
PEEK_ARMS = DECISION_ARMS[3:]
ALL_RECORD_ARMS = (*DECISION_ARMS, "shared_peek_prefix", "peek_and_stay")


class Issues:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, where: str, check: str, **detail) -> None:
        self.items.append({"where": where, "check": check, **detail})


def strict_bool(value, issues: Issues, where: str, field: str):
    """True/False pass through; None/missing -> None (recorded); anything else -> None + error."""
    if value is True or value is False:
        return value
    if value is None:
        issues.add(where, "oracle_unknown", field=field)
        return None
    issues.add(where, "oracle_non_bool", field=field, value=repr(value)[:40])
    return None


def req(d, key, issues: Issues, where: str):
    if not isinstance(d, dict) or key not in d:
        issues.add(where, "required_field_missing", field=key)
        return None
    return d[key]


def sealed_block_at(sealed: dict, si: int, t: int) -> dict | None:
    for b in sealed["subtasks"][si]["blocks"]:
        if int(b["t_phys"]) == int(t):
            return b
    return None


def prefix_oracle_evidence(sealed: dict, si: int, t: int) -> dict:
    """Current-subtask sealed prefix only (t_phys <= t_cand); never later blocks or earlier subtasks."""
    steps = []
    for b in sealed["subtasks"][si]["blocks"]:
        if int(b["t_phys"]) <= int(t):
            steps.extend(b["oracle_steps"])
    return {
        "any_true": any(x is True for x in steps),
        "n_steps": len(steps),
        "complete": len(steps) == int(t) and all(x is True or x is False for x in steps),
    }


def peek_executed(peek, need: int = PEEK_STEPS) -> bool:
    return isinstance(peek, dict) and peek.get("physical_steps") == need and peek.get("I_peek") is not None


def _cont_for(arm: str, rec: dict, issues: Issues, where: str):
    if arm.endswith("_continue"):
        return req(rec, "continuation", issues, where)
    if arm.endswith("_repair"):
        rr = req(rec, "repair_recovery", issues, where)
        if rec.get("repair_continuation") != rr:
            issues.add(where, "repair_alias_differs")
        return rr
    return None


def _handoff_block(cont: dict):
    handoff = cont.get("handoff")
    if not handoff:
        return None
    for b in reversed(cont.get("blocks") or []):
        if b.get("detector_first_trigger"):
            return b
    return None


def _segment_ok(cont: dict, issues: Issues, where: str, field: str):
    """Oracle at handoff for a continuation segment, cross-checked against its handoff block."""
    ok = strict_bool(cont.get("oracle_at_handoff"), issues, where, field)
    blk = _handoff_block(cont)
    if blk is None:
        issues.add(where, "handoff_block_missing", field=field)
    else:
        if blk.get("oracle_last") is not ok:
            issues.add(where, "handoff_block_oracle_mismatch", field=field)
        if int(cont["handoff"]["t"]) != int(blk["t_det"]):
            issues.add(where, "handoff_t_vs_block_t_det", field=field)
    return ok, blk


def derive_arm(arm: str, rec: dict, ctx: dict, shared: dict, issues: Issues) -> dict:
    """ctx: chain_id, si, t0, has_next, sealed_block, prefix (prefix_oracle_evidence)."""
    where = f"{ctx['atom']}:{arm}"
    t0 = ctx["t0"]
    rem = EP_LEN - t0
    is_peek = arm in PEEK_ARMS
    kind = arm.split("_", 1)[1]
    peek = rec.get("peek") if is_peek else None
    p_exec = peek_executed(peek) if is_peek else False
    p_steps = PEEK_STEPS if p_exec else 0
    valid_peek = peek_executed(shared)
    row = {
        "arm": arm,
        "arm_family": "peek" if is_peek else "direct",
        "arm_kind": kind,
        "remaining_budget_at_candidate": rem,
        "peek_budget_available": (rem >= PEEK_STEPS) if is_peek else None,
        "peek_executed": p_exec if is_peek else None,
        "valid_peek_candidate": valid_peek,
        "current_budget_after_entry": rem - p_steps,
    }
    if is_peek and p_exec != valid_peek:
        issues.add(where, "arm_peek_vs_shared_execution")
    if is_peek and p_exec != (rem >= PEEK_STEPS):
        issues.add(where, "peek_execution_vs_budget")

    # Status
    cont = _cont_for(arm, rec, issues, where) if kind != "handoff" else None
    blocked = rec.get("repair_skipped_at_limit") is True
    if kind == "handoff":
        if is_peek and not p_exec:
            status = "handoff_without_peek_insufficient_budget" if rem < PEEK_STEPS else "unidentifiable"
        else:
            status = "executed"
    elif not is_peek:
        status = "not_executable_no_current_budget" if rem == 0 else "executed"
    else:
        if rem < PEEK_STEPS:
            status = "not_executable_peek_insufficient_budget"
        elif rem - PEEK_STEPS == 0:
            status = "executed_budget_exhausted_after_peek"
        else:
            status = "executed"
    if kind == "repair" and status in ("executed",) and blocked:
        issues.add(where, "repair_blocked_but_budget_available")
    if kind == "repair" and status in ("executed_budget_exhausted_after_peek", "not_executable_no_current_budget",
                                       "not_executable_peek_insufficient_budget") and not blocked:
        issues.add(where, "repair_not_blocked_without_budget")
    if kind == "continue" and status != "executed" and cont is not None and int(cont.get("env_steps") or 0) != 0:
        issues.add(where, "continuation_steps_without_budget")
    executed = status in ("executed", "executed_budget_exhausted_after_peek", "handoff_without_peek_insufficient_budget")
    row["arm_status"] = status
    row["arm_executed"] = executed
    row["post_peek_current_budget_available"] = (rem - PEEK_STEPS > 0) if (is_peek and kind != "handoff" and p_exec) else None
    row["repair_started"] = (int(rec.get("repair_used_after", -1)) == 1) if kind == "repair" else None
    row["repair_blocked_at_limit"] = blocked if kind == "repair" else None

    # Current-task steps and costs
    cont_steps = int(cont["env_steps"]) if isinstance(cont, dict) and cont.get("env_steps") is not None else (0 if cont is None else None)
    if isinstance(cont, dict) and cont.get("env_steps") is None:
        issues.add(where, "continuation_env_steps_missing")
    retreat = 0
    recovery = 0
    normal = cont_steps or 0
    if kind == "repair":
        retreat = req(rec, "repair_retreat_steps", issues, where)
        retreat = int(retreat) if retreat is not None else 0
        if not blocked:
            recovery = min(cont_steps or 0, REPAIR_RECOVER_BUDGET)
            normal = (cont_steps or 0) - recovery
        else:
            normal = 0
    row["current_continuation_steps"] = cont_steps if kind != "handoff" else 0
    row["repair_retreat_steps"] = retreat if kind == "repair" else None
    row["repair_recovery_steps"] = recovery if kind == "repair" else None
    cur_phys = req(rec, "t_phys", issues, where)
    if cur_phys is not None and int(cur_phys) != t0 + p_steps + retreat + (cont_steps or 0):
        issues.add(where, "current_steps_vs_t_phys", t_phys=cur_phys)

    # Current-task outcome
    sealed_ok_raw = ctx["sealed_block"].get("oracle_last") if ctx["sealed_block"] else None
    handed = None
    ok = None
    ok_source = None
    handoff_phys = None
    if kind == "handoff" and executed:
        handed = True
        handoff_phys = cur_phys
        if is_peek and p_exec:
            ok = strict_bool(peek.get("oracle_after_return"), issues, where, "peek.oracle_after_return")
            ok_source = "branch_peek.oracle_after_return"
            if shared.get("oracle_after_return") is not peek.get("oracle_after_return"):
                issues.add(where, "peek_handoff_return_oracle_vs_shared")
        else:
            ok = strict_bool(sealed_ok_raw, issues, where, "gate1a_block_at_t_cand.oracle_last")
            ok_source = "gate1a_block_at_t_cand.oracle_last" + ("|no_peek_executed" if is_peek else "")
    elif kind != "handoff" and status == "executed":
        handed = cont.get("handoff") is not None
        if handed:
            ok, blk = _segment_ok(cont, issues, where, "continuation.oracle_at_handoff")
            ok_source = "branch_continuation.oracle_at_handoff"
            handoff_phys = int(blk["t_phys"]) if blk else None
        else:
            ok = False
            ok_source = "executed_no_handoff"
    elif status == "executed_budget_exhausted_after_peek":
        handed = False
        ok = False
        ok_source = "budget_exhausted_after_peek_no_handoff"
    row["cur_handed_off"] = handed
    row["cur_ok_at_handoff"] = ok
    row["cur_ok_source"] = ok_source
    row["cur_t_phys_end"] = cur_phys
    row["cur_reached_phys_limit"] = (int(cur_phys) == EP_LEN) if cur_phys is not None else None
    row["cur_handoff_at_phys_limit"] = (handoff_phys is not None and int(handoff_phys) == EP_LEN) if handed else (False if handed is False else None)
    row["recorded_truncated_by_360"] = cont.get("truncated_by_360") if isinstance(cont, dict) else None

    # Ever-observed Oracle on the true path only
    seen = ctx["prefix"]["any_true"]
    complete = ctx["prefix"]["complete"]
    if is_peek and p_exec:
        for f in ("oracle_before_peek", "oracle_at_apex", "oracle_after_return"):
            v = peek.get(f)
            if v is True:
                seen = True
            elif v is not True and v is not False:
                issues.add(where, "oracle_unknown", field=f"peek.{f}")
        complete = False
    if retreat:
        complete = False
    if isinstance(cont, dict) and executed and kind != "handoff":
        for b in cont.get("blocks") or []:
            if any(x is True for x in b.get("oracle_steps") or []):
                seen = True
            if len(b.get("oracle_steps") or []) != 10:
                complete = False
        if int(cont.get("tail_physical_steps") or 0) > 0:
            complete = False
    row["cur_observed_ever_oracle"] = seen if executed else None
    row["cur_ever_oracle_observation_complete"] = complete if executed else None
    if not executed:
        event = "not_executable"
    elif handed and ok is True:
        event = "ok_at_handoff"
    elif handed and ok is False:
        event = "ever_ok_handoff_after_lapse" if seen else (
            "handoff_never_observed_ok_complete" if complete else "handoff_never_observed_ok_incomplete")
    elif handed:
        event = "unknown_oracle_at_handoff"
    else:
        event = "ever_ok_no_handoff_timeout" if seen else (
            "observed_terminal_failure" if complete else "insufficient_observation")
    row["cur_event"] = event

    # Next task
    term = req(rec, "termination", issues, where) or {}
    ran = strict_bool(term.get("ran_next_subtask"), issues, where, "termination.ran_next_subtask")
    nxt = rec.get("next_subtask")
    if (nxt is not None) != bool(ran is True):
        issues.add(where, "ran_next_vs_record")
    has_next = ctx["has_next"]
    if not executed:
        next_status = "not_executable"
    elif not has_next:
        next_status = "no_next_task_last_in_sequence"
        if ran:
            issues.add(where, "ran_next_without_next_task")
    elif ran:
        next_status = "ran_next"
    elif term.get("truncated_at_360") is True:
        next_status = "next_not_run_truncated_at_360"
    elif handed is False:
        next_status = "next_not_run_no_current_handoff"
    else:
        next_status = "next_not_run_unexplained"
        issues.add(where, "next_not_run_unexplained")
    next_handed = None
    next_ok = None
    if next_status == "ran_next" and isinstance(nxt, dict):
        next_handed = nxt.get("handoff") is not None
        if next_handed:
            next_ok, _ = _segment_ok(nxt, issues, where, "next_subtask.oracle_at_handoff")
        else:
            next_ok = False
    row["has_next_task"] = has_next
    row["ran_next_subtask"] = ran if executed else None
    row["next_status"] = next_status
    row["next_handed_off"] = next_handed
    row["next_ok_at_handoff"] = next_ok
    row["next_event_unconditional"] = (
        None if (not executed or not has_next) else
        (False if next_status != "ran_next" else next_ok)
    )
    if not executed or ok is None:
        joint = None
    elif not has_next:
        joint = ok
    elif ok is False:
        joint = False
    elif next_status != "ran_next":
        joint = False
        issues.add(where, "cur_ok_but_next_not_run")
    else:
        joint = next_ok
    row["local_joint_ok"] = joint

    # Costs
    next_steps = int(nxt["env_steps"]) if isinstance(nxt, dict) else 0
    row["cost_peek_steps"] = p_steps
    row["cost_repair_retreat_steps"] = retreat
    row["cost_repair_recovery_steps"] = recovery
    row["cost_current_normal_steps"] = normal if kind != "handoff" else 0
    row["cost_next_steps"] = next_steps
    row["cost_arm_total_steps"] = p_steps + retreat + recovery + (normal if kind != "handoff" else 0) + next_steps
    fl = 0
    de = 0
    for seg in (cont if kind != "handoff" else None, nxt):
        if isinstance(seg, dict):
            fl += int(seg.get("flower_inferences") or 0)
            de += int(seg.get("detector_inferences") or 0)
    row["compute_flower_calls_recorded"] = fl
    row["compute_detector_calls"] = de
    row["compute_peek_feature_extractions_present"] = (
        int(peek["I_peek"].get("valid_token_mean") is not None) + int((peek.get("I_return") or {}).get("valid_token_mean") is not None)
    ) if p_exec else 0
    row["collection_wall_seconds"] = rec.get("wall_seconds")
    return row


def derive_candidate(atom: dict, sealed: dict, atom_name: str) -> tuple[list[dict], dict, Issues]:
    issues = Issues()
    cand = atom["candidate"]
    si = int(cand["subtask_index"])
    t0 = int(cand["t_phys"])
    arms = atom["expansion"]["arms"]
    shared = arms["shared_peek_prefix"]
    ctx = {
        "atom": atom_name,
        "si": si,
        "t0": t0,
        "has_next": si + 1 < len(sealed["sequence"]),
        "sealed_block": sealed_block_at(sealed, si, t0),
        "prefix": prefix_oracle_evidence(sealed, si, t0),
    }
    if ctx["sealed_block"] is None:
        issues.add(atom_name, "sealed_block_missing")
    rows = [derive_arm(a, arms[a], ctx, shared, issues) for a in DECISION_ARMS]
    ledger = atom["expansion"]["ledger"]
    shared_steps = PEEK_STEPS if peek_executed(shared) else 0
    tot = sum(r["cost_arm_total_steps"] for r in rows) + shared_steps
    if tot != ledger.get("env_steps_total"):
        issues.add(atom_name, "arm_costs_vs_ledger_total", arms=tot, ledger=ledger.get("env_steps_total"))
    if sum(r["compute_flower_calls_recorded"] for r in rows) != ledger.get("flower_inferences"):
        issues.add(atom_name, "flower_calls_vs_ledger")
    if sum(r["compute_detector_calls"] for r in rows) != ledger.get("detector_inferences"):
        issues.add(atom_name, "detector_calls_vs_ledger")
    rgb = ctx["sealed_block"]["rgb_static_sha256"] if ctx["sealed_block"] else None
    prefix_rgb = {}
    for a in ALL_RECORD_ARMS:
        if a in arms:
            prefix_rgb[a] = arms[a].get("prefix_rgb_static_sha256") == rgb and rgb is not None
            if not prefix_rgb[a]:
                issues.add(atom_name, "prefix_rgb_vs_gate1a", arm=a)
    meta = {
        "valid_peek": peek_executed(shared),
        "shared_steps": shared_steps,
        "prefix_rgb_match": prefix_rgb,
        "sealed_oracle_last_at_t": ctx["sealed_block"].get("oracle_last") if ctx["sealed_block"] else None,
        "prefix_oracle": ctx["prefix"],
        "has_next": ctx["has_next"],
    }
    return rows, meta, issues


def derive_stay(atom: dict, atom_name: str, issues: Issues) -> dict | None:
    arms = atom["expansion"]["arms"]
    st = arms.get("peek_and_stay")
    if st is None:
        return None
    t0 = int(atom["candidate"]["t_phys"])
    exe = peek_executed(st, STAY_STEPS)
    cont = st.get("continuation")
    handed = None
    ok = None
    if exe and isinstance(cont, dict):
        handed = cont.get("handoff") is not None
        if handed:
            ok, _ = _segment_ok(cont, issues, f"{atom_name}:peek_and_stay", "continuation.oracle_at_handoff")
        else:
            ok = False
    return {
        "executed": exe,
        "remaining_budget_after_stay": EP_LEN - t0 - (STAY_STEPS if exe else 0),
        "cur_handed_off": handed,
        "cur_ok_at_handoff": ok,
        "current_steps": (STAY_STEPS if exe else 0) + (int(cont["env_steps"]) if isinstance(cont, dict) else 0),
        "continuation_steps": int(cont["env_steps"]) if isinstance(cont, dict) else 0,
        "oracle_before_peek": st.get("oracle_before_peek"),
        "oracle_at_apex": st.get("oracle_at_apex"),
        "grasp_retained_at_apex": st.get("grasp_retained"),
        "contact_changed_at_apex": st.get("contact_changed"),
        "tcp_return_error_mm": st.get("tcp_return_error_mm"),
        "max_block_drift_mm": st.get("max_block_drift_mm"),
        "flower_calls_recorded": int(cont.get("flower_inferences") or 0) if isinstance(cont, dict) else 0,
        "detector_calls": int(cont.get("detector_inferences") or 0) if isinstance(cont, dict) else 0,
    }
