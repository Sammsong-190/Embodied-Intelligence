#!/usr/bin/env python3
"""Pure-CPU audit for Gate 1B Directed non-overlap 187 atoms.

Modes:
  --self-test              synthetic fixtures + live workset recomputation (no atoms required)
  --write-summary-audited  re-read every atom and observation file on disk; publish
                           summary_audited.json + candidate_sha256_manifest.json only if all
                           required checks pass, otherwise summary_audit_failed.json and exit 1

Never loads FLOWER, never inits CUDA, never starts WorkerSession/Mesa/simulator.
Never modifies atoms, observations, summary.json or any protected asset.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

AUDIT_PROTOCOL = "gate1b-directed-187-summary-audited-v1"
AUDIT_SOURCE_FILES = (
    "scripts/audit_gate1b_directed_187.py",
    "tests/test_gate1b_directed_187.py",
)
SEVEN = (
    "direct_continue", "direct_handoff", "direct_repair",
    "shared_peek_prefix", "peek_continue", "peek_handoff", "peek_repair",
)
DIAG = "peek_and_stay"
PEEK_ARMS = ("peek_continue", "peek_handoff", "peek_repair")
LOCAL_ARMS = ("direct_continue", "direct_handoff", "direct_repair", "peek_continue", "peek_handoff", "peek_repair")
OFFLINE_LABEL_FIELDS = (
    "baseline_prefix_valid_before_subtask",
    "candidate_after_first_failure",
    "first_failure_subtask",
    "post_failure_candidate_count",
    "offline_after_first_failure_label_only",
)
REPAIR_RECOVER_BUDGET = 30
EP_LEN = 360


def force_cpu_env() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def assert_no_cuda() -> None:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be empty for audit")
    if torch.cuda.is_initialized():
        raise RuntimeError("torch.cuda initialized during audit")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stats(values: list) -> dict:
    vals = sorted(float(v) for v in values)
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None}
    k = 0.9 * (len(vals) - 1)
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    p90 = vals[lo] + (vals[hi] - vals[lo]) * (k - lo)
    return {
        "n": len(vals),
        "mean": float(statistics.mean(vals)),
        "median": float(statistics.median(vals)),
        "p90": float(p90),
        "max": float(vals[-1]),
    }


def audit_source_digest() -> dict:
    files = {rel: sha256_file(ROOT / rel) for rel in AUDIT_SOURCE_FILES if (ROOT / rel).is_file()}
    material = "\n".join(f"{k}={files[k]}" for k in sorted(files)) + "\n"
    return {"audit_files_sha256": files, "audit_source_digest_sha256": sha256_bytes(material.encode())}


class Ledger:
    """Collects audit errors; required fields are never defaulted to passing values."""

    def __init__(self):
        self.errors: list[dict] = []

    def err(self, atom: str, check: str, **detail) -> None:
        self.errors.append({"atom": atom, "check": check, **detail})

    def require(self, cond: bool, atom: str, check: str, **detail) -> bool:
        if not cond:
            self.err(atom, check, **detail)
        return bool(cond)


def _is_hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _peek_executed(peek, need: int) -> bool:
    return isinstance(peek, dict) and peek.get("physical_steps") == need and peek.get("I_peek") is not None


def _cont_of(rec: dict):
    if "continuation" in rec:
        return rec["continuation"]
    if "repair_recovery" in rec:
        # repair_continuation is a serialization alias of the same record; counted once.
        return rec["repair_recovery"]
    return None


def check_continuation_record(L: Ledger, aid: str, where: str, c: dict, t_det0: int, phys_offset: int) -> int:
    """Validate one continuation segment; return its physical steps."""
    for key in ("blocks", "env_steps", "detector_inferences", "flower_inferences", "t_phys", "t_det",
                "decision_used_oracle", "nested_peek", "tail_physical_steps"):
        if key not in c:
            L.err(aid, "continuation_field_missing", where=where, field=key)
            return 0
    blocks = c["blocks"]
    L.require(c["decision_used_oracle"] is False, aid, "continuation_decision_used_oracle", where=where)
    L.require(c["nested_peek"] is False, aid, "continuation_nested_peek", where=where)
    L.require(int(c["detector_inferences"]) == len(blocks), aid, "detector_calls_equal_blocks", where=where,
              detector=c["detector_inferences"], blocks=len(blocks))
    for k, b in enumerate(blocks):
        exp_det = t_det0 + 10 * (k + 1)
        L.require(int(b["t_det"]) == exp_det, aid, "block_t_det_sequence", where=where, k=k, got=b["t_det"], expected=exp_det)
        L.require(int(b["t_phys"]) == exp_det + phys_offset, aid, "block_t_phys_offset", where=where, k=k,
                  got=b["t_phys"], expected=exp_det + phys_offset)
        L.require(int(b["t_phys"]) <= EP_LEN, aid, "block_t_phys_le_360", where=where, k=k)
        L.require(b.get("decision_used_oracle") is False, aid, "block_decision_used_oracle", where=where, k=k)
    tail = c["tail_physical_steps"] or 0
    L.require(0 <= int(tail) < 10, aid, "tail_lt_10", where=where, tail=tail)
    L.require(int(c["env_steps"]) == 10 * len(blocks) + int(tail), aid, "env_steps_blocks_plus_tail",
              where=where, env_steps=c["env_steps"], blocks=len(blocks), tail=tail)
    L.require(int(c["t_det"]) == t_det0 + 10 * len(blocks), aid, "t_det_end", where=where, got=c["t_det"])
    L.require(int(c["t_phys"]) <= EP_LEN, aid, "t_phys_end_le_360", where=where, got=c["t_phys"])
    if tail:
        L.require(int(c["t_phys"]) == EP_LEN, aid, "tail_only_at_360", where=where)
    return int(c["env_steps"])


def check_blind_payload(L: Ledger, aid: str, arm: str, peek: dict, stay: bool) -> None:
    for key in ("blind", "informed", "I_peek"):
        if key not in peek:
            L.err(aid, "peek_field_missing", arm=arm, field=key)
            return
    blind, informed = peek["blind"], peek["informed"]
    if not isinstance(blind, dict) or not isinstance(informed, dict):
        L.err(aid, "peek_channel_not_dict", arm=arm)
        return
    L.require(set(blind) == {"I_peek", "I_return", "I_peek_derivatives"}, aid, "blind_keys", arm=arm, keys=sorted(blind))
    L.require(blind["I_peek"] is None, aid, "blind_I_peek_not_none", arm=arm)
    L.require(blind["I_peek_derivatives"] is None, aid, "blind_derivatives_not_none", arm=arm)
    L.require(informed.get("I_peek") == peek["I_peek"] and informed.get("I_peek") is not None, aid,
              "informed_I_peek_mismatch", arm=arm)
    L.require(informed.get("I_peek_derivatives") is not None, aid, "informed_derivatives_missing", arm=arm)
    if stay:
        L.require(blind["I_return"] is None, aid, "stay_blind_I_return_not_none", arm=arm)
        L.require(informed.get("I_return") is None, aid, "stay_informed_I_return_not_none", arm=arm)
    else:
        L.require(peek.get("I_return") is not None, aid, "I_return_missing", arm=arm)
        L.require(blind["I_return"] == peek.get("I_return"), aid, "blind_I_return_not_shared_return", arm=arm)
        L.require(informed.get("I_return") == peek.get("I_return"), aid, "informed_I_return_mismatch", arm=arm)


def obs_signature(pack: dict) -> dict:
    return {k: pack.get(k) for k in ("rgb_static_sha256", "rgb_gripper_sha256", "ee_pos", "robot_obs", "static_grid", "gripper_grid")}


def stratum(cand: dict) -> str:
    ff = cand.get("first_failure_subtask")
    si = int(cand["subtask_index"])
    if ff is None:
        return "chain_without_failure"
    if si < int(ff):
        return "before_first_failure"
    if si == int(ff):
        return "first_failure_subtask"
    return "after_first_failure"


def oracle_invariance_check(ws_builder_inputs: dict) -> dict:
    """Scramble every oracle/failure label in sealed chains; rule-A emission must be identical."""
    from gate1b_4chain_gpu_batch import list_rule_a_candidates

    params = ws_builder_inputs["params"]
    changed_chains = 0
    mismatches = []
    for cid in ws_builder_inputs["chains"]:
        sealed = json.loads((ROOT / "outputs/gate1a_287/chains" / f"{cid}.json").read_text(encoding="utf-8"))
        base = list_rule_a_candidates(sealed, params)
        scr = copy.deepcopy(sealed)
        scr["first_failure_subtask"] = None if sealed.get("first_failure_subtask") is not None else 0
        scr["failure_mode"] = "scrambled"
        scr["true_completed_prefix_at_handoff"] = -1
        scr["true_completed_prefix_ever_oracle"] = -1
        for sub in scr["subtasks"]:
            sub["completed_by_oracle"] = not sub.get("completed_by_oracle")
            sub["oracle_any"] = not sub.get("oracle_any")
            sub["oracle_at_handoff"] = not sub.get("oracle_at_handoff")
            if isinstance(sub.get("handoff"), dict):
                sub["handoff"]["oracle_at_handoff"] = not sub["handoff"].get("oracle_at_handoff")
            for b in sub["blocks"]:
                b["oracle_last"] = not b.get("oracle_last")
                b["oracle_steps"] = [not x for x in (b.get("oracle_steps") or [])]
        other = list_rule_a_candidates(scr, params)
        strip = lambda rows: [{k: v for k, v in r.items() if k not in OFFLINE_LABEL_FIELDS} for r in rows]
        if strip(base) != strip(other):
            mismatches.append(cid)
        if [r.get("first_failure_subtask") for r in base] != [r.get("first_failure_subtask") for r in other]:
            changed_chains += 1
    return {
        "chains_tested": len(ws_builder_inputs["chains"]),
        "public_candidate_fields_mismatch_chains": mismatches,
        "offline_label_changed_chains": changed_chains,
        "scrambled_fields": [
            "first_failure_subtask", "failure_mode", "true_completed_prefix_*", "completed_by_oracle",
            "oracle_any", "oracle_at_handoff", "handoff.oracle_at_handoff", "blocks.oracle_last", "blocks.oracle_steps",
        ],
        "branch_selection": "no branch selector exists: all seven primary arms run unconditionally for every candidate",
    }


def blind_export_perturbation_check(sample_peek: dict | None) -> dict:
    """Perturb I_peek and its derivatives; the core blind_package export must be unchanged."""
    import numpy as np
    from gate1b_real_loop import blind_package

    if sample_peek is None:
        i_peek = {"static_grid": np.zeros((8, 8, 3)).tolist(), "rgb_static_sha256": "0" * 64}
        i_return = {"static_grid": np.ones((8, 8, 3)).tolist()}
    else:
        i_peek, i_return = sample_peek["I_peek"], sample_peek["I_return"]
    deriv = {"static_grid": copy.deepcopy(i_peek.get("static_grid"))}
    base = blind_package(i_peek, i_return, deriv)
    rng = np.random.default_rng(0)
    variants = []
    zero = copy.deepcopy(i_peek)
    rand = copy.deepcopy(i_peek)
    if isinstance(zero.get("static_grid"), list):
        zero["static_grid"] = np.zeros_like(np.asarray(zero["static_grid"], dtype=np.float32)).tolist()
        rand["static_grid"] = rng.random(np.asarray(rand["static_grid"]).shape).tolist()
    zero["rgb_static_sha256"] = "f" * 64
    for variant in (zero, rand):
        variants.append(blind_package(variant, i_return, {"static_grid": variant.get("static_grid")}) == base)
    return {
        "function": "gate1b_real_loop.blind_package (core Blind export constructor)",
        "perturbations": ["I_peek zeroed + hash replaced", "I_peek random"],
        "blind_output_unchanged": all(variants),
        "note": (
            "run_peek_prefix builds the Blind channel inline; that path is verified by payload isolation "
            "on every atom, not by this perturbation test. No learned selector exists to test."
        ),
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def audit_atom(L: Ledger, path: Path, entry: dict, rec: dict, pre: dict, annotations: dict, sealed: dict, ctx: dict) -> None:
    aid = path.stem
    from gate1b_directed_187 import ATOM_PROTOCOL, atom_filename, candidate_key

    L.require(rec.get("protocol") == ATOM_PROTOCOL, aid, "atom_protocol")
    L.require(path.name == atom_filename(entry), aid, "filename_identity")
    L.require(rec.get("chain_id") == entry["chain_id"], aid, "chain_identity")
    L.require(rec.get("directed_candidate_index") == entry["directed_candidate_index"], aid, "index_identity")
    cand = rec.get("candidate")
    if not isinstance(cand, dict):
        L.err(aid, "candidate_missing")
        return
    L.require(candidate_key(cand) == candidate_key(entry), aid, "candidate_key_identity")
    L.require(cand.get("directed_candidate_index") == entry["directed_candidate_index"], aid, "candidate_index_identity")
    L.require("natural_candidate_index" not in cand, aid, "natural_index_reused")
    exp = rec.get("expansion")
    if not isinstance(exp, dict) or not isinstance(exp.get("arms"), dict):
        L.err(aid, "expansion_missing")
        return
    L.require(exp.get("candidate") == cand, aid, "expansion_candidate_identity")

    prov = rec.get("run_provenance")
    if not isinstance(prov, dict):
        L.err(aid, "provenance_missing")
        return
    for key in ("source_digest_sha256", "input_digest_sha256", "workset_sha256", "diagnostic_subset_sha256"):
        L.require(prov.get(key) == pre[key], aid, f"provenance_{key}")
    for key in ("run_head_revision", "source_code_revision", "run_id", "started_utc", "completed_utc"):
        L.require(bool(prov.get(key)), aid, f"provenance_{key}_missing")
    ctx["run_heads"].add(prov.get("run_head_revision"))
    ctx["source_revisions"].add(prov.get("source_code_revision"))
    ctx["run_ids"][prov.get("run_id")] = ctx["run_ids"].get(prov.get("run_id"), 0) + 1

    arms = exp["arms"]
    selected = bool(entry["peek_and_stay_selected"])
    for arm in SEVEN:
        if arm not in arms:
            L.err(aid, "missing_primary_arm", arm=arm)
            return
    L.require((DIAG in arms) == selected, aid, "diagnostic_arm_presence")
    L.require(not (set(arms) - set(SEVEN) - {DIAG}), aid, "extra_arms", arms=sorted(arms))
    L.require(exp.get("full_chain_to_end") is None, aid, "full_chain_to_end_present")
    L.require(exp.get("primary_arm_count") == 7, aid, "primary_arm_count")
    ba = exp.get("blind_audit")
    if not isinstance(ba, dict) or "max_abs_diff" not in ba or "decision_used_oracle" not in ba or "nested_peek" not in ba:
        L.err(aid, "blind_audit_missing")
    else:
        L.require(ba["max_abs_diff"] == 0.0, aid, "blind_audit_declared_diff")
        L.require(ba["decision_used_oracle"] is False, aid, "blind_audit_oracle")
        L.require(ba["nested_peek"] is False, aid, "blind_audit_nested_peek")

    sessions = rec.get("session_evidence")
    if not isinstance(sessions, dict):
        L.err(aid, "session_evidence_missing")
        return
    for arm in ["prefix_ctx", *SEVEN, *([DIAG] if selected else [])]:
        if arm not in sessions:
            L.err(aid, "session_missing", arm=arm)
            return
        L.require(sessions[arm].get("closed") is True, aid, "session_not_closed", arm=arm)

    si = int(entry["subtask_index"])
    t0 = int(entry["t_phys"])
    rem = EP_LEN - t0
    seq = sealed["sequence"]
    has_next = si + 1 < len(seq)
    prior_steps = sum(len(b["command_bits"]) for sub in sealed["subtasks"][:si] for b in sub["blocks"])
    replay_expected = prior_steps + t0
    replay_names = [sub["name"] for sub in sealed["subtasks"][: si + 1]]
    next_name = seq[si + 1] if has_next else None
    next_lang = annotations[next_name][0] if has_next else None
    pctx = sessions["prefix_ctx"]
    L.require(pctx["env_steps"] == 0, aid, "prefix_ctx_env_steps")
    L.require(pctx["replay_steps"] == replay_expected, aid, "prefix_ctx_replay_steps")
    L.require([b["name"] for b in pctx["begin_task"]] == replay_names, aid, "prefix_ctx_tasks")

    shared = arms["shared_peek_prefix"]
    shared_exec = _peek_executed(shared, 10)
    L.require(shared_exec == (rem >= 10), aid, "shared_peek_budget_rule", remaining=rem)
    if shared_exec:
        L.require(shared.get("skipped") is False, aid, "shared_skipped_flag")
    else:
        L.require(shared.get("skipped") is True, aid, "shared_skipped_flag")
        L.require((shared.get("termination") or {}).get("termination_reason") == "peek_skipped_insufficient_budget",
                  aid, "shared_skip_reason")
        L.require(shared.get("peek_obs_files") is None, aid, "skipped_peek_has_files")
        L.require(shared.get("tcp_return_error_mm") is None, aid, "skipped_peek_has_metric")
    st = shared.get("termination") or {}
    L.require(st.get("t_det") == t0, aid, "shared_peek_t_det_advanced", got=st.get("t_det"))
    L.require(st.get("ran_next_subtask") is False, aid, "shared_ran_next")

    avail = rec.get("execution_availability")
    elig = rec.get("statistical_eligibility")
    if not isinstance(avail, dict) or not isinstance(elig, dict):
        L.err(aid, "availability_missing")
        return
    L.require(avail.get("shared_peek_executed") is shared_exec, aid, "availability_shared")
    L.require(avail.get("remaining_budget_at_candidate") == rem, aid, "availability_remaining")
    L.require(elig.get("valid_peek_treatment") is shared_exec, aid, "eligibility_valid_peek")
    L.require(elig.get("peek_perturbation_denominator") is shared_exec, aid, "eligibility_perturbation")
    L.require(elig.get("peek_causal_contrast_denominator") is shared_exec, aid, "eligibility_causal")

    ledger = exp.get("ledger")
    dledger = exp.get("diagnostic_ledger")
    if not isinstance(ledger, dict) or not isinstance(dledger, dict):
        L.err(aid, "ledger_missing")
        return
    sums = {"peek": 0, "retreat": 0, "cont": 0, "next": 0, "recovery": 0, "session": 0, "det": 0, "flower": 0}
    peek_signatures = {}
    for arm in SEVEN + ((DIAG,) if selected else ()):
        rec_arm = arms[arm]
        sess = sessions[arm]
        L.require(rec_arm.get("decision_used_oracle") is False, aid, "arm_decision_used_oracle", arm=arm)
        L.require(int(rec_arm.get("peek_used_after", 99)) <= 1, aid, "nested_peek_budget", arm=arm)
        L.require(int(rec_arm.get("repair_used_after", 99)) <= 1, aid, "extra_repair_budget", arm=arm)
        L.require(sess["replay_steps"] == replay_expected, aid, "replay_steps", arm=arm,
                  got=sess["replay_steps"], expected=replay_expected)
        tasks = sess["begin_task"]
        L.require([b["name"] for b in tasks[: si + 1]] == replay_names, aid, "replay_task_order", arm=arm)
        # Peek component
        need = 5 if arm == DIAG else 10
        if arm == "shared_peek_prefix" or arm == DIAG:
            peek = rec_arm
        elif arm in PEEK_ARMS:
            peek = rec_arm.get("peek")
        else:
            peek = None
        executed = _peek_executed(peek, need) if peek is not None else False
        if arm in PEEK_ARMS:
            L.require(executed == shared_exec, aid, "peek_arm_execution_matches_shared", arm=arm)
            L.require(int(rec_arm.get("peek_used_after", -1)) == (1 if executed else 0), aid, "peek_used_after", arm=arm)
            if not executed:
                L.require(not (peek or {}).get("peek_obs_files"), aid, "skipped_peek_has_files", arm=arm)
                L.require((peek or {}).get("tcp_return_error_mm") is None, aid, "skipped_peek_metric", arm=arm)
        elif arm not in ("shared_peek_prefix", DIAG):
            L.require(int(rec_arm.get("peek_used_after", -1)) == 0, aid, "direct_arm_peek_used", arm=arm)
        p_steps = need if executed else 0
        if executed:
            check_blind_payload(L, aid, arm, peek, stay=(arm == DIAG))
            if arm != DIAG:
                L.require(peek.get("t_det", t0) == t0, aid, "peek_advanced_t_det", arm=arm)
                peek_signatures[arm] = peek
        if arm == DIAG:
            L.require(executed == (rem >= 5), aid, "stay_budget_rule")
            L.require(rec_arm.get("detector_step_called") is False, aid, "stay_detector_called")
            L.require(rec_arm.get("diagnostic_only") is True and rec_arm.get("counts_toward_primary_seven_arms") is False,
                      aid, "stay_diagnostic_flags")
        # Repair retreat
        r_steps = 0
        if arm in ("direct_repair", "peek_repair"):
            if rec_arm.get("repair_skipped_at_limit"):
                L.require(rec_arm.get("repair_retreat_steps") == 0, aid, "repair_skipped_retreat", arm=arm)
                L.require(int(rec_arm.get("repair_used_after", -1)) == 0, aid, "repair_skipped_used", arm=arm)
            else:
                r_steps = int(rec_arm.get("repair_retreat_steps", -1))
                L.require(0 <= r_steps <= 4, aid, "repair_retreat_range", arm=arm, got=r_steps)
                L.require(int(rec_arm.get("repair_used_after", -1)) == 1, aid, "repair_used_after", arm=arm)
            L.require(rec_arm.get("repair_recovery") == rec_arm.get("repair_continuation"), aid,
                      "repair_alias_differs", arm=arm)
        # Current-subtask continuation
        cont = _cont_of(rec_arm)
        c_steps = 0
        if arm in ("direct_continue", "peek_continue", "direct_repair", "peek_repair") or (arm == DIAG and "continuation" in rec_arm):
            if cont is None:
                L.err(aid, "continuation_missing", arm=arm)
                continue
            c_steps = check_continuation_record(L, aid, f"{arm}.current", cont, t0, p_steps + r_steps)
            if arm in ("direct_repair", "peek_repair") and not rec_arm.get("repair_skipped_at_limit"):
                sums["recovery"] += min(c_steps, REPAIR_RECOVER_BUDGET)
                sums["cont"] += c_steps - min(c_steps, REPAIR_RECOVER_BUDGET)
            elif arm != DIAG:
                sums["cont"] += c_steps
            if arm != DIAG:
                sums["det"] += int(cont["detector_inferences"])
                sums["flower"] += int(cont["flower_inferences"])
        cur_steps = p_steps + r_steps + c_steps
        cur_det = t0 + 10 * (len(cont["blocks"]) if cont is not None else 0)
        L.require(int(rec_arm.get("t_phys", -1)) == t0 + cur_steps, aid, "arm_t_phys_current", arm=arm,
                  got=rec_arm.get("t_phys"), expected=t0 + cur_steps)
        L.require(int(rec_arm.get("t_phys", 999)) <= EP_LEN, aid, "arm_t_phys_le_360", arm=arm)
        L.require(int(rec_arm.get("t_det", -1)) == cur_det, aid, "arm_t_det_current", arm=arm,
                  got=rec_arm.get("t_det"), expected=cur_det)
        # Termination and next subtask
        term = rec_arm.get("termination")
        if not isinstance(term, dict) or "ran_next_subtask" not in term or "termination_reason" not in term:
            L.err(aid, "termination_missing", arm=arm)
            continue
        n_steps = 0
        if arm in LOCAL_ARMS:
            L.require(term.get("stop_mode") == "local_two_stage", aid, "stop_mode", arm=arm)
            if term["termination_reason"] == "last_subtask_handoff_stop":
                L.require(not has_next, aid, "last_subtask_stop_with_next_task", arm=arm)
            if arm in ("direct_handoff", "peek_handoff"):
                L.require(term["ran_next_subtask"] is has_next, aid, "handoff_next_rule", arm=arm)
            else:
                ended = cont is not None and cont.get("handoff") is not None
                expected_next = bool(ended and has_next and not term.get("truncated_at_360"))
                L.require(term["ran_next_subtask"] is expected_next, aid, "continue_repair_next_rule", arm=arm)
        else:
            L.require(term["ran_next_subtask"] is False, aid, "diag_or_shared_next", arm=arm)
        if term["ran_next_subtask"]:
            nxt = rec_arm.get("next_subtask")
            if not isinstance(nxt, dict):
                L.err(aid, "ran_next_without_record", arm=arm)
                continue
            n_steps = check_continuation_record(L, aid, f"{arm}.next", nxt, 0, 0)
            if nxt["blocks"]:
                L.require(nxt.get("first_detector_t_det") == 10, aid, "next_fresh_detector_clock", arm=arm)
            L.require(len(tasks) == si + 2, aid, "next_begin_task_count", arm=arm, got=len(tasks))
            if len(tasks) == si + 2:
                L.require(tasks[-1]["name"] == next_name, aid, "next_task_name", arm=arm, got=tasks[-1]["name"], expected=next_name)
                L.require(tasks[-1]["lang"] == next_lang, aid, "next_task_language", arm=arm)
                L.require(tasks[-1]["env_steps_before"] == cur_steps, aid, "next_begins_after_current", arm=arm)
            sums["next"] += n_steps
            sums["det"] += int(nxt["detector_inferences"])
            sums["flower"] += int(nxt["flower_inferences"])
            ctx["next_runs"][arm] += 1
        else:
            L.require("next_subtask" not in rec_arm, aid, "next_record_without_ran_next", arm=arm)
            L.require(len(tasks) == si + 1, aid, "unexpected_begin_task", arm=arm, got=len(tasks))
        L.require(sess["env_steps"] == cur_steps + n_steps, aid, "session_steps_vs_records", arm=arm,
                  session=sess["env_steps"], records=cur_steps + n_steps)
        if arm != DIAG:
            sums["peek"] += p_steps
            sums["retreat"] += r_steps
            sums["session"] += sess["env_steps"]
        else:
            L.require(dledger.get("env_steps_total") == sess["env_steps"], aid, "diagnostic_ledger_vs_session")
            L.require(dledger.get("env_steps_peek") == p_steps, aid, "diagnostic_ledger_peek")
    L.require(ledger.get("env_steps_total") == sums["session"], aid, "ledger_total_vs_session_steps",
              ledger=ledger.get("env_steps_total"), session=sums["session"])
    L.require(ledger.get("env_steps_peek") == sums["peek"], aid, "ledger_peek_vs_records")
    L.require(ledger.get("env_steps_repair_retreat") == sums["retreat"], aid, "ledger_retreat_vs_records")
    L.require(ledger.get("env_steps_repair_recovery") == sums["recovery"], aid, "ledger_recovery_vs_records")
    L.require(ledger.get("env_steps_normal") == sums["cont"] + sums["next"], aid, "ledger_normal_vs_records")
    L.require(ledger.get("detector_inferences") == sums["det"], aid, "ledger_detector_vs_records")
    L.require(ledger.get("flower_inferences") == sums["flower"], aid, "ledger_flower_vs_records")
    if not selected:
        L.require(dledger.get("env_steps_total") == 0, aid, "diagnostic_ledger_nonzero_without_diag")

    if entry["truncated_sequence_last_executed"]:
        for arm in ("direct_handoff", "peek_handoff"):
            if isinstance(arms[arm].get("next_subtask"), dict):
                ctx["truncated_next"][arm] += 1
                if arm == "peek_handoff":
                    ctx["truncated_next"]["peek_handoff_with_valid_peek" if shared_exec else "peek_handoff_without_peek_budget"] += 1

    if shared_exec:
        s_peek = shared
        for arm in PEEK_ARMS:
            other = peek_signatures.get(arm)
            if other is None:
                continue
            ctx["peek_refs_valid"] += 1
            for side in ("I_peek", "I_return"):
                if obs_signature(other[side]) != obs_signature(s_peek[side]):
                    L.err(aid, "peek_reference_observation_mismatch", arm=arm, side=side)
            for key in ("tcp_return_error_mm", "tcp_return_orn_error_rad", "max_block_drift_mm",
                        "max_block_orn_drift_rad", "grasp_retained", "contact_changed"):
                if other.get(key) != s_peek.get(key):
                    L.err(aid, "peek_reference_metric_mismatch", arm=arm, field=key)
        ctx["perturbation"].append({
            "atom": aid,
            "stratum": stratum(cand),
            "t_phys": t0,
            **{k: s_peek.get(k) for k in ("tcp_return_error_mm", "tcp_return_orn_error_rad", "max_block_drift_mm",
                                          "max_block_orn_drift_rad", "grasp_retained", "contact_changed",
                                          "oracle_before_peek", "oracle_at_apex", "oracle_after_return")},
        })
        for side in ("I_peek", "I_return"):
            for cam in ("rgb_static_sha256", "rgb_gripper_sha256"):
                L.require(_is_hex64((s_peek.get(side) or {}).get(cam)), aid, "peek_camera_hash_missing", side=side, cam=cam)
        cont_pc = arms["peek_continue"].get("continuation") or {}
        if int(cont_pc.get("env_steps") or 0) == 0 and int(cont_pc.get("t_phys") or 0) >= EP_LEN:
            ctx["peek_done_no_continuation"].append(aid)
    else:
        ctx["peek_unavailable"].append({
            "atom": aid,
            "directed_candidate_index": entry["directed_candidate_index"],
            "remaining_budget": rem,
            "reason": "peek_skipped_insufficient_budget",
            "peek_handoff_ran_next_subtask_without_peek": isinstance(arms["peek_handoff"].get("next_subtask"), dict),
            "unexecuted_operations": avail.get("unexecuted_operations"),
        })
    if selected and _peek_executed(arms[DIAG], 5):
        ctx["stay_chains"].add(entry["chain_id"])
        if shared_exec and arms[DIAG]["I_peek"].get("rgb_static_sha256") != shared["I_peek"].get("rgb_static_sha256"):
            ctx["stay_apex_differs_from_return_apex"].append(aid)
    ctx["strata"][stratum(cand)] = ctx["strata"].get(stratum(cand), 0) + 1

    # Observation files: re-read and compare against the last writer of each core filename.
    manifest = rec.get("peek_obs_manifest")
    if not isinstance(manifest, dict):
        L.err(aid, "peek_obs_manifest_missing")
        return
    for name in manifest:
        ctx["referenced_files"].setdefault(name, []).append(aid)
    if not shared_exec:
        L.require(not manifest or set(manifest) <= {f"{aid}_stay.npz", f"{aid}_I_peek_static.png", f"{aid}_I_peek_gripper.png"},
                  aid, "unavailable_peek_has_return_files")
    writers_peek = [a for a in ("shared_peek_prefix", "peek_handoff", "peek_continue", "peek_repair") if a in peek_signatures or (a == "shared_peek_prefix" and shared_exec)]
    last_return = peek_signatures.get("peek_repair") or (shared if shared_exec else None)
    last_apex = arms[DIAG] if selected and _peek_executed(arms[DIAG], 5) else last_return
    ctx["peek_file_checks"].append({
        "atom": aid,
        "manifest": manifest,
        "last_apex": None if last_apex is None else last_apex.get("I_peek"),
        "last_return": None if last_return is None else last_return.get("I_return"),
        "stay": arms[DIAG] if selected and _peek_executed(arms[DIAG], 5) else None,
        "writers": writers_peek,
    })


def verify_peek_files(L: Ledger, paths, ctx: dict) -> dict:
    import numpy as np
    from PIL import Image

    disk = {p.name for p in paths.peek_obs.iterdir()} if paths.peek_obs.is_dir() else set()
    referenced = set(ctx["referenced_files"])
    missing = sorted(referenced - disk)
    orphans = sorted(disk - referenced)
    dup_refs = sorted(n for n, owners in ctx["referenced_files"].items() if len(owners) > 1)
    for n in missing:
        L.err(n, "peek_obs_missing")
    for n in orphans:
        L.err(n, "peek_obs_orphan")
    for n in dup_refs:
        L.err(n, "peek_obs_referenced_by_multiple_atoms")
    corrupt = 0
    pixel_checked = 0
    npz_checked = 0
    file_sha = {}
    for item in ctx["peek_file_checks"]:
        aid = item["atom"]
        for name, info in item["manifest"].items():
            p = paths.peek_obs / name
            if not p.is_file():
                continue
            digest = sha256_file(p)
            file_sha[name] = digest
            if digest != info.get("file_sha256"):
                L.err(aid, "peek_obs_file_sha_mismatch", file=name)
            try:
                if p.suffix == ".png":
                    with Image.open(p) as img:
                        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
                    pix = sha256_bytes(np.ascontiguousarray(arr).tobytes())
                    if pix != info.get("pixel_sha256"):
                        L.err(aid, "peek_obs_pixel_sha_vs_manifest", file=name)
                    side = "I_peek" if "_I_peek_" in name else "I_return"
                    cam = "rgb_static_sha256" if name.endswith("_static.png") else "rgb_gripper_sha256"
                    ref = item["last_apex"] if side == "I_peek" else item["last_return"]
                    if ref is None or pix != ref.get(cam):
                        L.err(aid, "peek_obs_pixel_sha_vs_record", file=name)
                    pixel_checked += 1
                elif p.suffix == ".npz":
                    with np.load(p) as data:
                        if name.endswith("_stay.npz"):
                            src, side = item["stay"]["I_peek"], "I_peek"
                        else:
                            src, side = item["last_return"], "I_return"
                        for field, dtype in (("static_grid", np.float32), ("gripper_grid", np.float32), ("robot_obs", np.float64)):
                            key = f"{side}_{field}"
                            if key not in data.files or not np.array_equal(data[key].astype(dtype), np.asarray(src[field], dtype=dtype)):
                                L.err(aid, "peek_obs_npz_vs_record", file=name, key=key)
                    npz_checked += 1
                else:
                    L.err(aid, "peek_obs_unexpected_type", file=name)
            except Exception as exc:
                corrupt += 1
                L.err(aid, "peek_obs_unreadable", file=name, error=f"{type(exc).__name__}: {exc}")
    return {
        "files_on_disk": len(disk),
        "files_referenced": len(referenced),
        "missing_n": len(missing),
        "orphan_n": len(orphans),
        "corrupt_n": corrupt,
        "multiply_referenced_n": len(dup_refs),
        "png_pixel_hash_checked": pixel_checked,
        "npz_content_checked": npz_checked,
        "file_sha256": file_sha,
        "pixel_vs_file_hash_note": "pixel_sha256 = sha256 of decoded uint8 RGB array (comparable to core rgb hashes); file_sha256 = sha256 of PNG/NPZ bytes",
        "naming_note": "core writes per-atom filenames shared by all return-peek arms; on-disk content is the last writer (peek_repair, or peek_and_stay for I_peek PNGs on diagnostic atoms)",
    }


def run_audit(paths=None) -> dict:
    """Returns the audit payload; raises nothing for check failures (they land in errors)."""
    from gate1b_directed_187 import EXPECTED_COUNTS, Paths, atom_filename, build_workset, candidate_key
    from smoke_flower_calvin import load_annotations

    force_cpu_env()
    assert_no_cuda()
    paths = paths or Paths()
    L = Ledger()
    pre = json.loads(paths.cpu_precheck.read_text(encoding="utf-8"))
    if not pre.get("passed"):
        L.err("cpu_precheck", "precheck_not_passed")
    ws = build_workset()
    for key in ("workset_sha256", "diagnostic_subset_sha256", "sealed_gate_set_sha256"):
        L.require(ws[key] == pre.get(key), "workset", f"recomputed_{key}_vs_precheck")
    expect = {
        "source_digest_sha256": pre.get("source_digest_sha256"),
        "input_digest_sha256": pre.get("input_digest_sha256"),
        "workset_sha256": ws["workset_sha256"],
        "diagnostic_subset_sha256": ws["diagnostic_subset_sha256"],
    }
    annotations = load_annotations()
    by_name = {atom_filename(e): e for e in ws["candidates"]}
    natural = set(ws["natural_ids"])
    ctx = {
        "run_heads": set(), "source_revisions": set(), "run_ids": {},
        "next_runs": {a: 0 for a in LOCAL_ARMS},
        "truncated_next": {"direct_handoff": 0, "peek_handoff": 0, "peek_handoff_with_valid_peek": 0, "peek_handoff_without_peek_budget": 0},
        "peek_refs_valid": 0, "perturbation": [], "peek_unavailable": [], "peek_done_no_continuation": [],
        "stay_chains": set(), "stay_apex_differs_from_return_apex": [], "strata": {},
        "referenced_files": {}, "peek_file_checks": [],
    }
    disk_entries = sorted(paths.candidates.iterdir()) if paths.candidates.is_dir() else []
    stray = [p.name for p in disk_entries if not p.name.endswith(".json")]
    for n in stray:
        L.err(n, "stray_file_in_candidates")
    atoms = [p for p in disk_entries if p.name.endswith(".json")]
    seen_keys = set()
    seen_idx = set()
    atom_sha = {}
    local_two = 0
    chains_seen = set()
    sealed_cache = {}
    for path in atoms:
        atom_sha[path.name] = sha256_file(path)
        entry = by_name.get(path.name)
        if entry is None:
            L.err(path.stem, "atom_not_in_workset")
            continue
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            L.err(path.stem, "atom_json_invalid", error=str(exc))
            continue
        key = candidate_key(entry)
        if key in seen_keys:
            L.err(path.stem, "duplicate_key")
        seen_keys.add(key)
        seen_idx.add(entry["directed_candidate_index"])
        chains_seen.add(entry["chain_id"])
        if entry["chain_id"] in natural:
            L.err(path.stem, "natural_chain_atom")
        cid = entry["chain_id"]
        if cid not in sealed_cache:
            sealed_cache[cid] = json.loads((ROOT / "outputs/gate1a_287/chains" / f"{cid}.json").read_text(encoding="utf-8"))
        n_before = len(L.errors)
        audit_atom(L, path, entry, rec, expect, annotations, sealed_cache[cid], ctx)
        exp = rec.get("expansion") or {}
        if exp.get("full_chain_to_end") is None and all(
            ((exp.get("arms") or {}).get(a) or {}).get("termination", {}).get("stop_mode") == "local_two_stage" for a in LOCAL_ARMS
        ):
            local_two += 1
        _ = n_before
    missing_keys = sorted(set(by_name) - {p.name for p in atoms})
    for n in missing_keys:
        L.err(n, "atom_missing")
    missing_idx = sorted(set(range(len(ws["candidates"]))) - seen_idx)
    peek_files = verify_peek_files(L, paths, ctx)

    incomplete_in_peek = []
    if paths.incomplete.is_dir():
        archived = {p.name for p in paths.incomplete.rglob("*") if p.is_file()}
        disk_peek = {p.name for p in paths.peek_obs.iterdir()} if paths.peek_obs.is_dir() else set()
        incomplete_in_peek = sorted((archived - {"archive_record.json"}) & disk_peek)
        for n in incomplete_in_peek:
            L.err(n, "archived_incomplete_file_also_in_peek_obs")

    sealed_gate = json.loads(paths.sealed_gate.read_text(encoding="utf-8")) if paths.sealed_gate.is_file() else None
    if sealed_gate is None:
        L.err("sealed_match_gate", "missing")
    else:
        L.require(sealed_gate.get("passed") is True, "sealed_match_gate", "passed")
        L.require(sealed_gate.get("candidate_count") == EXPECTED_COUNTS["sealed_gate_unique_candidates"], "sealed_match_gate", "count")
        L.require(sealed_gate.get("expand_calls_during_gate") == 0, "sealed_match_gate", "expand_calls")
        gate_keys = [(r["chain_id"], r["subtask_index"], r["t_phys"]) for r in sealed_gate.get("results", [])]
        L.require(gate_keys == [(r["chain_id"], r["subtask_index"], r["t_phys"]) for r in ws["sealed_gate_set"]],
                  "sealed_match_gate", "keys_vs_workset_gate_set")
    summary = json.loads(paths.summary.read_text(encoding="utf-8")) if paths.summary.is_file() else None
    if summary is None:
        L.err("summary", "missing")
    else:
        L.require(summary.get("gate1b_directed_remaining_started") is True, "summary", "directed_started_flag")
        L.require(summary.get("gate1b_started") is False, "summary", "gate1b_started_flag")
        L.require(summary.get("gate2_started") is False, "summary", "gate2_started_flag")

    oracle = oracle_invariance_check({"params": ws["frozen"]["candidate_rule"], "chains": ws["chains_with_candidates"]})
    if oracle["public_candidate_fields_mismatch_chains"]:
        L.err("oracle_invariance", "candidate_emission_depends_on_oracle", chains=oracle["public_candidate_fields_mismatch_chains"])
    sample = None
    for item in ctx["peek_file_checks"]:
        if item["last_return"] is not None and item["last_apex"] is not None:
            sample = {"I_peek": item["last_apex"], "I_return": item["last_return"]}
            break
    blind_perturb = blind_export_perturbation_check(sample)
    if not blind_perturb["blind_output_unchanged"]:
        L.err("blind_export", "blind_package_depends_on_I_peek")

    n_valid = len(ctx["perturbation"])
    n_unavail = len(ctx["peek_unavailable"])
    expected_checks = {
        "atoms": (len(atoms), EXPECTED_COUNTS["candidates"]),
        "chains_with_atoms": (len(chains_seen), EXPECTED_COUNTS["chains_with_candidates"]),
        "shared_peek_valid": (n_valid, EXPECTED_COUNTS["shared_peek_executable"]),
        "shared_peek_unavailable": (n_unavail, EXPECTED_COUNTS["shared_peek_insufficient_budget"]),
        "peek_refs_valid": (ctx["peek_refs_valid"], EXPECTED_COUNTS["peek_reference_valid"]),
        "truncated_direct_handoff_next": (ctx["truncated_next"]["direct_handoff"], EXPECTED_COUNTS["truncated_sequence_candidates"]),
        "truncated_peek_handoff_next": (ctx["truncated_next"]["peek_handoff"], EXPECTED_COUNTS["truncated_sequence_candidates"]),
        "local_two_stage_atoms": (local_two, EXPECTED_COUNTS["candidates"]),
        "peek_and_stay_chains": (len(ctx["stay_chains"]), 30),
    }
    for name, (got, want) in expected_checks.items():
        L.require(got == want, "counts", name, got=got, expected=want)

    pert = ctx["perturbation"]
    by_stratum = {}
    for row in pert:
        by_stratum.setdefault(row["stratum"], []).append(row)

    def pstats(rows):
        return {
            "n": len(rows),
            "tcp_return_error_mm": stats([r["tcp_return_error_mm"] for r in rows]),
            "tcp_return_orn_error_rad": stats([r["tcp_return_orn_error_rad"] for r in rows]),
            "max_block_drift_mm": stats([r["max_block_drift_mm"] for r in rows]),
            "max_block_orn_drift_rad": stats([r["max_block_orn_drift_rad"] for r in rows]),
            "grasp_retained_true": sum(1 for r in rows if r["grasp_retained"] is True),
            "contact_changed_true": sum(1 for r in rows if r["contact_changed"] is True),
            "oracle_before_peek_true_offline": sum(1 for r in rows if r["oracle_before_peek"] is True),
            "oracle_at_apex_true_offline": sum(1 for r in rows if r["oracle_at_apex"] is True),
            "oracle_after_return_true_offline": sum(1 for r in rows if r["oracle_after_return"] is True),
        }

    audit_src = audit_source_digest()
    payload = {
        "protocol": AUDIT_PROTOCOL,
        "passed": not L.errors,
        "errors_n": len(L.errors),
        "errors_sample": L.errors[:100],
        "audit_source": audit_src,
        "run_source": {
            "source_digest_sha256": expect["source_digest_sha256"],
            "input_digest_sha256": expect["input_digest_sha256"],
            "source_code_revisions_in_atoms": sorted(x for x in ctx["source_revisions"] if x),
            "run_head_revisions_in_atoms": sorted(x for x in ctx["run_heads"] if x),
            "run_ids_atom_counts": ctx["run_ids"],
        },
        "gpu_touched": False,
        "cuda_initialized": False,
        "identity": {
            "atoms_on_disk": len(atoms),
            "unique_keys": len(seen_keys),
            "indices_covered": len(seen_idx),
            "index_missing": missing_idx,
            "atoms_missing": missing_keys,
            "chains_with_atoms": len(chains_seen),
            "zero_candidate_chains": ws["zero_candidate_chains"],
            "natural_chain_atoms": sum(1 for e in L.errors if e["check"] == "natural_chain_atom"),
            "stray_files": stray,
        },
        "stop_conditions": {
            "truncated_sequence_candidates": len(ws["truncated"]),
            "truncated_next_subtask": ctx["truncated_next"],
            "next_subtask_runs_by_arm": ctx["next_runs"],
            "local_two_stage_atoms": local_two,
            "full_chain_to_end_atoms": sum(1 for e in L.errors if e["check"] == "full_chain_to_end_present"),
            "next_subtask_evidence": "task name/lang from session begin_task log (proxy), fresh clock from blocks t_det/t_phys starting at 10",
        },
        "peek": {
            "shared_peek_slots": len(atoms),
            "shared_peek_valid": n_valid,
            "shared_peek_unavailable_insufficient_budget": n_unavail,
            "peek_reference_slots": 3 * len(atoms),
            "peek_reference_valid": ctx["peek_refs_valid"],
            "peek_reference_unavailable": 3 * len(atoms) - ctx["peek_refs_valid"],
            "unavailable_detail": ctx["peek_unavailable"],
            "peek_completed_but_no_current_subtask_continuation": ctx["peek_done_no_continuation"],
            "peek_and_stay_distinct_chains": len(ctx["stay_chains"]),
            "peek_and_stay_apex_differs_from_return_apex": ctx["stay_apex_differs_from_return_apex"],
            "counting_note": (
                f"{len(atoms)} is the candidate-level shared Peek slot count and {n_valid} the executed shared Peeks; "
                f"{ctx['peek_refs_valid']} are valid follow-up arm references. The core physically replays a Peek in "
                "each Peek arm for branch isolation; those replays are not counted as independent Peeks here."
            ),
            "observation_files": {k: v for k, v in peek_files.items() if k != "file_sha256"},
        },
        "blind_oracle": {
            "declared_fields": "blind_audit.max_abs_diff/decision_used_oracle/nested_peek are core declarations, checked for exact values only",
            "payload_isolation": "every executed Peek: Blind keys exact, I_peek/derivatives None, I_return equals shared return; Informed holds I_peek",
            "oracle_candidate_invariance": oracle,
            "blind_export_perturbation": blind_perturb,
            "issues_n": sum(1 for e in L.errors if "oracle" in e["check"] or "blind" in e["check"] or "nested" in e["check"]),
        },
        "clock_and_ledger": {
            "scope": (
                "per-arm session proxy step counts vs core records; t_det +10 per detector block, Peek/repair retreat/tail "
                "without detector calls; next subtask fresh clock; ledger buckets recomputed from records "
                "(repair recovery split reuses the core 30-step rule)"
            ),
            "not_audited": "ledger_quarters is cumulative core bookkeeping and is not treated as a per-arm ledger",
            "issues_n": sum(1 for e in L.errors if e["check"].startswith(("ledger", "block_", "arm_t_", "session_", "env_steps", "t_det", "t_phys", "tail"))),
        },
        "peek_perturbation": {
            "denominator": "valid candidate-level shared Peeks only",
            "all": pstats(pert),
            "by_first_failure_stratum": {k: pstats(v) for k, v in sorted(by_stratum.items())},
            "candidate_strata_counts_all_atoms": ctx["strata"],
            "no_post_hoc_reject_threshold": True,
            "interpretation": {
                "grasp_retained": "gripper logic label equal before/after; not proof the object stayed grasped",
                "contact_changed": "contact count changed; not a comparison of contact partners or locations",
                "max_block_drift_mm": "max over blocks of start-to-end displacement, not the max drift during the Peek",
                "peek_and_return": "physical return residual exists; the state is not fully restored",
                "labels": "oracle and first-failure strata are offline labels only",
            },
        },
        "sealed_match_gate": None if sealed_gate is None else {
            k: sealed_gate.get(k) for k in ("passed", "candidate_count", "expand_calls_before_gate", "expand_calls_after_gate",
                                             "expand_calls_during_gate", "matching_semantics", "scope_note")
        },
        "summary_json_sha256": None if summary is None else sha256_file(paths.summary),
        "gate1b_directed_remaining_started": True,
        "gate1b_started": False,
        "gate2_started": False,
        "stop_point": "directed187_complete_awaiting_review",
    }
    manifest = {
        "protocol": "gate1b-directed-187-candidate-sha256-manifest-v1",
        "atoms_n": len(atom_sha),
        "atoms_sha256": atom_sha,
        "peek_obs_n": len(peek_files["file_sha256"]),
        "peek_obs_file_sha256": peek_files["file_sha256"],
        "source_digest_sha256": expect["source_digest_sha256"],
        "input_digest_sha256": expect["input_digest_sha256"],
    }
    return {"payload": payload, "manifest": manifest, "errors": L.errors}


def write_summary_audited(paths=None) -> int:
    from gate1b_directed_187 import Paths

    paths = paths or Paths()
    result = run_audit(paths)
    audited = paths.out / "summary_audited.json"
    manifest = paths.out / "candidate_sha256_manifest.json"
    failed = paths.out / "summary_audit_failed.json"
    if result["errors"]:
        for stale in (audited, manifest):
            if stale.is_file():
                os.replace(stale, stale.with_name(stale.stem + ".invalidated.json"))
        write_json(failed, result["payload"])
        print(json.dumps({"passed": False, "errors_n": len(result["errors"]), "sample": result["errors"][:10], "path": str(failed)}, indent=2))
        return 1
    write_json(manifest, result["manifest"])
    write_json(audited, result["payload"])
    if failed.is_file():
        os.replace(failed, failed.with_name("summary_audit_failed.superseded.json"))
    p = result["payload"]
    print(json.dumps({
        "passed": True,
        "path": str(audited),
        "atoms": p["identity"]["atoms_on_disk"],
        "shared_peek_valid": p["peek"]["shared_peek_valid"],
        "peek_reference_valid": p["peek"]["peek_reference_valid"],
        "truncated_next": p["stop_conditions"]["truncated_next_subtask"],
        "cuda_initialized": False,
    }, indent=2))
    return 0


def self_test() -> int:
    from gate1b_directed_187 import EXPECTED_COUNTS, build_workset

    force_cpu_env()
    assert_no_cuda()
    ws = build_workset()
    assert len(ws["candidates"]) == EXPECTED_COUNTS["candidates"]
    assert len(ws["truncated"]) == EXPECTED_COUNTS["truncated_sequence_candidates"]
    assert len(ws["sealed_gate_set"]) == EXPECTED_COUNTS["sealed_gate_unique_candidates"]
    oracle = oracle_invariance_check({"params": ws["frozen"]["candidate_rule"], "chains": ws["chains_with_candidates"]})
    assert not oracle["public_candidate_fields_mismatch_chains"], oracle
    assert blind_export_perturbation_check(None)["blind_output_unchanged"]
    L = Ledger()
    check_continuation_record(L, "x", "synthetic", {
        "blocks": [{"t_det": 50, "t_phys": 60, "decision_used_oracle": False}],
        "env_steps": 10, "detector_inferences": 1, "flower_inferences": 2, "t_phys": 60, "t_det": 50,
        "decision_used_oracle": False, "nested_peek": False, "tail_physical_steps": 0,
    }, 40, 10)
    assert not L.errors, L.errors
    L2 = Ledger()
    check_continuation_record(L2, "x", "synthetic", {"blocks": [], "env_steps": 0}, 40, 0)
    assert L2.errors and L2.errors[0]["check"] == "continuation_field_missing"
    assert stats([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])["p90"] == 9.1
    assert_no_cuda()
    print(json.dumps({
        "passed": True,
        "candidates": len(ws["candidates"]),
        "truncated": len(ws["truncated"]),
        "sealed_gate": len(ws["sealed_gate_set"]),
        "oracle_invariance_chains": oracle["chains_tested"],
        "cuda_initialized": False,
    }, indent=2))
    return 0


def main(argv=None) -> int:
    force_cpu_env()
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--write-summary-audited", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    return write_summary_audited()


if __name__ == "__main__":
    raise SystemExit(main())
