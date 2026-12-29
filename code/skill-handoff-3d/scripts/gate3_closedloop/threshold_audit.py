"""Independently audit a pure threshold rollout, including incorrect handoffs."""
from __future__ import annotations

import hashlib
import math

import numpy as np


def initial_trace(raw, feat):
    vec = np.ascontiguousarray(feat, dtype=np.float32)
    if not np.isfinite(vec).all():
        raise RuntimeError("non-finite initial feature")
    return dict(rgb=dict(raw["rgb_sha256"]), feature_sha256=hashlib.sha256(vec.tobytes()).hexdigest())


def sample_trace(chunk):
    return {k: chunk[k] for k in ("chunk_idx", "seed", "noise_sha256", "action_chunk_sha256")}


def audit_threshold(record, tau):
    if (record["sealed"] is not True or record["worker_exit"] != 0 or len(record["sequence"]) != 5
            or not 1 <= len(record["subtasks"]) <= 5 or record.get("oracle_online_reads", 0)
            or record["decision_contract"]["oracle_used_for_decision"] is not False):
        raise RuntimeError("invalid threshold record")
    prefix = steps = 0
    for i, sub in enumerate(record["subtasks"]):
        blocks = sub["blocks"]
        if (i != sub["index"] or sub["name"] != record["sequence"][i] or not 1 <= len(blocks) <= 36
                or sub["t_phys"] != len(blocks) * 10 or sub["t_phys"] != sub["t_det"]
                or sub.get("repair_events") or sub.get("interventions_used", 0)
                or ("decisions" in sub and len(sub["decisions"]) != len(blocks))):
            raise RuntimeError("threshold subtask drift")
        cross = None
        for j, block in enumerate(blocks, 1):
            score = float(block["detector_score"])
            if (not math.isfinite(score) or not 0 <= score <= 1 or block["t_phys"] != j * 10
                    or block["t_det"] != block["t_phys"] or block["decision_used_oracle"]
                    or len(block["command_bits"]) != 10):
                raise RuntimeError("invalid threshold boundary")
            if cross is None and score >= tau:
                cross = j * 10
            if tau == .88 and bool(block["detector_first_trigger"]) != (cross == j * 10):
                raise RuntimeError("incorrect detector trigger")
            if "decisions" in sub:
                d = sub["decisions"][j-1]
                action = "handoff" if cross else ("timeout" if j == 36 else "continue")
                if d["kind"] != action or d["queried"] or d["t_phys"] != j * 10:
                    raise RuntimeError("non-threshold decision")
        end = sub["t_phys"]
        handoff = sub["handoff"]
        if cross is None:
            if handoff is not None or end != 360 or i + 1 != len(record["subtasks"]):
                raise RuntimeError("unexpected timeout")
        elif (cross != end or not handoff or handoff["t"] != end
              or handoff["score"] != blocks[-1]["detector_score"]
              or (i < 4 and i + 1 == len(record["subtasks"]))):
            raise RuntimeError("missed first crossing or stopped on an incorrect handoff")
        ok = bool(handoff and blocks[-1]["oracle_last"])
        if ok != sub["oracle_at_handoff"] or ok != sub.get("completed_ok_final", ok):
            raise RuntimeError("incorrect endpoint label")
        if prefix == i and ok:
            prefix += 1
        steps += end
    if steps != record["env_steps"] or prefix != record["true_completed_prefix_at_handoff"]:
        raise RuntimeError("invalid threshold totals")
    return dict(prefix=prefix, steps=steps, n_blocks=steps // 10)


def compare_prefix(rec, ref, strict=False):
    """Compare through the first actual action difference, inclusive. No score-only shortcuts."""
    if rec["chain_id"] != ref["chain_id"] or rec["sequence"] != ref["sequence"]:
        raise RuntimeError("wrong reference pairing")
    peak, n = 0., 0
    for i, sub in enumerate(ref["subtasks"]):
        if i >= len(rec["subtasks"]):
            raise RuntimeError("chain truncated before a policy difference")
        other = rec["subtasks"][i]
        for key in ("initial", "index", "name", "lang"):
            if other[key] != sub[key]:
                raise RuntimeError(f"{key} mismatch before first decision difference at s{i}")
        for j, b in enumerate(sub["blocks"]):
            if j >= len(other["blocks"]):
                raise RuntimeError("subtask truncated before a policy difference")
            a = other["blocks"][j]
            n += 1
            for key in ("t_phys", "t_det", "sample", "command_bits", "rgb_static_sha256", "rgb_gripper_sha256",
                        "oracle_last", "detector_first_trigger"):
                if a[key] != b[key]:
                    raise RuntimeError(f"unexplained {key} mismatch at s{i} t{b['t_phys']}")
            for key in ("detector_score", "tcp_pos", "tcp_orn", "delta_tcp_pos_prev_m", "delta_tcp_orn_prev_rad",
                        "static_grid_l1_start", "static_grid_l1_prev", "gripper_grid_l1_start", "gripper_grid_l1_prev"):
                x, y = a[key], b[key]
                if x is None and y is None:
                    continue
                if x is None or y is None or np.shape(x) != np.shape(y):
                    raise RuntimeError(f"{key} shape or null mismatch")
                delta = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
                if not math.isfinite(delta) or delta > 1e-6:
                    raise RuntimeError(f"{key} delta {delta} at s{i} t{b['t_phys']}")
                peak = max(peak, delta)
            expected = "handoff" if b["detector_score"] >= .88 else ("timeout" if b["t_phys"] == 360 else "continue")
            if "decisions" in other:
                d = other["decisions"][j]
                if d["t_phys"] != a["t_phys"] or d["score"] != a["detector_score"]:
                    raise RuntimeError("decision clock or score drift")
                if d["kind"] != expected:
                    if strict or d["kind"] not in ("handoff", "continue", "repair", "timeout"):
                        raise RuntimeError(f"unexpected decision difference s{i} t{b['t_phys']}")
                    return dict(passed=True, blocks=n, max_abs_diff=peak, full=False,
                                divergence=dict(index=i, t=b["t_phys"], baseline=expected, arm=d["kind"]))
        if len(other["blocks"]) != len(sub["blocks"]):
            raise RuntimeError("extra blocks before divergence")
    from gate3_closedloop.runtime import compare_alignment
    check = compare_alignment(rec, ref)
    if not check["passed"]:
        raise RuntimeError(f"inconsistent undiverged trajectory: {check}")
    return dict(passed=True, blocks=n, max_abs_diff=peak, full=True, divergence=None)


def compare_repeat(got, prior):
    """Two- vs four-worker LR repeat, including repair and all queried probabilities."""
    from gate3_closedloop.runtime import compare_alignment
    check = compare_alignment(got, prior)
    if not check["passed"]:
        raise RuntimeError(f"LR smoke did not repeat: {check}")
    for a, b in zip(got["subtasks"], prior["subtasks"]):
        # Decision.legal_arms is an ordered tuple in memory, and a list after JSON round-trip.
        # Normalize only this representation. Preserve order, scores and every other field exactly.
        da, db = [[dict(d, legal_arms=list(d["legal_arms"])) for d in s["decisions"]] for s in (a, b)]
        if da != db:
            raise RuntimeError("LR nonrepeatable decisions")
        for field in ("initial", "repair_events", "handoff"):
            if a[field] != b[field]:
                raise RuntimeError(f"LR nonrepeatable {field}")
        if any(x["sample"] != y["sample"] for x, y in zip(a["blocks"], b["blocks"])):
            raise RuntimeError("LR noise or action mismatch")
    return check
