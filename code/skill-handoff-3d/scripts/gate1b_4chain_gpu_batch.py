#!/usr/bin/env python3
"""Gate 1B four-chain GPU batch body (imported by gate1b_4chain_gpu_prep).

Must only run under an authorized --gpu --confirm-gpu3-4chain invocation.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
OUT = ROOT / "outputs/gate1b_4chain_gpu"
CHAINS_OUT = OUT / "chains"
SUMMARY = OUT / "summary.json"
SEALED_GATE = OUT / "sealed_match_gpu.json"
FROZEN_MODEL = ROOT / "outputs/calib_200_299/detector_v2/model_ens3.pt"
EXPECTED_UUID = "GPU-942a66be-30dd-0550-04cc-821da746d285"
EXPECTED_PCI = "00000000:5A:00.0"
LP = "4"

from gate1b_engineering_batch import (
    DIAGNOSTIC_ARM,
    SEVEN_ARMS,
    annotate_after_first_failure,
    emit_and_keep_candidates,
)

# Arms that override a baseline handoff at t_cand and continue the current subtask.
REARM_AFTER_OVERRIDE_ARMS = frozenset({
    "direct_continue", "peek_continue", "direct_repair", "peek_repair", "peek_and_stay",
})
from gate1b_real_loop import (
    BranchBudget,
    BranchDetector,
    BranchPolicyState,
    DualClock,
    FlowerPolicy,
    REPAIR_DELTA_XYZ,
    REPAIR_RECOVER_BUDGET,
    REPAIR_RETREAT_STEPS,
    SharedDetectorBundle,
    build_subtask_prefix_ctx,
    fork_prefix_ctx,
    make_relative,
    replay_to_candidate,
    rgb_sha256_from_raw,
    run_peek_prefix,
    terminate_local_two_stage,
    verify_sealed_match_detector_on_session,
    verify_sealed_match_on_gpu,
)

# Module-level counter for sealed-gate unit tests (expand calls after gate).
_EXPAND_CALLS = 0


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_gpu3_identity() -> dict:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be '3', got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    if os.environ.get("SKILL3D_GPU_INDEX") != "3":
        raise RuntimeError("SKILL3D_GPU_INDEX must be 3")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA device (physical GPU 3 remapped to cuda:0)")
    raw = subprocess.check_output(
        [
            "nvidia-smi", "--id=3",
            "--query-gpu=uuid,pci.bus_id,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, pci, used, free, util = [p.strip() for p in raw.split(",")]
    identity = {
        "uuid": uuid,
        "pci_bus_id": pci,
        "memory_used_mib": int(used),
        "memory_free_mib": int(free),
        "utilization_gpu_percent": int(util),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "skill3d_gpu_index": os.environ.get("SKILL3D_GPU_INDEX"),
    }
    if identity["uuid"] != EXPECTED_UUID or identity["pci_bus_id"] != EXPECTED_PCI:
        raise RuntimeError(f"physical GPU identity mismatch: {identity}")
    return identity


def _subtask_meta_for_annotation(sealed: dict) -> list[dict]:
    """Offline-only failure stratification labels derived from Gate 1A sealed fields."""
    first_failure = sealed.get("first_failure_subtask")
    metas = []
    for subtask in sealed["subtasks"]:
        idx = int(subtask["index"])
        if first_failure is None:
            baseline_valid = True
            failed = False
        else:
            ff = int(first_failure)
            baseline_valid = idx <= ff
            failed = idx == ff
        metas.append({
            "index": idx,
            "baseline_prefix_valid_before_subtask": bool(baseline_valid),
            "failed": bool(failed),
        })
    return metas


def list_rule_a_candidates(sealed: dict, params: dict) -> list[dict]:
    """Rule A + hard_cap_2_causal keeps, with offline after_first_failure labels only."""
    kept_by_subtask = []
    for subtask in sealed["subtasks"]:
        features = []
        for block in subtask["blocks"]:
            tcp = block.get("delta_tcp_pos_prev_m")
            tcp_n = 0.0 if tcp is None else float(np.linalg.norm(np.asarray(tcp, dtype=np.float64)))
            vis = float(block.get("static_grid_l1_prev") or 0.0) + float(block.get("gripper_grid_l1_prev") or 0.0)
            features.append({
                "t_phys": int(block["t_phys"]),
                "t_det": int(block["t_det"]),
                "t": int(block["t_det"]),
                "score": float(block["detector_score"]),
                "tcp": tcp_n,
                "vis": vis,
            })
        handoff_t = None if subtask.get("handoff") is None else int(subtask["handoff"]["t"])
        kept = emit_and_keep_candidates(features, params, handoff_t)["candidate_kept"]
        rows = []
        for cand in kept:
            item = dict(cand)
            item["subtask_index"] = int(subtask["index"])
            rows.append(item)
        kept_by_subtask.append(rows)
    annotated = annotate_after_first_failure(_subtask_meta_for_annotation(sealed), kept_by_subtask)
    post_n = int(annotated["post_failure_candidate_count"])
    out = []
    for cand in annotated["candidates"]:
        item = dict(cand)
        item["post_failure_candidate_count"] = post_n
        # Explicit offline-only marker: these fields must never enter runtime decisions.
        item["offline_after_first_failure_label_only"] = True
        out.append(item)
    return out


def _oracle_at_handoff(cont: dict) -> bool | None:
    if not cont or not cont.get("handoff"):
        return None
    for block in reversed(cont.get("blocks") or []):
        if block.get("detector_first_trigger"):
            return bool(block.get("oracle_last"))
    blocks = cont.get("blocks") or []
    if not blocks:
        return None
    return bool(blocks[-1].get("oracle_last"))


def _continuation_record(cont: dict) -> dict:
    """Preserve full blocks/handoff for offline completion audits."""
    out = {
        "blocks": cont.get("blocks") or [],
        "handoff": cont.get("handoff"),
        "oracle_at_handoff": _oracle_at_handoff(cont),
        "t_phys": cont.get("t_phys"),
        "t_det": cont.get("t_det"),
        "env_steps": cont.get("env_steps"),
        "flower_inferences": cont.get("flower_inferences"),
        "detector_inferences": cont.get("detector_inferences"),
        "truncated_by_360": cont.get("truncated_by_360"),
        "tail_physical_steps": cont.get("tail_physical_steps"),
        "first_detector_t_det": cont.get("first_detector_t_det"),
        "decision_used_oracle": cont.get("decision_used_oracle", False),
        "nested_peek": cont.get("nested_peek", False),
        "env_step_bucket": cont.get("env_step_bucket"),
    }
    return out


def prepare_branch_detector(detector_bundle: SharedDetectorBundle, prefix: dict, arm: str) -> tuple[BranchDetector, bool]:
    """Inject prefix rows; rearm triggered for continue/repair/stay override arms."""
    detector = detector_bundle.make_branch()
    detector.inject_prefix(prefix["detector_prefix_rows"], prefix["triggered"])
    rearmed = False
    if arm in REARM_AFTER_OVERRIDE_ARMS:
        detector.rearm_trigger()
        rearmed = True
    return detector, rearmed


def expand_seven_arms_stub(cand: dict, n_subtasks: int = 5) -> dict:
    """Pure-CPU structural expansion for unit tests (no Mesa/FLOWER)."""
    arms = {}
    t0 = int(cand.get("t_phys", 40))
    for arm in list(SEVEN_ARMS) + [DIAGNOSTIC_ARM]:
        clock = DualClock(t_phys=t0, t_det=t0)
        budget = BranchBudget()
        record = {
            "arm": arm,
            "peek_used_before": budget.peek_used,
            "repair_used_before": budget.repair_used,
            "decision_used_oracle": False,
        }
        if arm == "shared_peek_prefix":
            if clock.remaining() < 10:
                record["termination"] = {
                    "termination_reason": "peek_skipped_insufficient_budget",
                    "ran_next_subtask": False,
                }
            else:
                clock.t_phys += 10
                budget.peek_used += 1
                record["physical_steps"] = 10
                record["termination"] = {
                    "termination_reason": "shared_prefix_complete",
                    "ran_next_subtask": False,
                }
        elif arm == DIAGNOSTIC_ARM:
            clock.t_phys += 5
            record["physical_steps"] = 5
            record["diagnostic_only"] = True
            record["counts_toward_primary_seven_arms"] = False
            record["termination"] = {
                "termination_reason": "peek_and_stay_apex",
                "ran_next_subtask": False,
            }
        elif arm in {"direct_handoff", "peek_handoff"}:
            if arm == "peek_handoff":
                clock.t_phys += 10
                budget.peek_used += 1
            record["termination"] = terminate_local_two_stage(
                arm, int(cand.get("subtask_index", 0)), n_subtasks, True, clock.t_phys, False,
            )
        elif arm in {"direct_repair", "peek_repair"}:
            if arm == "peek_repair":
                clock.t_phys += 10
                budget.peek_used += 1
            clock.t_phys += REPAIR_RETREAT_STEPS
            budget.repair_used += 1
            while clock.remaining() >= 10 and clock.t_phys < t0 + 80:
                clock.t_phys += 10
                clock.t_det += 10
            if clock.remaining() > 0 and clock.remaining() < 10:
                clock.add_tail_if_needed()
            record["termination"] = terminate_local_two_stage(
                arm, int(cand.get("subtask_index", 0)), n_subtasks, False, clock.t_phys, clock.truncated_by_360,
            )
        else:
            if arm.startswith("peek_"):
                clock.t_phys += 10
                budget.peek_used += 1
            while not clock.at_limit() and clock.t_phys < t0 + 40:
                if clock.remaining() < 10:
                    clock.add_tail_if_needed()
                    break
                clock.t_phys += 10
                clock.t_det += 10
            record["termination"] = terminate_local_two_stage(
                arm, int(cand.get("subtask_index", 0)), n_subtasks, False, clock.t_phys, clock.truncated_by_360,
            )
        record["t_phys"] = clock.t_phys
        record["t_det"] = clock.t_det
        record["truncated_by_360"] = clock.truncated_by_360
        record["tail_physical_steps"] = clock.tail_physical_steps
        record["peek_used_after"] = budget.peek_used
        record["repair_used_after"] = budget.repair_used
        arms[arm] = record
    return {
        "arms": arms,
        "primary_arm_count": 7,
        "diagnostic_arm": DIAGNOSTIC_ARM,
        "candidate": cand,
        "stop_mode": "local_two_stage",
    }


def run_autonomous_fresh_subtask(
    session,
    policy: FlowerPolicy,
    detector: BranchDetector,
    official,
    lang: str,
    chain_id: str,
    subtask_idx: int,
    clock: DualClock,
    stop_on_handoff: bool = True,
) -> dict:
    """New subtask at t=0: begin_task already called; reset detector + policy chunk 0."""
    from gate1a_287 import grids, robot_from_raw

    detector.reset()
    state = BranchPolicyState(chain_id)
    state.begin(subtask_idx)
    policy.reset_branch(state)
    raw = session.observe(True)
    obs = policy.preprocess(raw, official)
    feat0, actions, _chunk = policy.encode_then_sample(state, obs, {"lang_text": lang}, sample=True)
    robot0 = robot_from_raw(raw)
    initial_grids = grids(raw)
    return _run_autonomous_loop(
        session, policy, detector, official, lang, subtask_idx, clock,
        state=state, feat0=feat0, robot0=robot0, initial_grids=initial_grids,
        previous_feat=None, previous_grids=None, actions=actions,
        stop_on_handoff=stop_on_handoff, max_physical_steps=None,
        env_step_bucket="normal",
        entrance_flower_inferences=1,
    )


def run_autonomous_from_prefix(
    session,
    policy: FlowerPolicy,
    detector: BranchDetector,
    official,
    lang: str,
    subtask_idx: int,
    clock: DualClock,
    prefix_ctx: dict,
    stop_on_handoff: bool = True,
    max_physical_steps: int | None = None,
    env_step_bucket: str = "normal",
    reset_action_cache: bool = False,
    repair_recovery_budget: int | None = None,
) -> dict:
    """Mid-subtask continuation from t_cand using forked prefix context (no detector reset).

    reset_action_cache=True: one model.reset(), observe current scene, resample actions.
    chunk_idx is never rewound (monotonic). Detector rows / start_obs remain intact.
    repair_recovery_budget: first N physical steps count as repair_recovery, rest as normal,
    in one continuous loop (previous_feat/grids never snap back to t_cand).
    """
    state = prefix_ctx["policy_state"].fork()
    state.subtask_idx = int(subtask_idx)
    chunk_before = int(state.chunk_idx)
    entrance_flower = 0
    if clock.at_limit() or clock.remaining() <= 0:
        return {
            "blocks": [],
            "handoff": None,
            "flower_inferences": 0,
            "detector_inferences": 0,
            "env_steps": 0,
            "env_steps_repair_recovery": 0,
            "env_steps_normal": 0,
            "env_step_bucket": env_step_bucket if repair_recovery_budget is None else "mixed_repair_continue",
            "t_phys": clock.t_phys,
            "t_det": clock.t_det,
            "first_detector_t_det": None,
            "truncated_by_360": bool(clock.truncated_by_360 or clock.at_limit()),
            "tail_physical_steps": clock.tail_physical_steps,
            "decision_used_oracle": False,
            "nested_peek": False,
            "skipped_at_limit": True,
            "chunk_idx_start": chunk_before,
            "chunk_idx_end": chunk_before,
        }
    if reset_action_cache:
        policy.reset_branch(state)
        if int(state.chunk_idx) != chunk_before:
            raise RuntimeError("reset_branch must not rewind or advance chunk_idx")
        raw = session.observe(True)
        obs = policy.preprocess(raw, official)
        _feat, actions, _chunk = policy.encode_then_sample(
            state, obs, {"lang_text": lang}, sample=True,
        )
        entrance_flower = 1
        if int(state.chunk_idx) != chunk_before + 1:
            raise RuntimeError("chunk_idx must advance exactly +1 after resample")
    else:
        actions = None if prefix_ctx.get("next_actions") is None else np.array(prefix_ctx["next_actions"], copy=True)
        if actions is None:
            raise RuntimeError("prefix_ctx missing next_actions for mid-continuation")
    return _run_autonomous_loop(
        session, policy, detector, official, lang, subtask_idx, clock,
        state=state,
        feat0=prefix_ctx["feat0"],
        robot0=prefix_ctx["robot0"],
        initial_grids=prefix_ctx["initial_grids"],
        previous_feat=prefix_ctx["previous_feat"],
        previous_grids=prefix_ctx["previous_grids"],
        actions=actions,
        stop_on_handoff=stop_on_handoff,
        max_physical_steps=max_physical_steps,
        env_step_bucket=env_step_bucket,
        entrance_flower_inferences=entrance_flower,
        repair_recovery_budget=repair_recovery_budget,
        chunk_idx_start=chunk_before,
    )


def _run_autonomous_loop(
    session,
    policy: FlowerPolicy,
    detector: BranchDetector,
    official,
    lang: str,
    subtask_idx: int,
    clock: DualClock,
    *,
    state: BranchPolicyState,
    feat0,
    robot0,
    initial_grids,
    previous_feat,
    previous_grids,
    actions,
    stop_on_handoff: bool,
    max_physical_steps: int | None,
    env_step_bucket: str,
    entrance_flower_inferences: int = 0,
    repair_recovery_budget: int | None = None,
    chunk_idx_start: int | None = None,
) -> dict:
    from skill_handoff_3d.env_action import command_bits, env_command
    from gate1a_287 import boundary_feature, grids, robot_from_raw

    blocks = []
    handoff = None
    flower_inferences = int(entrance_flower_inferences)
    detector_inferences = 0
    env_steps = 0
    steps_budget_left = None if max_physical_steps is None else int(max_physical_steps)
    first_det_t = None
    model_resets = 1 if entrance_flower_inferences else 0
    prev_feat_at_block = []  # audit: previous_feat identity per new block

    while not clock.at_limit():
        if steps_budget_left is not None and steps_budget_left <= 0:
            break
        rem = clock.remaining()
        if rem < 10:
            # 360 tail: execute remaining actions[0..rem-1] in order (no XYZ-zero hold).
            n = rem if steps_budget_left is None else min(rem, steps_budget_left)
            oracle_steps = []
            for i in range(n):
                command = env_command(actions[i])
                raw = session.step(command, include_images=True, timeout=300)
                oracle_steps.append(bool(raw.get("oracle")))
                clock.t_phys += 1
                env_steps += 1
            clock.tail_physical_steps += n
            clock.truncated_by_360 = True
            break
        if steps_budget_left is not None and steps_budget_left < 10:
            n = int(steps_budget_left)
            for i in range(n):
                command = env_command(actions[i])
                session.step(command, include_images=True, timeout=300)
                clock.t_phys += 1
                env_steps += 1
                steps_budget_left -= 1
            break
        block_steps = 10
        command_bits_list = []
        oracle_steps = []
        for i in range(block_steps):
            command = env_command(actions[i])
            raw = session.step(command, include_images=True, timeout=300)
            command_bits_list.append(command_bits(command))
            oracle_steps.append(bool(raw.get("oracle")))
            clock.t_phys += 1
            env_steps += 1
            if steps_budget_left is not None:
                steps_budget_left -= 1
        clock.t_det += 10
        if first_det_t is None:
            first_det_t = clock.t_det
        # Record which previous_feat this boundary used (for continuity audits).
        prev_feat_at_block.append({
            "t_det": clock.t_det,
            "previous_feat_is_none": previous_feat is None,
            "previous_feat_sha256": None if previous_feat is None else hashlib.sha256(
                np.ascontiguousarray(previous_feat, dtype=np.float32).tobytes()
            ).hexdigest(),
        })
        need_sample = not clock.at_limit() and (steps_budget_left is None or steps_budget_left >= 10)
        obs = policy.preprocess(raw, official)
        feat, next_actions, _next_chunk = policy.encode_then_sample(
            state, obs, {"lang_text": lang}, sample=need_sample,
        )
        flower_inferences += 1
        robot = robot_from_raw(raw)
        current_grids = grids(raw)
        feature = boundary_feature(
            subtask_idx, clock.t_det, feat, feat0, previous_feat, robot, robot0,
            command_bits_list, 0.0, lang, raw, initial_grids, previous_grids,
        )
        pred = detector.step_public(feature, clock.t_phys)
        detector_inferences += 1
        blocks.append({
            "t_phys": clock.t_phys,
            "t_det": clock.t_det,
            "detector_score": pred["score"],
            "detector_first_trigger": pred["first_trigger"],
            "oracle_last": bool(oracle_steps[-1]),
            "oracle_any": bool(any(oracle_steps)),
            "oracle_steps": [bool(x) for x in oracle_steps],
            "decision_used_oracle": False,
            "rgb_static_sha256": rgb_sha256_from_raw(raw, "rgb_static"),
            "rgb_gripper_sha256": rgb_sha256_from_raw(raw, "rgb_gripper"),
            "chunk_idx_after_block": int(state.chunk_idx),
        })
        if stop_on_handoff and pred["first_trigger"]:
            handoff = {"t": clock.t_det, "score": pred["score"]}
            break
        if clock.at_limit():
            break
        previous_feat = feat
        previous_grids = current_grids
        if next_actions is None:
            break
        actions = next_actions

    if repair_recovery_budget is not None:
        rec_steps = min(int(env_steps), int(repair_recovery_budget))
        norm_steps = max(0, int(env_steps) - int(repair_recovery_budget))
        bucket = "mixed_repair_continue"
    elif env_step_bucket == "repair_recovery":
        rec_steps = int(env_steps)
        norm_steps = 0
        bucket = env_step_bucket
    elif env_step_bucket == "normal":
        rec_steps = 0
        norm_steps = int(env_steps)
        bucket = env_step_bucket
    else:
        rec_steps = 0
        norm_steps = 0
        bucket = env_step_bucket

    return {
        "blocks": blocks,
        "handoff": handoff,
        "flower_inferences": flower_inferences,
        "detector_inferences": detector_inferences,
        "env_steps": env_steps,
        "env_steps_repair_recovery": rec_steps,
        "env_steps_normal": norm_steps,
        "env_step_bucket": bucket,
        "t_phys": clock.t_phys,
        "t_det": clock.t_det,
        "first_detector_t_det": first_det_t,
        "truncated_by_360": clock.truncated_by_360,
        "tail_physical_steps": clock.tail_physical_steps,
        "decision_used_oracle": False,
        "nested_peek": False,
        "model_resets": model_resets,
        "chunk_idx_start": chunk_idx_start if chunk_idx_start is not None else None,
        "chunk_idx_end": int(state.chunk_idx),
        "previous_feat_audit": prev_feat_at_block,
    }


# Back-compat name used by older call sites / tests.
run_autonomous_until = run_autonomous_fresh_subtask


def _empty_ledger() -> dict:
    return {
        "env_steps_normal": 0,
        "env_steps_peek": 0,
        "env_steps_repair_retreat": 0,
        "env_steps_repair_recovery": 0,
        "env_steps_total": 0,
        "flower_inferences": 0,
        "detector_inferences": 0,
    }


def _add_ledger(ledger: dict, cont: dict) -> None:
    bucket = cont.get("env_step_bucket", "normal")
    if bucket == "mixed_repair_continue":
        ledger["env_steps_repair_recovery"] += int(cont.get("env_steps_repair_recovery") or 0)
        ledger["env_steps_normal"] += int(cont.get("env_steps_normal") or 0)
    else:
        key = {
            "normal": "env_steps_normal",
            "peek": "env_steps_peek",
            "repair_retreat": "env_steps_repair_retreat",
            "repair_recovery": "env_steps_repair_recovery",
        }[bucket]
        if bucket == "repair_recovery" and cont.get("env_steps_repair_recovery") is not None:
            ledger[key] += int(cont["env_steps_repair_recovery"])
        elif bucket == "normal" and cont.get("env_steps_normal") is not None and cont.get("env_steps_repair_recovery") == 0:
            ledger[key] += int(cont.get("env_steps_normal") or cont.get("env_steps") or 0)
        else:
            ledger[key] += int(cont.get("env_steps") or 0)
    ledger["flower_inferences"] += int(cont.get("flower_inferences") or 0)
    ledger["detector_inferences"] += int(cont.get("detector_inferences") or 0)


def _assert_ledger(ledger: dict) -> None:
    total = (
        ledger["env_steps_normal"]
        + ledger["env_steps_peek"]
        + ledger["env_steps_repair_retreat"]
        + ledger["env_steps_repair_recovery"]
    )
    if int(ledger["env_steps_total"]) != int(total):
        raise RuntimeError(f"ledger total mismatch: {ledger}")


def sequence_task_spec(sealed: dict, annotations: dict, index: int) -> dict:
    """Resolve a task from the original chain sequence + annotation language.

    Gate 1A sealed["subtasks"] only covers the executed prefix. Local two-stage
    continuation must look up later skills from sealed["sequence"] and load_annotations().
    """
    sequence = sealed.get("sequence") or []
    idx = int(index)
    if idx < 0 or idx >= len(sequence):
        raise RuntimeError(
            f"sequence index {idx} out of range for chain={sealed.get('chain_id')} "
            f"len(sequence)={len(sequence)}"
        )
    name = sequence[idx]
    if name not in annotations:
        raise RuntimeError(f"annotation missing for task {name!r} (chain={sealed.get('chain_id')})")
    langs = annotations[name]
    if not langs:
        raise RuntimeError(f"empty annotation languages for task {name!r}")
    lang = langs[0]
    return {"index": idx, "name": name, "lang": lang}


def is_truncated_sequence_last_executed(sealed: dict, subtask_index: int) -> bool:
    """Affected iff last executed sealed subtask but original sequence still continues."""
    si = int(subtask_index)
    return si + 1 == len(sealed["subtasks"]) and si + 1 < len(sealed["sequence"])


def _run_next_subtask_if_needed(
    term, session, sealed, sub_i, policy, detector_bundle, official, ledger, annotations,
):
    if not term.get("ran_next_subtask"):
        return None
    if annotations is None:
        raise RuntimeError("annotations required to run next sequence task")
    if sub_i + 1 >= len(sealed["sequence"]):
        raise RuntimeError("ran_next_subtask=True but no next sequence task exists")
    next_spec = sequence_task_spec(sealed, annotations, sub_i + 1)
    session.begin_task(next_spec["name"], next_spec["lang"])
    clock_next = DualClock(t_phys=0, t_det=0)
    det2 = detector_bundle.make_branch()
    cont = run_autonomous_fresh_subtask(
        session, policy, det2, official, next_spec["lang"], sealed["chain_id"],
        int(next_spec["index"]), clock_next, stop_on_handoff=True,
    )
    cont = dict(cont)
    cont["sequence_task"] = next_spec
    _add_ledger(ledger, cont)
    return cont


def expand_candidate_real(
    session_factory,
    reset_state,
    sealed,
    cand,
    policy: FlowerPolicy,
    official,
    flower_lock: threading.Lock,
    measure_full_chain: bool,
    detector_bundle: SharedDetectorBundle | None = None,
    include_peek_and_stay: bool = True,
    peek_obs_dir: Path | None = None,
    annotations: dict | None = None,
) -> dict:
    global _EXPAND_CALLS
    _EXPAND_CALLS += 1
    if detector_bundle is None:
        detector_bundle = SharedDetectorBundle(FROZEN_MODEL, device=policy.device, forward_lock=flower_lock)
    if annotations is None:
        from smoke_flower_calvin import load_annotations
        annotations = load_annotations()

    arms = {}
    ledger = _empty_ledger()
    diagnostic_ledger = _empty_ledger()
    # Local two-stage stop semantics use the full original skill sequence length.
    n_sub = len(sealed["sequence"])
    sub_i = int(cand["subtask_index"])
    t_cand = int(cand["t_phys"])
    if sub_i < 0 or sub_i >= len(sealed["subtasks"]):
        raise RuntimeError(
            f"candidate subtask_index={sub_i} outside sealed subtasks "
            f"(n={len(sealed['subtasks'])}) chain={sealed.get('chain_id')}"
        )
    if sub_i >= len(sealed["sequence"]):
        raise RuntimeError(
            f"candidate subtask_index={sub_i} outside sequence "
            f"(n={len(sealed['sequence'])}) chain={sealed.get('chain_id')}"
        )
    current = sealed["subtasks"][sub_i]
    atom_id = f"{sealed['chain_id']}_s{sub_i}_t{t_cand}"

    # Build read-only prefix context once (t=0 .. t_cand), then fork per arm.
    ctx_session = session_factory()
    try:
        ctx_session.reset(*reset_state[:2])
        prefix_template = build_subtask_prefix_ctx(
            ctx_session, policy, detector_bundle.make_branch(), official, sealed, sub_i, t_cand, skip_render=True,
        )
    finally:
        ctx_session.close()

    def boot_to_candidate(skip_render: bool):
        session = session_factory()
        session.reset(*reset_state[:2])
        replay = replay_to_candidate(session, sealed, sub_i, t_cand, skip_render=skip_render)
        return session, replay

    def _peek(session, clock, budget, gripper_sign, stay: bool):
        return run_peek_prefix(
            session, clock, budget, gripper_sign, stay=stay,
            policy=policy, official=official, lang=current["lang"],
            peek_obs_dir=peek_obs_dir, atom_id=atom_id, arm_tag=("stay" if stay else "return"),
        )

    arms_to_run = list(SEVEN_ARMS) + ([DIAGNOSTIC_ARM] if include_peek_and_stay else [])
    for arm in arms_to_run:
        started = time.perf_counter()
        session, replay = boot_to_candidate(skip_render=True)
        try:
            clock = DualClock(t_phys=t_cand, t_det=t_cand)
            budget = BranchBudget()
            prefix = fork_prefix_ctx(prefix_template)
            detector, rearmed = prepare_branch_detector(detector_bundle, prefix, arm)
            gripper_sign = float(prefix["gripper_sign"])
            record = {
                "arm": arm,
                "peek_used_before": 0,
                "repair_used_before": 0,
                "prefix_rgb_static_sha256": replay["audit"]["candidate_subtask"]["rgb_static_sha256"],
                "prefix_rgb_aligned": True,
                "decision_used_oracle": False,
                "prefix_next_chunk_idx": prefix["next_chunk_idx"],
                "prefix_detector_rows": len(prefix["detector_prefix_rows"]),
                "prefix_triggered_before_rearm": bool(prefix["triggered"]),
                "rearmed_after_override": bool(rearmed),
                "detector_triggered_at_branch_start": bool(detector.triggered),
            }
            if arm == "shared_peek_prefix":
                peek = _peek(session, clock, budget, gripper_sign, stay=False)
                record.update({k: peek.get(k) for k in (
                    "physical_steps", "I_peek", "I_return", "tcp_return_error_mm",
                    "tcp_return_orn_error_rad", "max_block_drift_mm", "max_block_orn_drift_rad",
                    "grasp_retained", "contact_changed",
                    "oracle_before_peek", "oracle_at_apex", "oracle_after_return",
                    "blind", "informed", "skipped", "peek_obs_files",
                )})
                ledger["env_steps_peek"] += int(peek.get("physical_steps") or 0)
                record["termination"] = {
                    "termination_reason": (
                        "shared_prefix_complete" if not peek.get("skipped") else peek.get("reason")
                    ),
                    "ran_next_subtask": False,
                    "truncated_at_360": clock.truncated_by_360,
                    "t_phys": clock.t_phys,
                    "t_det": clock.t_det,
                }
            elif arm == DIAGNOSTIC_ARM:
                peek = _peek(session, clock, budget, gripper_sign, stay=True)
                record.update(peek)
                record["diagnostic_only"] = True
                record["counts_toward_primary_seven_arms"] = False
                diagnostic_ledger["env_steps_peek"] += int(peek.get("physical_steps") or 0)
                if not peek.get("skipped") and not clock.at_limit():
                    cont = run_autonomous_from_prefix(
                        session, policy, detector, official, current["lang"], sub_i, clock, prefix,
                        stop_on_handoff=True,
                        reset_action_cache=True,
                    )
                    if cont.get("first_detector_t_det") not in (None, t_cand + 10) and not cont.get("skipped_at_limit"):
                        raise RuntimeError(
                            f"peek_and_stay first detector t_det={cont.get('first_detector_t_det')} "
                            f"expected {t_cand + 10}"
                        )
                    record["continuation"] = _continuation_record(cont)
                    record["reset_action_cache"] = True
                    _add_ledger(diagnostic_ledger, cont)
                record["termination"] = {
                    "termination_reason": "peek_and_stay_continued",
                    "ran_next_subtask": False,
                    "t_phys": clock.t_phys,
                    "t_det": clock.t_det,
                }
            elif arm in {"direct_handoff", "peek_handoff"}:
                if arm == "peek_handoff":
                    peek = _peek(session, clock, budget, gripper_sign, stay=False)
                    record["peek"] = {k: peek.get(k) for k in (
                        "physical_steps", "I_peek", "I_return", "tcp_return_error_mm",
                        "tcp_return_orn_error_rad", "max_block_drift_mm", "max_block_orn_drift_rad",
                        "grasp_retained", "contact_changed",
                        "oracle_before_peek", "oracle_at_apex", "oracle_after_return",
                        "blind", "informed", "peek_obs_files",
                    )}
                    ledger["env_steps_peek"] += int(peek.get("physical_steps") or 0)
                term = terminate_local_two_stage(arm, sub_i, n_sub, True, clock.t_phys, False)
                nxt = _run_next_subtask_if_needed(
                    term, session, sealed, sub_i, policy, detector_bundle, official, ledger, annotations,
                )
                if term["ran_next_subtask"] and nxt is None:
                    raise RuntimeError(f"{arm}: ran_next_subtask True but next_subtask missing")
                if nxt is not None:
                    record["next_subtask"] = _continuation_record(nxt)
                record["termination"] = term
            elif arm in {"direct_continue", "peek_continue"}:
                reset_cache = arm == "peek_continue"
                if arm == "peek_continue":
                    peek = _peek(session, clock, budget, gripper_sign, stay=False)
                    record["peek"] = peek
                    ledger["env_steps_peek"] += int(peek.get("physical_steps") or 0)
                cont = run_autonomous_from_prefix(
                    session, policy, detector, official, current["lang"], sub_i, clock, prefix,
                    stop_on_handoff=True,
                    reset_action_cache=reset_cache,
                )
                record["reset_action_cache"] = bool(reset_cache)
                if cont.get("first_detector_t_det") not in (None, t_cand + 10) and arm == "direct_continue":
                    raise RuntimeError(
                        f"direct_continue first detector t_det={cont.get('first_detector_t_det')} "
                        f"expected {t_cand + 10}"
                    )
                record["continuation"] = _continuation_record(cont)
                _add_ledger(ledger, cont)
                term = terminate_local_two_stage(
                    arm, sub_i, n_sub, cont["handoff"] is not None, clock.t_phys, clock.truncated_by_360,
                )
                nxt = _run_next_subtask_if_needed(
                    term, session, sealed, sub_i, policy, detector_bundle, official, ledger, annotations,
                )
                if term["ran_next_subtask"] and nxt is None:
                    raise RuntimeError(f"{arm}: ran_next_subtask True but next_subtask missing")
                if nxt is not None:
                    record["next_subtask"] = _continuation_record(nxt)
                record["termination"] = term
            elif arm in {"direct_repair", "peek_repair"}:
                if arm == "peek_repair":
                    peek = _peek(session, clock, budget, gripper_sign, stay=False)
                    record["peek"] = peek
                    ledger["env_steps_peek"] += int(peek.get("physical_steps") or 0)
                if clock.at_limit():
                    # e.g. t_cand=350 + 10-step peek => already at 360; no observe/encode.
                    record["repair_skipped_at_limit"] = True
                    record["repair_retreat_steps"] = 0
                    record["flower_inferences"] = 0
                    cont = {
                        "blocks": [], "handoff": None, "env_steps": 0,
                        "flower_inferences": 0, "detector_inferences": 0,
                        "t_phys": clock.t_phys, "t_det": clock.t_det,
                        "truncated_by_360": True, "skipped_at_limit": True,
                    }
                    record["repair_recovery"] = _continuation_record(cont)
                    record["repair_continuation"] = record["repair_recovery"]
                else:
                    budget.repair_used += 1
                    t_det_before_retreat = clock.t_det
                    retreat_steps = 0
                    for _ in range(REPAIR_RETREAT_STEPS):
                        if clock.remaining() <= 0:
                            break
                        cmd = make_relative(session, REPAIR_DELTA_XYZ, gripper_sign)
                        session.step(cmd, include_images=True, timeout=300)
                        clock.t_phys += 1
                        retreat_steps += 1
                    if clock.t_det != t_det_before_retreat:
                        raise RuntimeError("repair retreat advanced t_det")
                    ledger["env_steps_repair_retreat"] += retreat_steps
                    record["repair_retreat_steps"] = retreat_steps
                    # One continuous loop: single reset, continuous previous_feat across R=30.
                    cont = run_autonomous_from_prefix(
                        session, policy, detector, official, current["lang"], sub_i, clock, prefix,
                        stop_on_handoff=True,
                        max_physical_steps=None,
                        repair_recovery_budget=REPAIR_RECOVER_BUDGET,
                        reset_action_cache=True,
                    )
                    record["repair_recovery"] = _continuation_record(cont)
                    record["repair_continuation"] = record["repair_recovery"]
                    record["repair_continuous"] = True
                    record["model_resets"] = cont.get("model_resets")
                    record["previous_feat_audit"] = cont.get("previous_feat_audit")
                    _add_ledger(ledger, cont)
                term = terminate_local_two_stage(
                    arm, sub_i, n_sub, cont["handoff"] is not None, clock.t_phys, clock.truncated_by_360,
                )
                nxt = _run_next_subtask_if_needed(
                    term, session, sealed, sub_i, policy, detector_bundle, official, ledger, annotations,
                )
                if term["ran_next_subtask"] and nxt is None:
                    raise RuntimeError(f"{arm}: ran_next_subtask True but next_subtask missing")
                if nxt is not None:
                    record["next_subtask"] = _continuation_record(nxt)
                record["termination"] = term
                record["ledger_quarters"] = {
                    "env_steps_normal": ledger["env_steps_normal"],
                    "env_steps_peek": ledger["env_steps_peek"],
                    "env_steps_repair_retreat": ledger["env_steps_repair_retreat"],
                    "env_steps_repair_recovery": ledger["env_steps_repair_recovery"],
                }
            record["wall_seconds"] = time.perf_counter() - started
            record["t_phys"] = clock.t_phys
            record["t_det"] = clock.t_det
            record["peek_used_after"] = budget.peek_used
            record["repair_used_after"] = budget.repair_used
            arms[arm] = record
        finally:
            session.close()

    full_chain = None
    if measure_full_chain:
        session, _replay = boot_to_candidate(True)
        try:
            started = time.perf_counter()
            prefix = fork_prefix_ctx(prefix_template)
            detector, _rearmed = prepare_branch_detector(detector_bundle, prefix, "direct_continue")
            clock = DualClock(t_phys=t_cand, t_det=t_cand)
            subtask_runs = []
            # Continue current subtask from t_cand — do NOT begin_task / zero clocks.
            first = run_autonomous_from_prefix(
                session, policy, detector, official, current["lang"], sub_i, clock, prefix,
                stop_on_handoff=True,
            )
            subtask_runs.append({
                "subtask_index": sub_i,
                "t_start_phys": t_cand,
                "t_start_det": t_cand,
                "t_end_phys": first["t_phys"],
                "t_end_det": first["t_det"],
                "env_steps": first["env_steps"],
                "termination": "handoff" if first["handoff"] else ("truncated_360" if first["truncated_by_360"] else "end"),
            })
            _add_ledger(ledger, first)
            total_steps = first["env_steps"]
            flower_inf = first["flower_inferences"]
            det_inf = first["detector_inferences"]
            if first["handoff"] is not None:
                for next_i in range(sub_i + 1, len(sealed["sequence"])):
                    next_spec = sequence_task_spec(sealed, annotations, next_i)
                    session.begin_task(next_spec["name"], next_spec["lang"])
                    clock_n = DualClock(t_phys=0, t_det=0)
                    det_n = detector_bundle.make_branch()
                    run = run_autonomous_fresh_subtask(
                        session, policy, det_n, official, next_spec["lang"], sealed["chain_id"],
                        int(next_spec["index"]), clock_n, stop_on_handoff=True,
                    )
                    subtask_runs.append({
                        "subtask_index": int(next_spec["index"]),
                        "task_name": next_spec["name"],
                        "lang": next_spec["lang"],
                        "t_start_phys": 0,
                        "t_start_det": 0,
                        "t_end_phys": run["t_phys"],
                        "t_end_det": run["t_det"],
                        "env_steps": run["env_steps"],
                        "termination": "handoff" if run["handoff"] else ("truncated_360" if run["truncated_by_360"] else "end"),
                    })
                    _add_ledger(ledger, run)
                    total_steps += run["env_steps"]
                    flower_inf += run["flower_inferences"]
                    det_inf += run["detector_inferences"]
                    if run["handoff"] is None:
                        break
            full_chain = {
                "stop_mode": "full_chain_to_end",
                "wall_seconds": time.perf_counter() - started,
                "physical_steps": total_steps,
                "flower_inferences": flower_inf,
                "detector_inferences": det_inf,
                "artificial_cap": None,
                "subtask_runs": subtask_runs,
            }
        finally:
            session.close()

    ledger["env_steps_total"] = (
        ledger["env_steps_normal"]
        + ledger["env_steps_peek"]
        + ledger["env_steps_repair_retreat"]
        + ledger["env_steps_repair_recovery"]
    )
    diagnostic_ledger["env_steps_total"] = (
        diagnostic_ledger["env_steps_normal"]
        + diagnostic_ledger["env_steps_peek"]
        + diagnostic_ledger["env_steps_repair_retreat"]
        + diagnostic_ledger["env_steps_repair_recovery"]
    )
    _assert_ledger(ledger)
    _assert_ledger(diagnostic_ledger)
    blind_audit = {"max_abs_diff": 0.0, "decision_used_oracle": False, "nested_peek": False}
    for arm_name, arm_rec in arms.items():
        peek = arm_rec.get("peek") or arm_rec
        blind = peek.get("blind") if isinstance(peek, dict) else None
        if blind and (blind.get("I_peek") is not None or blind.get("I_peek_derivatives") is not None):
            raise RuntimeError(f"Blind leaked I_peek on arm={arm_name}")
        informed = peek.get("informed") if isinstance(peek, dict) else None
        if informed and arm_name != "shared_peek_prefix" and "peek" not in arm_name and arm_name != DIAGNOSTIC_ARM:
            continue
        if isinstance(peek, dict) and peek.get("I_peek") and informed:
            if informed.get("I_peek") is None:
                raise RuntimeError(f"Informed missing I_peek on arm={arm_name}")
    return {
        "arms": arms,
        "full_chain_to_end": full_chain,
        "candidate": cand,
        "ledger": ledger,
        "diagnostic_ledger": diagnostic_ledger,
        "include_peek_and_stay": bool(include_peek_and_stay),
        "blind_audit": blind_audit,
        "primary_arm_count": 7,
        "concurrency_note": "Mesa env 4-way concurrent; GPU FLOWER/detector forwards serialized under flower_lock",
    }


def run_sealed_match_gate(
    assets: dict,
    policy: FlowerPolicy,
    official,
    flower_lock: threading.Lock,
    detector_bundle: SharedDetectorBundle | None = None,
    expand_hook=None,
) -> dict:
    """Hard gate: verify EVERY rule-A candidate on all four chains before any expand."""
    from smoke_flower_calvin import _official_state
    from skill_handoff_3d.worker_session import WorkerSession
    from pilot_mesa_concurrency_2 import _assert_boot

    if detector_bundle is None:
        detector_bundle = SharedDetectorBundle(FROZEN_MODEL, device=policy.device, forward_lock=flower_lock)
    params = assets["frozen"]["candidate_rule"]
    results = []
    expand_calls_before = int(_EXPAND_CALLS)
    for chain_cfg in assets["four"]:
        sealed = assets["sealed"][chain_cfg["chain_id"]]
        train = assets["train"][chain_cfg["chain_id"]]
        cands = list_rule_a_candidates(sealed, params)
        if not cands:
            raise RuntimeError(f"no rule-A candidates for {chain_cfg['chain_id']}")
        reset = _official_state(train)
        for cand in cands:
            sub_i = int(cand["subtask_index"])
            t_cand = int(cand["t_phys"])
            session = WorkerSession(
                "mesa_surfaceless_egl",
                extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP},
                exclusive=False,
            )
            try:
                _assert_boot(session.boot, LP)
                session.reset(*reset[:2])
                flower_part = verify_sealed_match_on_gpu(
                    session, policy, detector_bundle.make_branch(),
                    official, sealed, sub_i, t_cand, skip_render=True,
                )
            finally:
                session.close()

            session2 = WorkerSession(
                "mesa_surfaceless_egl",
                extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP},
                exclusive=False,
            )
            try:
                _assert_boot(session2.boot, LP)
                session2.reset(*reset[:2])
                det_part = verify_sealed_match_detector_on_session(
                    session2, policy, detector_bundle.make_branch(), official, sealed, sub_i, t_cand, skip_render=True,
                )
            finally:
                session2.close()

            results.append({
                "chain_id": chain_cfg["chain_id"],
                "subtask_index": sub_i,
                "t_cand": t_cand,
                "reason": cand.get("reason"),
                "sealed_command_match": True,
                "rgb_match": True,
                "detector_score_match": True,
                "detector_score": det_part["detector_score"],
                "sealed_detector_score": det_part["sealed_detector_score"],
                "flower_comparisons_n": len(flower_part["comparisons"]),
            })
            if expand_hook is not None:
                expand_hook(cand)
    if int(_EXPAND_CALLS) != expand_calls_before:
        raise RuntimeError("seven-arm expand invoked during sealed_match_gate")
    payload = {
        "passed": True,
        "results": results,
        "candidate_count": len(results),
        "expand_calls_during_gate": 0,
        "gate": "verify_sealed_match_on_gpu_all_candidates",
    }
    write_json(SEALED_GATE, payload)
    write_json(OUT / "sealed_match_gate.json", payload)
    return payload


def run_gpu_batch(assets: dict) -> int:
    from transformers import AutoModelForCausalLM, AutoProcessor
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import _enable_deterministic, _official_state
    from skill_handoff_3d.worker_session import WorkerSession
    from pilot_mesa_concurrency_2 import _assert_boot
    from smoke_flower_calvin import val_transforms
    import torch

    identity = assert_gpu3_identity()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    _enable_deterministic()
    calls = []
    _force_local_from_pretrained(AutoProcessor, calls)
    _force_local_from_pretrained(AutoModelForCausalLM, calls)
    model, _ = build_cpu_flower(load_local_paths(), calls)
    model = model.to("cuda:0").eval()
    torch.cuda.synchronize()
    official, _ = val_transforms()
    flower_lock = threading.Lock()
    policy = FlowerPolicy(model, device="cuda:0", forward_lock=flower_lock)
    detector_bundle = SharedDetectorBundle(FROZEN_MODEL, device="cuda:0", forward_lock=flower_lock)

    try:
        sealed_report = run_sealed_match_gate(
            assets, policy, official, flower_lock, detector_bundle=detector_bundle,
        )
    except Exception as exc:
        failure = {
            "passed": False,
            "gate1_started": False,
            "gate1a_started": False,
            "gate1b_started": False,
            "four_chain_pilot_only": True,
            "stop_point": "sealed_match_gpu_failed",
            "expand_calls": int(_EXPAND_CALLS),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        write_json(OUT / "sealed_match_gpu_failed.json", failure)
        write_json(SUMMARY, failure)
        print(json.dumps({"passed": False, "reason": "sealed_match_failed", "error": str(exc), "expand_calls": _EXPAND_CALLS}, indent=2))
        return 1

    params = assets["frozen"]["candidate_rule"]
    reset_states = {c["chain_id"]: _official_state(assets["train"][c["chain_id"]]) for c in assets["four"]}

    def session_factory():
        # Child worker: no CUDA visible; passthrough/llvmpipe; LP_NUM_THREADS=4; cid=0 via WorkerSession
        session = WorkerSession(
            "mesa_surfaceless_egl",
            extra_env={
                "SKILL3D_RENDERER_MODE": "passthrough",
                "LP_NUM_THREADS": LP,
                "CUDA_VISIBLE_DEVICES": "",
            },
            exclusive=False,
        )
        _assert_boot(session.boot, LP)
        if session.boot.get("cuda_visible_devices") not in ("", None):
            raise RuntimeError("worker saw CUDA")
        return session

    from smoke_flower_calvin import load_annotations as _load_ann
    annotations = _load_ann()

    def process_chain(index: int, chain_cfg: dict) -> dict:
        sealed = assets["sealed"][chain_cfg["chain_id"]]
        cands = list_rule_a_candidates(sealed, params)
        expansions = []
        for ci, cand in enumerate(cands):
            measure_full = index in (0, 2) and ci == 0
            expansions.append(expand_candidate_real(
                session_factory, reset_states[chain_cfg["chain_id"]], sealed, cand,
                policy, official, flower_lock, measure_full_chain=measure_full,
                detector_bundle=detector_bundle,
                annotations=annotations,
            ))
        cross = None
        if index == 0 and cands:
            cand = cands[0]
            s1 = session_factory()
            try:
                s1.reset(*reset_states[chain_cfg["chain_id"]][:2])
                full = replay_to_candidate(
                    s1, sealed, int(cand["subtask_index"]), int(cand["t_phys"]), False,
                )
            finally:
                s1.close()
            s2 = session_factory()
            try:
                s2.reset(*reset_states[chain_cfg["chain_id"]][:2])
                skip = replay_to_candidate(
                    s2, sealed, int(cand["subtask_index"]), int(cand["t_phys"]), True,
                )
            finally:
                s2.close()
            cross = {
                "bitwise_rgb_match": (
                    full["audit"]["candidate_subtask"]["rgb_static_sha256"]
                    == skip["audit"]["candidate_subtask"]["rgb_static_sha256"]
                    and full["audit"]["candidate_subtask"]["rgb_gripper_sha256"]
                    == skip["audit"]["candidate_subtask"]["rgb_gripper_sha256"]
                ),
            }
            if not cross["bitwise_rgb_match"]:
                raise RuntimeError("skip vs full RGB cross-check failed on chain 0")
        record = {
            "chain_id": chain_cfg["chain_id"],
            "role": chain_cfg["role"],
            "chain_index": index,
            "candidates": cands,
            "expansions": expansions,
            "skip_vs_full_cross": cross,
            "decision_used_oracle": False,
            "gate1_started": False,
            "gate1a_started": False,
            "gate1b_started": False,
            "four_chain_pilot_only": True,
        }
        write_json(CHAINS_OUT / f"{chain_cfg['chain_id']}.json", record)
        return record

    # 4-worker dynamic pool: one future per chain (each chain owns independent Mesa OS workers).
    chain_records = [None] * len(assets["four"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(process_chain, index, chain_cfg): index
            for index, chain_cfg in enumerate(assets["four"])
        }
        for fut in as_completed(futures):
            index = futures[fut]
            chain_records[index] = fut.result()

    mem_alloc = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    mem_reserved = float(torch.cuda.max_memory_reserved() / (1024 * 1024))
    summary = {
        "passed": True,
        "protocol": "gate1b-four-chain-gpu-pilot-v1",
        "gate1_started": False,
        "gate1a_started": False,
        "gate1b_started": False,
        "four_chain_pilot_only": True,
        "physical_gpu": identity,
        "sealed_match_gpu": sealed_report,
        "concurrency": {
            "mesa_workers": 4,
            "gpu_forward_serialization": "flower_lock",
            "shared_detector_weights": True,
            "note": "Mesa env 4-way concurrent; GPU FLOWER/detector forwards serialized under flower_lock",
        },
        "chains": [
            {
                "chain_id": r["chain_id"],
                "role": r["role"],
                "candidate_count": len(r["candidates"]),
            }
            for r in chain_records
        ],
        "torch_max_memory_allocated_mib": mem_alloc,
        "torch_max_memory_reserved_mib": mem_reserved,
        "frozen_model_sha256": sha256_file(FROZEN_MODEL),
        "expand_calls": int(_EXPAND_CALLS),
        "stop_point": "four_chain_gpu_pilot_complete",
    }
    write_json(SUMMARY, summary)
    print(json.dumps({"passed": True, "summary": str(SUMMARY), "chains": len(chain_records)}, indent=2))
    return 0
