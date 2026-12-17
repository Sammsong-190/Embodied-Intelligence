#!/usr/bin/env python3
"""Gate 1B real closed-loop primitives: prefix replay, FLOWER rebuild, Peek/Repair.

CPU-safe by default. GPU forward paths require an explicit release flag and a
caller-held mutex; this module never refreshes GPU holders or launches run_on_gpu3.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
EP_LEN = 360
PEEK_OUT_STEPS = 5
PEEK_RETURN_STEPS = 5
PEEK_TOTAL_STEPS = PEEK_OUT_STEPS + PEEK_RETURN_STEPS
REPAIR_RETREAT_STEPS = 4
REPAIR_RECOVER_BUDGET = 30
# Per-step world delta must stay within the protocol 0.015 m bound and within
# the robot's public relative command scale (max_rel_pos * magic_pos).
PEEK_STEP_LIMIT_M = 0.015


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rgb_sha256_from_raw(raw: dict, camera: str) -> str:
    image = raw["rgb"][camera]
    return sha256_bytes(np.ascontiguousarray(image, dtype=np.uint8).tobytes())


def command_bits_sha256(bits_list: list) -> str:
    return sha256_bytes(json.dumps(bits_list, separators=(",", ":")).encode())


def quat_angle_rad(a, b) -> float:
    qa = np.asarray(a, dtype=np.float64).reshape(4)
    qb = np.asarray(b, dtype=np.float64).reshape(4)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    qb = qb / (np.linalg.norm(qb) + 1e-12)
    dot = float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0))
    return float(2.0 * math.acos(dot))


@dataclass
class DualClock:
    t_phys: int = 0
    t_det: int = 0
    limit: int = EP_LEN
    tail_physical_steps: int = 0
    truncated_by_360: bool = False
    log: list = field(default_factory=list)

    def remaining(self) -> int:
        return max(0, int(self.limit) - int(self.t_phys))

    def at_limit(self) -> bool:
        return int(self.t_phys) >= int(self.limit)

    def add_tail_if_needed(self) -> dict | None:
        rem = self.remaining()
        if rem <= 0 or rem >= 10:
            return None
        self.t_phys += rem
        self.tail_physical_steps += rem
        self.truncated_by_360 = True
        event = {
            "kind": "tail_physical_steps",
            "steps": rem,
            "t_phys": self.t_phys,
            "t_det": self.t_det,
            "calls_detector": False,
            "truncated_by_360": True,
            "tail_physical_steps": rem,
        }
        self.log.append(event)
        return event


@dataclass
class BranchBudget:
    peek_used: int = 0
    repair_used: int = 0
    max_peek: int = 1
    max_repair: int = 1

    def allow_peek(self) -> bool:
        return self.peek_used < self.max_peek

    def allow_repair(self) -> bool:
        return self.repair_used < self.max_repair


@dataclass
class PolicySlot:
    chain_id: str
    subtask_idx: int = 0
    chunk_idx: int = 0
    rollout_step_counter: int = 0

    def begin(self, index: int) -> None:
        self.subtask_idx = int(index)
        self.chunk_idx = 0
        self.rollout_step_counter = 0


class BranchDetector:
    """Isolated OnlineSpatialTemporalDetector history for one branch."""

    def __init__(self, model_path: Path, device: str = "cpu", forward_lock: threading.Lock | None = None):
        from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector

        self.device = device
        self.forward_lock = forward_lock or threading.Lock()
        self.inner = OnlineSpatialTemporalDetector.load(model_path, device=device)
        self.inner.reset()
        self.rows: list[dict] = []

    def reset(self) -> None:
        with self.forward_lock:
            self.inner.reset()
        self.rows = []

    def clone(self, model_path: Path) -> "BranchDetector":
        other = BranchDetector(model_path, device=self.device, forward_lock=threading.Lock())
        for row in self.inner.rows:
            with other.forward_lock:
                other.inner.step(copy.deepcopy(row))
            other.rows.append({"t_det": int(row["t"]), "t_phys": int(row["t"]), "detector_row_index": len(other.rows)})
        return other

    def step_public(self, public_row: dict, t_phys: int) -> dict:
        with self.forward_lock:
            pred = self.inner.step(public_row)
        record = {
            "t_det": int(pred["t"]),
            "t_phys": int(t_phys),
            "detector_row_index": len(self.rows),
            "score": float(pred["score"]),
            "first_trigger": bool(pred["first_trigger"]),
        }
        self.rows.append(record)
        return record


class FlowerPolicy:
    """Shared FLOWER with serialized encode/sample. Device is caller-chosen."""

    def __init__(self, model, device: str, forward_lock: threading.Lock | None = None):
        import torch

        self.torch = torch
        self.model = model
        self.device = device
        self.lock = forward_lock or threading.Lock()
        self.real_randn = torch.randn
        if int(model.multistep) != 10 or int(model.act_window_size) != 10:
            raise RuntimeError("FLOWER action chunk is not 10")

    def reset(self) -> None:
        with self.lock:
            self.model.reset()

    def preprocess(self, raw: dict, official) -> dict:
        from smoke_flower_calvin import official_preprocess

        return official_preprocess(
            {"rgb_static": raw["rgb"]["rgb_static"], "rgb_gripper": raw["rgb"]["rgb_gripper"]},
            official,
        )

    def encode_then_sample(self, slot: PolicySlot, obs, goal, sample: bool):
        from skill_handoff_3d.flower_split import observation_batch, valid_token_mean
        from smoke_flower_calvin import seed_chunk

        torch = self.torch
        with self.lock, torch.inference_mode():
            features = self.model.encode_observations(observation_batch(obs, goal))
            feat = np.ascontiguousarray(valid_token_mean(features).detach().cpu().numpy(), dtype=np.float32)
            actions = None
            chunk_record = None
            if sample:
                seeded = seed_chunk(0, slot.chain_id, slot.subtask_idx, slot.chunk_idx)
                captured = []

                def hooked(*args, **kwargs):
                    tensor = self.real_randn(*args, **kwargs)
                    captured.append(np.array(tensor.detach().contiguous().cpu().numpy(), copy=True))
                    return tensor

                torch.randn = hooked
                try:
                    sequence = self.model.sample_actions(
                        torch.randn(
                            len(features["features"]),
                            int(self.model.act_window_size),
                            int(self.model.action_dim),
                            device=features["features"].device,
                        ),
                        features,
                        inference=True,
                    )
                    if torch.cuda.is_available() and str(features["features"].device).startswith("cuda"):
                        torch.cuda.synchronize()
                finally:
                    torch.randn = self.real_randn
                if len(captured) != 1:
                    raise RuntimeError(f"FLOWER sample drew {len(captured)} noise tensors")
                chunk = np.ascontiguousarray(sequence.detach().float().cpu().numpy(), dtype=np.float32).reshape(10, 7)
                chunk_record = {
                    "subtask_idx": int(slot.subtask_idx),
                    "chunk_idx": int(slot.chunk_idx),
                    "seed": seeded,
                    "action_chunk_sha256": sha256_bytes(chunk.tobytes()),
                    "noise_sha256": sha256_bytes(b"".join(np.ascontiguousarray(a).tobytes() for a in captured)),
                }
                actions = chunk
                slot.chunk_idx += 1
                slot.rollout_step_counter = 0
            return feat, actions, chunk_record


def workspace_scales(session) -> tuple[float, float]:
    scales = session.boot.get("scales") or {}
    max_rel = float(scales["max_rel_pos"])
    magic = float(scales["magic_pos"])
    if max_rel <= 0 or magic <= 0:
        raise RuntimeError(f"invalid workspace scales {scales}")
    return max_rel, magic


def peek_step_delta(session) -> np.ndarray:
    """Symmetric +z peek step, clipped to protocol 0.015 m and command scale."""
    max_rel, magic = workspace_scales(session)
    scale = max_rel * magic
    step = min(float(PEEK_STEP_LIMIT_M), float(scale))
    if step <= 0:
        raise RuntimeError("peek step collapsed to zero")
    return np.asarray([0.0, 0.0, step], dtype=np.float64)


def make_relative(session, delta_xyz, gripper_sign: float):
    from skill_handoff_3d.env_action import relative_command

    max_rel, magic = workspace_scales(session)
    return relative_command(delta_xyz, gripper_sign, max_rel, magic)


def replay_subtask_commands(session, subtask: dict, upto_t_phys: int | None, skip_render: bool) -> dict:
    """Replay sealed command_bits inside one already-begun subtask."""
    stepped = 0
    last = None
    render_steps = 0
    physics_only = 0
    target = int(upto_t_phys) if upto_t_phys is not None else sum(len(b["command_bits"]) for b in subtask["blocks"])
    for block in subtask["blocks"]:
        for bits in block["command_bits"]:
            if stepped >= target:
                break
            # Skip camera for all but the final needed step when optimized.
            is_last = stepped == target - 1
            use_skip = bool(skip_render and not is_last)
            last = session.step_bits(bits, include_images=not use_skip, skip_render=use_skip, timeout=300)
            stepped += 1
            if use_skip:
                physics_only += 1
            else:
                render_steps += 1
        if stepped >= target:
            break
    if last is None and target > 0:
        raise RuntimeError("replay produced no steps")
    if skip_render and target > 0:
        last = session.observe(True)
        render_steps += 1
    return {
        "steps": stepped,
        "raw": last,
        "render_steps": render_steps,
        "physics_only_steps": physics_only,
        "rgb_static_sha256": None if last is None else rgb_sha256_from_raw(last, "rgb_static"),
        "rgb_gripper_sha256": None if last is None else rgb_sha256_from_raw(last, "rgb_gripper"),
    }


def replay_to_candidate(
    session,
    sealed: dict,
    subtask_index: int,
    t_cand: int,
    skip_render: bool = True,
) -> dict:
    """From chain reset_state (already applied), replay 0..subtask_index-1 fully, then prefix to t_cand."""
    if t_cand % 10:
        raise RuntimeError(f"t_cand must be a 10-step boundary, got {t_cand}")
    if subtask_index < 0 or subtask_index >= len(sealed["subtasks"]):
        raise RuntimeError("subtask_index out of range")
    audit = {"prior_subtasks": [], "candidate_subtask": None}
    for prior in sealed["subtasks"][:subtask_index]:
        session.begin_task(prior["name"], prior["lang"])
        full_steps = sum(len(b["command_bits"]) for b in prior["blocks"])
        # Prior subtasks: skip-render through all but observe at end for continuity.
        result = replay_subtask_commands(session, prior, full_steps, skip_render=skip_render)
        # Hard-align against sealed final block RGB of that subtask.
        sealed_last = prior["blocks"][-1]
        if result["rgb_static_sha256"] != sealed_last["rgb_static_sha256"]:
            raise RuntimeError(
                f"prior subtask {prior['index']} static RGB hash mismatch "
                f"got={result['rgb_static_sha256']} sealed={sealed_last['rgb_static_sha256']}"
            )
        if result["rgb_gripper_sha256"] != sealed_last["rgb_gripper_sha256"]:
            raise RuntimeError(
                f"prior subtask {prior['index']} gripper RGB hash mismatch "
                f"got={result['rgb_gripper_sha256']} sealed={sealed_last['rgb_gripper_sha256']}"
            )
        audit["prior_subtasks"].append({
            "index": prior["index"],
            "name": prior["name"],
            "steps": result["steps"],
            "rgb_static_sha256": result["rgb_static_sha256"],
            "rgb_gripper_sha256": result["rgb_gripper_sha256"],
            "aligned": True,
        })
    current = sealed["subtasks"][subtask_index]
    session.begin_task(current["name"], current["lang"])
    result = replay_subtask_commands(session, current, t_cand, skip_render=skip_render)
    sealed_block = next(b for b in current["blocks"] if int(b["t_phys"]) == int(t_cand))
    if result["rgb_static_sha256"] != sealed_block["rgb_static_sha256"]:
        raise RuntimeError(
            f"candidate t={t_cand} static RGB hash mismatch "
            f"got={result['rgb_static_sha256']} sealed={sealed_block['rgb_static_sha256']}"
        )
    if result["rgb_gripper_sha256"] != sealed_block["rgb_gripper_sha256"]:
        raise RuntimeError(
            f"candidate t={t_cand} gripper RGB hash mismatch "
            f"got={result['rgb_gripper_sha256']} sealed={sealed_block['rgb_gripper_sha256']}"
        )
    audit["candidate_subtask"] = {
        "index": current["index"],
        "name": current["name"],
        "t_cand": t_cand,
        "rgb_static_sha256": result["rgb_static_sha256"],
        "rgb_gripper_sha256": result["rgb_gripper_sha256"],
        "aligned": True,
        "skip_render": skip_render,
    }
    return {"raw": result["raw"], "audit": audit, "sealed_block": sealed_block, "steps": result["steps"]}


def rebuild_flower_along_replay(
    session,
    policy: FlowerPolicy,
    official,
    sealed: dict,
    subtask_index: int,
    t_cand: int,
    skip_render: bool = True,
) -> dict:
    """Replay physics with sealed bits while rebuilding FLOWER chunk state; assert next chunk match."""
    from skill_handoff_3d.env_action import command_bits, env_command

    chain_id = sealed["chain_id"]
    comparisons = []
    # Prior subtasks: reset + full chunk rebuild (env uses sealed bits).
    for prior in sealed["subtasks"][:subtask_index]:
        session.begin_task(prior["name"], prior["lang"])
        policy.reset()
        slot = PolicySlot(chain_id)
        slot.begin(int(prior["index"]))
        raw = session.observe(True)
        obs = policy.preprocess(raw, official)
        goal = {"lang_text": prior["lang"]}
        _feat, actions, chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
        for block in prior["blocks"]:
            sealed_bits = block["command_bits"]
            rebuilt_bits = [command_bits(env_command(actions[i])) for i in range(10)]
            match = rebuilt_bits == sealed_bits
            comparisons.append({
                "subtask": prior["index"],
                "t_phys": block["t_phys"],
                "match": match,
                "rebuilt_sha256": command_bits_sha256(rebuilt_bits),
                "sealed_sha256": block["command_bits_sha256"],
            })
            # Advance env with sealed bits (teacher-forced physics).
            for i, bits in enumerate(sealed_bits):
                is_last = (block is prior["blocks"][-1] and i == len(sealed_bits) - 1)
                use_skip = bool(skip_render and not is_last)
                raw = session.step_bits(bits, include_images=not use_skip, skip_render=use_skip, timeout=300)
            if skip_render:
                raw = session.observe(True)
            # Sample next chunk unless this was the final boundary of the subtask handoff end.
            if block is not prior["blocks"][-1]:
                obs = policy.preprocess(raw, official)
                _feat, actions, chunk = policy.encode_then_sample(slot, obs, goal, sample=True)

    current = sealed["subtasks"][subtask_index]
    session.begin_task(current["name"], current["lang"])
    policy.reset()
    slot = PolicySlot(chain_id)
    slot.begin(int(current["index"]))
    raw = session.observe(True)
    obs = policy.preprocess(raw, official)
    goal = {"lang_text": current["lang"]}
    _feat, actions, chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
    for block in current["blocks"]:
        t_phys = int(block["t_phys"])
        sealed_bits = block["command_bits"]
        rebuilt_bits = [command_bits(env_command(actions[i])) for i in range(10)]
        match = rebuilt_bits == sealed_bits
        comparisons.append({
            "subtask": current["index"],
            "t_phys": t_phys,
            "match": match,
            "rebuilt_sha256": command_bits_sha256(rebuilt_bits),
            "sealed_sha256": block["command_bits_sha256"],
            "chunk_record": chunk,
        })
        for i, bits in enumerate(sealed_bits):
            is_last = t_phys == t_cand and i == len(sealed_bits) - 1
            use_skip = bool(skip_render and not is_last)
            raw = session.step_bits(bits, include_images=not use_skip, skip_render=use_skip, timeout=300)
        if skip_render:
            raw = session.observe(True)
        if t_phys == t_cand:
            # Rebuild next action block at the candidate boundary (policy state for branch start).
            obs = policy.preprocess(raw, official)
            _feat, next_actions, next_chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
            return {
                "raw": raw,
                "comparisons": comparisons,
                "all_matched": all(c["match"] for c in comparisons),
                "slot": {"subtask_idx": slot.subtask_idx, "chunk_idx": slot.chunk_idx},
                "next_action_chunk_sha256": next_chunk["action_chunk_sha256"],
                "next_actions": next_actions,
                "policy_counters": {
                    "rollout_step_counter": int(getattr(policy.model, "rollout_step_counter", -1)),
                    "multistep": int(getattr(policy.model, "multistep", -1)),
                },
            }
        obs = policy.preprocess(raw, official)
        _feat, actions, chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
    raise RuntimeError(f"t_cand={t_cand} not found in subtask {subtask_index}")


def terminate_local_two_stage(arm, current_index, n_subtasks, ended_with_handoff, t_phys, truncated):
    ran_next = False
    reason = "current_subtask_finished"
    if arm in {"direct_handoff", "peek_handoff"}:
        if current_index + 1 < n_subtasks:
            ran_next = True
            reason = "switched_to_next_subtask"
        else:
            reason = "last_subtask_handoff_stop"
    elif arm in {"direct_continue", "direct_repair", "peek_continue", "peek_repair"}:
        if ended_with_handoff and current_index + 1 < n_subtasks:
            ran_next = True
            reason = "handoff_then_next_subtask"
        elif ended_with_handoff:
            reason = "last_subtask_handoff_stop"
    if truncated:
        reason = "truncated_at_360"
        ran_next = False
    return {
        "stop_mode": "local_two_stage",
        "arm": arm,
        "termination_reason": reason,
        "ran_next_subtask": bool(ran_next),
        "truncated_at_360": bool(truncated),
        "t_phys": int(t_phys),
    }


def run_peek_prefix(session, clock: DualClock, budget: BranchBudget, gripper_sign: float, stay: bool = False) -> dict:
    if not budget.allow_peek():
        raise RuntimeError("peek budget exhausted")
    need = PEEK_OUT_STEPS if stay else PEEK_TOTAL_STEPS
    if clock.remaining() < need:
        return {
            "skipped": True,
            "reason": "peek_skipped_insufficient_budget",
            "needed_steps": need,
            "remaining": clock.remaining(),
            "t_phys": clock.t_phys,
            "t_det": clock.t_det,
        }
    delta = peek_step_delta(session)
    back = -delta
    start_raw = session.observe(True)
    before = {
        "ee_pos": list(start_raw["physics"]["ee_pos"]),
        "ee_orn": list(start_raw["physics"]["ee_orn"]),
        "blocks": copy.deepcopy(start_raw["physics"]["blocks"]),
        "oracle": bool(start_raw.get("oracle")),
        "gripper": (start_raw.get("logic") or {}).get("gripper"),
        "contacts_n": len(start_raw.get("contacts") or []),
    }
    t_det_before = clock.t_det
    commands = []
    apex_raw = None
    return_raw = None
    for i in range(PEEK_OUT_STEPS):
        cmd = make_relative(session, delta, gripper_sign)
        commands.append(cmd.tolist())
        apex_raw = session.step(cmd, include_images=True, timeout=300)
        clock.t_phys += 1
    i_peek = {
        "rgb_static_sha256": rgb_sha256_from_raw(apex_raw, "rgb_static"),
        "rgb_gripper_sha256": rgb_sha256_from_raw(apex_raw, "rgb_gripper"),
        "ee_pos": list(apex_raw["physics"]["ee_pos"]),
        "step": PEEK_OUT_STEPS,
    }
    oracle_at_apex = bool(apex_raw.get("oracle"))
    if stay:
        budget.peek_used += 1
        if clock.t_det != t_det_before:
            raise RuntimeError("peek advanced t_det")
        informed = {"I_peek": copy.deepcopy(i_peek), "I_return": None, "I_peek_derivatives": {"static_prefix": i_peek["rgb_static_sha256"][:16]}}
        blind = {"I_peek": None, "I_return": None, "I_peek_derivatives": None}
        return {
            "skipped": False,
            "stay": True,
            "physical_steps": PEEK_OUT_STEPS,
            "return_steps": 0,
            "commands": commands,
            "I_peek": i_peek,
            "I_return": None,
            "informed": informed,
            "blind": blind,
            "oracle_before_peek": before["oracle"],
            "oracle_at_apex": oracle_at_apex,
            "oracle_after_return": None,
            "tcp_return_error_mm": None,
            "tcp_return_orn_error_rad": None,
            "max_block_drift_mm": None,
            "max_block_orn_drift_rad": None,
            "grasp_retained": before["gripper"] == (apex_raw.get("logic") or {}).get("gripper"),
            "contact_changed": before["contacts_n"] != len(apex_raw.get("contacts") or []),
            "t_phys": clock.t_phys,
            "t_det": clock.t_det,
            "detector_step_called": False,
            "delta_xyz_m": delta.tolist(),
        }
    for i in range(PEEK_RETURN_STEPS):
        cmd = make_relative(session, back, gripper_sign)
        commands.append(cmd.tolist())
        return_raw = session.step(cmd, include_images=True, timeout=300)
        clock.t_phys += 1
    i_return = {
        "rgb_static_sha256": rgb_sha256_from_raw(return_raw, "rgb_static"),
        "rgb_gripper_sha256": rgb_sha256_from_raw(return_raw, "rgb_gripper"),
        "ee_pos": list(return_raw["physics"]["ee_pos"]),
        "step": PEEK_TOTAL_STEPS,
    }
    budget.peek_used += 1
    if clock.t_det != t_det_before:
        raise RuntimeError("peek advanced t_det")
    tcp_err = float(np.linalg.norm(np.asarray(return_raw["physics"]["ee_pos"]) - np.asarray(before["ee_pos"])))
    orn_err = quat_angle_rad(return_raw["physics"]["ee_orn"], before["ee_orn"])
    block_mm = 0.0
    block_rad = 0.0
    for name, item in (return_raw["physics"].get("blocks") or {}).items():
        prev = before["blocks"][name]
        block_mm = max(block_mm, float(np.linalg.norm(np.asarray(item["pos"]) - np.asarray(prev["pos"]))) * 1000.0)
        block_rad = max(block_rad, quat_angle_rad(item["orn"], prev["orn"]))
    informed = {
        "I_peek": copy.deepcopy(i_peek),
        "I_return": copy.deepcopy(i_return),
        "I_peek_derivatives": {"static_prefix": i_peek["rgb_static_sha256"][:16]},
    }
    blind = {"I_peek": None, "I_return": copy.deepcopy(i_return), "I_peek_derivatives": None}
    return {
        "skipped": False,
        "stay": False,
        "physical_steps": PEEK_TOTAL_STEPS,
        "return_steps": PEEK_RETURN_STEPS,
        "commands": commands,
        "I_peek": i_peek,
        "I_return": i_return,
        "informed": informed,
        "blind": blind,
        "oracle_before_peek": before["oracle"],
        "oracle_at_apex": oracle_at_apex,
        "oracle_after_return": bool(return_raw.get("oracle")),
        "tcp_return_error_mm": tcp_err * 1000.0,
        "tcp_return_orn_error_rad": orn_err,
        "max_block_drift_mm": block_mm,
        "max_block_orn_drift_rad": block_rad,
        "grasp_retained": before["gripper"] == (return_raw.get("logic") or {}).get("gripper"),
        "contact_changed": before["contacts_n"] != len(return_raw.get("contacts") or []),
        "t_phys": clock.t_phys,
        "t_det": clock.t_det,
        "detector_step_called": False,
        "delta_xyz_m": delta.tolist(),
    }


def assert_oracle_not_read_online(fn: Callable, *args, **kwargs):
    """Wrap a decision function: fail if it touches oracle keys on inputs."""

    class Guard(dict):
        def __getitem__(self, key):
            if str(key).startswith("oracle"):
                raise RuntimeError(f"online path read oracle field {key}")
            return super().__getitem__(key)

        def get(self, key, default=None):
            if str(key).startswith("oracle"):
                raise RuntimeError(f"online path read oracle field {key}")
            return super().get(key, default)

    guarded = []
    for arg in args:
        if isinstance(arg, dict):
            guarded.append(Guard({k: v for k, v in arg.items() if not str(k).startswith("oracle")}))
        else:
            guarded.append(arg)
    return fn(*guarded, **kwargs)


def blind_package(i_peek, i_return, derivatives) -> dict:
    # Construction-time strip — never post-hoc.
    return {"I_peek": None, "I_return": copy.deepcopy(i_return), "I_peek_derivatives": None, "channel": "blind"}


def informed_package(i_peek, i_return, derivatives) -> dict:
    return {
        "I_peek": copy.deepcopy(i_peek),
        "I_return": copy.deepcopy(i_return),
        "I_peek_derivatives": copy.deepcopy(derivatives),
        "channel": "informed",
    }


def cuda_is_initialized() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    except Exception:
        return False
