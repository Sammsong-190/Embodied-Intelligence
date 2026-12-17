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
REPAIR_DELTA_XYZ = (0.0, 0.0, 0.01)
DETECTOR_SCORE_TOL = 1e-6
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
class BranchPolicyState:
    """Per-branch FLOWER mutable state restored under flower_lock before each forward."""

    chain_id: str
    subtask_idx: int = 0
    chunk_idx: int = 0
    rollout_step_counter: int = 0
    pred_action_seq: Any = None

    def begin(self, index: int) -> None:
        self.subtask_idx = int(index)
        self.chunk_idx = 0
        self.rollout_step_counter = 0
        self.pred_action_seq = None

    def fork(self) -> "BranchPolicyState":
        return BranchPolicyState(
            chain_id=self.chain_id,
            subtask_idx=self.subtask_idx,
            chunk_idx=self.chunk_idx,
            rollout_step_counter=self.rollout_step_counter,
            pred_action_seq=None if self.pred_action_seq is None else self.pred_action_seq.detach().clone(),
        )


# Back-compat alias used by older callers / tests.
PolicySlot = BranchPolicyState


class SharedDetectorBundle:
    """Load frozen detector weights once; share read-only models across branches."""

    def __init__(self, model_path: Path, device: str = "cpu", forward_lock: threading.Lock | None = None):
        import torch
        from skill_handoff_3d.spatial_temporal_net import (
            PT_FEATURE_VERSION,
            TorchFeatureStandardizer,
            WideDeepSpatialTemporalNet,
        )

        payload = torch.load(Path(model_path), map_location="cpu")
        if payload["feature_version"] != PT_FEATURE_VERSION or payload["K"] != 10 or payload["m"] != 1:
            raise RuntimeError("unsupported frozen detector contract")
        if len(payload["state_dicts"]) != 3:
            raise RuntimeError("frozen detector must contain three seed models")
        self.device = torch.device(device)
        self.lock = forward_lock or threading.Lock()
        self.tau = float(payload["tau_final"])
        self.models = []
        for state in payload["state_dicts"]:
            model = WideDeepSpatialTemporalNet(**payload["model_kwargs"])
            model.load_state_dict(state, strict=True)
            self.models.append(model.to(self.device).eval())
        self.standardizer = TorchFeatureStandardizer({
            k: v.float().to(self.device) for k, v in payload["standardizer"].items()
        })

    def make_branch(self) -> "BranchDetector":
        return BranchDetector(self)


class BranchDetector:
    """Branch-local detector history over a shared frozen weight bundle."""

    def __init__(
        self,
        bundle_or_path,
        device: str = "cpu",
        forward_lock: threading.Lock | None = None,
    ):
        if isinstance(bundle_or_path, SharedDetectorBundle):
            self.bundle = bundle_or_path
        else:
            self.bundle = SharedDetectorBundle(Path(bundle_or_path), device=device, forward_lock=forward_lock)
        self.device = str(self.bundle.device)
        self.forward_lock = self.bundle.lock
        self.public_rows: list[dict] = []
        self.triggered = False
        self.rows: list[dict] = []  # audit trail

    def reset(self) -> None:
        self.public_rows = []
        self.triggered = False
        self.rows = []

    def fork(self) -> "BranchDetector":
        other = BranchDetector(self.bundle)
        other.public_rows = copy.deepcopy(self.public_rows)
        other.triggered = bool(self.triggered)
        other.rows = copy.deepcopy(self.rows)
        return other

    def inject_prefix(self, public_rows: list[dict], triggered: bool) -> None:
        self.public_rows = copy.deepcopy(public_rows)
        self.triggered = bool(triggered)
        self.rows = [
            {
                "t_det": int(row["t"]),
                "t_phys": int(row["t"]),
                "detector_row_index": i,
                "score": None,
                "first_trigger": False,
            }
            for i, row in enumerate(self.public_rows)
        ]

    def rearm_trigger(self) -> None:
        """Keep causal feature prefix; allow a new first_trigger after meta override."""
        self.triggered = False

    def clone(self, model_path: Path | None = None) -> "BranchDetector":
        _ = model_path
        return self.fork()

    def step_public(self, public_row: dict, t_phys: int) -> dict:
        import torch
        from skill_handoff_3d.spatial_temporal_net import (
            PUBLIC_WHITELIST,
            collate_segments,
            extract_segment_public_features,
        )

        public = {k: copy.deepcopy(public_row[k]) for k in PUBLIC_WHITELIST}
        t = int(public["t"])
        if t < 10 or t > 360 or t % 10 or (not self.public_rows and t != 10) or (
            self.public_rows and t != int(self.public_rows[-1]["t"]) + 10
        ):
            raise RuntimeError("step must advance one K=10 boundary, reset at each subtask")
        if self.public_rows and public["lang_text"] != self.public_rows[0]["lang_text"]:
            raise RuntimeError("instruction changed without detector.reset()")
        rows_for_pred = self.public_rows + [public]
        with self.forward_lock, torch.inference_mode():
            features = extract_segment_public_features(rows_for_pred)
            batch = self.bundle.standardizer.transform_padded(
                collate_segments([features], None, self.bundle.device)
            )
            parts = [
                torch.sigmoid(model(
                    batch["visual"], batch["static_map"], batch["gripper_map"],
                    batch["low_dim"], batch["lang"],
                ))[0, : len(rows_for_pred)].cpu().numpy()
                for model in self.bundle.models
            ]
            scores = np.mean(np.stack(parts), axis=0, dtype=np.float64)
            if not np.isfinite(scores).all():
                raise RuntimeError("non-finite frozen detector output")
            score = float(scores[-1])
        self.public_rows.append(public)
        fire = score >= self.bundle.tau and not self.triggered
        self.triggered = self.triggered or fire
        record = {
            "t_det": t,
            "t_phys": int(t_phys),
            "detector_row_index": len(self.rows),
            "score": score,
            "first_trigger": bool(fire),
        }
        self.rows.append(record)
        return record


class FlowerPolicy:
    """Shared FLOWER with serialized encode/sample and per-branch state restore."""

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
        """Legacy: reset shared model under lock (prefer reset_branch)."""
        with self.lock:
            self.model.reset()

    def reset_branch(self, state: BranchPolicyState) -> None:
        with self.lock:
            self.model.reset()
            self.model.rollout_step_counter = 0
            self.model.pred_action_seq = None
        state.rollout_step_counter = 0
        state.pred_action_seq = None

    def preprocess(self, raw: dict, official) -> dict:
        from smoke_flower_calvin import official_preprocess

        return official_preprocess(
            {"rgb_static": raw["rgb"]["rgb_static"], "rgb_gripper": raw["rgb"]["rgb_gripper"]},
            official,
        )

    def encode_then_sample(self, slot: BranchPolicyState, obs, goal, sample: bool):
        from skill_handoff_3d.flower_split import observation_batch, valid_token_mean
        from smoke_flower_calvin import seed_chunk

        torch = self.torch
        with self.lock, torch.inference_mode():
            # Atomically restore this branch's mutable FLOWER state.
            self.model.rollout_step_counter = int(slot.rollout_step_counter)
            self.model.pred_action_seq = slot.pred_action_seq

            features = self.model.encode_observations(observation_batch(obs, goal))
            feat = np.ascontiguousarray(valid_token_mean(features).detach().cpu().numpy(), dtype=np.float32)
            actions = None
            chunk_record = None
            if sample:
                seeded = seed_chunk(0, slot.chain_id, slot.subtask_idx, slot.chunk_idx)
                device = features["features"].device
                # Branch-local generator under lock (no unlocked global monkey-patch).
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seeded["torch_seed"]))
                noise = torch.randn(
                    len(features["features"]),
                    int(self.model.act_window_size),
                    int(self.model.action_dim),
                    device=device,
                    generator=gen,
                )
                captured = [np.array(noise.detach().contiguous().cpu().numpy(), copy=True)]

                def hooked(*args, **kwargs):
                    # Any internal draws while locked still serialize via flower_lock.
                    if "generator" not in kwargs:
                        kwargs = dict(kwargs)
                        kwargs["generator"] = gen
                    tensor = self.real_randn(*args, **kwargs)
                    captured.append(np.array(tensor.detach().contiguous().cpu().numpy(), copy=True))
                    return tensor

                torch.randn = hooked
                try:
                    sequence = self.model.sample_actions(noise, features, inference=True)
                    if torch.cuda.is_available() and str(device).startswith("cuda"):
                        torch.cuda.synchronize()
                finally:
                    torch.randn = self.real_randn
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
                self.model.rollout_step_counter = 0
            # Save branch-private state back out of the shared model.
            slot.rollout_step_counter = int(getattr(self.model, "rollout_step_counter", 0))
            pred = getattr(self.model, "pred_action_seq", None)
            slot.pred_action_seq = None if pred is None else pred.detach().clone()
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
        slot = BranchPolicyState(chain_id)
        slot.begin(int(prior["index"]))
        policy.reset_branch(slot)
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
    slot = BranchPolicyState(chain_id)
    slot.begin(int(current["index"]))
    policy.reset_branch(slot)
    raw = session.observe(True)
    obs = policy.preprocess(raw, official)
    goal = {"lang_text": current["lang"]}
    feat0, actions, chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
    previous_feat = None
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
            feat, next_actions, next_chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
            return {
                "raw": raw,
                "comparisons": comparisons,
                "all_matched": all(c["match"] for c in comparisons),
                "slot": {
                    "subtask_idx": slot.subtask_idx,
                    "chunk_idx": slot.chunk_idx,
                    "rollout_step_counter": slot.rollout_step_counter,
                },
                "policy_state": slot.fork(),
                "feat0": feat0,
                "previous_feat": previous_feat,
                "feat_at_cand": feat,
                "next_action_chunk_sha256": next_chunk["action_chunk_sha256"],
                "next_actions": next_actions,
                "policy_counters": {
                    "rollout_step_counter": int(slot.rollout_step_counter),
                    "multistep": int(getattr(policy.model, "multistep", -1)),
                    "chunk_idx": int(slot.chunk_idx),
                },
            }
        obs = policy.preprocess(raw, official)
        previous_feat, actions, chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
    raise RuntimeError(f"t_cand={t_cand} not found in subtask {subtask_index}")


def hard_assert_sealed_command_match(comparisons: list[dict], context: str = "") -> None:
    """Raise immediately if any rebuilt command block diverges from Gate 1A sealed bits."""
    bad = [c for c in comparisons if not c.get("match")]
    if bad:
        raise RuntimeError(
            f"sealed_command_match failed{(' @ ' + context) if context else ''}: "
            f"{len(bad)} mismatched block(s); first={bad[0]}"
        )


def rebuild_detector_scores_along_replay(
    session,
    policy: FlowerPolicy,
    detector: BranchDetector,
    official,
    sealed: dict,
    subtask_index: int,
    t_cand: int,
    skip_render: bool = True,
) -> dict:
    """Replay sealed bits while rebuilding FLOWER features + detector scores up to t_cand."""
    from skill_handoff_3d.env_action import command_bits, env_command
    from gate1a_287 import boundary_feature, grids, robot_from_raw

    chain_id = sealed["chain_id"]
    score_rows = []
    # Advance physics through prior subtasks without detector (detector resets per subtask).
    for prior in sealed["subtasks"][:subtask_index]:
        session.begin_task(prior["name"], prior["lang"])
        for block in prior["blocks"]:
            for i, bits in enumerate(block["command_bits"]):
                is_last = block is prior["blocks"][-1] and i == len(block["command_bits"]) - 1
                use_skip = bool(skip_render and not is_last)
                session.step_bits(bits, include_images=not use_skip, skip_render=use_skip, timeout=300)
        if skip_render:
            session.observe(True)

    current = sealed["subtasks"][subtask_index]
    session.begin_task(current["name"], current["lang"])
    detector.reset()
    slot = BranchPolicyState(chain_id)
    slot.begin(int(current["index"]))
    policy.reset_branch(slot)
    raw = session.observe(True)
    obs = policy.preprocess(raw, official)
    goal = {"lang_text": current["lang"]}
    feat0, actions, _chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
    robot0 = robot_from_raw(raw)
    initial_grids = grids(raw)
    previous_grids = None
    previous_feat = None
    next_actions = None
    for block in current["blocks"]:
        t_phys = int(block["t_phys"])
        sealed_bits = block["command_bits"]
        rebuilt_bits = [command_bits(env_command(actions[i])) for i in range(10)]
        for i, bits in enumerate(sealed_bits):
            is_last = t_phys == t_cand and i == len(sealed_bits) - 1
            use_skip = bool(skip_render and not is_last)
            raw = session.step_bits(bits, include_images=not use_skip, skip_render=use_skip, timeout=300)
        if skip_render:
            raw = session.observe(True)
        obs = policy.preprocess(raw, official)
        robot = robot_from_raw(raw)
        current_grids = grids(raw)
        # Encode features at every boundary; sample the *next* chunk for continuation.
        # At t_cand, next_chunk_idx (pre-sample) must equal t_cand // 10.
        if t_phys < t_cand:
            feat, next_actions, _chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
        else:
            expected_next = int(t_cand) // 10
            if int(slot.chunk_idx) != expected_next:
                raise RuntimeError(
                    f"pre-sample chunk_idx={slot.chunk_idx} != t_cand//10={expected_next}"
                )
            feat, next_actions, _chunk = policy.encode_then_sample(slot, obs, goal, sample=True)
        feature = boundary_feature(
            int(current["index"]), t_phys, feat, feat0, previous_feat,
            robot, robot0, sealed_bits, 0.0, current["lang"], raw,
            initial_grids, previous_grids,
        )
        pred = detector.step_public(feature, t_phys)
        sealed_score = float(block["detector_score"])
        score_rows.append({
            "t_phys": t_phys,
            "score": float(pred["score"]),
            "sealed_score": sealed_score,
            "match": abs(float(pred["score"]) - sealed_score) <= DETECTOR_SCORE_TOL,
            "command_bits_match": rebuilt_bits == sealed_bits,
            "rgb_static_sha256": rgb_sha256_from_raw(raw, "rgb_static"),
            "rgb_gripper_sha256": rgb_sha256_from_raw(raw, "rgb_gripper"),
            "sealed_rgb_static_sha256": block["rgb_static_sha256"],
            "sealed_rgb_gripper_sha256": block["rgb_gripper_sha256"],
            "rgb_match": (
                rgb_sha256_from_raw(raw, "rgb_static") == block["rgb_static_sha256"]
                and rgb_sha256_from_raw(raw, "rgb_gripper") == block["rgb_gripper_sha256"]
            ),
        })
        if t_phys == t_cand:
            expected_rows = t_cand // 10
            if len(detector.public_rows) != expected_rows:
                raise RuntimeError(
                    f"detector_prefix_rows length {len(detector.public_rows)} != t_cand//10={expected_rows}"
                )
            # next_chunk_idx is the index that was used to sample continuation actions (= t_cand//10).
            next_chunk_idx = int(t_cand) // 10
            ctx = {
                "subtask_index": int(current["index"]),
                "t_cand": int(t_cand),
                "lang": current["lang"],
                "feat0": copy.deepcopy(feat0),
                "robot0": copy.deepcopy(robot0),
                "initial_grids": copy.deepcopy(initial_grids),
                "previous_feat": copy.deepcopy(feat),
                "previous_grids": copy.deepcopy(current_grids),
                "detector_prefix_rows": copy.deepcopy(detector.public_rows),
                "triggered": bool(detector.triggered),
                "next_chunk_idx": next_chunk_idx,
                "next_actions": None if next_actions is None else np.array(next_actions, copy=True),
                # policy_state after sampling continuation chunk (chunk_idx == next_chunk_idx + 1)
                "policy_state": slot.fork(),
                "gripper_sign": float(block.get("gripper_cmd_last", 1.0)),
            }
            return {"rows": score_rows, "raw": raw, "final": score_rows[-1], "prefix_ctx": ctx}
        previous_feat = feat
        previous_grids = current_grids
        actions = next_actions
    raise RuntimeError(f"t_cand={t_cand} not found in subtask {subtask_index}")


def build_subtask_prefix_ctx(
    session,
    policy: FlowerPolicy,
    detector: BranchDetector,
    official,
    sealed: dict,
    subtask_index: int,
    t_cand: int,
    skip_render: bool = True,
) -> dict:
    """Build read-only mid-subtask continuation context from t=0 .. t_cand."""
    scored = rebuild_detector_scores_along_replay(
        session, policy, detector, official, sealed, subtask_index, t_cand, skip_render=skip_render,
    )
    ctx = scored["prefix_ctx"]
    if int(ctx["next_chunk_idx"]) != int(t_cand) // 10:
        raise RuntimeError(
            f"next_chunk_idx={ctx['next_chunk_idx']} != t_cand//10={t_cand // 10}"
        )
    return ctx


def fork_prefix_ctx(ctx: dict) -> dict:
    """Deep-copy prefix context for one branch (detector history + feat anchors)."""
    return {
        "subtask_index": int(ctx["subtask_index"]),
        "t_cand": int(ctx["t_cand"]),
        "lang": ctx["lang"],
        "feat0": copy.deepcopy(ctx["feat0"]),
        "robot0": copy.deepcopy(ctx["robot0"]),
        "initial_grids": copy.deepcopy(ctx["initial_grids"]),
        "previous_feat": copy.deepcopy(ctx["previous_feat"]),
        "previous_grids": copy.deepcopy(ctx["previous_grids"]),
        "detector_prefix_rows": copy.deepcopy(ctx["detector_prefix_rows"]),
        "triggered": bool(ctx["triggered"]),
        "next_chunk_idx": int(ctx["next_chunk_idx"]),
        "next_actions": None if ctx.get("next_actions") is None else np.array(ctx["next_actions"], copy=True),
        "policy_state": ctx["policy_state"].fork(),
        "gripper_sign": float(ctx.get("gripper_sign", 1.0)),
    }


def verify_sealed_match_on_gpu(
    session,
    policy: FlowerPolicy,
    detector: BranchDetector,
    official,
    sealed: dict,
    subtask_index: int,
    t_cand: int,
    skip_render: bool = True,
) -> dict:
    """Hard gate before seven-arm expand: command bits, RGB, and detector score must match sealed.

    Raises RuntimeError on any mismatch — callers must abort before seven-arm work.
    """
    rebuilt = rebuild_flower_along_replay(
        session, policy, official, sealed, subtask_index, t_cand, skip_render=skip_render,
    )
    hard_assert_sealed_command_match(
        rebuilt["comparisons"],
        context=f"chain={sealed.get('chain_id')} sub={subtask_index} t={t_cand}",
    )
    # Reset env for detector path (session already advanced); caller should pass a fresh session
    # OR we require detector rebuild on a separate session. Here we only validate flower result
    # RGB from the landed raw against the sealed block at t_cand.
    sealed_block = None
    for block in sealed["subtasks"][subtask_index]["blocks"]:
        if int(block["t_phys"]) == int(t_cand):
            sealed_block = block
            break
    if sealed_block is None:
        raise RuntimeError(f"sealed block missing at t_cand={t_cand}")
    rgb_static = rgb_sha256_from_raw(rebuilt["raw"], "rgb_static")
    rgb_gripper = rgb_sha256_from_raw(rebuilt["raw"], "rgb_gripper")
    if rgb_static != sealed_block["rgb_static_sha256"] or rgb_gripper != sealed_block["rgb_gripper_sha256"]:
        raise RuntimeError(
            f"sealed RGB mismatch chain={sealed.get('chain_id')} t={t_cand} "
            f"static={rgb_static} vs {sealed_block['rgb_static_sha256']} "
            f"gripper={rgb_gripper} vs {sealed_block['rgb_gripper_sha256']}"
        )
    return {
        "sealed_command_match": True,
        "rgb_match": True,
        "comparisons": rebuilt["comparisons"],
        "rgb_static_sha256": rgb_static,
        "rgb_gripper_sha256": rgb_gripper,
        "sealed_detector_score": float(sealed_block["detector_score"]),
        "detector_score_pending_separate_session": True,
        "raw": rebuilt["raw"],
        "rebuilt": rebuilt,
    }


def verify_sealed_match_detector_on_session(
    session,
    policy: FlowerPolicy,
    detector: BranchDetector,
    official,
    sealed: dict,
    subtask_index: int,
    t_cand: int,
    skip_render: bool = True,
) -> dict:
    """Second half of the sealed gate: detector score at t_cand on a fresh session."""
    scored = rebuild_detector_scores_along_replay(
        session, policy, detector, official, sealed, subtask_index, t_cand, skip_render=skip_render,
    )
    final = scored["final"]
    if not final["command_bits_match"]:
        raise RuntimeError(
            f"detector-path command bits mismatch at t={t_cand} chain={sealed.get('chain_id')}"
        )
    if not final["rgb_match"]:
        raise RuntimeError(
            f"detector-path RGB mismatch at t={t_cand} chain={sealed.get('chain_id')}"
        )
    if not final["match"]:
        raise RuntimeError(
            f"detector_score mismatch chain={sealed.get('chain_id')} t={t_cand} "
            f"got={final['score']} sealed={final['sealed_score']}"
        )
    return {
        "sealed_command_match": True,
        "rgb_match": True,
        "detector_score_match": True,
        "detector_score": final["score"],
        "sealed_detector_score": final["sealed_score"],
        "rows": scored["rows"],
    }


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


def public_observation_pack(
    raw: dict,
    *,
    policy: FlowerPolicy | None = None,
    official=None,
    lang: str | None = None,
    extract_valid_token_mean: bool = False,
) -> dict:
    """Compact public observation representation for I_peek / I_return audits."""
    from gate1a_287 import grids, robot_from_raw

    static_g, grip_g = grids(raw)
    robot = robot_from_raw(raw)
    pack = {
        "rgb_static_sha256": rgb_sha256_from_raw(raw, "rgb_static"),
        "rgb_gripper_sha256": rgb_sha256_from_raw(raw, "rgb_gripper"),
        "ee_pos": list(raw["physics"]["ee_pos"]),
        "static_grid": np.asarray(static_g, dtype=np.float32).reshape(8, 8, 3).tolist(),
        "gripper_grid": np.asarray(grip_g, dtype=np.float32).reshape(4, 4, 3).tolist(),
        "robot_obs": np.asarray(robot, dtype=np.float64).tolist(),
        "valid_token_mean": None,
    }
    if extract_valid_token_mean and policy is not None and official is not None:
        obs = policy.preprocess(raw, official)
        slot = BranchPolicyState("peek_public_feat")
        feat, _, _ = policy.encode_then_sample(slot, obs, {"lang_text": lang or ""}, sample=False)
        pack["valid_token_mean"] = np.asarray(feat, dtype=np.float32).reshape(-1).tolist()
    return pack


def _save_peek_rgb_png(peek_obs_dir: Path | None, atom_id: str, tag: str, raw: dict) -> dict | None:
    if peek_obs_dir is None:
        return None
    peek_obs_dir.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
    except ImportError:
        Image = None
    files = {}
    for cam, key in (("static", "rgb_static"), ("gripper", "rgb_gripper")):
        arr = np.asarray(raw["rgb"][key], dtype=np.uint8)
        path = peek_obs_dir / f"{atom_id}_{tag}_{cam}.png"
        if Image is not None:
            Image.fromarray(arr).save(path)
        else:
            # Fallback: raw bytes sidecar (tests may run without PIL).
            path = path.with_suffix(".npy")
            np.save(path, arr)
        files[f"{tag}_{cam}"] = str(path)
    return files


def _save_peek_npz(peek_obs_dir: Path | None, atom_id: str, payload: dict) -> str | None:
    if peek_obs_dir is None:
        return None
    peek_obs_dir.mkdir(parents=True, exist_ok=True)
    path = peek_obs_dir / f"{atom_id}.npz"
    np.savez_compressed(path, **{
        k: np.asarray(v) for k, v in payload.items() if v is not None
    })
    return str(path)


def run_peek_prefix(
    session,
    clock: DualClock,
    budget: BranchBudget,
    gripper_sign: float,
    stay: bool = False,
    *,
    policy: FlowerPolicy | None = None,
    official=None,
    lang: str | None = None,
    peek_obs_dir: Path | None = None,
    atom_id: str | None = None,
    arm_tag: str = "peek",
) -> dict:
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
    extract_vtm = policy is not None and official is not None
    i_peek = public_observation_pack(
        apex_raw, policy=policy, official=official, lang=lang, extract_valid_token_mean=extract_vtm,
    )
    i_peek["step"] = PEEK_OUT_STEPS
    peek_deriv = {
        "static_prefix": i_peek["rgb_static_sha256"][:16],
        "static_grid": i_peek["static_grid"],
        "gripper_grid": i_peek["gripper_grid"],
        "robot_obs": i_peek["robot_obs"],
        "valid_token_mean": i_peek.get("valid_token_mean"),
    }
    oracle_at_apex = bool(apex_raw.get("oracle"))
    atom = atom_id or f"peek_t{clock.t_phys}"
    png_files = {}
    saved = _save_peek_rgb_png(peek_obs_dir, atom, "I_peek", apex_raw)
    if saved:
        png_files.update(saved)
    if stay:
        budget.peek_used += 1
        if clock.t_det != t_det_before:
            raise RuntimeError("peek advanced t_det")
        # Construction-time Blind strip — I_peek and derivatives are None, never post-hoc.
        informed = {
            "I_peek": copy.deepcopy(i_peek),
            "I_return": None,
            "I_peek_derivatives": copy.deepcopy(peek_deriv),
        }
        blind = {"I_peek": None, "I_return": None, "I_peek_derivatives": None}
        npz = _save_peek_npz(peek_obs_dir, f"{atom}_{arm_tag}", {
            "I_peek_static_grid": i_peek["static_grid"],
            "I_peek_gripper_grid": i_peek["gripper_grid"],
            "I_peek_robot_obs": i_peek["robot_obs"],
            "I_peek_valid_token_mean": i_peek.get("valid_token_mean"),
        })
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
            "peek_obs_files": {"npz": npz, **png_files},
        }
    for i in range(PEEK_RETURN_STEPS):
        cmd = make_relative(session, back, gripper_sign)
        commands.append(cmd.tolist())
        return_raw = session.step(cmd, include_images=True, timeout=300)
        clock.t_phys += 1
    i_return = public_observation_pack(
        return_raw, policy=policy, official=official, lang=lang, extract_valid_token_mean=extract_vtm,
    )
    i_return["step"] = PEEK_TOTAL_STEPS
    saved_ret = _save_peek_rgb_png(peek_obs_dir, atom, "I_return", return_raw)
    if saved_ret:
        png_files.update(saved_ret)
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
        "I_peek_derivatives": copy.deepcopy(peek_deriv),
    }
    blind = {"I_peek": None, "I_return": copy.deepcopy(i_return), "I_peek_derivatives": None}
    npz = _save_peek_npz(peek_obs_dir, f"{atom}_{arm_tag}", {
        "I_peek_static_grid": i_peek["static_grid"],
        "I_peek_gripper_grid": i_peek["gripper_grid"],
        "I_peek_robot_obs": i_peek["robot_obs"],
        "I_peek_valid_token_mean": i_peek.get("valid_token_mean"),
        "I_return_static_grid": i_return["static_grid"],
        "I_return_gripper_grid": i_return["gripper_grid"],
        "I_return_robot_obs": i_return["robot_obs"],
        "I_return_valid_token_mean": i_return.get("valid_token_mean"),
    })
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
        "peek_obs_files": {"npz": npz, **png_files},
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
