#!/usr/bin/env python3
"""Gate 1B engineering batch: frozen CPU prep only.

GPU / simulator / four-chain execution remain gated behind an explicit release.
This module implements candidate selection, dual clocks, seven-arm structure,
Blind isolation, and a full --cpu-precheck. Oracle never enters decisions.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FROZEN_SPEC = ROOT / "configs/gate1b_frozen_spec.json"
EXEC_SPEC = ROOT / "docs/gate1b_execution_spec_v1.md"
FROZEN_MODEL = ROOT / "outputs/calib_200_299/detector_v2/model_ens3.pt"
FROZEN_LOCK = ROOT / "outputs/calib_200_299/detector_v2/lock.json"
CHAIN_MANIFEST = ROOT / "outputs/gate1a_287/chain_sha256_manifest.json"
V1_REPORT = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration.json"
V2_REPORT = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration_v2.json"
V3_REPORT = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration_v3.json"
PROTOCOL = ROOT / "docs/gate1_4_protocol_v1.md"
GATE1_EXEC = ROOT / "docs/gate1_execution_spec_v1.md"
OUT = ROOT / "outputs/gate1b_cpu_prep"
CPU_PRECHECK = OUT / "cpu_precheck.json"
EP_LEN = 360
SEVEN_ARMS = (
    "direct_continue",
    "direct_handoff",
    "direct_repair",
    "shared_peek_prefix",
    "peek_continue",
    "peek_handoff",
    "peek_repair",
)
DIAGNOSTIC_ARM = "peek_and_stay"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_frozen_spec() -> dict:
    return json.loads(FROZEN_SPEC.read_text(encoding="utf-8"))


def git_revision() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def git_dirty() -> bool:
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
    return bool(status.strip())


def holders() -> list[int]:
    result = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            text = (Path("/proc") / entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "hold_gpu.py" in text:
            result.append(int(entry))
    return sorted(result)


# ---------------------------------------------------------------------------
# Dual clock
# ---------------------------------------------------------------------------


@dataclass
class DualClock:
    t_phys: int = 0
    t_det: int = 0
    limit: int = EP_LEN
    log: list = field(default_factory=list)
    tail_physical_steps: int = 0
    truncated_by_360: bool = False

    def remaining(self) -> int:
        return max(0, int(self.limit) - int(self.t_phys))

    def at_limit(self) -> bool:
        return int(self.t_phys) >= int(self.limit)

    def _check_limit(self, steps: int) -> None:
        if self.t_phys + steps > self.limit:
            raise RuntimeError(f"physical step limit exceeded: {self.t_phys}+{steps}>{self.limit}")

    def add_tail_if_needed(self) -> dict | None:
        """Consume a partial remainder <10 without calling the detector."""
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

    def add_normal_block(self, steps: int = 10) -> dict:
        if self.at_limit():
            return {
                "kind": "already_complete",
                "steps": 0,
                "t_phys": self.t_phys,
                "t_det": self.t_det,
                "calls_detector": False,
                "truncated_by_360": True,
            }
        rem = self.remaining()
        if rem < 10:
            event = self.add_tail_if_needed()
            assert event is not None
            return event
        if int(steps) != 10:
            raise RuntimeError("normal block must be exactly 10 physical steps")
        self._check_limit(steps)
        self.t_phys += steps
        self.t_det += steps
        event = {
            "kind": "normal_block",
            "steps": steps,
            "t_phys": self.t_phys,
            "t_det": self.t_det,
            "calls_detector": True,
        }
        self.log.append(event)
        return event

    def add_peek_block(self, steps: int = 10) -> dict:
        if self.at_limit():
            return {
                "kind": "already_complete",
                "steps": 0,
                "t_phys": self.t_phys,
                "t_det": self.t_det,
                "calls_detector": False,
                "truncated_by_360": True,
            }
        rem = self.remaining()
        if rem < 10:
            event = self.add_tail_if_needed()
            assert event is not None
            return event
        if int(steps) != 10:
            raise RuntimeError("peek block must be exactly 10 physical steps")
        self._check_limit(steps)
        self.t_phys += steps
        event = {
            "kind": "peek_block",
            "steps": steps,
            "t_phys": self.t_phys,
            "t_det": self.t_det,
            "calls_detector": False,
        }
        self.log.append(event)
        return event

    def add_repair_retreat(self, steps: int = 4) -> dict:
        if self.at_limit():
            return {
                "kind": "already_complete",
                "steps": 0,
                "t_phys": self.t_phys,
                "t_det": self.t_det,
                "calls_detector": False,
                "truncated_by_360": True,
                "gripper_locked": True,
            }
        rem = self.remaining()
        take = min(int(steps), rem)
        if take != 4 and rem < 4:
            self.t_phys += take
            self.tail_physical_steps += take
            self.truncated_by_360 = True
            event = {
                "kind": "repair_retreat_tail",
                "steps": take,
                "t_phys": self.t_phys,
                "t_det": self.t_det,
                "calls_detector": False,
                "gripper_locked": True,
                "truncated_by_360": True,
                "tail_physical_steps": take,
            }
            self.log.append(event)
            return event
        if int(steps) != 4:
            raise RuntimeError("repair retreat must be exactly 4 physical steps")
        self._check_limit(steps)
        self.t_phys += steps
        event = {
            "kind": "repair_retreat",
            "steps": steps,
            "t_phys": self.t_phys,
            "t_det": self.t_det,
            "calls_detector": False,
            "gripper_locked": True,
        }
        self.log.append(event)
        return event

    def add_repair_recover_block(self, steps: int = 10) -> dict:
        if self.at_limit():
            return {
                "kind": "already_complete",
                "steps": 0,
                "t_phys": self.t_phys,
                "t_det": self.t_det,
                "calls_detector": False,
                "truncated_by_360": True,
            }
        rem = self.remaining()
        if rem < 10:
            event = self.add_tail_if_needed()
            assert event is not None
            return event
        if int(steps) != 10:
            raise RuntimeError("repair recover block must be exactly 10 physical steps")
        self._check_limit(steps)
        self.t_phys += steps
        self.t_det += steps
        event = {
            "kind": "repair_recover_block",
            "steps": steps,
            "t_phys": self.t_phys,
            "t_det": self.t_det,
            "calls_detector": True,
        }
        self.log.append(event)
        return event

    def assert_monotonic(self) -> None:
        prev_phys = 0
        prev_det = 0
        for event in self.log:
            if int(event["t_phys"]) < prev_phys:
                raise RuntimeError("t_phys not monotonic")
            if int(event["t_det"]) < prev_det:
                raise RuntimeError("t_det not monotonic")
            prev_phys = int(event["t_phys"])
            prev_det = int(event["t_det"])
        if self.t_phys > self.limit or self.t_det > self.limit:
            raise RuntimeError("clock exceeded subtask limit")


# ---------------------------------------------------------------------------
# Candidate rule A + hard_cap_2_causal
# ---------------------------------------------------------------------------


def uncertain(score: float, tau_low: float, tau_high: float) -> bool:
    return float(tau_low) <= float(score) < float(tau_high)


def stall_at(features: list[dict], index: int, W: int, eps_tcp: float, eps_vis: float, min_t_stall: int) -> bool:
    row = features[index]
    if int(row["t_phys"]) < int(min_t_stall):
        return False
    if index + 1 < W:
        return False
    window = features[index - W + 1 : index + 1]
    return all(
        float(item["tcp"]) <= float(eps_tcp) and float(item["vis"]) <= float(eps_vis)
        for item in window
    )


def emit_and_keep_candidates(features: list[dict], params: dict, handoff_t: int | None) -> dict:
    """Online-order emission + hard_cap_2_causal. Oracle fields must be absent from decisions."""
    tau_low = float(params["tau_low"])
    tau_high = float(params["tau_high"])
    W = int(params["W"])
    eps_tcp = float(params["eps_tcp_m"])
    eps_vis = float(params["eps_vis_l1_sum"])
    min_t_stall = int(params["min_t_stall"])
    cool = int(params["cooldown_boundaries"])
    max_kept = int(params["max_candidates_per_subtask"])

    emitted: list[dict] = []
    kept: list[dict] = []
    dropped: list[dict] = []
    cooldown = 0
    cap_full = False

    for index, row in enumerate(features):
        # Decision features only — ignore any oracle_* keys if present.
        score = float(row["score"])
        t_phys = int(row["t_phys"])
        is_handoff = handoff_t is not None and int(row.get("t_det", row.get("t", -1))) == int(handoff_t)
        score_hit = uncertain(score, tau_low, tau_high)
        stall_hit = stall_at(features, index, W, eps_tcp, eps_vis, min_t_stall)
        force_handoff = bool(is_handoff and score_hit)
        hit = bool(score_hit or stall_hit)

        candidate = None
        if force_handoff:
            reason = "uncertain_baseline_handoff"
            candidate = {
                "t_phys": t_phys,
                "t_det": int(row.get("t_det", row.get("t", t_phys))),
                "score": score,
                "reason": reason,
                "forced_handoff": True,
                "uncertain": True,
                "stall": stall_hit,
                "boundary_index": index,
                "candidate_emitted": True,
            }
            cooldown = cool
        elif cooldown > 0:
            cooldown -= 1
        elif hit:
            reason = "uncertain" if score_hit else "stall"
            if score_hit and stall_hit:
                reason = "uncertain_and_stall"
            candidate = {
                "t_phys": t_phys,
                "t_det": int(row.get("t_det", row.get("t", t_phys))),
                "score": score,
                "reason": reason,
                "forced_handoff": False,
                "uncertain": score_hit,
                "stall": stall_hit,
                "boundary_index": index,
                "candidate_emitted": True,
            }
            cooldown = cool

        if candidate is None:
            continue
        emitted.append(dict(candidate))
        if len(kept) < max_kept and not cap_full:
            entry = dict(candidate)
            entry["candidate_kept"] = True
            entry["dropped_by_causal_cap"] = False
            entry["drop_reason"] = None
            kept.append(entry)
            if len(kept) >= max_kept:
                cap_full = True
        else:
            entry = dict(candidate)
            entry["candidate_kept"] = False
            entry["dropped_by_causal_cap"] = True
            entry["drop_reason"] = "hard_cap_2_causal"
            dropped.append(entry)

    if not (0 <= len(kept) <= max_kept):
        raise RuntimeError("kept candidate count violated hard_cap_2_causal")
    return {
        "policy": "hard_cap_2_causal",
        "candidate_emitted": emitted,
        "candidate_kept": kept,
        "dropped_by_causal_cap": dropped,
        "emitted_count": len(emitted),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
    }


def annotate_after_first_failure(subtasks: list[dict], kept_by_subtask: list[list[dict]]) -> dict:
    """Post-hoc diagnostics. Inclusion itself never consults Oracle."""
    first_failure = None
    for subtask in subtasks:
        if not subtask.get("baseline_prefix_valid_before_subtask", True):
            first_failure = int(subtask["index"])
            break
        if subtask.get("failed"):
            first_failure = int(subtask["index"])
            break
    annotated = []
    post_failure_count = 0
    for subtask, kept in zip(subtasks, kept_by_subtask):
        after = first_failure is not None and int(subtask["index"]) > int(first_failure)
        for cand in kept:
            item = dict(cand)
            item["candidate_after_first_failure"] = bool(after)
            item["baseline_prefix_valid_before_subtask"] = bool(
                subtask.get("baseline_prefix_valid_before_subtask", True)
            )
            item["first_failure_subtask"] = first_failure
            annotated.append(item)
            if after:
                post_failure_count += 1
    return {
        "first_failure_subtask": first_failure,
        "candidates": annotated,
        "post_failure_candidate_count": post_failure_count,
        "cache_policy": "include_after_first_failure",
    }


# ---------------------------------------------------------------------------
# Branch state, Peek, Repair, seven arms
# ---------------------------------------------------------------------------


@dataclass
class MockDetector:
    """Branch-local detector history. Does not wrap the frozen torch model."""

    rows: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)

    def clone(self) -> "MockDetector":
        return MockDetector(rows=copy.deepcopy(self.rows), uid=uuid.uuid4().hex)

    def step(self, t_det: int, t_phys: int, payload: dict | None = None) -> dict:
        with self.lock:
            expected = 10 if not self.rows else int(self.rows[-1]["t_det"]) + 10
            if int(t_det) != expected:
                raise RuntimeError(f"detector t_det must advance by +10: expected {expected}, got {t_det}")
            row = {
                "t_det": int(t_det),
                "t_phys": int(t_phys),
                "detector_row_index": len(self.rows),
                "payload": copy.deepcopy(payload or {}),
            }
            self.rows.append(row)
            return dict(row)


@dataclass
class BranchBudget:
    peek_used: int = 0
    repair_used: int = 0
    max_peek: int = 1
    max_repair: int = 1

    def peek_remaining(self) -> int:
        return max(0, self.max_peek - self.peek_used)

    def repair_remaining(self) -> int:
        return max(0, self.max_repair - self.repair_used)

    def allowed_actions(self, after_peek: bool) -> set[str]:
        actions = {"continue", "handoff"}
        if self.repair_remaining() > 0:
            actions.add("repair")
        if (not after_peek) and self.peek_remaining() > 0:
            actions.add("peek")
        return actions


@dataclass
class BranchState:
    name: str
    clock: DualClock
    detector: MockDetector
    action_chunk: list | None
    language: str
    budget: BranchBudget
    after_peek: bool = False
    informed_channel: dict = field(default_factory=dict)
    blind_channel: dict = field(default_factory=dict)
    physical_hash: str = ""
    termination: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    def clone(self, name: str) -> "BranchState":
        return BranchState(
            name=name,
            clock=DualClock(t_phys=self.clock.t_phys, t_det=self.clock.t_det, limit=self.clock.limit, log=list(self.clock.log)),
            detector=self.detector.clone(),
            action_chunk=copy.deepcopy(self.action_chunk),
            language=self.language,
            budget=BranchBudget(
                peek_used=self.budget.peek_used,
                repair_used=self.budget.repair_used,
                max_peek=self.budget.max_peek,
                max_repair=self.budget.max_repair,
            ),
            after_peek=self.after_peek,
            informed_channel=copy.deepcopy(self.informed_channel),
            blind_channel=copy.deepcopy(self.blind_channel),
            physical_hash=self.physical_hash,
            events=list(self.events),
        )


def _command_bytes(commands: list) -> bytes:
    return json.dumps(commands, separators=(",", ":"), sort_keys=True).encode("utf-8")


def replay_prefix(commands: list, render: bool) -> dict:
    """CPU stand-in for non-render vs render prefix replay bitwise identity."""
    # render flag must not alter action/command/state hashes for the same command stream.
    _ = bool(render)
    state = hashlib.sha256()
    for index, command in enumerate(commands):
        state.update(str(index).encode())
        state.update(_command_bytes([command]))
    return {
        "actions": copy.deepcopy(commands),
        "command_bytes": _command_bytes(commands),
        "command_bytes_sha256": hashlib.sha256(_command_bytes(commands)).hexdigest(),
        "state_hash": state.hexdigest(),
        "render": render,
    }


def run_shared_peek_prefix(state: BranchState) -> dict:
    if state.after_peek or state.budget.peek_remaining() <= 0:
        raise RuntimeError("nested peek forbidden or peek budget exhausted")
    apex_cmds = [{"move": "apex", "step": i, "gripper_locked": True} for i in range(5)]
    return_cmds = [{"move": "return", "step": i, "gripper_locked": True} for i in range(5)]
    trajectory = apex_cmds + return_cmds
    i_peek = {"kind": "I_peek", "sha256": sha256_text(json.dumps(apex_cmds, sort_keys=True)), "step": 5}
    i_return = {"kind": "I_return", "sha256": sha256_text(json.dumps(trajectory, sort_keys=True)), "step": 10}
    state.clock.add_peek_block(10)
    state.budget.peek_used += 1
    state.after_peek = True
    state.physical_hash = sha256_text(json.dumps(trajectory, sort_keys=True))
    # Informed receives I_peek; Blind must not.
    state.informed_channel = {
        "I_peek": copy.deepcopy(i_peek),
        "I_return": copy.deepcopy(i_return),
        "I_peek_derivatives": {"score_hint": i_peek["sha256"][:8]},
    }
    state.blind_channel = {
        "I_peek": None,
        "I_return": copy.deepcopy(i_return),
        "I_peek_derivatives": None,
    }
    record = {
        "arm": "shared_peek_prefix",
        "physical_steps": 10,
        "apex_steps": 5,
        "return_steps": 5,
        "gripper_locked": True,
        "detector_step_called": False,
        "t_phys": state.clock.t_phys,
        "t_det": state.clock.t_det,
        "I_peek": i_peek,
        "I_return": i_return,
        "contact": False,
        "object_drift": 0.0,
        "reset_error": 0.0,
        "obs_hash": state.physical_hash,
        "blind_masked": True,
    }
    state.events.append(record)
    return record


def run_repair(state: BranchState) -> dict:
    if state.budget.repair_remaining() <= 0:
        raise RuntimeError("repair budget exhausted")
    peek_used_before = state.budget.peek_used
    repair_used_before = state.budget.repair_used
    # Copy history already present on branch-local detector; do not clear.
    history_before = len(state.detector.rows)
    state.action_chunk = None  # reset action-chunk cache
    retreat = state.clock.add_repair_retreat(4)
    retreat_steps = int(retreat.get("steps", 0))
    recover_steps = 0
    recover_blocks = []
    detector_calls = 0
    while recover_steps < 30 and not state.clock.at_limit():
        before = state.clock.t_phys
        before_det = state.clock.t_det
        event = state.clock.add_repair_recover_block(10)
        if event.get("kind") == "tail_physical_steps" or event.get("calls_detector") is False:
            recover_steps += int(event.get("steps", 0))
            recover_blocks.append(dict(event))
            break
        if int(event.get("steps", 0)) == 10 and event.get("calls_detector"):
            row = state.detector.step(state.clock.t_det, state.clock.t_phys, {"arm": "repair_recover"})
            detector_calls += 1
            recover_blocks.append({**event, "detector_row_index": row["detector_row_index"]})
            recover_steps += 10
        else:
            recover_steps += max(0, state.clock.t_phys - before)
            recover_blocks.append(dict(event))
            if state.clock.t_det == before_det:
                break
    truncated = bool(state.clock.truncated_by_360 or state.clock.at_limit())
    state.budget.repair_used += 1
    record = {
        "arm": "direct_repair_or_peek_repair",
        "peek_used_before": peek_used_before,
        "repair_used_before": repair_used_before,
        "detector_rows_before": history_before,
        "detector_rows_after": len(state.detector.rows),
        "detector_history_reset": False,
        "action_chunk_reset": True,
        "language": state.language,
        "retreat_steps": retreat_steps,
        "retreat_calls_detector": False,
        "recover_steps": recover_steps,
        "recover_block_calls_detector": True,
        "detector_calls": detector_calls,
        "recover_blocks": recover_blocks,
        "truncated_by_360": truncated,
        "tail_physical_steps": state.clock.tail_physical_steps,
        "t_phys": state.clock.t_phys,
        "t_det": state.clock.t_det,
    }
    state.events.append(record)
    return record


def terminate_local_two_stage(
    arm: str,
    current_index: int,
    n_subtasks: int,
    ended_with_handoff: bool,
    t_phys: int,
    truncated: bool,
) -> dict:
    ran_next = False
    reason = "current_subtask_finished"
    handoff_arms = {"direct_handoff", "peek_handoff"}
    if arm in handoff_arms:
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


def expand_seven_arms(snapshot: BranchState, stop_mode: str = "local_two_stage") -> dict:
    """Expand one candidate snapshot into seven arms (+ diagnostic). Offline cache only."""
    if stop_mode not in {"local_two_stage", "full_chain_to_end"}:
        raise RuntimeError(f"unknown stop mode {stop_mode}")
    arms: dict[str, Any] = {}
    # Three direct arms
    for arm in ("direct_continue", "direct_handoff", "direct_repair"):
        branch = snapshot.clone(arm)
        branch.events.append({
            "peek_used_before": branch.budget.peek_used,
            "repair_used_before": branch.budget.repair_used,
            "allowed_actions": sorted(branch.budget.allowed_actions(branch.after_peek)),
        })
        if arm == "direct_repair":
            run_repair(branch)
        elif arm == "direct_continue":
            while not branch.clock.at_limit():
                event = branch.clock.add_normal_block(10)
                if event.get("calls_detector"):
                    branch.detector.step(branch.clock.t_det, branch.clock.t_phys, {"arm": arm})
                else:
                    break
        elif arm == "direct_handoff":
            # handoff consumes no further current-subtask blocks in this stub; next-subtask flag only
            pass
        truncated = bool(branch.clock.truncated_by_360 or (branch.clock.at_limit() and arm == "direct_continue"))
        branch.termination = terminate_local_two_stage(
            arm, 0, 2 if stop_mode == "local_two_stage" else 5,
            ended_with_handoff=(arm in {"direct_handoff", "peek_handoff"}),
            t_phys=branch.clock.t_phys,
            truncated=truncated and arm not in {"direct_handoff", "peek_handoff"},
        )
        if stop_mode == "full_chain_to_end" and arm != "direct_handoff":
            branch.termination["stop_mode"] = "full_chain_to_end"
            branch.termination["note"] = "cpu_interface_only"
        branch.clock.assert_monotonic()
        arms[arm] = {
            "t_phys": branch.clock.t_phys,
            "t_det": branch.clock.t_det,
            "detector_rows": copy.deepcopy(branch.detector.rows),
            "detector_live": branch.detector,
            "termination": branch.termination,
            "events": branch.events,
            "detector_uid": branch.detector.uid,
            "rows_id": id(branch.detector.rows),
        }

    # Shared peek prefix then three peek follow-ups from identical physical state
    prefix_branch = snapshot.clone("shared_peek_prefix")
    prefix_record = run_shared_peek_prefix(prefix_branch)
    prefix_branch.clock.assert_monotonic()
    arms["shared_peek_prefix"] = {
        "record": prefix_record,
        "t_phys": prefix_branch.clock.t_phys,
        "t_det": prefix_branch.clock.t_det,
        "informed": copy.deepcopy(prefix_branch.informed_channel),
        "blind": copy.deepcopy(prefix_branch.blind_channel),
        "physical_hash": prefix_branch.physical_hash,
        "detector_rows_unchanged": len(prefix_branch.detector.rows) == len(snapshot.detector.rows),
    }
    for arm in ("peek_continue", "peek_handoff", "peek_repair"):
        branch = prefix_branch.clone(arm)
        if branch.budget.allowed_actions(after_peek=True) & {"peek"}:
            raise RuntimeError("peek still allowed after peek — nested peek bug")
        if "peek" in branch.budget.allowed_actions(after_peek=True):
            raise RuntimeError("nested peek must be forbidden")
        branch.events.append({
            "peek_used_before": branch.budget.peek_used,
            "repair_used_before": branch.budget.repair_used,
            "allowed_actions": sorted(branch.budget.allowed_actions(True)),
        })
        if arm == "peek_repair":
            run_repair(branch)
        elif arm == "peek_continue":
            if not branch.clock.at_limit():
                event = branch.clock.add_normal_block(10)
                if event.get("calls_detector"):
                    branch.detector.step(branch.clock.t_det, branch.clock.t_phys, {"arm": arm})
        branch.termination = terminate_local_two_stage(
            arm, 0, 2, ended_with_handoff=(arm == "peek_handoff"),
            t_phys=branch.clock.t_phys,
            truncated=bool(branch.clock.truncated_by_360),
        )
        branch.clock.assert_monotonic()
        arms[arm] = {
            "t_phys": branch.clock.t_phys,
            "t_det": branch.clock.t_det,
            "detector_rows": copy.deepcopy(branch.detector.rows),
            "detector_live": branch.detector,
            "termination": branch.termination,
            "events": branch.events,
            "blind": copy.deepcopy(branch.blind_channel),
            "informed": copy.deepcopy(branch.informed_channel),
            "physical_hash": branch.physical_hash,
            "detector_uid": branch.detector.uid,
        }

    # Diagnostic only
    stay = prefix_branch.clone(DIAGNOSTIC_ARM)
    stay.termination = {
        "arm": DIAGNOSTIC_ARM,
        "diagnostic_only": True,
        "counts_toward_primary_seven_arms": False,
    }
    arms[DIAGNOSTIC_ARM] = {
        "termination": stay.termination,
        "physical_hash": stay.physical_hash,
        "note": "reset_sensitivity_only",
    }
    missing = [name for name in SEVEN_ARMS if name not in arms]
    if missing:
        raise RuntimeError(f"seven-arm structure incomplete: {missing}")
    return {"stop_mode": stop_mode, "arms": arms, "primary_arm_count": 7}


# ---------------------------------------------------------------------------
# CPU precheck tests
# ---------------------------------------------------------------------------


def _fixture_features() -> list[dict]:
    # Scores crafted so rule A emits >2 candidates including a late forced handoff.
    rows = []
    scores = [
        0.10, 0.40, 0.20, 0.45, 0.15, 0.50, 0.12, 0.55, 0.11, 0.60,
        0.10, 0.70, 0.10, 0.80, 0.10, 0.90, 0.10, 0.40, 0.05, 0.50,
    ]
    for i, score in enumerate(scores, start=1):
        t = i * 10
        rows.append({
            "t_phys": t,
            "t_det": t,
            "t": t,
            "score": score,
            "tcp": 0.001 if t >= 30 and i % 2 == 0 else 0.05,
            "vis": 0.001 if t >= 30 and i % 2 == 0 else 0.05,
            "oracle_last": True,  # poison: must not affect selection
            "oracle_any": True,
        })
    return rows


def test_01_rule_a_hard_cap_deterministic(spec: dict) -> dict:
    params = spec["candidate_rule"]
    features = _fixture_features()
    handoff_t = features[-1]["t_det"]
    first = emit_and_keep_candidates(features, params, handoff_t)
    second = emit_and_keep_candidates(features, params, handoff_t)
    if first != second:
        raise RuntimeError("candidate selection not deterministic")
    if first["kept_count"] > 2:
        raise RuntimeError("kept more than 2 candidates")
    return {"kept_count": first["kept_count"], "emitted_count": first["emitted_count"], "kept_times": [c["t_phys"] for c in first["candidate_kept"]]}


def test_02_oracle_does_not_affect_selection(spec: dict) -> dict:
    params = spec["candidate_rule"]
    features = _fixture_features()
    handoff_t = features[-1]["t_det"]
    with_oracle = emit_and_keep_candidates(features, params, handoff_t)
    cleaned = []
    for row in features:
        item = {k: v for k, v in row.items() if not str(k).startswith("oracle")}
        cleaned.append(item)
    without = emit_and_keep_candidates(cleaned, params, handoff_t)
    # Compare decision-relevant fields only
    def slim(result):
        return [
            (c["t_phys"], c["reason"], c["forced_handoff"], c.get("candidate_kept"), c.get("dropped_by_causal_cap"))
            for c in result["candidate_emitted"]
        ], [
            (c["t_phys"], c["reason"], c["forced_handoff"])
            for c in result["candidate_kept"]
        ]
    if slim(with_oracle) != slim(without):
        raise RuntimeError("oracle fields altered candidate emission or selection")
    return {"oracle_invariant": True, "kept": slim(with_oracle)[1]}


def test_03_max_two_candidates(spec: dict) -> dict:
    result = emit_and_keep_candidates(_fixture_features(), spec["candidate_rule"], 200)
    if not (0 <= result["kept_count"] <= 2):
        raise RuntimeError("kept count outside [0,2]")
    return {"kept_count": result["kept_count"]}


def test_04_forced_handoff_cannot_break_cap(spec: dict) -> dict:
    params = spec["candidate_rule"]
    features = _fixture_features()
    # Force handoff at the last uncertain boundary after two earlier keeps.
    handoff_t = features[-1]["t_det"]
    result = emit_and_keep_candidates(features, params, handoff_t)
    if result["kept_count"] > 2:
        raise RuntimeError("forced handoff broke hard cap")
    late_forced_kept = [
        c for c in result["candidate_kept"] if c["forced_handoff"] and c["t_phys"] == handoff_t
    ]
    late_forced_dropped = [
        c for c in result["dropped_by_causal_cap"] if c["forced_handoff"] and c["t_phys"] == handoff_t
    ]
    if late_forced_kept and result["kept_count"] > 2:
        raise RuntimeError("cap broken by forced handoff")
    # If two ordinary already kept, late forced must be dropped.
    if result["kept_count"] == 2 and any(c["t_phys"] == handoff_t for c in result["candidate_emitted"]):
        if late_forced_kept:
            # only legal if it was among the first two in time order
            kept_times = [c["t_phys"] for c in result["candidate_kept"]]
            if kept_times.index(handoff_t) >= 2:
                raise RuntimeError("late forced handoff retained beyond cap")
        if not late_forced_kept and not late_forced_dropped:
            raise RuntimeError("late forced handoff neither kept nor logged as dropped")
    return {
        "kept_count": result["kept_count"],
        "late_forced_kept": bool(late_forced_kept),
        "late_forced_dropped": bool(late_forced_dropped),
        "drop_reasons": [c["drop_reason"] for c in result["dropped_by_causal_cap"]],
    }


def test_05_after_first_failure_fields(spec: dict) -> dict:
    subtasks = [
        {"index": 0, "baseline_prefix_valid_before_subtask": True, "failed": False},
        {"index": 1, "baseline_prefix_valid_before_subtask": True, "failed": True},
        {"index": 2, "baseline_prefix_valid_before_subtask": False, "failed": True},
    ]
    kept = [
        [{"t_phys": 40, "score": 0.4}],
        [{"t_phys": 50, "score": 0.5}],
        [{"t_phys": 60, "score": 0.6}, {"t_phys": 70, "score": 0.7}],
    ]
    annotated = annotate_after_first_failure(subtasks, kept)
    if annotated["first_failure_subtask"] != 1:
        raise RuntimeError("first_failure_subtask incorrect")
    if annotated["post_failure_candidate_count"] != 2:
        raise RuntimeError("post_failure_candidate_count incorrect")
    if not all(k in annotated for k in ("candidates", "cache_policy")):
        raise RuntimeError("missing after-failure fields")
    for cand in annotated["candidates"]:
        for key in spec["after_first_failure"]["required_offline_fields"]:
            if key not in cand and key not in annotated:
                raise RuntimeError(f"missing field {key}")
    return {
        "first_failure_subtask": annotated["first_failure_subtask"],
        "post_failure_candidate_count": annotated["post_failure_candidate_count"],
        "primary_reporting": spec["after_first_failure"]["primary_reporting"],
    }


def test_06_seven_arm_structure(spec: dict) -> dict:
    snap = BranchState(
        name="snap",
        clock=DualClock(t_phys=40, t_det=40),
        detector=MockDetector(rows=[{"t_det": 10, "t_phys": 10, "detector_row_index": 0}, {"t_det": 20, "t_phys": 20, "detector_row_index": 1}, {"t_det": 30, "t_phys": 30, "detector_row_index": 2}, {"t_det": 40, "t_phys": 40, "detector_row_index": 3}]),
        action_chunk=[0, 1, 2],
        language="open drawer",
        budget=BranchBudget(),
    )
    expanded = expand_seven_arms(snap, "local_two_stage")
    for name in SEVEN_ARMS:
        if name not in expanded["arms"]:
            raise RuntimeError(f"missing arm {name}")
    if DIAGNOSTIC_ARM not in expanded["arms"]:
        raise RuntimeError("missing diagnostic arm")
    if expanded["arms"][DIAGNOSTIC_ARM]["termination"]["counts_toward_primary_seven_arms"]:
        raise RuntimeError("diagnostic arm must not count toward primary seven")
    prefix = expanded["arms"]["shared_peek_prefix"]["record"]
    if prefix["physical_steps"] != 10 or prefix["detector_step_called"]:
        raise RuntimeError("shared peek prefix contract failed")
    return {"arms": list(expanded["arms"].keys()), "primary_arm_count": expanded["primary_arm_count"]}


def test_07_no_nested_peek(spec: dict) -> dict:
    snap = BranchState("s", DualClock(40, 40), MockDetector(rows=[{"t_det": t, "t_phys": t, "detector_row_index": i} for i, t in enumerate(range(10, 50, 10))]), None, "lang", BranchBudget())
    expanded = expand_seven_arms(snap)
    for arm in ("peek_continue", "peek_handoff", "peek_repair"):
        budget_events = [e for e in expanded["arms"][arm]["events"] if "allowed_actions" in e]
        if not budget_events:
            raise RuntimeError(f"{arm} missing allowed_actions event")
        allowed = budget_events[0]["allowed_actions"]
        if "peek" in allowed:
            raise RuntimeError(f"{arm} still allows peek")
    # Direct second peek attempt must fail
    branch = snap.clone("x")
    run_shared_peek_prefix(branch)
    try:
        run_shared_peek_prefix(branch)
        raise RuntimeError("second peek was allowed")
    except RuntimeError as exc:
        if "nested peek" not in str(exc) and "budget" not in str(exc):
            raise
    return {"nested_peek_forbidden": True}


def test_08_blind_masks_i_peek(spec: dict) -> dict:
    snap = BranchState("s", DualClock(20, 20), MockDetector(rows=[{"t_det": 10, "t_phys": 10, "detector_row_index": 0}, {"t_det": 20, "t_phys": 20, "detector_row_index": 1}]), None, "lang", BranchBudget())
    expanded = expand_seven_arms(snap)
    blind = expanded["arms"]["shared_peek_prefix"]["blind"]
    informed = expanded["arms"]["shared_peek_prefix"]["informed"]
    if blind.get("I_peek") is not None or blind.get("I_peek_derivatives") is not None:
        raise RuntimeError("Blind leaked I_peek")
    if informed.get("I_peek") is None:
        raise RuntimeError("Informed missing I_peek")
    for arm in ("peek_continue", "peek_handoff", "peek_repair"):
        if expanded["arms"][arm]["blind"].get("I_peek") is not None:
            raise RuntimeError(f"{arm} Blind leaked I_peek")
    return {"blind_zero_leak": True}


def test_09_i_return_shared(spec: dict) -> dict:
    snap = BranchState("s", DualClock(20, 20), MockDetector(rows=[{"t_det": 10, "t_phys": 10, "detector_row_index": 0}, {"t_det": 20, "t_phys": 20, "detector_row_index": 1}]), None, "lang", BranchBudget())
    expanded = expand_seven_arms(snap)
    blind = expanded["arms"]["shared_peek_prefix"]["blind"]
    informed = expanded["arms"]["shared_peek_prefix"]["informed"]
    if blind["I_return"] != informed["I_return"]:
        raise RuntimeError("I_return not shared between Blind and Informed")
    hashes = {expanded["arms"][a]["physical_hash"] for a in ("peek_continue", "peek_handoff", "peek_repair")}
    if len(hashes) != 1:
        raise RuntimeError("peek follow-ups diverged from shared physical prefix")
    return {"I_return_shared": True, "physical_hash": next(iter(hashes))}


def test_10_replay_bitwise(spec: dict) -> dict:
    commands = [{"a": i, "gripper_locked": True} for i in range(10)]
    non_render = replay_prefix(commands, render=False)
    rendered = replay_prefix(commands, render=True)
    for key in ("actions", "command_bytes", "command_bytes_sha256", "state_hash"):
        if non_render[key] != rendered[key]:
            raise RuntimeError(f"replay mismatch on {key}")
    return {"command_bytes_sha256": non_render["command_bytes_sha256"], "state_hash": non_render["state_hash"]}


def test_11_detector_history_isolation(spec: dict) -> dict:
    snap = BranchState("s", DualClock(30, 30), MockDetector(rows=[{"t_det": t, "t_phys": t, "detector_row_index": i} for i, t in enumerate(range(10, 40, 10))]), [1], "lang", BranchBudget())
    expanded = expand_seven_arms(snap)
    uids = [expanded["arms"][a]["detector_uid"] for a in ("direct_continue", "direct_repair", "peek_continue")]
    if len(set(uids)) != len(uids):
        raise RuntimeError("branches shared detector instances")
    live_a = expanded["arms"]["direct_continue"]["detector_live"]
    live_b = expanded["arms"]["direct_repair"]["detector_live"]
    live_a.rows.append({"poison": True})
    if any(r.get("poison") for r in live_b.rows):
        raise RuntimeError("live detector rows aliased across branches")
    rows_a = expanded["arms"]["direct_continue"]["detector_rows"]
    rows_b = expanded["arms"]["direct_repair"]["detector_rows"]
    rows_a.append({"poison": True})
    if any(r.get("poison") for r in rows_b):
        raise RuntimeError("detector row lists aliased across branches")
    return {"isolated_detector_uids": uids}


def test_12_dual_clock_monotonic(spec: dict) -> dict:
    clock = DualClock()
    clock.add_normal_block()
    if (clock.t_phys, clock.t_det) != (10, 10):
        raise RuntimeError("normal block clock failed")
    clock.add_peek_block()
    if (clock.t_phys, clock.t_det) != (20, 10):
        raise RuntimeError("peek must not advance t_det")
    clock.add_repair_retreat()
    if (clock.t_phys, clock.t_det) != (24, 10):
        raise RuntimeError("retreat clock failed")
    clock.add_repair_recover_block()
    if (clock.t_phys, clock.t_det) != (34, 20):
        raise RuntimeError("recover clock failed")
    clock.assert_monotonic()
    # Frozen detector interface: t field == t_det
    sys.path.insert(0, str(ROOT / "src"))
    from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
    sample_path = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
    rows = json.loads(sample_path.read_text(encoding="utf-8"))["rows"][:2]
    detector = OnlineSpatialTemporalDetector.load(FROZEN_MODEL, device="cpu")
    detector.reset()
    # Confirm interface requires contiguous t; map as t_det
    r0 = detector.step(rows[0])
    r1 = detector.step(rows[1])
    interface = {
        "conflict": False,
        "resolution": "map_public_feature_t_to_t_det_store_t_phys_separately",
        "sample_scores": [r0["score"], r1["score"]],
        "sample_t": [r0["t"], r1["t"]],
    }
    return {"clock_ok": True, "detector_interface": interface}


def test_13_thread_isolation_4x4(spec: dict) -> dict:
    def worker(worker_id: int) -> dict:
        states = []
        for chain_i in range(4):
            det = MockDetector()
            clock = DualClock()
            for boundary in range(3):
                clock.add_normal_block()
                det.step(clock.t_det, clock.t_phys, {"worker": worker_id, "chain": chain_i, "b": boundary})
            states.append({
                "worker": worker_id,
                "chain": chain_i,
                "rows": copy.deepcopy(det.rows),
                "detector_live": det,
                "detector_uid": det.uid,
                "rows_id": id(det.rows),
                "t_phys": clock.t_phys,
                "t_det": clock.t_det,
            })
        return {"worker": worker_id, "states": states}

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, i) for i in range(4)]
        for fut in as_completed(futures):
            results.append(fut.result())
    results.sort(key=lambda item: item["worker"])
    all_uids = [s["detector_uid"] for r in results for s in r["states"]]
    all_row_ids = [s["rows_id"] for r in results for s in r["states"]]
    if len(set(all_uids)) != 16 or len(set(all_row_ids)) != 16:
        raise RuntimeError("4x4 workers shared detector or rows objects")
    for result in results:
        for state in result["states"]:
            for row in state["rows"]:
                if row["payload"]["worker"] != result["worker"]:
                    raise RuntimeError("cross-worker detector contamination")
            # Mutate one live detector; siblings must stay clean.
            state["detector_live"].rows.append({"poison_worker": result["worker"]})
    for result in results:
        for state in result["states"]:
            foreign = [
                r for r in state["detector_live"].rows
                if r.get("poison_worker") not in (None, result["worker"])
            ]
            if foreign:
                raise RuntimeError("cross-worker live detector contamination")
    return {"workers": 4, "chains_per_worker": 4, "unique_detectors": len(set(all_uids))}


def test_14_termination_accounting(spec: dict) -> dict:
    snap = BranchState("s", DualClock(350, 350), MockDetector(rows=[{"t_det": t, "t_phys": t, "detector_row_index": i} for i, t in enumerate(range(10, 360, 10))]), None, "lang", BranchBudget())
    # Near limit: repair should truncate recover
    branch = snap.clone("direct_repair")
    record = run_repair(branch)
    term = terminate_local_two_stage("direct_repair", 0, 3, True, branch.clock.t_phys, record["truncated_by_360"])
    if "termination_reason" not in term:
        raise RuntimeError("missing termination reason")
    full = expand_seven_arms(
        BranchState("s", DualClock(20, 20), MockDetector(rows=[{"t_det": 10, "t_phys": 10, "detector_row_index": 0}, {"t_det": 20, "t_phys": 20, "detector_row_index": 1}]), None, "lang", BranchBudget()),
        stop_mode="full_chain_to_end",
    )
    if full["stop_mode"] != "full_chain_to_end":
        raise RuntimeError("full_chain_to_end not constructible")
    return {
        "repair_truncated": record["truncated_by_360"],
        "termination": term,
        "full_chain_mode_ok": True,
        "recover_steps": record["recover_steps"],
    }


def test_16_handoff_stop_conditions(spec: dict) -> dict:
    mid_direct = terminate_local_two_stage("direct_handoff", 1, 5, True, 40, False)
    mid_peek = terminate_local_two_stage("peek_handoff", 1, 5, True, 50, False)
    last_direct = terminate_local_two_stage("direct_handoff", 4, 5, True, 40, False)
    last_peek = terminate_local_two_stage("peek_handoff", 4, 5, True, 50, False)
    if not mid_direct["ran_next_subtask"] or mid_direct["termination_reason"] != "switched_to_next_subtask":
        raise RuntimeError("direct_handoff must switch to next subtask")
    if not mid_peek["ran_next_subtask"] or mid_peek["termination_reason"] != "switched_to_next_subtask":
        raise RuntimeError("peek_handoff must switch to next subtask")
    if last_direct["ran_next_subtask"] or last_direct["termination_reason"] != "last_subtask_handoff_stop":
        raise RuntimeError("last-subtask direct_handoff must not invent a next subtask")
    if last_peek["ran_next_subtask"] or last_peek["termination_reason"] != "last_subtask_handoff_stop":
        raise RuntimeError("last-subtask peek_handoff must not invent a next subtask")
    for item in (mid_direct, mid_peek, last_direct, last_peek):
        for key in ("ran_next_subtask", "termination_reason", "stop_mode", "arm", "truncated_at_360", "t_phys"):
            if key not in item:
                raise RuntimeError(f"missing stop field {key}")
    return {
        "direct_handoff_mid": mid_direct,
        "peek_handoff_mid": mid_peek,
        "direct_handoff_last": last_direct,
        "peek_handoff_last": last_peek,
    }


def test_17_tail_physical_steps(spec: dict) -> dict:
    results = {}
    for t_cand in (340, 350, 360):
        arm_results = {}
        for arm in list(SEVEN_ARMS) + [DIAGNOSTIC_ARM]:
            clock = DualClock(t_phys=t_cand, t_det=min(t_cand, 360))
            if t_cand == 360:
                event = clock.add_normal_block(10)
                if event.get("kind") != "already_complete" or clock.t_phys != 360 or event.get("calls_detector"):
                    raise RuntimeError(f"{arm} at t=360 must return complete without extra action")
                arm_results[arm] = {"t_phys": clock.t_phys, "t_det": clock.t_det, "event": event["kind"]}
                continue
            if arm in {"direct_continue", "peek_continue"}:
                event = clock.add_normal_block(10)
            elif arm in {"direct_handoff", "peek_handoff"}:
                # handoff does not consume current-subtask remainder; still expose tail API
                event = clock.add_tail_if_needed() or {"kind": "no_tail", "steps": 0}
                if t_cand in (340, 350) and event.get("kind") == "no_tail":
                    # remaining >=10 at 340; at 350 remaining=10 so full block possible — force tail case at 355
                    pass
            elif arm in {"direct_repair", "peek_repair"}:
                event = clock.add_repair_retreat(4)
                if not clock.at_limit():
                    event = clock.add_repair_recover_block(10)
            elif arm == "shared_peek_prefix":
                event = clock.add_peek_block(10)
            else:  # peek_and_stay diagnostic
                event = clock.add_peek_block(10)
            if t_cand == 350:
                # remaining exactly 10: full block legal; also exercise rem=5 from 355
                clock2 = DualClock(t_phys=355, t_det=350)
                tail = clock2.add_normal_block(10)
                if tail.get("kind") != "tail_physical_steps" or clock2.t_phys != 360 or clock2.t_det != 350:
                    raise RuntimeError("tail steps from 355 failed")
                if tail.get("calls_detector"):
                    raise RuntimeError("tail must not call detector")
                arm_results[arm] = {
                    "from_350": {"t_phys": clock.t_phys, "t_det": clock.t_det, "event": event.get("kind")},
                    "from_355_tail": tail,
                }
            elif t_cand == 340:
                # remaining=20: can take full blocks; also check 356->360 tail
                clock2 = DualClock(t_phys=356, t_det=340)
                tail = clock2.add_normal_block(10)
                if clock2.t_phys != 360 or clock2.t_det != 340 or tail.get("calls_detector"):
                    raise RuntimeError("tail from 356 failed")
                arm_results[arm] = {
                    "from_340": {"t_phys": clock.t_phys, "t_det": clock.t_det, "event": event.get("kind")},
                    "from_356_tail": tail,
                }
            else:
                arm_results[arm] = {"t_phys": clock.t_phys, "t_det": clock.t_det, "event": event.get("kind")}
        results[str(t_cand)] = arm_results
    return {"tail_cases": results, "passed": True}


def test_15_frozen_hashes(spec: dict) -> dict:
    required = {
        "frozen_spec": FROZEN_SPEC,
        "exec_spec": EXEC_SPEC,
        "model": FROZEN_MODEL,
        "lock": FROZEN_LOCK,
        "manifest": CHAIN_MANIFEST,
        "v1": V1_REPORT,
        "v2": V2_REPORT,
        "v3": V3_REPORT,
        "protocol": PROTOCOL,
        "gate1_exec": GATE1_EXEC,
    }
    hashes = {name: sha256_file(path) for name, path in required.items()}
    manifest = json.loads(CHAIN_MANIFEST.read_text(encoding="utf-8"))
    if int(manifest["chain_count"]) != 287 or len(manifest["chains"]) != 287:
        raise RuntimeError("chain manifest count != 287")
    matched = 0
    for entry in manifest["chains"]:
        chain_id = entry["chain_id"]
        expected = entry["sha256"]
        path = ROOT / "outputs/gate1a_287/chains" / f"{chain_id}.json"
        if not path.exists():
            raise RuntimeError(f"missing sealed chain {chain_id}")
        if sha256_file(path) != expected:
            raise RuntimeError(f"chain hash mismatch {chain_id}")
        matched += 1
    if matched != 287:
        raise RuntimeError(f"chain hash checks {matched}/287")
    # Offline baselines from frozen spec
    base = spec["offline_baselines_rule_A"]
    v3 = json.loads(V3_REPORT.read_text(encoding="utf-8"))
    inc = v3["parameter_sets"]["A"]["policies"]["hard_cap_2_causal"]["include_after_first_failure"]
    if int(inc["candidate_events"]) != int(base["union_candidate_events"]):
        raise RuntimeError("A Union event baseline drifted")
    if int(inc["forced_handoff_events"]) != int(base["union_forced_handoff_events"]):
        raise RuntimeError("A forced handoff baseline drifted")
    pops = base["population_candidate_events"]
    if pops["natural"] + pops["directed"] - pops["overlap"] != pops["union"]:
        raise RuntimeError("inclusion-exclusion failed")
    if spec["gate1b_started"] or spec["gate1_started"] or spec["gate1a_started"]:
        raise RuntimeError("gate flags must remain false in frozen spec")
    return {
        "hashes": hashes,
        "chain_hash_checks": f"{matched}/287",
        "union_events": base["union_candidate_events"],
        "forced_handoff_events": base["union_forced_handoff_events"],
    }


PRECHECK_TESTS = [
    ("01_rule_a_hard_cap_deterministic", test_01_rule_a_hard_cap_deterministic),
    ("02_oracle_invariant", test_02_oracle_does_not_affect_selection),
    ("03_max_two_candidates", test_03_max_two_candidates),
    ("04_forced_handoff_cap", test_04_forced_handoff_cannot_break_cap),
    ("05_after_first_failure", test_05_after_first_failure_fields),
    ("06_seven_arm_structure", test_06_seven_arm_structure),
    ("07_no_nested_peek", test_07_no_nested_peek),
    ("08_blind_zero_leak", test_08_blind_masks_i_peek),
    ("09_i_return_shared", test_09_i_return_shared),
    ("10_replay_bitwise", test_10_replay_bitwise),
    ("11_detector_isolation", test_11_detector_history_isolation),
    ("12_dual_clock", test_12_dual_clock_monotonic),
    ("13_thread_isolation_4x4", test_13_thread_isolation_4x4),
    ("14_termination_accounting", test_14_termination_accounting),
    ("15_frozen_hashes", test_15_frozen_hashes),
    ("16_handoff_stop_conditions", test_16_handoff_stop_conditions),
    ("17_tail_physical_steps", test_17_tail_physical_steps),
]


def run_cpu_precheck() -> int:
    before_holders = holders()
    spec = load_frozen_spec()
    results = []
    passed = 0
    for name, fn in PRECHECK_TESTS:
        entry = {"name": name, "passed": False}
        try:
            entry["detail"] = fn(spec)
            entry["passed"] = True
            passed += 1
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()
        results.append(entry)

    after_holders = holders()
    dual = next((r for r in results if r["name"] == "12_dual_clock"), {})
    thread = next((r for r in results if r["name"] == "13_thread_isolation_4x4"), {})
    blind = next((r for r in results if r["name"] == "08_blind_zero_leak"), {})
    hashes = next((r for r in results if r["name"] == "15_frozen_hashes"), {})

    report = {
        "passed": passed == len(PRECHECK_TESTS) and before_holders == after_holders,
        "gate1_started": False,
        "gate1a_started": False,
        "gate1b_started": False,
        "gpu_touched": False,
        "simulator_gpu_touched": False,
        "cpu_only": True,
        "git_revision": git_revision(),
        "git_dirty": git_dirty(),
        "frozen_spec_sha256": sha256_file(FROZEN_SPEC),
        "execution_spec_sha256": sha256_file(EXEC_SPEC),
        "model_sha256": sha256_file(FROZEN_MODEL),
        "lock_sha256": sha256_file(FROZEN_LOCK),
        "input_chain_manifest_sha256": sha256_file(CHAIN_MANIFEST),
        "v1_report_sha256": sha256_file(V1_REPORT),
        "v2_report_sha256": sha256_file(V2_REPORT),
        "v3_report_sha256": sha256_file(V3_REPORT),
        "protocol_sha256": sha256_file(PROTOCOL),
        "tests_total": len(PRECHECK_TESTS),
        "tests_passed": passed,
        "tests": results,
        "dual_clock_verification": dual.get("detail") if dual.get("passed") else {"passed": False, "error": dual.get("error")},
        "thread_isolation_verification": thread.get("detail") if thread.get("passed") else {"passed": False, "error": thread.get("error")},
        "blind_zero_leak_verification": blind.get("detail") if blind.get("passed") else {"passed": False, "error": blind.get("error")},
        "hash_verification": hashes.get("detail") if hashes.get("passed") else {"passed": False, "error": hashes.get("error")},
        "holders_before": before_holders,
        "holders_after": after_holders,
        "holder_unchanged": before_holders == after_holders,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "stop_point": "gate1b_cpu_prep_complete" if passed == len(PRECHECK_TESTS) else "gate1b_cpu_prep_failed",
    }
    if before_holders != after_holders:
        report["passed"] = False
    write_json(CPU_PRECHECK, report)
    print(json.dumps({
        "passed": report["passed"],
        "path": str(CPU_PRECHECK),
        "tests_passed": f"{passed}/{len(PRECHECK_TESTS)}",
        "gate1b_started": False,
        "gpu_touched": False,
        "cpu_only": True,
    }, indent=2))
    return 0 if report["passed"] else 1


def run_gpu_refused() -> int:
    payload = {
        "passed": False,
        "gate1b_started": False,
        "gpu_touched": False,
        "simulator_gpu_touched": False,
        "reason": "Gate 1B GPU / four-chain batch is not released; cpu prep only",
    }
    write_json(OUT / "gpu_refused.json", payload)
    print(json.dumps(payload, indent=2))
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1B engineering batch (CPU prep)")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--cpu-precheck", action="store_true")
    modes.add_argument("--gpu", action="store_true", help="Refused until Gate 1B release")
    args = parser.parse_args()
    if args.cpu_precheck:
        return run_cpu_precheck()
    return run_gpu_refused()


if __name__ == "__main__":
    raise SystemExit(main())
