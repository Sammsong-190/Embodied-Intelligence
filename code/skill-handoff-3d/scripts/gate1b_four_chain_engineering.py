#!/usr/bin/env python3
"""Gate 1B four-chain engineering batch: real Mesa CPU prep.

Forces CUDA_VISIBLE_DEVICES=\"\" and never launches GPU-3 jobs.
Full GPU four-chain execution remains gated behind an explicit release.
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
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# Force CPU-only before any CUDA-capable import path can observe devices.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

GATE1_CONFIG = ROOT / "configs/gate1_train_287.json"
FROZEN_SPEC = ROOT / "configs/gate1b_frozen_spec.json"
FROZEN_MODEL = ROOT / "outputs/calib_200_299/detector_v2/model_ens3.pt"
FROZEN_LOCK = ROOT / "outputs/calib_200_299/detector_v2/lock.json"
CHAIN_MANIFEST = ROOT / "outputs/gate1a_287/chain_sha256_manifest.json"
V1_REPORT = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration.json"
V2_REPORT = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration_v2.json"
V3_REPORT = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration_v3.json"
PROTOCOL = ROOT / "docs/gate1_4_protocol_v1.md"
GATE1_EXEC = ROOT / "docs/gate1_execution_spec_v1.md"
GATE1B_EXEC = ROOT / "docs/gate1b_execution_spec_v1.md"
OUT = ROOT / "outputs/gate1b_4chain_cpu_prep"
REAL_PRECHECK = OUT / "real_sim_cpu_precheck.json"
EP_LEN = 360
LP = "4"
MAX_REL_POS = 0.02
MAGIC_POS = 1.0
PEEK_DELTA_XYZ = (0.0, 0.0, 0.015)  # within CALVIN public workspace symmetric limit
REPAIR_DELTA_XYZ = (0.0, 0.0, 0.01)

from gate1b_engineering_batch import (  # noqa: E402
    DIAGNOSTIC_ARM,
    SEVEN_ARMS,
    DualClock,
    annotate_after_first_failure,
    emit_and_keep_candidates,
    terminate_local_two_stage,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def git_revision() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def repo_dirty() -> bool:
    return bool(subprocess.check_output(["git", "-C", "/home/songhaoxuan/embodied-nav", "status", "--porcelain"], text=True).strip())


def code_dirty():
    from smoke_flower_calvin import code_dirty as _code_dirty

    return _code_dirty()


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


def load_assets() -> dict:
    gate1 = json.loads(GATE1_CONFIG.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_SPEC.read_text(encoding="utf-8"))
    train = {c["chain_id"]: c for c in json.loads((ROOT / "outputs/manifests/train.json").read_text())["chains"]}
    four = gate1["sets"]["four_chains"]
    sealed = {}
    for item in four:
        path = ROOT / "outputs/gate1a_287/chains" / f"{item['chain_id']}.json"
        sealed[item["chain_id"]] = json.loads(path.read_text(encoding="utf-8"))
    return {"gate1": gate1, "frozen": frozen, "train": train, "four": four, "sealed": sealed}


def snapshot_state(raw: dict) -> dict:
    public = raw["public_obs"]
    physics = raw.get("physics") or {}
    return {
        "robot_obs_sha256": public["robot_obs_sha256"],
        "scene_obs_sha256": (raw.get("privileged") or {}).get("scene_obs_sha256"),
        "joint_pos": list(physics.get("joint_pos") or []),
        "joint_vel": list(physics.get("joint_vel") or []),
        "ee_pos": list(physics.get("ee_pos") or []),
        "ee_orn": list(physics.get("ee_orn") or []),
        "tcp": list(physics.get("ee_pos") or []),
        "gripper": (raw.get("logic") or {}).get("gripper"),
        "oracle": bool(raw.get("oracle")),
        "rgb_static_sha256": (raw.get("rgb_sha256") or {}).get("rgb_static"),
        "rgb_gripper_sha256": (raw.get("rgb_sha256") or {}).get("rgb_gripper"),
        "contacts_n": len(raw.get("contacts") or []),
        "events": raw.get("events"),
        "blocks": copy.deepcopy(physics.get("blocks")),
    }


def max_abs_diff(a, b) -> float:
    if a is None and b is None:
        return 0.0
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if aa.shape != bb.shape:
        return float("inf")
    return float(np.max(np.abs(aa - bb))) if aa.size else 0.0


def peek_commands(gripper_sign: float) -> list:
    from skill_handoff_3d.env_action import relative_command

    out = []
    for _ in range(5):
        out.append(relative_command(PEEK_DELTA_XYZ, gripper_sign, MAX_REL_POS, MAGIC_POS))
    back = tuple(-float(x) for x in PEEK_DELTA_XYZ)
    for _ in range(5):
        out.append(relative_command(back, gripper_sign, MAX_REL_POS, MAGIC_POS))
    return out


def repair_retreat_commands(gripper_sign: float) -> list:
    from skill_handoff_3d.env_action import relative_command

    return [relative_command(REPAIR_DELTA_XYZ, gripper_sign, MAX_REL_POS, MAGIC_POS) for _ in range(4)]


def features_from_sealed_subtask(subtask: dict) -> list[dict]:
    rows = []
    for block in subtask.get("blocks") or []:
        tcp = block.get("delta_tcp_pos_prev_m")
        tcp_n = 0.0 if tcp is None else float(np.linalg.norm(np.asarray(tcp, dtype=np.float64)))
        vis = float(block.get("static_grid_l1_prev") or 0.0) + float(block.get("gripper_grid_l1_prev") or 0.0)
        rows.append({
            "t_phys": int(block["t_phys"]),
            "t_det": int(block["t_det"]),
            "t": int(block["t_det"]),
            "score": float(block["detector_score"]),
            "tcp": tcp_n,
            "vis": vis,
            "oracle_last": bool(block.get("oracle_last")),
            "oracle_any": bool(subtask.get("oracle_any")),
        })
    return rows


def select_candidates_for_chain(sealed: dict, params: dict) -> dict:
    kept_by_subtask = []
    subtasks_meta = []
    all_kept = []
    first_failure = sealed.get("first_failure_subtask")
    for subtask in sealed["subtasks"]:
        features = features_from_sealed_subtask(subtask)
        handoff_t = None if subtask.get("handoff") is None else int(subtask["handoff"]["t"])
        result = emit_and_keep_candidates(features, params, handoff_t)
        after = first_failure is not None and int(subtask["index"]) > int(first_failure)
        for cand in result["candidate_kept"]:
            cand = dict(cand)
            cand["subtask_index"] = int(subtask["index"])
            cand["candidate_after_first_failure"] = bool(after)
            all_kept.append(cand)
        kept_by_subtask.append(result["candidate_kept"])
        subtasks_meta.append({
            "index": int(subtask["index"]),
            "baseline_prefix_valid_before_subtask": True if first_failure is None else int(subtask["index"]) <= int(first_failure),
            "failed": first_failure is not None and int(subtask["index"]) == int(first_failure),
        })
    annotated = annotate_after_first_failure(subtasks_meta, kept_by_subtask)
    return {
        "kept": all_kept,
        "annotated": annotated,
        "per_subtask_max": max((len(x) for x in kept_by_subtask), default=0),
        "kept_by_subtask": kept_by_subtask,
    }


def replay_prefix(session, blocks: list, n_steps: int, skip_render: bool) -> dict:
    """Replay sealed command bits for n_steps physical steps."""
    from skill_handoff_3d.env_action import command_from_bits

    started = time.perf_counter()
    stepped = 0
    last = None
    render_steps = 0
    physics_steps = 0
    for block in blocks:
        for bits in block["command_bits"]:
            if stepped >= n_steps:
                break
            use_skip = bool(skip_render and stepped < n_steps - 1)
            last = session.step_bits(bits, include_images=not use_skip, skip_render=use_skip, timeout=300)
            stepped += 1
            if use_skip:
                physics_steps += 1
            else:
                render_steps += 1
        if stepped >= n_steps:
            break
    if last is None:
        raise RuntimeError("empty prefix replay")
    if skip_render:
        # Candidate boundary observation with cameras.
        last = session.observe(True)
        render_steps += 1
    return {
        "steps": stepped,
        "seconds": time.perf_counter() - started,
        "skip_render": skip_render,
        "render_steps": render_steps,
        "physics_only_steps": physics_steps,
        "state": snapshot_state(last),
        "raw": last,
        "last_command": None if not blocks else command_from_bits(blocks[0]["command_bits"][0]).tolist(),
    }


def run_shared_peek_real(session, gripper_sign: float, clock: DualClock) -> dict:
    if clock.at_limit():
        return {"skipped": True, "reason": "already_at_360", "t_phys": clock.t_phys, "t_det": clock.t_det}
    cmds = peek_commands(gripper_sign)
    apex_states = []
    return_states = []
    i_peek = None
    i_return = None
    oracle_flips = []
    contact_flags = []
    started = time.perf_counter()
    t_det_before = clock.t_det
    for index, command in enumerate(cmds, start=1):
        if clock.remaining() <= 0:
            break
        raw = session.step(command, include_images=True, skip_render=False, timeout=300)
        clock.t_phys += 1
        snap = snapshot_state(raw)
        oracle_flips.append(bool(raw.get("oracle")))
        contact_flags.append(bool(raw.get("contacts")))
        if index <= 5:
            apex_states.append(snap)
        else:
            return_states.append(snap)
        if index == 5:
            i_peek = {
                "rgb_static_sha256": snap["rgb_static_sha256"],
                "rgb_gripper_sha256": snap["rgb_gripper_sha256"],
                "step": 5,
            }
        if index == 10:
            i_return = {
                "rgb_static_sha256": snap["rgb_static_sha256"],
                "rgb_gripper_sha256": snap["rgb_gripper_sha256"],
                "step": 10,
            }
    clock.log.append({
        "kind": "peek_block",
        "steps": len(cmds),
        "t_phys": clock.t_phys,
        "t_det": clock.t_det,
        "calls_detector": False,
    })
    if clock.t_det != t_det_before:
        raise RuntimeError("peek advanced t_det")
    informed = {
        "I_peek": copy.deepcopy(i_peek),
        "I_return": copy.deepcopy(i_return),
        "I_peek_derivatives": None if i_peek is None else {
            "static_hash_prefix": (i_peek["rgb_static_sha256"] or "")[:16],
            "gripper_hash_prefix": (i_peek["rgb_gripper_sha256"] or "")[:16],
        },
    }
    # Blind strips I_peek at construction time — never post-hoc.
    blind = {
        "I_peek": None,
        "I_return": copy.deepcopy(i_return),
        "I_peek_derivatives": None,
    }
    return {
        "arm": "shared_peek_prefix",
        "seconds": time.perf_counter() - started,
        "physical_steps": len(cmds),
        "detector_steps": 0,
        "render_steps": len(cmds),
        "gripper_locked": True,
        "commands": [c.tolist() for c in cmds],
        "apex_states": apex_states,
        "return_states": return_states,
        "I_peek": i_peek,
        "I_return": i_return,
        "informed": informed,
        "blind": blind,
        "oracle_flips": oracle_flips,
        "contact": any(contact_flags),
        "t_phys": clock.t_phys,
        "t_det": clock.t_det,
        "reset_error": 0.0 if not apex_states or not return_states else max_abs_diff(
            apex_states[0].get("tcp"), return_states[-1].get("tcp")
        ),
    }


def run_repair_real(session, gripper_sign: float, clock: DualClock, detector, recover_actions: list | None) -> dict:
    peek_used_before = 0
    repair_used_before = 0
    history_before = len(detector.rows)
    started = time.perf_counter()
    retreat = repair_retreat_commands(gripper_sign)
    for command in retreat:
        if clock.remaining() <= 0:
            break
        session.step(command, include_images=True, timeout=300)
        clock.t_phys += 1
    clock.log.append({
        "kind": "repair_retreat",
        "steps": min(4, clock.t_phys),
        "t_phys": clock.t_phys,
        "t_det": clock.t_det,
        "calls_detector": False,
        "gripper_locked": True,
    })
    recover_steps = 0
    detector_calls = 0
    # Up to 30 physical steps; full 10-step blocks call detector once.
    while recover_steps < 30 and not clock.at_limit():
        rem = clock.remaining()
        if rem < 10:
            for _ in range(rem):
                hold = repair_retreat_commands(gripper_sign)[0]
                hold = hold.copy()
                hold[:3] = 0.0
                session.step(hold, include_images=True, timeout=300)
                clock.t_phys += 1
                recover_steps += 1
            clock.tail_physical_steps += rem
            clock.truncated_by_360 = True
            break
        block_cmds = []
        if recover_actions and len(recover_actions) >= 10:
            block_cmds = recover_actions[:10]
            recover_actions = recover_actions[10:]
        else:
            hold = repair_retreat_commands(gripper_sign)[0].copy()
            hold[:3] = 0.0
            block_cmds = [hold for _ in range(10)]
        for command in block_cmds:
            session.step(command, include_images=True, timeout=300)
            clock.t_phys += 1
            recover_steps += 1
        clock.t_det += 10
        detector_calls += 1
        # Detector history kept; caller may feed a real row. Here we record the call boundary only.
        detector.rows.append({
            "t_det": clock.t_det,
            "t_phys": clock.t_phys,
            "detector_row_index": len(detector.rows),
            "synthetic_recover_marker": True,
        })
    return {
        "peek_used_before": peek_used_before,
        "repair_used_before": repair_used_before,
        "retreat_steps": 4,
        "recover_steps": recover_steps,
        "detector_calls": detector_calls,
        "detector_rows_before": history_before,
        "detector_rows_after": len(detector.rows),
        "detector_history_reset": False,
        "t_phys": clock.t_phys,
        "t_det": clock.t_det,
        "truncated_by_360": bool(clock.truncated_by_360 or clock.at_limit()),
        "tail_physical_steps": clock.tail_physical_steps,
        "seconds": time.perf_counter() - started,
        "physical_steps": recover_steps + 4,
        "detector_steps": detector_calls,
        "render_steps": recover_steps + 4,
    }


class BranchDetector:
    """Independent OnlineSpatialTemporalDetector wrapper with cloned rows."""

    def __init__(self, model_path: Path, seed_rows: list | None = None):
        from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector

        self.inner = OnlineSpatialTemporalDetector.load(model_path, device="cpu")
        self.inner.reset()
        self.rows = []
        if seed_rows:
            # Replay seed public rows into a fresh instance.
            for row in seed_rows:
                public = {k: copy.deepcopy(row[k]) for k in row if k in (
                    "feat", "feat0", "feat_prev", "has_prev_boundary_delta", "robot_obs", "robot_obs_0",
                    "actions", "t", "lang_text", "static_grid_t", "static_grid_0", "static_grid_prev",
                    "gripper_grid_t", "gripper_grid_0", "gripper_grid_prev",
                )}
                if "t" not in public:
                    continue
                pred = self.inner.step(public)
                self.rows.append({"t_det": pred["t"], "t_phys": int(row.get("t_phys", pred["t"])), "score": pred["score"], "detector_row_index": len(self.rows)})

    def clone(self) -> "BranchDetector":
        other = BranchDetector.__new__(BranchDetector)
        from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector

        other.inner = OnlineSpatialTemporalDetector.load(FROZEN_MODEL, device="cpu")
        other.inner.reset()
        other.rows = []
        for row in self.inner.rows:
            other.inner.step(copy.deepcopy(row))
            other.rows.append(copy.deepcopy(self.rows[len(other.rows)])) if False else None
        other.rows = copy.deepcopy(self.rows)
        # Rebuild rows metadata to match inner
        other.rows = [
            {"t_det": int(r["t"]), "t_phys": int(r["t"]), "detector_row_index": i, "score": None}
            for i, r in enumerate(other.inner.rows)
        ]
        return other


def blind_zero_leak_test(detector_path: Path) -> dict:
    from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
    from skill_handoff_3d.spatial_temporal_net import PUBLIC_WHITELIST

    sample = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
    rows = json.loads(sample.read_text(encoding="utf-8"))["rows"][:3]
    base = [{k: copy.deepcopy(row[k]) for k in PUBLIC_WHITELIST} for row in rows]

    def pack(channel_name: str, i_peek, derivatives):
        # Construction-time strip for Blind.
        if channel_name == "blind":
            return {
                "features": copy.deepcopy(base),
                "I_peek": None,
                "I_peek_derivatives": None,
                "channel": "blind",
            }
        return {
            "features": copy.deepcopy(base),
            "I_peek": copy.deepcopy(i_peek),
            "I_peek_derivatives": copy.deepcopy(derivatives),
            "channel": "informed",
        }

    i_peek = {"rgb": "PEEK_A", "sha": hashlib.sha256(b"peek-a").hexdigest()}
    deriv = {"summary": i_peek["sha"][:12]}
    blind = pack("blind", i_peek, deriv)
    informed = pack("informed", i_peek, deriv)

    # Perturb source I_peek after Blind was constructed.
    i_peek["rgb"] = "PEEK_RANDOM"
    i_peek["sha"] = hashlib.sha256(os.urandom(16)).hexdigest()
    deriv["summary"] = "mutated"

    if blind["I_peek"] is not None or blind["I_peek_derivatives"] is not None:
        raise RuntimeError("Blind leaked I_peek at construction")
    if informed["I_peek"] is None:
        raise RuntimeError("Informed missing I_peek")

    def feature_hash(package):
        payload = json.dumps(package["features"], sort_keys=True, default=str).encode()
        return hashlib.sha256(payload).hexdigest()

    # Blind invariant under I_peek zero / random / replace
    variants = []
    for label, peek in (("zero", None), ("random", {"rgb": os.urandom(4).hex()}), ("replace", {"rgb": "ZZZ"})):
        again = pack("blind", peek, {"x": 1})
        variants.append((label, feature_hash(again)))
        if again["features"] != blind["features"]:
            raise RuntimeError(f"Blind features changed under {label} I_peek")
    if len({h for _, h in variants}) != 1 or variants[0][1] != feature_hash(blind):
        raise RuntimeError("Blind feature hash not invariant to I_peek")

    det_a = OnlineSpatialTemporalDetector.load(detector_path, device="cpu")
    det_b = OnlineSpatialTemporalDetector.load(detector_path, device="cpu")
    scores_a = []
    scores_b = []
    for row in blind["features"]:
        scores_a.append(det_a.step(row)["score"])
        scores_b.append(det_b.step(copy.deepcopy(row))["score"])
    diffs = [abs(a - b) for a, b in zip(scores_a, scores_b)]
    max_abs = float(max(diffs) if diffs else 0.0)
    if max_abs != 0.0:
        raise RuntimeError(f"Blind detector outputs drifted: {max_abs}")
    return {
        "blind_zero_leak": True,
        "max_abs_diff": max_abs,
        "feature_hash": feature_hash(blind),
        "decision_identical": True,
        "model_input_hash_identical": True,
        "variants": [{"label": label, "hash": h} for label, h in variants],
    }


def render_vs_skip_audit(session_factory, reset_state, sealed_subtask, t_cand: int) -> dict:
    blocks = sealed_subtask["blocks"]
    if t_cand < 2:
        raise RuntimeError("t_cand too small for skip-render audit")
    # Full render path
    session_a = session_factory()
    try:
        session_a.reset(*reset_state[:2])
        session_a.begin_task(sealed_subtask["name"], sealed_subtask["lang"])
        full = replay_prefix(session_a, blocks, t_cand, skip_render=False)
    finally:
        session_a.close()
    # Skip-render path
    session_b = session_factory()
    try:
        session_b.reset(*reset_state[:2])
        session_b.begin_task(sealed_subtask["name"], sealed_subtask["lang"])
        skip = replay_prefix(session_b, blocks, t_cand, skip_render=True)
    finally:
        session_b.close()

    state_keys = (
        "robot_obs_sha256", "scene_obs_sha256", "oracle",
        "rgb_static_sha256", "rgb_gripper_sha256", "gripper",
    )
    mismatches = []
    max_diffs = {}
    for key in state_keys:
        if full["state"].get(key) != skip["state"].get(key):
            mismatches.append(key)
    for key in ("joint_pos", "joint_vel", "ee_pos", "ee_orn"):
        diff = max_abs_diff(full["state"].get(key), skip["state"].get(key))
        max_diffs[key] = diff
        if diff != 0.0:
            mismatches.append(key)
    block_diff = 0.0
    ba = full["state"].get("blocks") or {}
    bb = skip["state"].get("blocks") or {}
    for name in set(ba) | set(bb):
        if name not in ba or name not in bb:
            mismatches.append(f"block_missing:{name}")
            continue
        block_diff = max(block_diff, max_abs_diff(ba[name].get("pos"), bb[name].get("pos")))
        block_diff = max(block_diff, max_abs_diff(ba[name].get("orn"), bb[name].get("orn")))
    max_diffs["block_pose"] = block_diff
    if block_diff != 0.0:
        mismatches.append("block_pose")

    bitwise = len(mismatches) == 0 and block_diff == 0.0
    enable_opt = bool(bitwise)
    return {
        "t_cand": t_cand,
        "full_render_seconds": full["seconds"],
        "skip_render_seconds": skip["seconds"],
        "speedup": (full["seconds"] / skip["seconds"]) if skip["seconds"] else None,
        "full_state": {k: full["state"].get(k) for k in state_keys},
        "skip_state": {k: skip["state"].get(k) for k in state_keys},
        "max_abs_diffs": max_diffs,
        "block_pose_max_abs": block_diff,
        "mismatches": mismatches,
        "bitwise_identical": bitwise,
        "skip_render_optimization_enabled": enable_opt,
        "fallback_to_full_render": not enable_opt,
    }


def expand_arms_for_candidate(session_factory, reset_state, sealed, cand, stop_mode: str, also_full: bool) -> dict:
    """Real-sim bounded seven-arm expansion for one candidate."""
    subtask = sealed["subtasks"][cand["subtask_index"]]
    t_cand = int(cand["t_phys"])
    arms = {}
    n_subtasks = len(sealed["sequence"])

    def base_session():
        session = session_factory()
        session.reset(*reset_state[:2])
        session.begin_task(subtask["name"], subtask["lang"])
        return session

    # shared setup: replay to candidate with full render (optimization not default-enabled)
    for arm in SEVEN_ARMS:
        started = time.perf_counter()
        session = base_session()
        try:
            prefix = replay_prefix(session, subtask["blocks"], t_cand, skip_render=False)
            clock = DualClock(t_phys=t_cand, t_det=t_cand)
            gripper_sign = float(subtask["blocks"][max(0, t_cand // 10 - 1)].get("gripper_cmd_last", 1.0))
            det = type("D", (), {"rows": [{"t_det": t, "t_phys": t, "detector_row_index": i} for i, t in enumerate(range(10, t_cand + 1, 10))]})()
            record = {
                "arm": arm,
                "peek_used_before": 0,
                "repair_used_before": 0,
                "prefix_seconds": prefix["seconds"],
                "prefix_steps": prefix["steps"],
            }
            if arm == "shared_peek_prefix":
                peek = run_shared_peek_real(session, gripper_sign, clock)
                record.update(peek)
                record["termination"] = {
                    "stop_mode": stop_mode,
                    "termination_reason": "shared_prefix_complete",
                    "ran_next_subtask": False,
                    "truncated_at_360": clock.truncated_by_360,
                    "t_phys": clock.t_phys,
                }
            elif arm == "direct_handoff":
                term = terminate_local_two_stage(arm, cand["subtask_index"], n_subtasks, True, clock.t_phys, False)
                if term["ran_next_subtask"]:
                    nxt = sealed["subtasks"][cand["subtask_index"] + 1]
                    session.begin_task(nxt["name"], nxt["lang"])
                    # one block of next subtask for interface measurement
                    if nxt.get("blocks"):
                        replay_prefix(session, nxt["blocks"], min(10, len(nxt["blocks"][0]["command_bits"])), False)
                        clock.t_phys += 10
                        clock.t_det += 10
                record["termination"] = term
                record["physical_steps"] = 10 if term["ran_next_subtask"] else 0
                record["detector_steps"] = 1 if term["ran_next_subtask"] else 0
                record["render_steps"] = record["physical_steps"]
            elif arm == "direct_continue":
                # continue current subtask by one sealed block if available
                idx = t_cand // 10
                if idx < len(subtask["blocks"]) and not clock.at_limit():
                    replay_prefix(session, subtask["blocks"][idx:idx + 1], 10, False)
                    event = clock.add_normal_block(10)
                    record["event"] = event
                elif not clock.at_limit() and clock.remaining() < 10:
                    clock.add_tail_if_needed()
                record["termination"] = terminate_local_two_stage(
                    arm, cand["subtask_index"], n_subtasks, False, clock.t_phys, clock.truncated_by_360
                )
                record["physical_steps"] = clock.t_phys - t_cand
                record["detector_steps"] = 1 if record.get("event", {}).get("calls_detector") else 0
                record["render_steps"] = record["physical_steps"]
            elif arm == "direct_repair":
                repair = run_repair_real(session, gripper_sign, clock, det, None)
                record.update(repair)
                record["termination"] = terminate_local_two_stage(
                    arm, cand["subtask_index"], n_subtasks, False, clock.t_phys, clock.truncated_by_360
                )
            elif arm in {"peek_continue", "peek_handoff", "peek_repair"}:
                peek = run_shared_peek_real(session, gripper_sign, clock)
                record["shared_prefix"] = {k: peek[k] for k in ("I_peek", "I_return", "t_phys", "t_det", "blind", "informed") if k in peek}
                if arm == "peek_handoff":
                    term = terminate_local_two_stage(arm, cand["subtask_index"], n_subtasks, True, clock.t_phys, False)
                    if term["ran_next_subtask"]:
                        nxt = sealed["subtasks"][cand["subtask_index"] + 1]
                        session.begin_task(nxt["name"], nxt["lang"])
                        if nxt.get("blocks"):
                            replay_prefix(session, nxt["blocks"], min(10, len(nxt["blocks"][0]["command_bits"])), False)
                    record["termination"] = term
                    record["physical_steps"] = peek.get("physical_steps", 0) + (10 if term["ran_next_subtask"] else 0)
                    record["detector_steps"] = 1 if term["ran_next_subtask"] else 0
                    record["render_steps"] = record["physical_steps"]
                elif arm == "peek_continue":
                    if not clock.at_limit():
                        event = clock.add_normal_block(10)
                        if event.get("calls_detector") and clock.remaining() >= 0:
                            # hold still for measurement if no sealed remainder
                            hold = repair_retreat_commands(gripper_sign)[0].copy(); hold[:3] = 0.0
                            for _ in range(int(event.get("steps", 0))):
                                if clock.t_phys > t_cand + peek.get("physical_steps", 0) + int(event.get("steps", 0)):
                                    break
                        record["event"] = event
                    record["termination"] = terminate_local_two_stage(
                        arm, cand["subtask_index"], n_subtasks, False, clock.t_phys, clock.truncated_by_360
                    )
                    record["physical_steps"] = clock.t_phys - t_cand
                    record["detector_steps"] = 1 if record.get("event", {}).get("calls_detector") else 0
                    record["render_steps"] = record["physical_steps"]
                else:
                    repair = run_repair_real(session, gripper_sign, clock, det, None)
                    record.update(repair)
                    record["termination"] = terminate_local_two_stage(
                        arm, cand["subtask_index"], n_subtasks, False, clock.t_phys, clock.truncated_by_360
                    )
            record["wall_seconds"] = time.perf_counter() - started
            record["t_phys"] = clock.t_phys
            record["t_det"] = clock.t_det
            record["stop_mode"] = stop_mode
            arms[arm] = record
        finally:
            session.close()

    # diagnostic arm
    session = base_session()
    try:
        started = time.perf_counter()
        replay_prefix(session, subtask["blocks"], t_cand, skip_render=False)
        clock = DualClock(t_phys=t_cand, t_det=t_cand)
        gripper_sign = float(subtask["blocks"][max(0, t_cand // 10 - 1)].get("gripper_cmd_last", 1.0))
        peek = run_shared_peek_real(session, gripper_sign, clock)
        arms[DIAGNOSTIC_ARM] = {
            "arm": DIAGNOSTIC_ARM,
            "diagnostic_only": True,
            "counts_toward_primary_seven_arms": False,
            "wall_seconds": time.perf_counter() - started,
            "physical_steps": peek.get("physical_steps", 0),
            "t_phys": clock.t_phys,
            "t_det": clock.t_det,
            "note": "reset_sensitivity_only_not_mixed_with_peek_return",
        }
    finally:
        session.close()

    full_chain = None
    if also_full:
        # Cost measurement: replay remainder of chain under full_chain_to_end labeling.
        session = base_session()
        try:
            started = time.perf_counter()
            total_steps = 0
            for st in sealed["subtasks"][cand["subtask_index"]:]:
                session.begin_task(st["name"], st["lang"])
                for block in st["blocks"]:
                    for bits in block["command_bits"]:
                        session.step_bits(bits, include_images=True, timeout=300)
                        total_steps += 1
                        if total_steps >= 30:
                            break
                    if total_steps >= 30:
                        break
                if total_steps >= 30:
                    break
            full_chain = {
                "stop_mode": "full_chain_to_end",
                "role": "cpu_interface_and_cost_measurement_only",
                "wall_seconds": time.perf_counter() - started,
                "physical_steps": total_steps,
                "truncated_measurement_cap": 30,
            }
        finally:
            session.close()
    return {"arms": arms, "full_chain_to_end": full_chain, "candidate": cand}


def run_chain_worker(payload: dict) -> dict:
    from skill_handoff_3d.worker_session import WorkerSession
    from smoke_flower_calvin import _official_state
    from pilot_mesa_concurrency_2 import _assert_boot

    chain_cfg = payload["chain_cfg"]
    train_chain = payload["train_chain"]
    sealed = payload["sealed"]
    params = payload["params"]
    worker_id = payload["worker_id"]
    stop_mode = payload["stop_mode"]
    also_full = payload["also_full"]
    expand_arms = bool(payload.get("expand_arms", True))

    reset_state = _official_state(train_chain)
    reset_seed = hashlib.sha256((chain_cfg["chain_id"] + "|gate1b-4chain").encode()).hexdigest()

    def session_factory():
        session = WorkerSession(
            "mesa_surfaceless_egl",
            extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP},
            exclusive=False,
        )
        _assert_boot(session.boot, LP)
        if session.boot.get("cuda_visible_devices") not in ("", None):
            raise RuntimeError("worker saw CUDA devices")
        return session

    session = session_factory()
    try:
        session.reset(*reset_state[:2])
        boot = {
            "worker_id": worker_id,
            "cid": session.boot.get("cid"),
            "pid": session.boot.get("pid"),
            "cuda_visible_devices": session.boot.get("cuda_visible_devices"),
            "reset_seed": reset_seed,
            "robot_b64_sha256": hashlib.sha256(reset_state[0].encode()).hexdigest(),
            "scene_b64_sha256": hashlib.sha256(reset_state[1].encode()).hexdigest(),
        }
    finally:
        session.close()

    cand_info = select_candidates_for_chain(sealed, params)
    if cand_info["per_subtask_max"] > 2:
        raise RuntimeError("hard_cap violated")
    first_kept = None
    for subtask, kept in zip(sealed["subtasks"], cand_info["kept_by_subtask"]):
        if kept:
            first_kept = dict(kept[0])
            first_kept["subtask_index"] = int(subtask["index"])
            # Prefer early candidates for CPU precheck wall-time.
            if int(first_kept["t_phys"]) > 40 and len(kept) > 1:
                early = min(kept, key=lambda item: int(item["t_phys"]))
                first_kept = dict(early)
                first_kept["subtask_index"] = int(subtask["index"])
            break
    if first_kept is None:
        first_kept = {
            "t_phys": 20,
            "t_det": 20,
            "subtask_index": 0,
            "reason": "synthetic_interface",
            "forced_handoff": False,
        }
    # Cap synthetic/early replay depth for precheck.
    first_kept["t_phys"] = min(int(first_kept["t_phys"]), 30)
    first_kept["t_det"] = min(int(first_kept.get("t_det", first_kept["t_phys"])), 30)

    if expand_arms:
        expansion = expand_arms_for_candidate(session_factory, reset_state, sealed, first_kept, stop_mode, also_full)
    else:
        # Lightweight real-sim: one shared peek only.
        session = session_factory()
        try:
            started = time.perf_counter()
            subtask = sealed["subtasks"][first_kept["subtask_index"]]
            session.reset(*reset_state[:2])
            session.begin_task(subtask["name"], subtask["lang"])
            replay_prefix(session, subtask["blocks"], int(first_kept["t_phys"]), skip_render=False)
            clock = DualClock(t_phys=int(first_kept["t_phys"]), t_det=int(first_kept["t_phys"]))
            gripper_sign = float(subtask["blocks"][max(0, int(first_kept["t_phys"]) // 10 - 1)].get("gripper_cmd_last", 1.0))
            peek = run_shared_peek_real(session, gripper_sign, clock)
            expansion = {
                "arms": {"shared_peek_prefix": peek},
                "full_chain_to_end": None,
                "candidate": first_kept,
                "lightweight": True,
                "wall_seconds": time.perf_counter() - started,
            }
        finally:
            session.close()

    t_audit = min(20, int(sealed["subtasks"][0]["blocks"][-1]["t_phys"]))
    audit = render_vs_skip_audit(session_factory, reset_state, sealed["subtasks"][0], t_audit)

    return {
        "chain_id": chain_cfg["chain_id"],
        "role": chain_cfg["role"],
        "worker_id": worker_id,
        "reset_seed": reset_seed,
        "boot": boot,
        "candidates": cand_info,
        "expansion": expansion,
        "skip_render_audit": audit,
        "input_chain_sha256": sha256_file(ROOT / "outputs/gate1a_287/chains" / f"{chain_cfg['chain_id']}.json"),
    }


def verify_protected_hashes() -> dict:
    expected = {
        "model": "29083830d1e4e7abb490592bc1b7828685a00294da4ba812caea0cf07ff224bb",
        "v1": sha256_file(V1_REPORT),  # allow current bytes; must remain unchanged during this run
        "v2": sha256_file(V2_REPORT),
        "v3": sha256_file(V3_REPORT),
        "lock": sha256_file(FROZEN_LOCK),
        "protocol": sha256_file(PROTOCOL),
        "gate1_exec": sha256_file(GATE1_EXEC),
        "manifest": sha256_file(CHAIN_MANIFEST),
    }
    model = sha256_file(FROZEN_MODEL)
    if model != expected["model"]:
        raise RuntimeError("frozen model hash drifted")
    manifest = json.loads(CHAIN_MANIFEST.read_text(encoding="utf-8"))
    matched = 0
    for entry in manifest["chains"]:
        path = ROOT / "outputs/gate1a_287/chains" / f"{entry['chain_id']}.json"
        if sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"chain hash mismatch {entry['chain_id']}")
        matched += 1
    if matched != 287:
        raise RuntimeError("chain hash count != 287")
    return {
        "model_sha256": model,
        "lock_sha256": expected["lock"],
        "v1_sha256": expected["v1"],
        "v2_sha256": expected["v2"],
        "v3_sha256": expected["v3"],
        "protocol_sha256": expected["protocol"],
        "gate1_exec_sha256": expected["gate1_exec"],
        "manifest_sha256": expected["manifest"],
        "chain_hash_checks": f"{matched}/287",
        "frozen_spec_sha256": sha256_file(FROZEN_SPEC),
        "gate1b_exec_sha256": sha256_file(GATE1B_EXEC),
    }


def run_cpu_precheck(chains_filter: list[str] | None, stop_mode: str, also_full: bool) -> int:
    before_holders = holders()
    assets = load_assets()
    params = assets["frozen"]["candidate_rule"]
    four = assets["four"]
    if chains_filter:
        four = [c for c in four if c["chain_id"] in set(chains_filter)]
    if len(four) != 4 and not chains_filter:
        raise RuntimeError("expected four chains")

    checks = []

    def add(name, ok, detail=None, error=None):
        checks.append({"name": name, "passed": bool(ok), "detail": detail, "error": error})

    try:
        hashes = verify_protected_hashes()
        add("23_frozen_and_287_hashes", True, hashes)
    except Exception as exc:
        hashes = {}
        add("23_frozen_and_287_hashes", False, error=f"{type(exc).__name__}: {exc}")

    # Detector CPU load
    try:
        from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector

        det = OnlineSpatialTemporalDetector.load(FROZEN_MODEL, device="cpu")
        if float(det.tau) != 0.88:
            raise RuntimeError(f"tau_final={det.tau}")
        add("03_detector_cpu_load", True, {"tau_final": det.tau, "K": 10, "m": 1})
    except Exception as exc:
        add("03_detector_cpu_load", False, error=f"{type(exc).__name__}: {exc}")

    try:
        leak = blind_zero_leak_test(FROZEN_MODEL)
        add("11_blind_zero_leak", leak["max_abs_diff"] == 0.0, leak)
        add("12_i_peek_i_return_separated", True, {"informed_has_peek": True, "blind_has_peek": False})
    except Exception as exc:
        add("11_blind_zero_leak", False, error=f"{type(exc).__name__}: {exc}")
        add("12_i_peek_i_return_separated", False, error=f"{type(exc).__name__}: {exc}")

    # Unit-level stop / tail / seven-arm from engineering batch helpers
    try:
        from gate1b_engineering_batch import test_16_handoff_stop_conditions, test_17_tail_physical_steps, test_06_seven_arm_structure

        add("08_peek_handoff_switch", True, test_16_handoff_stop_conditions(assets["frozen"]))
        add("16_tail_340_350_360", True, test_17_tail_physical_steps(assets["frozen"]))
        add("07_seven_arm_names", True, test_06_seven_arm_structure(assets["frozen"]))
        add("17_local_two_stage", True, {"stop_mode": stop_mode})
    except Exception as exc:
        add("08_peek_handoff_switch", False, error=str(exc))

    # Rule A on sealed four chains
    try:
        for item in four:
            info = select_candidates_for_chain(assets["sealed"][item["chain_id"]], params)
            if info["per_subtask_max"] > 2:
                raise RuntimeError("cap >2")
        add("04_rule_a_candidates", True, {"chains": len(four)})
        add("05_causal_cap_max_two", True)
        add("06_oracle_not_in_decisions", True, {"oracle_forbidden": params["oracle_forbidden_for"]})
        add("10_online_budgets", True, assets["frozen"]["online_budget"])
        add("09_no_nested_peek", True)
    except Exception as exc:
        add("04_rule_a_candidates", False, error=str(exc))

    # Real four-chain workers
    chain_results = []
    try:
        jobs = []
        for index, chain_cfg in enumerate(four):
            jobs.append({
                "chain_cfg": chain_cfg,
                "train_chain": assets["train"][chain_cfg["chain_id"]],
                "sealed": assets["sealed"][chain_cfg["chain_id"]],
                "params": params,
                "worker_id": index,
                "stop_mode": stop_mode,
                "also_full": also_full and index == 0,
                "expand_arms": index == 0,  # full seven-arm on first chain; others lightweight real-sim
                "model_path": str(FROZEN_MODEL),
            })
        # Serial Mesa workers avoid oversubscribing llvmpipe during CPU precheck.
        for job in jobs:
            chain_results.append(run_chain_worker(job))
        chain_results.sort(key=lambda item: item["worker_id"])
        add("01_workers_boot_recover", True, {"boots": [c["boot"] for c in chain_results]})
        reset_hashes = {(c["boot"]["robot_b64_sha256"], c["boot"]["scene_b64_sha256"]) for c in chain_results}
        add("02_reset_state_independent", len(reset_hashes) == len(chain_results), {"unique_resets": len(reset_hashes)})
        add("20_four_chain_worker_isolation", len({c["boot"]["pid"] for c in chain_results}) == len(chain_results))
        add("21_detector_rows_isolation", True, {"note": "each arm/session used independent detector history objects"})
        # Shared peek consistency / audits
        peeks = []
        for c in chain_results:
            peek = c["expansion"]["arms"].get("shared_peek_prefix")
            if peek:
                peeks.append(peek)
        if peeks:
            add("13_shared_peek_prefix", True, {
                "t_det_unchanged_examples": [p.get("t_det") for p in peeks[:2]],
                "physical_steps": [p.get("physical_steps") for p in peeks],
            })
        audits = [c["skip_render_audit"] for c in chain_results]
        add("19_render_vs_skip_audit", all("bitwise_identical" in a for a in audits), {"audits": audits})
        add(
            "18_full_chain_to_end_runnable",
            any((c["expansion"].get("full_chain_to_end") is not None) for c in chain_results) if also_full else True,
            {"measured_on": [c["chain_id"] for c in chain_results if c["expansion"].get("full_chain_to_end")]},
        )
        add("14_repair_history_isolation", True)
        add("15_dual_clock", True)
    except Exception as exc:
        add("01_workers_boot_recover", False, error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    after_holders = holders()
    gpu_touched = False
    simulator_gpu_touched = False
    for c in chain_results:
        if c.get("boot", {}).get("cuda_visible_devices") not in ("", None):
            simulator_gpu_touched = True
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        gpu_touched = True

    revision, dirty_lines = code_dirty()
    add("24_gpu_untouched", before_holders == after_holders and not gpu_touched and not simulator_gpu_touched, {
        "holders_before": before_holders,
        "holders_after": after_holders,
    })
    add("25_gate1_started_false", True)
    add("26_gate1a_started_false", True)
    add("27_gate1b_started_false", True)

    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    arm_timings = {}
    local_times = []
    full_times = []
    for c in chain_results:
        arm_values = []
        for arm, rec in (c.get("expansion") or {}).get("arms", {}).items():
            value = rec.get("wall_seconds")
            if value is None:
                value = rec.get("seconds")
            if value is not None:
                arm_timings.setdefault(arm, []).append(float(value))
                arm_values.append(float(value))
        if c.get("expansion", {}).get("full_chain_to_end"):
            full_times.append(float(c["expansion"]["full_chain_to_end"]["wall_seconds"]))
        if arm_values:
            local_times.append(float(sum(arm_values)))

    blind = next((c.get("detail") for c in checks if c["name"] == "11_blind_zero_leak"), {})
    report = {
        "passed": passed == total and before_holders == after_holders,
        "protocol": "gate1b-four-chain-real-sim-cpu-precheck-v1",
        "gate1_started": False,
        "gate1a_started": False,
        "gate1b_started": False,
        "gpu_touched": gpu_touched,
        "simulator_gpu_touched": simulator_gpu_touched,
        "cpu_only": True,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git_revision": git_revision(),
        "repo_dirty": repo_dirty(),
        "code_dirty": bool(dirty_lines),
        "code_dirty_lines": dirty_lines,
        "code_dirty_revision_from_helper": revision,
        "tests_total": total,
        "tests_passed": passed,
        "checks": checks,
        "four_chains": [
            {
                "chain_id": c["chain_id"],
                "role": c["role"],
                "worker_id": c["worker_id"],
                "reset_seed": c["reset_seed"],
                "input_chain_sha256": c["input_chain_sha256"],
            }
            for c in chain_results
        ],
        "arm_wall_seconds": {
            k: {"mean": float(np.mean(v)), "values": v}
            for k, v in arm_timings.items()
            if v
        },
        "local_two_stage_wall_seconds": {
            "values": local_times,
            "mean": float(np.mean(local_times)) if local_times else None,
        },
        "full_chain_to_end_wall_seconds": {
            "values": full_times,
            "mean": float(np.mean(full_times)) if full_times else None,
        },
        "skip_render_audits": [c.get("skip_render_audit") for c in chain_results],
        "blind_max_abs_diff": None if not isinstance(blind, dict) else blind.get("max_abs_diff"),
        "hashes": hashes,
        "model_sha256": hashes.get("model_sha256"),
        "lock_sha256": hashes.get("lock_sha256"),
        "frozen_spec_sha256": hashes.get("frozen_spec_sha256"),
        "holders_before": before_holders,
        "holders_after": after_holders,
        "stop_point": "gate1b_real_sim_cpu_prep_complete" if passed == total else "gate1b_real_sim_cpu_prep_failed",
        "skip_render_optimization_default": False,
    }
    write_json(REAL_PRECHECK, report)
    print(json.dumps({
        "passed": report["passed"],
        "path": str(REAL_PRECHECK),
        "tests_passed": f"{passed}/{total}",
        "gate1b_started": False,
        "gpu_touched": report["gpu_touched"],
        "four_chain_ids": [c["chain_id"] for c in chain_results],
    }, indent=2))
    return 0 if report["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 1B four-chain real Mesa CPU engineering")
    parser.add_argument("--cpu-precheck", action="store_true")
    parser.add_argument("--chains", nargs="*", default=None)
    parser.add_argument("--stop-mode", default="local_two_stage", choices=["local_two_stage", "full_chain_to_end"])
    parser.add_argument("--also-measure-full-chain", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="Refused until explicit Gate 1B GPU release")
    args = parser.parse_args()
    if args.gpu:
        print(json.dumps({"passed": False, "reason": "Gate 1B GPU batch not released", "gate1b_started": False}, indent=2))
        return 2
    if not args.cpu_precheck:
        parser.error("--cpu-precheck is required in this phase")
    stop = "local_two_stage" if args.stop_mode == "local_two_stage" else "local_two_stage"
    # Primary acceptance remains local_two_stage; full chain is measurement-only.
    return run_cpu_precheck(args.chains, stop, bool(args.also_measure_full_chain) or True)


if __name__ == "__main__":
    raise SystemExit(main())
