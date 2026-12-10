"""Discovery-to-replay and restore-to-restore comparisons. No PyBullet import."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from skill_handoff_3d.env_action import command_from_bits
from skill_handoff_3d.scene_objects import SCENE_BLOCKS

T0_JOINT = 1e-7
T0_EE_POS = 1e-7
T0_EE_ORN = 1e-6
T0_BLOCK_POS = 1e-7
T0_BLOCK_ORN = 1e-6
T0_BLOCK_VEL = 1e-7
TRAJ_JOINT = 1e-4
TRAJ_EE_POS = 1e-4
TRAJ_EE_ORN = 1e-3
TRAJ_BLOCK_POS = 1e-4
TRAJ_BLOCK_ORN = 1e-3
ACTION_MAX = 1e-4
ACTION_MEAN = 1e-5
RGB_MAE = 0.5
RGB_P99 = 2.0
RGB_FRAC = 0.001


def quat_angle(left, right) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("inf")
    dot = float(np.clip(abs(np.dot(a / na, b / nb)), 0.0, 1.0))
    return float(2.0 * np.arccos(dot))


def max_abs(left, right) -> float:
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    if delta.size == 0:
        return 0.0
    return float(np.max(np.abs(delta)))


def rgb_metrics(left, right) -> Dict[str, Any]:
    if left is None or right is None:
        return {
            "passed": False,
            "reason": "missing_image",
            "mae": None,
            "p99": None,
            "frac_gt2": None,
            "equal": False,
        }
    a = np.asarray(left)
    b = np.asarray(right)
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3:
        return {
            "passed": False,
            "reason": "shape",
            "shape": list(a.shape),
            "other_shape": list(b.shape),
            "mae": None,
            "p99": None,
            "frac_gt2": None,
            "equal": False,
        }
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    max_channel = diff.max(axis=-1)
    gray_error = np.abs(a.astype(np.float64).mean(axis=-1) - b.astype(np.float64).mean(axis=-1))
    mae = float(gray_error.mean())
    p99 = float(np.quantile(max_channel.astype(np.float64), 0.99))
    frac = float(np.mean(max_channel > 2))
    return {
        "passed": bool(mae <= RGB_MAE and p99 <= RGB_P99 and frac <= RGB_FRAC),
        "mae": mae,
        "p99": p99,
        "frac_gt2": frac,
        "max_channel": int(max_channel.max()) if max_channel.size else 0,
        "equal": bool(np.array_equal(a, b)),
        "shape": list(a.shape),
    }


def _worst_rgb(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    usable = [row for row in rows if row.get("mae") is not None]
    if not usable:
        return {"passed": False, "mae": None, "p99": None, "frac_gt2": None, "equal": False, "n": 0}
    return {
        "passed": all(row["passed"] for row in usable),
        "mae": max(row["mae"] for row in usable),
        "p99": max(row["p99"] for row in usable),
        "frac_gt2": max(row["frac_gt2"] for row in usable),
        "equal": all(row.get("equal") for row in usable),
        "n": len(usable),
    }


def _pair_rgb(current, reference) -> List[Dict[str, Any]]:
    rows = []
    left = current.get("rgb") or {}
    right = reference.get("rgb") or {}
    for key in ("rgb_static", "rgb_gripper"):
        rows.append(rgb_metrics(left.get(key), right.get(key)))
    return rows


def _contact_key(item: Dict[str, Any]):
    return (
        item.get("body_name"),
        item.get("body_uid"),
        item.get("link_index"),
        item.get("link_name"),
        item.get("joint_name") or "",
        item.get("other_body"),
        item.get("other_body_uid"),
        item.get("other_link_index"),
        item.get("other_link"),
        item.get("other_joint") or "",
        item.get("robot_link_index"),
        item.get("robot_link_name") or "",
    )


def _same_contacts(current, reference) -> bool:
    left = sorted(_contact_key(item) for item in current or [])
    right = sorted(_contact_key(item) for item in reference or [])
    return left == right


def _engine_delta(left, right) -> float:
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict) or set(left) != set(right):
            return float("inf")
        return max((_engine_delta(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)) or len(left) != len(right):
            return float("inf")
        return max((_engine_delta(a, b) for a, b in zip(left, right)), default=0.0)
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if bool(left) == bool(right) else float("inf")
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right))
    return 0.0 if left == right else float("inf")


def _logic_reasons(current, reference) -> List[str]:
    reasons = []
    for name, saved in reference["logic"]["buttons"].items():
        live = current["logic"]["buttons"][name]
        if int(live["logical"]) != int(saved["logical"]) or bool(live["prev_is_pressed"]) != bool(saved["prev_is_pressed"]):
            reasons.append(f"button {name}")
    for name, saved in reference["logic"]["switches"].items():
        live = current["logic"]["switches"][name]
        if int(live["logical"]) != int(saved["logical"]):
            reasons.append(f"switch {name}")
    for name, saved in reference["logic"]["lights"].items():
        live = current["logic"]["lights"][name]
        if int(live["logical"]) != int(saved["logical"]):
            reasons.append(f"light {name} logical")
        if live.get("rgba") is None or saved.get("rgba") is None or max_abs(live["rgba"], saved["rgba"]) > 1e-6:
            reasons.append(f"light {name} rgba")
    if int(current["logic"]["gripper"]) != int(reference["logic"]["gripper"]):
        reasons.append("gripper")
    if not _same_contacts(current.get("contacts"), reference.get("contacts")):
        reasons.append("contacts")
    if not _same_contacts(current.get("support_contacts"), reference.get("support_contacts")):
        reasons.append("support_contacts")
    return reasons


def _continuous(current, reference, kind: str) -> Dict[str, Any]:
    physics = current["physics"]
    other = reference["physics"]
    joint_pos = max_abs(physics["joint_pos"], other["joint_pos"])
    joint_vel = max_abs(physics["joint_vel"], other["joint_vel"])
    ee_pos = max_abs(physics["ee_pos"], other["ee_pos"])
    ee_orn = quat_angle(physics["ee_orn"], other["ee_orn"])
    target_pos = max_abs(physics["targets"]["target_pos"], other["targets"]["target_pos"])
    target_orn = max_abs(physics["targets"]["target_orn"], other["targets"]["target_orn"])
    block_pos = 0.0
    block_orn = 0.0
    block_lin = 0.0
    block_ang = 0.0
    for name in SCENE_BLOCKS:
        block_pos = max(block_pos, max_abs(physics["blocks"][name]["pos"], other["blocks"][name]["pos"]))
        block_orn = max(block_orn, quat_angle(physics["blocks"][name]["orn"], other["blocks"][name]["orn"]))
        block_lin = max(block_lin, max_abs(physics["blocks"][name]["lin"], other["blocks"][name]["lin"]))
        block_ang = max(block_ang, max_abs(physics["blocks"][name]["ang"], other["blocks"][name]["ang"]))
    body_pos = 0.0
    body_orn = 0.0
    body_lin = 0.0
    body_ang = 0.0
    if len(physics["bodies"]) != len(other["bodies"]):
        body_pos = float("inf")
    else:
        for live, saved in zip(physics["bodies"], other["bodies"]):
            if int(live["uid"]) != int(saved["uid"]):
                body_pos = float("inf")
                break
            body_pos = max(body_pos, max_abs(live["pos"], saved["pos"]))
            body_orn = max(body_orn, quat_angle(live["orn"], saved["orn"]))
            body_lin = max(body_lin, max_abs(live["lin"], saved["lin"]))
            body_ang = max(body_ang, max_abs(live["ang"], saved["ang"]))
    engine = _engine_delta(physics.get("engine"), other.get("engine"))
    errors = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "ee_pos": ee_pos,
        "ee_orn": ee_orn,
        "target_pos": target_pos,
        "target_orn": target_orn,
        "block_pos": block_pos,
        "block_orn": block_orn,
        "block_lin": block_lin,
        "block_ang": block_ang,
        "body_pos": body_pos,
        "body_orn": body_orn,
        "body_lin": body_lin,
        "body_ang": body_ang,
        "engine": engine,
    }
    if kind == "t0":
        errors["passed"] = bool(
            joint_pos <= T0_JOINT
            and joint_vel <= T0_JOINT
            and ee_pos <= T0_EE_POS
            and ee_orn <= T0_EE_ORN
            and target_pos <= T0_EE_POS
            and target_orn <= T0_EE_ORN
            and block_pos <= T0_BLOCK_POS
            and block_orn <= T0_BLOCK_ORN
            and block_lin <= T0_BLOCK_VEL
            and block_ang <= T0_BLOCK_VEL
            and body_pos <= T0_BLOCK_POS
            and body_orn <= T0_BLOCK_ORN
            and body_lin <= T0_BLOCK_VEL
            and body_ang <= T0_BLOCK_VEL
            and engine <= 0.0
        )
    else:
        errors["passed"] = bool(
            joint_pos <= TRAJ_JOINT
            and ee_pos <= TRAJ_EE_POS
            and ee_orn <= TRAJ_EE_ORN
            and target_pos <= TRAJ_EE_POS
            and target_orn <= TRAJ_EE_ORN
            and block_pos <= TRAJ_BLOCK_POS
            and block_orn <= TRAJ_BLOCK_ORN
        )
    return errors


def _accumulate(current: Dict[str, Any], update: Dict[str, Any]) -> None:
    for key, value in update.items():
        if key == "passed":
            continue
        current[key] = max(float(current.get(key, 0.0)), float(value))


def _first_true(flags: List[bool]) -> Optional[int]:
    for index, flag in enumerate(flags):
        if flag:
            return index
    return None


def _command_float32(step) -> np.ndarray:
    command = step.get("command") or {}
    if command.get("dtype") != "float32" or list(command.get("shape") or []) != [7]:
        raise RuntimeError(f"step command is not float32[7]: {command.get('dtype')} {command.get('shape')}")
    values = command_from_bits(command["bits"])
    if command_from_bits(values.view(np.uint32).tolist()).tobytes() != values.tobytes():
        raise RuntimeError("float32 command is not idempotent")
    return values


def _action_errors(candidate_steps, reference_steps) -> Dict[str, Any]:
    per_step = []
    elements = []
    grippers = []
    for candidate, reference in zip(candidate_steps, reference_steps):
        left = _command_float32(candidate)
        right = _command_float32(reference)
        delta = np.abs(left[:6].astype(np.float64) - right[:6].astype(np.float64))
        per_step.append(float(np.max(delta)) if delta.size else 0.0)
        elements.extend(float(item) for item in delta.tolist())
        grippers.append(int(np.sign(left[-1])) == int(np.sign(right[-1])) and abs(float(left[-1])) == 1.0)
    max_error = float(np.max(per_step)) if per_step else 0.0
    mean_error = float(np.mean(elements)) if elements else 0.0
    return {
        "max_abs": max_error,
        "mean_abs": mean_error,
        "passed": bool(max_error <= ACTION_MAX and mean_error <= ACTION_MEAN and all(grippers)),
        "gripper_equal": bool(all(grippers)) if grippers else True,
    }


def _oracle(candidate_steps, reference_steps, candidate_t0, reference_t0) -> Dict[str, Any]:
    left = [bool(step["oracle"]) for step in candidate_steps]
    right = [bool(step["oracle"]) for step in reference_steps]
    left_first = _first_true(left)
    right_first = _first_true(right)
    return {
        "equal": bool(left == right and bool(candidate_t0) == bool(reference_t0) and left_first == right_first),
        "candidate_first": left_first,
        "reference_first": right_first,
        "candidate_t0": bool(candidate_t0),
        "reference_t0": bool(reference_t0),
        "candidate_flags": left,
        "reference_flags": right,
    }


def compare_rollout(reference, candidate, phase: str) -> Dict[str, Any]:
    """Compare one replay with the discovery trace, or restore 2 with restore 1."""
    snap_reasons = _logic_reasons(candidate["snap"], reference["snap"])
    snap_continuous = _continuous(candidate["snap"], reference["snap"], "t0")
    rgb_rows = _pair_rgb(candidate["snap"], reference["snap"])
    snap_rgb = _worst_rgb(rgb_rows)
    prefix_passed = bool(not snap_reasons and snap_continuous["passed"] and snap_rgb["passed"])
    worst = {key: value for key, value in snap_continuous.items() if key != "passed"}
    first = None if prefix_passed else -1
    length_ok = len(candidate["steps"]) == len(reference["steps"])
    step_count = min(len(candidate["steps"]), len(reference["steps"]))
    logic_ok = True
    bits_ok = True
    float32_ok = True
    for index in range(step_count):
        current = candidate["steps"][index]
        saved = reference["steps"][index]
        reasons = _logic_reasons(current, saved)
        continuous = _continuous(current, saved, "traj")
        rgb = _worst_rgb(_pair_rgb(current, saved))
        rgb_rows.extend(_pair_rgb(current, saved))
        _accumulate(worst, continuous)
        if reasons:
            logic_ok = False
        try:
            left = _command_float32(current)
            right = _command_float32(saved)
        except (RuntimeError, ValueError, TypeError):
            float32_ok = False
            bits_ok = False
            left = right = None
        if phase == "fixed" and left is not None and right is not None:
            if left.tobytes() != right.tobytes():
                bits_ok = False
        step_passed = bool(not reasons and continuous["passed"] and rgb["passed"] and float32_ok and (phase != "fixed" or bits_ok))
        if first is None and not step_passed:
            first = index
    if not length_ok and first is None:
        first = step_count
    actions = None
    if phase == "closed" and length_ok and float32_ok:
        actions = _action_errors(candidate["steps"], reference["steps"])
        if first is None and not actions["passed"]:
            first = 0
    oracle = _oracle(candidate["steps"], reference["steps"], candidate["snap"]["oracle"], reference["snap"]["oracle"])
    if first is None and not oracle["equal"]:
        first = 0 if oracle["candidate_first"] is None else oracle["candidate_first"]
    rgb = _worst_rgb(rgb_rows)
    passed = bool(
        prefix_passed
        and length_ok
        and logic_ok
        and float32_ok
        and bits_ok
        and rgb["passed"]
        and oracle["equal"]
        and first is None
        and (actions is None or actions["passed"])
    )
    if phase == "closed" and actions is None:
        passed = False
    return {
        "passed": passed,
        "prefix_passed": prefix_passed,
        "first_divergence_step": first,
        "steps": step_count,
        "t0_reasons": snap_reasons,
        "t0_joint_pos": snap_continuous["joint_pos"],
        "t0_joint_vel": snap_continuous["joint_vel"],
        "t0_ee_pos": snap_continuous["ee_pos"],
        "t0_ee_orn": snap_continuous["ee_orn"],
        "t0_target_pos": snap_continuous["target_pos"],
        "t0_block_pos": snap_continuous["block_pos"],
        "t0_block_orn": snap_continuous["block_orn"],
        "joint_pos": worst["joint_pos"],
        "ee_pos": worst["ee_pos"],
        "ee_orn": worst["ee_orn"],
        "target_pos": worst["target_pos"],
        "block_pos": worst["block_pos"],
        "block_orn": worst["block_orn"],
        "rgb_mae": rgb["mae"],
        "rgb_p99": rgb["p99"],
        "rgb_frac_gt2": rgb["frac_gt2"],
        "rgb_equal": rgb.get("equal"),
        "command_bits_equal": bits_ok,
        "command_float32": float32_ok,
        "action_max_abs": None if actions is None else actions["max_abs"],
        "action_mean_abs": None if actions is None else actions["mean_abs"],
        "gripper_equal": True if actions is None else actions["gripper_equal"],
        "oracle_equal": oracle["equal"],
        "oracle_t0_reference": oracle["reference_t0"],
        "oracle_t0_candidate": oracle["candidate_t0"],
        "first_success_step_reference": oracle["reference_first"],
        "first_success_step_candidate": oracle["candidate_first"],
    }
