#!/usr/bin/env python3
"""Three-way clean-client replay for 12 Train snapshots.

Each of clean_orig, clean_restore_1, and clean_restore_2 is a new PyBullet
client. It replays the action prefix from the chain's initial condition, then
either repeats the recorded future actions or restores the policy and RNG and
calls model.step. The scan client is only a recorder. CPU precheck does not
take a GPU.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pybullet as p

from skill_handoff_3d.scene_objects import (
    SCENE_BLOCKS,
    object_pose,
    pose_set,
    require_live_scene,
    require_movable,
    target_block,
)
from skill_handoff_3d.snapshot_replay import (
    actions_hash,
    capture_controller,
    close_client,
    install_motor_recorder,
    measure_world,
    oracle_success,
    restore_controller,
    run_closed_trio,
    run_fixed_trio,
)

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
REPO = Path("/home/songhaoxuan/embodied-nav")
MANIFESTS = ROOT / "outputs" / "manifests"
AUDITS = ROOT / "outputs" / "audits"
JSONL_PATH = AUDITS / "branch_replay_clean_12.jsonl"
SUMMARY_PATH = AUDITS / "branch_replay_clean_summary.json"
SNAP_DIR = AUDITS / "replay_snapshots_12"
CPU_PATH = AUDITS / "branch_replay_cpu_precheck.json"
MIN_FUTURE = 10
MIN_PROBE = 12
EP_LEN = 360
GATE_DEV_SHA = "70f9efa3910272b2aaa60beed5bad586f8dfbc3a1fba81b5656cd73691d7c5e1"
SLOTS = (
    "free_approach",
    "free_translate",
    "free_post_release",
    "contact_block",
    "contact_env",
    "grasp_stable",
    "grasp_carry",
    "chunk_mid",
    "button_pre",
    "button_post",
    "switch_pre",
    "switch_post",
)
DETERMINISTIC_WARNINGS = []


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize(value):
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, str):
        return value
    return str(value)


def canonical_hash(value) -> str:
    payload = json.dumps(sanitize(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(sanitize(record), indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(sanitize(record), separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def git_status():
    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True)
    return revision, dirty.strip()


def self_test_names():
    info = {
        "scene_info": {
            "movable_objects": {
                name: {
                    "current_pos": (0.0, 0.0, 0.0),
                    "current_orn": (0.0, 0.0, 0.0, 1.0),
                    "contacts": (),
                }
                for name in SCENE_BLOCKS
            }
        }
    }
    poses = pose_set(info, {}, target_block("rotate_pink_block_right"))
    names = [item["name"] for item in poses]
    if names != list(SCENE_BLOCKS):
        raise RuntimeError(f"pose_set names {names}")
    if target_block("lift_red_block_table") != "block_red":
        raise RuntimeError("red block scene name was not block_red")
    if target_block("lift_blue_block_slider") != "block_blue":
        raise RuntimeError("blue block scene name was not block_blue")
    object_pose(info, "block_pink", {})
    for illegal in ("red_block", "blue_block", "pink_block", "not_a_block"):
        try:
            require_movable(info, illegal)
        except RuntimeError as exc:
            if illegal not in str(exc):
                raise RuntimeError(f"illegal name {illegal} raised without its name: {exc}") from exc
        else:
            raise RuntimeError(f"illegal scene name {illegal} did not fail")
    return {"scene_blocks": list(SCENE_BLOCKS), "illegal_names_raise": True}


def cuda_import_unchanged():
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "99"
    script = ROOT / "scripts" / "test_cuda_visible_unchanged.py"
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "import rewrote CUDA_VISIBLE_DEVICES or failed to import\n"
            + completed.stdout
            + completed.stderr
        )
    if "cuda_visible_devices=99 unchanged" not in completed.stdout:
        raise RuntimeError(completed.stdout + completed.stderr)
    return {"cuda_visible_devices": "99", "unchanged": True}


def _tcp(env):
    state = p.getLinkState(
        env.robot.robot_uid,
        env.robot.tcp_link_id,
        computeForwardKinematics=0,
        physicsClientId=env.cid,
    )
    return np.array(state[0], dtype=np.float64)


def _rotate(quat, vector):
    x, y, z, w = [float(value) for value in quat]
    qvec = np.array([x, y, z], dtype=np.float64)
    cross = np.cross(qvec, vector)
    return vector + w * 2.0 * cross + np.cross(qvec, 2.0 * cross)


def contact_sets(env):
    robot_uid = int(env.robot.robot_uid)
    block_uids = {int(obj.uid) for obj in env.scene.movable_objects}
    points = list(p.getContactPoints(bodyA=robot_uid, physicsClientId=env.cid))
    points.extend(p.getContactPoints(bodyB=robot_uid, physicsClientId=env.cid))
    blocks = []
    scene_parts = []
    seen = set()
    for point in points:
        body_a = int(point[1])
        body_b = int(point[2])
        other = body_b if body_a == robot_uid else body_a
        if other == robot_uid or other in seen:
            continue
        seen.add(other)
        if other in block_uids:
            blocks.append(other)
        else:
            scene_parts.append(other)
    return blocks, scene_parts


def step_delta(env, delta, gripper):
    scale = float(env.robot.max_rel_pos) * float(env.robot.magic_scaling_factor_pos)
    relative = np.clip(np.asarray(delta, dtype=np.float64) / scale, -1.0, 1.0)
    action = np.zeros(7, dtype=np.float64)
    action[:3] = relative
    action[-1] = float(gripper)
    raw, _reward, _done, info = env.step(action)
    return action, raw, info


def seek(env, target, gripper, max_steps, tolerance):
    """Command the target pose toward a point and wait for the fingertip to arrive."""
    target = np.asarray(target, dtype=np.float64)
    for _ in range(max_steps):
        if float(np.linalg.norm(target - _tcp(env))) <= tolerance:
            return True
        delta = target - np.asarray(env.robot.target_pos, dtype=np.float64)
        if float(np.linalg.norm(delta)) < 0.004:
            step_delta(env, np.zeros(3), gripper)
        else:
            step_delta(env, delta, gripper)
    return float(np.linalg.norm(target - _tcp(env))) <= tolerance


def reset_to(env, robot_obs, scene_obs):
    env.reset(robot_obs=np.array(robot_obs, copy=True), scene_obs=np.array(scene_obs, copy=True))
    for button in env.scene.buttons:
        button.prev_is_pressed = bool(button._is_pressed)


def cpu_meta(category):
    return {
        "lang_text": "cpu-precheck",
        "rollout_step_counter": 0,
        "start_info_sha256": "cpu-precheck",
        "category": category,
    }


class Script:
    """Record every relative command a scripted discovery rollout sends."""

    def __init__(self, env):
        self.env = env
        self.actions = []

    def move(self, delta, gripper):
        action, raw, info = step_delta(self.env, delta, gripper)
        self.actions.append(np.array(action, dtype=np.float64, copy=True))
        return raw, info

    def seek(self, target, gripper, max_steps, tolerance):
        target = np.asarray(target, dtype=np.float64)
        for _ in range(max_steps):
            if float(np.linalg.norm(target - _tcp(self.env))) <= tolerance:
                return True
            delta = target - np.asarray(self.env.robot.target_pos, dtype=np.float64)
            if float(np.linalg.norm(delta)) < 0.004:
                self.move(np.zeros(3), gripper)
            else:
                self.move(delta, gripper)
        return float(np.linalg.norm(target - _tcp(self.env))) <= tolerance


def _place_red(env, orientation):
    block = next(obj for obj in env.scene.movable_objects if obj.name == "block_red")
    position = [0.12, -0.10, 0.48]
    p.resetBasePositionAndOrientation(block.uid, position, orientation, physicsClientId=env.cid)
    p.resetBaseVelocity(block.uid, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=env.cid)
    return block


def _max_field(result, name):
    return max(result["restore_1"][name], result["restore_2"][name])


def _assert_disconnected(cids):
    for cid in cids:
        if p.isConnected(int(cid)):
            raise RuntimeError(f"physics client {cid} is still connected")


def make_step(env, command, raw, meta, continuous=None, oracle=False, counter_before=None):
    del env, command, raw, meta, continuous, oracle, counter_before
    raise RuntimeError("same-client step capture is not the clean-client protocol")


def _link_position(env, obj):
    state = p.getLinkState(obj.uid, obj.joint_index, physicsClientId=env.cid)
    return np.array(state[0], dtype=np.float64)


def _named_contacts(env):
    blocks, scene_parts = contact_sets(env)
    names = {}
    for obj in env.scene.movable_objects:
        names[int(obj.uid)] = obj.name
    for collection in (env.scene.buttons, env.scene.switches, env.scene.lights, env.scene.doors):
        for obj in collection:
            names[int(obj.uid)] = obj.name
    return {
        "block_uids": [int(item) for item in blocks],
        "block_names": [names.get(int(item), str(int(item))) for item in blocks],
        "scene_uids": [int(item) for item in scene_parts],
        "scene_names": [names.get(int(item), str(int(item))) for item in scene_parts],
    }


def _factory():
    from smoke_flower_calvin import build_env

    def factory():
        return build_env()

    return factory


def _discover_contact(robot_obs, scene_obs):
    from smoke_flower_calvin import build_env

    env, _effective, _tasks = build_env()
    cid = int(env.cid)
    try:
        reset_to(env, robot_obs, scene_obs)
        block = next(obj for obj in env.scene.movable_objects if obj.name == "block_red")
        orientation = [float(value) for value in p.getBasePositionAndOrientation(block.uid, physicsClientId=env.cid)[1]]
        block = _place_red(env, orientation)
        script = Script(env)
        above = np.array([0.12, -0.10, 0.58])
        if not script.seek(above, gripper=1, max_steps=80, tolerance=0.025):
            raise RuntimeError(f"could not hover over block_red; tcp={_tcp(env).tolist()}")
        touched = False
        before = _named_contacts(env)
        for lower in range(20):
            if int(block.uid) in contact_sets(env)[0]:
                touched = True
                break
            goal = np.array([0.12, -0.10, 0.58 - 0.01 * (lower + 1)])
            for _ in range(8):
                if int(block.uid) in contact_sets(env)[0]:
                    touched = True
                    break
                before = _named_contacts(env)
                script.move(goal - np.asarray(env.robot.target_pos, dtype=np.float64), 1)
                if int(block.uid) in contact_sets(env)[0]:
                    touched = True
                    break
                if float(np.linalg.norm(_tcp(env) - goal)) < 0.02:
                    break
            if touched:
                break
        if not touched:
            raise RuntimeError(f"scripted motion never touched block_red; tcp={_tcp(env).tolist()}")
        after = _named_contacts(env)
        if "block_red" not in after["block_names"]:
            raise RuntimeError(f"contact set does not name block_red: {after}")
        prefix_len = len(script.actions)
        for _ in range(MIN_FUTURE):
            script.move(np.array([0.01, 0.0, 0.0]), 1)
        return {
            "orientation": orientation,
            "prefix": script.actions[:prefix_len],
            "future": script.actions[prefix_len:],
            "contacts_before": before,
            "contacts_after": after,
            "cid": cid,
        }
    finally:
        close_client(env)


def _discover_flip(robot_obs, scene_obs, kind):
    from smoke_flower_calvin import build_env

    env, _effective, _tasks = build_env()
    cid = int(env.cid)
    try:
        reset_to(env, robot_obs, scene_obs)
        if kind == "button":
            obj = next(item for item in env.scene.buttons if item.name == "base__button")
            offset = np.array([0.0, 0.06, 0.06])
        else:
            obj = next(item for item in env.scene.switches if item.name == "base__switch")
            offset = np.array([0.0, -0.06, 0.06])
        light = obj.light
        position = _link_position(env, obj)
        start = position + offset
        start[2] = max(float(start[2]), float(position[2]) + 0.04)
        script = Script(env)
        if not script.seek(start, gripper=-1, max_steps=50, tolerance=0.03):
            raise RuntimeError(f"could not approach {obj.name}; tcp={_tcp(env).tolist()}")
        pre_logic = None
        post_logic = None
        for _ in range(60):
            pre_logic = measure_world(env, images=env.get_obs()["rgb_obs"], meta=cpu_meta(kind))["logic"]
            script.move(_link_position(env, obj) - np.asarray(env.robot.target_pos, dtype=np.float64), -1)
            post_logic = measure_world(env, images=env.get_obs()["rgb_obs"], meta=cpu_meta(kind))["logic"]
            logical_before = pre_logic["buttons" if kind == "button" else "switches"][obj.name]["logical"]
            logical_after = post_logic["buttons" if kind == "button" else "switches"][obj.name]["logical"]
            light_before = pre_logic["lights"][light.name]["logical"]
            light_after = post_logic["lights"][light.name]["logical"]
            if logical_before != logical_after or light_before != light_after:
                break
        else:
            raise RuntimeError(f"{obj.name} did not flip; tcp={_tcp(env).tolist()} joint={obj.get_state()}")
        if kind == "button" and pre_logic["buttons"][obj.name]["prev_is_pressed"] == post_logic["buttons"][obj.name]["prev_is_pressed"]:
            raise RuntimeError("prev_is_pressed did not change across the button trigger")
        if pre_logic["lights"][light.name]["rgba"] == post_logic["lights"][light.name]["rgba"]:
            raise RuntimeError(f"{light.name} visual color did not change")
        prefix_len = len(script.actions)
        for _ in range(MIN_PROBE):
            script.move(np.array([0.004, 0.0, 0.0]), -1)
        return {
            "prefix": script.actions[:prefix_len],
            "future": script.actions[prefix_len:],
            "pre_logic": pre_logic,
            "post_logic": post_logic,
            "cid": cid,
            "approach": start.tolist(),
        }
    finally:
        close_client(env)


def _cpu_case(name, robot_obs, scene_obs, prefix, future, setup, probe):
    if len(future) < (MIN_PROBE if probe else MIN_FUTURE):
        raise RuntimeError(f"{name} future length {len(future)} is below the required probe")
    meta = cpu_meta(name)
    bundle = {
        "category": name,
        "robot_obs": np.asarray(robot_obs, dtype=np.float64).tolist(),
        "scene_obs": np.asarray(scene_obs, dtype=np.float64).tolist(),
        "prefix_actions": [np.asarray(item, dtype=np.float64).tolist() for item in prefix],
        "future_actions": [np.asarray(item, dtype=np.float64).tolist() for item in future],
        "post_event_probe": bool(probe),
        "post_event_probe_steps": len(future) if probe else 0,
    }
    bundle["prefix_actions_hash"] = actions_hash(bundle["prefix_actions"])
    path = SNAP_DIR / f"cpu_{name}.json"
    write_json(path, bundle)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if loaded["prefix_actions_hash"] != bundle["prefix_actions_hash"]:
        raise RuntimeError(f"{name} prefix hash changed when read back from disk")
    fixed = run_fixed_trio(
        _factory(),
        loaded["robot_obs"],
        loaded["scene_obs"],
        loaded["prefix_actions"],
        loaded["future_actions"],
        meta,
        setup=setup,
    )
    _assert_disconnected(fixed["cids"])
    report = {
        "passed": bool(fixed["passed"] and fixed["prefix_passed"]),
        "prefix_passed": fixed["prefix_passed"],
        "future_steps": len(loaded["future_actions"]),
        "post_event_probe_steps": bundle["post_event_probe_steps"],
        "prefix_actions_hash": loaded["prefix_actions_hash"],
        "snapshot_state_hash": fixed["snapshot_state_hash"],
        "motor_cmd_hash": fixed["motor_cmd_hash"],
        "env_config_hash": fixed["env_config_hash"],
        "cids": fixed["cids"],
        "cids_released": True,
        "prefix_joint_pos": _max_field(fixed, "t0_joint_pos"),
        "prefix_ee_pos": _max_field(fixed, "t0_ee_pos"),
        "prefix_block_pos": _max_field(fixed, "t0_block_pos"),
        "fixed_joint_pos": _max_field(fixed, "joint_pos"),
        "fixed_ee_pos": _max_field(fixed, "ee_pos"),
        "fixed_ee_orn": _max_field(fixed, "ee_orn"),
        "fixed_block_pos": _max_field(fixed, "block_pos"),
        "fixed_block_orn": _max_field(fixed, "block_orn"),
        "rgb_mae": max(fixed["restore_1"]["rgb_mae"], fixed["restore_2"]["rgb_mae"]),
        "rgb_p99": max(fixed["restore_1"]["rgb_p99"], fixed["restore_2"]["rgb_p99"]),
        "rgb_frac_gt2": max(fixed["restore_1"]["rgb_frac_gt2"], fixed["restore_2"]["rgb_frac_gt2"]),
        "reasons": {
            "restore_1": fixed["restore_1"]["t0_reasons"],
            "restore_2": fixed["restore_2"]["t0_reasons"],
        },
    }
    if not report["passed"]:
        raise RuntimeError(f"{name} clean-client replay failed: {sanitize(report)}")
    return report


def run_cpu_precheck():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    started = time.perf_counter()
    report = {"names": self_test_names(), "cuda_import": cuda_import_unchanged(), "protocol": "clean_client_prefix"}
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU precheck changed CUDA_VISIBLE_DEVICES")
    install_motor_recorder()
    from smoke_flower_calvin import build_env

    env, effective, _tasks = build_env()
    initial_cid = int(env.cid)
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("building the environment changed CUDA_VISIBLE_DEVICES")
        info = require_live_scene(env)
        report["live_scene"] = {
            "blocks": [object_pose(info, name, {})["name"] for name in SCENE_BLOCKS],
            "buttons": [obj.name for obj in env.scene.buttons],
            "switches": [obj.name for obj in env.scene.switches],
            "lights": [obj.name for obj in env.scene.lights],
        }
        initial = env.get_obs()
        robot_obs = np.array(initial["robot_obs"], copy=True)
        scene_obs = np.array(initial["scene_obs"], copy=True)
        report["render_backend"] = effective["render_backend"]
    finally:
        close_client(env)
    _assert_disconnected([initial_cid])
    discovered = _discover_contact(robot_obs, scene_obs)
    _assert_disconnected([discovered["cid"]])
    orientation = discovered["orientation"]

    def place(clean):
        _place_red(clean, orientation)

    report["contact"] = _cpu_case(
        "contact", robot_obs, scene_obs, discovered["prefix"], discovered["future"], place, probe=False,
    )
    report["contact"]["contacts_before"] = discovered["contacts_before"]
    report["contact"]["contacts_after"] = discovered["contacts_after"]
    print("cpu_precheck contact passed", flush=True)
    for kind in ("button", "switch"):
        flip = _discover_flip(robot_obs, scene_obs, kind)
        _assert_disconnected([flip["cid"]])
        report[kind] = _cpu_case(kind, robot_obs, scene_obs, flip["prefix"], flip["future"], None, probe=True)
        report[kind]["pre_logical"] = flip["pre_logic"]
        report[kind]["post_logical"] = flip["post_logic"]
        print(f"cpu_precheck {kind} passed", flush=True)
    report["passed"] = True
    report["elapsed_seconds"] = time.perf_counter() - started
    write_json(CPU_PATH, report)
    print(json.dumps({"cpu_precheck": str(CPU_PATH), "passed": True}, indent=2), flush=True)
    return report



def _nearest_block_distance(env, tcp):
    distances = []
    for obj in env.scene.movable_objects:
        position, _orn = p.getBasePositionAndOrientation(obj.uid, physicsClientId=env.cid)
        distances.append(float(np.linalg.norm(tcp - np.array(position))))
    return min(distances) if distances else 0.0


def _block_speed(env):
    info = env.get_info()
    speed = 0.0
    for name in SCENE_BLOCKS:
        velocity = require_movable(info, name)["current_lin_vel"]
        speed = max(speed, float(np.linalg.norm(velocity)))
    return speed


def _lift_block_task(task: str) -> bool:
    return re.fullmatch(r"lift_(red|blue|pink)_block_.+", task) is not None


def _block_positions(env):
    info = env.get_info()
    positions = {}
    for name in SCENE_BLOCKS:
        obj = require_movable(info, name)
        positions[name] = (int(obj["uid"]), np.array(obj["current_pos"], dtype=np.float64))
    return positions


class Motion:
    def __init__(self, env, task):
        self.env = env
        self.task = task
        self.tcp = []
        self.grip = []
        self.distance = []
        self.new_block = []
        self.new_env = []
        self.block_pos = []
        self.seen_block = False
        self.seen_env = False
        self.block_streak = 0
        self.saw_closed_block = False
        self.opened_recently = 0
        self.carry_evidence = None
        self.update(initial=True)

    def update(self, initial=False):
        env = self.env
        tcp = _tcp(env)
        grip = int(np.asarray(env.robot.gripper_action).reshape(-1)[0])
        blocks, scene_parts = contact_sets(env)
        if initial:
            self.initial_blocks = set(blocks)
            self.initial_env = set(scene_parts)
        new_blocks = [item for item in blocks if item not in self.initial_blocks]
        new_scene = [item for item in scene_parts if item not in self.initial_env]
        self.tcp.append(tcp)
        self.grip.append(grip)
        self.new_block.append(bool(new_blocks))
        self.new_env.append(bool(new_scene))
        self.block_pos.append(_block_positions(env))
        self.distance.append(_nearest_block_distance(env, tcp))
        if new_blocks:
            self.block_streak += 1
        else:
            self.block_streak = 0
        if grip == -1 and new_blocks:
            self.saw_closed_block = True
        if len(self.grip) >= 2 and self.grip[-2] == -1 and grip == 1:
            self.opened_recently = 6
        elif self.opened_recently:
            self.opened_recently -= 1

    def _delta(self, count):
        if len(self.tcp) <= count:
            return None
        return self.tcp[-1] - self.tcp[-1 - count]

    def categories(self, model, taken):
        found = []
        sequence = getattr(model, "pred_action_seq", None)
        if "chunk_mid" not in taken and int(model.rollout_step_counter) == 5 and sequence is not None:
            found.append("chunk_mid")
        grip = self.grip[-1]
        delta = self._delta(5)
        free = not self.new_block[-1] and not self.new_env[-1]
        if free and grip == 1 and delta is not None:
            distance_drop = self.distance[-1 - 5] - self.distance[-1]
            horizontal = float(np.linalg.norm(delta[:2]))
            if "free_approach" not in taken and distance_drop > 0.01 and self.distance[-1] > 0.03:
                found.append("free_approach")
            elif "free_translate" not in taken and horizontal > 0.02 and abs(float(delta[2])) < 0.01:
                found.append("free_translate")
            if (
                "free_post_release" not in taken
                and self.opened_recently > 0
                and self.saw_closed_block
                and horizontal > 0.01
            ):
                found.append("free_post_release")
        if self.new_block[-1] and not self.seen_block and "contact_block" not in taken:
            found.append("contact_block")
        if self.new_env[-1] and not self.seen_env and "contact_env" not in taken:
            found.append("contact_env")
        if self.new_block[-1]:
            self.seen_block = True
        if self.new_env[-1]:
            self.seen_env = True
        if grip == -1 and self.block_streak >= 5 and delta is not None:
            speed = _block_speed(self.env)
            moved = float(np.linalg.norm(delta))
            if "grasp_stable" not in taken and speed < 0.02 and moved < 0.01:
                found.append("grasp_stable")
            if "grasp_carry" not in taken and self._carrying(delta):
                found.append("grasp_carry")
        return found

    def _carrying(self, delta):
        """Closed gripper, a real block contact, and that block moving with the hand."""
        if not _lift_block_task(self.task) or float(np.linalg.norm(delta)) <= 0.02:
            return False
        if len(self.block_pos) <= 5:
            return False
        blocks, _scene = contact_sets(self.env)
        current = self.block_pos[-1]
        past = self.block_pos[-6]
        for name, (uid, pos) in current.items():
            if uid not in blocks:
                continue
            disp = pos - past[name][1]
            if float(np.linalg.norm(disp)) > 0.01 and float(np.dot(disp, delta)) > 0.0:
                self.carry_evidence = {
                    "task": self.task,
                    "gripper": -1,
                    "block_name": name,
                    "block_contact": True,
                    "block_displacement_m": [float(value) for value in disp],
                    "tcp_displacement_m": [float(value) for value in delta],
                }
                return True
        return False


def _logic_view(env):
    buttons = {}
    for obj in env.scene.buttons:
        light = None if obj.light is None else int(obj.light.state.value)
        buttons[obj.name] = (int(obj.state.value), bool(obj.prev_is_pressed), light)
    switches = {}
    for obj in env.scene.switches:
        light = None if obj.light is None else int(obj.light.state.value)
        switches[obj.name] = (int(obj.state.value), light)
    return buttons, switches


def _trigger_changed(before, after):
    for name, left in before.items():
        right = after[name]
        if left[0] != right[0] or left[-1] != right[-1]:
            return True
    return False


def _chunks_spanned(counters):
    if not counters:
        return 0
    chunks = 0 if int(counters[0]) % 10 == 0 else 1
    for value in counters:
        if int(value) % 10 == 0:
            chunks += 1
    return chunks


def _failure_phase(fixed, closed):
    if fixed is None or not fixed.get("prefix_passed", False):
        return "物理不可复现"
    if not fixed["passed"]:
        return "fixed_action"
    if closed is None or not closed["passed"]:
        return "closed_loop"
    return None


def _clone_input(processed):
    return {
        "rgb_obs": {
            key: value.detach().float().cpu().numpy().copy()
            for key, value in processed["rgb_obs"].items()
        }
    }


def _forbidden_chain_ids():
    banned = set()
    for name in ("gate_dev.json", "locked_test.json"):
        payload = json.loads((MANIFESTS / name).read_text(encoding="utf-8"))
        for chain in payload.get("chains", []):
            banned.add(chain["chain_id"])
        for chain_id in payload.get("script2_reference_chain_ids", []):
            banned.add(chain_id)
    gate_hash = sha256_file(MANIFESTS / "gate_dev.json")
    if gate_hash != GATE_DEV_SHA:
        raise RuntimeError(f"gate_dev.json hash changed: {gate_hash}")
    return banned


def _train_chains(banned):
    payload = json.loads((MANIFESTS / "train.json").read_text(encoding="utf-8"))
    selected = []
    for chain in payload["chains"]:
        if chain.get("split") != "Train":
            raise RuntimeError(f"train.json contains split {chain.get('split')}")
        if chain["chain_id"] in banned:
            raise RuntimeError(f"train chain {chain['chain_id']} is also Gate-Dev or Locked-Test")
        selected.append(chain)
    return selected


def _earliest(*steps):
    values = [step for step in steps if step is not None]
    if not values:
        return None
    return min(values)


def _minimum_future(category):
    if category in ("button_post", "switch_post"):
        return MIN_PROBE
    return MIN_FUTURE


def _capture_boundary(env, model, chain, task, step_index, chain_actions, base_meta, start_info, tasks, contacts_before, contacts_after, motion, category, images):
    policy, rng = capture_controller(model, env)
    logic = measure_world(env, images=images, model=model, meta=base_meta)["logic"]
    return {
        "category": category,
        "chain_id": chain["chain_id"],
        "manifest_index": chain.get("manifest_index"),
        "task": task,
        "step": int(step_index),
        "prefix_len": len(chain_actions),
        "policy": policy,
        "rng": rng,
        "lang_text": base_meta["lang_text"],
        "start_info": start_info,
        "start_info_sha256": base_meta["start_info_sha256"],
        "rollout_step_counter": int(model.rollout_step_counter),
        "oracle_at_t0": oracle_success(tasks, start_info, env.get_info(), task),
        "contacts_before": contacts_before,
        "contacts_after": contacts_after,
        "carry": copy.deepcopy(motion.carry_evidence) if category == "grasp_carry" else None,
        "post_event_probe": category in ("button_post", "switch_post"),
        "logic": logic,
    }


def _accept_boundary(category, step_index, provisional, filled, used_keys, chunk_anchors, chain, task, **kwargs):
    if category in filled or category in provisional:
        return False
    key = (chain["chain_id"], task, int(step_index))
    if key in used_keys:
        return False
    if category == "free_translate" and (chain["chain_id"], task, int(step_index) // 10) in chunk_anchors:
        return False
    if category == "grasp_carry" and not _lift_block_task(task):
        return False
    provisional[category] = _capture_boundary(category=category, step_index=step_index, chain=chain, task=task, **kwargs)
    used_keys.add(key)
    if category == "chunk_mid":
        chunk_anchors.add((chain["chain_id"], task, int(step_index) // 10))
    print(f"snapshot_marked {category} task={task} step={step_index}", flush=True)
    return True


def _commit_prepared(category, step_index, prepared, provisional, filled, used_keys, chunk_anchors, chain, task):
    """Keep a boundary captured before env.step, without sampling the policy again."""
    if category in filled or category in provisional or prepared is None:
        return False
    key = (chain["chain_id"], task, int(step_index))
    if key in used_keys:
        return False
    provisional[category] = prepared
    used_keys.add(key)
    print(f"snapshot_marked {category} task={task} step={step_index}", flush=True)
    return True


def _materialize(item, chain_actions, chain_counters, robot_obs, scene_obs):
    prefix = list(chain_actions[: item["prefix_len"]])
    future = list(chain_actions[item["prefix_len"] :])
    counters = list(chain_counters[item["prefix_len"] :])
    if len(future) < _minimum_future(item["category"]):
        raise RuntimeError(f"{item['category']} future {len(future)} is shorter than required")
    bundle = {
        "category": item["category"],
        "chain_id": item["chain_id"],
        "manifest_index": item["manifest_index"],
        "task": item["task"],
        "step": item["step"],
        "robot_obs": [float(value) for value in np.asarray(robot_obs).reshape(-1)],
        "scene_obs": [float(value) for value in np.asarray(scene_obs).reshape(-1)],
        "prefix_actions": prefix,
        "future_actions": future,
        "future_counters": [int(value) for value in counters],
        "policy": item["policy"],
        "rng": item["rng"],
        "lang_text": item["lang_text"],
        "start_info": item["start_info"],
        "start_info_sha256": item["start_info_sha256"],
        "rollout_step_counter": item["rollout_step_counter"],
        "oracle_at_t0": item["oracle_at_t0"],
        "contacts_before": item["contacts_before"],
        "contacts_after": item["contacts_after"],
        "carry": item["carry"],
        "logic": item["logic"],
        "post_event_probe": item["post_event_probe"],
        "post_event_probe_steps": len(future) if item["post_event_probe"] else 0,
    }
    bundle["prefix_actions_hash"] = actions_hash(bundle["prefix_actions"])
    path = SNAP_DIR / f"{item['category']}.json"
    write_json(path, bundle)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if actions_hash(loaded["prefix_actions"]) != bundle["prefix_actions_hash"]:
        raise RuntimeError(f"{item['category']} prefix hash changed when read back from disk")
    if loaded["prefix_actions_hash"] != bundle["prefix_actions_hash"]:
        raise RuntimeError(f"{item['category']} stored prefix hash does not match")
    return loaded


def _phase_view(phase):
    if phase is None:
        return None
    return {
        "passed": phase["passed"],
        "prefix_passed": phase["prefix_passed"],
        "restore_1": phase["restore_1"],
        "restore_2": phase["restore_2"],
        "snapshot_state_hash": phase["snapshot_state_hash"],
        "motor_cmd_hash": phase["motor_cmd_hash"],
        "env_config_hash": phase["env_config_hash"],
        "cids": phase["cids"],
    }


def _max_phase(phase, key):
    if phase is None:
        return None
    return max(phase["restore_1"][key], phase["restore_2"][key])


def _make_record(loaded, fixed, closed):
    phase = _failure_phase(fixed, closed)
    return {
        "category": loaded["category"],
        "chain_id": loaded["chain_id"],
        "manifest_index": loaded.get("manifest_index"),
        "task": loaded["task"],
        "step": loaded["step"],
        "future_steps": len(loaded["future_actions"]),
        "chunks_spanned": _chunks_spanned(loaded["future_counters"]),
        "post_event_probe": bool(loaded["post_event_probe"]),
        "post_event_probe_steps": int(loaded["post_event_probe_steps"]),
        "grasp_carry": loaded.get("carry"),
        "logic": loaded.get("logic"),
        "contacts_before": loaded.get("contacts_before"),
        "contacts_after": loaded.get("contacts_after"),
        "prefix_actions_hash": loaded["prefix_actions_hash"],
        "snapshot_state_hash": None if fixed is None else fixed["snapshot_state_hash"],
        "motor_cmd_hash": None if fixed is None else fixed["motor_cmd_hash"],
        "env_config_hash": None if fixed is None else fixed["env_config_hash"],
        "fixed_action": _phase_view(fixed),
        "closed_loop": _phase_view(closed),
        "prefix_joint_pos": _max_phase(fixed, "t0_joint_pos"),
        "prefix_ee_pos": _max_phase(fixed, "t0_ee_pos"),
        "prefix_ee_orn": _max_phase(fixed, "t0_ee_orn"),
        "prefix_block_pos": _max_phase(fixed, "t0_block_pos"),
        "prefix_block_orn": _max_phase(fixed, "t0_block_orn"),
        "fixed_joint_pos": _max_phase(fixed, "joint_pos"),
        "fixed_ee_pos": _max_phase(fixed, "ee_pos"),
        "fixed_ee_orn": _max_phase(fixed, "ee_orn"),
        "fixed_block_pos": _max_phase(fixed, "block_pos"),
        "fixed_block_orn": _max_phase(fixed, "block_orn"),
        "closed_action_max_abs": _max_phase(closed, "action_max_abs"),
        "closed_action_mean_abs": _max_phase(closed, "action_mean_abs"),
        "rgb_mae": max(
            value
            for value in (
                _max_phase(fixed, "rgb_mae"),
                _max_phase(closed, "rgb_mae"),
            )
            if value is not None
        ) if fixed is not None else None,
        "rgb_p99": max(
            value
            for value in (
                _max_phase(fixed, "rgb_p99"),
                _max_phase(closed, "rgb_p99"),
            )
            if value is not None
        ) if fixed is not None else None,
        "rgb_frac_gt2": max(
            value
            for value in (
                _max_phase(fixed, "rgb_frac_gt2"),
                _max_phase(closed, "rgb_frac_gt2"),
            )
            if value is not None
        ) if fixed is not None else None,
        "gripper_equal": None if closed is None else bool(closed["restore_1"]["gripper_equal"] and closed["restore_2"]["gripper_equal"]),
        "oracle_equal": None if closed is None else bool(closed["restore_1"]["oracle_equal"] and closed["restore_2"]["oracle_equal"]),
        "first_divergence_step": _earliest(
            None if fixed is None else fixed["restore_1"]["first_divergence_step"],
            None if fixed is None else fixed["restore_2"]["first_divergence_step"],
            None if closed is None else closed["restore_1"]["first_divergence_step"],
            None if closed is None else closed["restore_2"]["first_divergence_step"],
        ),
        "failure_phase": phase,
        "physically_irreproducible": phase == "物理不可复现",
        "passed": phase is None,
    }


def _constraint_ok(record):
    if record.get("post_event_probe") and int(record.get("post_event_probe_steps") or 0) < MIN_PROBE:
        return False
    if record.get("category") == "grasp_carry":
        evidence = record.get("grasp_carry") or {}
        if not _lift_block_task(record.get("task", "")) or evidence.get("gripper") != -1 or not evidence.get("block_contact"):
            return False
    if record.get("category") in ("contact_block", "contact_env"):
        if not record.get("contacts_before") or not record.get("contacts_after"):
            return False
    if int(record.get("future_steps") or 0) < MIN_FUTURE:
        return False
    return True


def _summary(records, extra):
    by_slot = {}
    for record in records:
        by_slot[record["category"]] = record
    keys = [
        (record.get("chain_id"), record.get("task"), record.get("step"))
        for record in records
        if record.get("chain_id") is not None
    ]
    rows = []
    for slot in SLOTS:
        record = by_slot.get(slot)
        if record is None:
            rows.append({"category": slot, "passed": False, "missing": True})
            continue
        rows.append(
            {
                "category": slot,
                "chain_id": record.get("chain_id"),
                "task": record.get("task"),
                "step": record.get("step"),
                "chunks_spanned": record.get("chunks_spanned"),
                "future_steps": record.get("future_steps"),
                "post_event_probe_steps": record.get("post_event_probe_steps"),
                "grasp_carry": record.get("grasp_carry"),
                "logic": record.get("logic"),
                "contacts_before": record.get("contacts_before"),
                "contacts_after": record.get("contacts_after"),
                "prefix_joint_pos": record.get("prefix_joint_pos"),
                "prefix_ee_pos": record.get("prefix_ee_pos"),
                "prefix_ee_orn": record.get("prefix_ee_orn"),
                "prefix_block_pos": record.get("prefix_block_pos"),
                "prefix_block_orn": record.get("prefix_block_orn"),
                "fixed_joint_pos": record.get("fixed_joint_pos"),
                "fixed_ee_pos": record.get("fixed_ee_pos"),
                "fixed_ee_orn": record.get("fixed_ee_orn"),
                "fixed_block_pos": record.get("fixed_block_pos"),
                "fixed_block_orn": record.get("fixed_block_orn"),
                "closed_action_max_abs": record.get("closed_action_max_abs"),
                "closed_action_mean_abs": record.get("closed_action_mean_abs"),
                "rgb_mae": record.get("rgb_mae"),
                "rgb_p99": record.get("rgb_p99"),
                "rgb_frac_gt2": record.get("rgb_frac_gt2"),
                "gripper_equal": record.get("gripper_equal"),
                "oracle_equal": record.get("oracle_equal"),
                "prefix_actions_hash": record.get("prefix_actions_hash"),
                "snapshot_state_hash": record.get("snapshot_state_hash"),
                "motor_cmd_hash": record.get("motor_cmd_hash"),
                "env_config_hash": record.get("env_config_hash"),
                "first_divergence_step": record.get("first_divergence_step"),
                "failure_phase": record.get("failure_phase"),
                "physically_irreproducible": record.get("physically_irreproducible"),
                "passed": bool(record.get("passed")) and _constraint_ok(record),
            }
        )
    translate = by_slot.get("free_translate")
    chunk = by_slot.get("chunk_mid")
    same_chunk = False
    if translate and chunk and translate.get("chain_id") == chunk.get("chain_id") and translate.get("task") == chunk.get("task"):
        if int(translate.get("step", -1)) // 10 == int(chunk.get("step", -2)) // 10:
            same_chunk = True
    payload = {
        "passed": (
            len(by_slot) == len(SLOTS)
            and len(keys) == len(set(keys))
            and not same_chunk
            and all(row["passed"] for row in rows)
        ),
        "n_snapshots": len(records),
        "keys_unique": len(keys) == len(set(keys)),
        "free_translate_same_chunk_as_chunk_mid": same_chunk,
        "missing_slots": [slot for slot in SLOTS if slot not in by_slot],
        "rows": rows,
        "deterministic_warnings": list(DETERMINISTIC_WARNINGS),
        "protocol": "clean_client_prefix",
    }
    payload.update(extra)
    return payload


def _replay_loaded(loaded, model, preprocess, factory, scan_env):
    meta = {
        "lang_text": loaded["lang_text"],
        "rollout_step_counter": loaded["rollout_step_counter"],
        "start_info_sha256": loaded["start_info_sha256"],
    }
    saved_policy, saved_rng = capture_controller(model, scan_env)
    fixed = None
    closed = None
    try:
        fixed = run_fixed_trio(
            factory,
            loaded["robot_obs"],
            loaded["scene_obs"],
            loaded["prefix_actions"],
            loaded["future_actions"],
            meta,
            task_name=loaded["task"],
            start_info=loaded["start_info"],
        )
        _assert_disconnected(fixed["cids"])
        if not fixed["prefix_passed"]:
            print(f"snapshot_unreproducible {loaded['category']}", flush=True)
            return _make_record(loaded, fixed, None)
        closed = run_closed_trio(
            factory,
            loaded["robot_obs"],
            loaded["scene_obs"],
            loaded["prefix_actions"],
            loaded["future_actions"],
            meta,
            model,
            preprocess,
            loaded["policy"],
            loaded["rng"],
            loaded["task"],
            loaded["start_info"],
        )
        _assert_disconnected(closed["cids"])
        if loaded["post_event_probe"] and int(closed["steps"]) < MIN_PROBE:
            raise RuntimeError(f"{loaded['category']} closed loop ran {closed['steps']} steps")
        return _make_record(loaded, fixed, closed)
    finally:
        restore_controller(model, scan_env, saved_policy, saved_rng)

def _enable_deterministic():
    import warnings
    import torch

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.use_deterministic_algorithms(True, warn_only=True)
        for item in caught:
            DETERMINISTIC_WARNINGS.append(f"{item.category.__name__}: {item.message}")
    previous = warnings.showwarning

    def _show(message, category, filename, lineno, file=None, line=None):
        text = f"{category.__name__}: {message}"
        if "deterministic" in text.lower() and text not in DETERMINISTIC_WARNINGS:
            DETERMINISTIC_WARNINGS.append(text)
        return previous(message, category, filename, lineno, file, line)

    warnings.showwarning = _show


def _run_subtask(
    env,
    tasks,
    model,
    preprocess,
    chain,
    task,
    base_meta,
    filled,
    records,
    extra,
    robot_obs,
    scene_obs,
    chain_actions,
    chain_counters,
    used_keys,
    chunk_anchors,
    factory,
):
    import torch
    from smoke_flower_calvin import discretize_gripper

    model.reset()
    raw = env.get_obs()
    start_info = sanitize(copy.deepcopy(env.get_info()))
    base_meta = dict(base_meta)
    base_meta["lang_text"] = base_meta["annotations"][task][0]
    base_meta["start_info_sha256"] = canonical_hash(start_info)
    base_meta["chain_id"] = chain["chain_id"]
    motion = Motion(env, task)
    provisional = {}
    want_button = False
    want_switch = False
    oracle_hit = False
    step_index = 0
    contacts_prev = _named_contacts(env)
    capture_args = {
        "env": env,
        "model": model,
        "chain_actions": chain_actions,
        "base_meta": base_meta,
        "start_info": start_info,
        "tasks": tasks,
        "motion": motion,
    }
    while step_index < EP_LEN:
            contacts_now = _named_contacts(env)
            boundary_kwargs = {
                "provisional": provisional,
                "filled": filled,
                "used_keys": used_keys,
                "chunk_anchors": chunk_anchors,
                "chain": chain,
                "task": task,
                "contacts_before": contacts_prev,
                "contacts_after": contacts_now,
                "images": raw["rgb_obs"],
                **capture_args,
            }
            if want_button:
                _accept_boundary("button_post", step_index, **boundary_kwargs)
                want_button = False
            if want_switch:
                _accept_boundary("switch_post", step_index, **boundary_kwargs)
                want_switch = False
            for category in motion.categories(model, set(filled) | set(provisional)):
                _accept_boundary(category, step_index, **boundary_kwargs)
            rolling_button = None
            rolling_switch = None
            if "button_pre" not in filled and "button_pre" not in provisional and "led" in task and "lightbulb" not in task:
                rolling_button = _capture_boundary(
                    category="button_pre",
                    step_index=step_index,
                    chain=chain,
                    task=task,
                    contacts_before=contacts_prev,
                    contacts_after=contacts_now,
                    images=raw["rgb_obs"],
                    **capture_args,
                )
            if "switch_pre" not in filled and "switch_pre" not in provisional and "lightbulb" in task:
                rolling_switch = _capture_boundary(
                    category="switch_pre",
                    step_index=step_index,
                    chain=chain,
                    task=task,
                    contacts_before=contacts_prev,
                    contacts_after=contacts_now,
                    images=raw["rgb_obs"],
                    **capture_args,
                )
            pending = [
                item
                for item in provisional.values()
                if len(chain_actions) - item["prefix_len"] < _minimum_future(item["category"])
            ]
            if oracle_hit and not pending:
                break
            frames = {
                "rgb_static": raw["rgb_obs"]["rgb_static"],
                "rgb_gripper": raw["rgb_obs"]["rgb_gripper"],
            }
            obs = preprocess(frames)
            counter_before = int(model.rollout_step_counter)
            buttons_before, switches_before = _logic_view(env)
            with torch.inference_mode():
                action = model.step(obs, {"lang_text": base_meta["lang_text"]})
            values = action.detach().float().cpu().numpy().reshape(-1)
            command = discretize_gripper(values)
            raw, _reward, _done, info = env.step(command)
            chain_actions.append([float(value) for value in np.asarray(command).reshape(-1)])
            chain_counters.append(counter_before)
            if oracle_success(tasks, start_info, info, task):
                oracle_hit = True
            motion.update()
            buttons_after, switches_after = _logic_view(env)
            if rolling_button is not None and _trigger_changed(buttons_before, buttons_after):
                if _commit_prepared(
                    "button_pre", step_index, rolling_button, provisional, filled, used_keys, chunk_anchors, chain, task,
                ):
                    want_button = "button_post" not in filled and "button_post" not in provisional
            if rolling_switch is not None and _trigger_changed(switches_before, switches_after):
                if _commit_prepared(
                    "switch_pre", step_index, rolling_switch, provisional, filled, used_keys, chunk_anchors, chain, task,
                ):
                    want_switch = "switch_post" not in filled and "switch_post" not in provisional
            contacts_prev = contacts_now
            step_index += 1
    for category, item in list(provisional.items()):
        if category in filled:
            continue
        if len(chain_actions) - item["prefix_len"] < _minimum_future(category):
            print(
                f"snapshot_discarded {category} future={len(chain_actions) - item['prefix_len']}",
                flush=True,
            )
            continue
        try:
            loaded = _materialize(item, chain_actions, chain_counters, robot_obs, scene_obs)
            row = _replay_loaded(loaded, model, preprocess, factory, env)
        except Exception as exc:
            import traceback

            row = {
                "category": category,
                "chain_id": chain["chain_id"],
                "task": task,
                "step": item["step"],
                "passed": False,
                "failure_phase": "replay_exception",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        append_jsonl(JSONL_PATH, row)
        records.append(row)
        filled[category] = row
        write_json(SUMMARY_PATH, _summary(records, extra))
        print(
            f"snapshot_flushed {category} passed={row['passed']} "
            f"phase={row.get('failure_phase')} slots={len(filled)}/{len(SLOTS)}",
            flush=True,
        )
    return oracle_hit

def run_gpu():
    import torch
    from skill_handoff_3d.flower_loader import (
        _force_local_from_pretrained,
        build_cpu_flower,
        load_local_paths,
    )
    from skill_handoff_3d.initial_condition import OFFICIAL_KEY_ORDER, rebuild_initial_condition
    from smoke_flower_calvin import (
        build_env,
        load_annotations,
        nvml_snapshot,
        official_preprocess,
        val_transforms,
    )
    from transformers import AutoModelForCausalLM, AutoProcessor
    from flower.evaluation.utils import get_env_state_for_initial_condition

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("branch replay must see only physical GPU 2")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG is not :4096:8")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("cuda:0 is not the single visible device")
    _enable_deterministic()
    identity = nvml_snapshot()
    if identity["uuid"] != "GPU-3da2d8bd-25d0-349b-f88c-da4e93c7b230":
        raise RuntimeError(f"unexpected GPU uuid {identity['uuid']}")
    if identity["pci_bus_id"] != "00000000:38:00.0":
        raise RuntimeError(f"unexpected GPU pci {identity['pci_bus_id']}")
    install_motor_recorder()
    env, effective, tasks = build_env()
    if effective["render_backend"] != "pybullet_direct_cpu_software" or effective["use_egl"]:
        raise RuntimeError(f"render backend is not PyBullet DIRECT: {effective}")
    paths = load_local_paths()
    calls = []
    _force_local_from_pretrained(AutoProcessor, calls)
    _force_local_from_pretrained(AutoModelForCausalLM, calls)
    model, _captured = build_cpu_flower(paths, calls)
    torch.cuda.reset_peak_memory_stats()
    model = model.to("cuda:0")
    torch.cuda.synchronize()
    model.eval()
    official, _slim = val_transforms()

    def preprocess(frames):
        return official_preprocess(frames, official)

    annotations = load_annotations()
    revision, dirty = git_status()
    banned = _forbidden_chain_ids()
    chains = _train_chains(banned)
    config_parts = [
        sha256_file(MANIFESTS / "train.json"),
        sha256_file(MANIFESTS / "gate_dev.json"),
        sha256_file(MANIFESTS / "locked_test.json"),
        effective["merged_config_sha256"],
        sha256_file(Path(paths["pretrained_model_path"])),
        sha256_file(Path(paths["flower_config"])),
        sha256_file(Path(__file__).resolve()),
        sha256_file(ROOT / "src" / "skill_handoff_3d" / "snapshot_replay.py"),
        sha256_file(ROOT / "src" / "skill_handoff_3d" / "scene_objects.py"),
        f"pybullet={getattr(p, 'getAPIVersion', lambda: 'unknown')()}",
        f"torch={torch.__version__}",
        f"numpy={np.__version__}",
        revision,
    ]
    config_hash = hashlib.sha256("\n".join(config_parts).encode()).hexdigest()
    base_meta = {
        "annotations": annotations,
        "config_hash": config_hash,
        "git_revision": revision,
        "git_dirty": bool(dirty),
    }
    extra = {
        "git_revision": revision,
        "git_dirty": bool(dirty),
        "git_status": dirty[:20000],
        "config_hash": config_hash,
        "config_parts": config_parts,
        "render_backend": effective["render_backend"],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "physical_gpu_uuid": identity["uuid"],
        "physical_gpu_pci": identity["pci_bus_id"],
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
    }
    JSONL_PATH.write_text("", encoding="utf-8")
    records = []
    filled = {}
    used_keys = set()
    chunk_anchors = set()

    def factory():
        return build_env()

    started = time.perf_counter()
    scanned = 0
    peak_used = identity.get("memory_used_mib")
    try:
        for chain_index, chain in enumerate(chains):
            if len(filled) == len(SLOTS):
                break
            scanned = chain_index + 1
            condition = rebuild_initial_condition(chain["initial_condition"])
            if list(condition) != OFFICIAL_KEY_ORDER:
                raise RuntimeError(f"initial condition order {list(condition)}")
            robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
            robot_obs = np.array(robot_obs, dtype=np.float64, copy=True)
            scene_obs = np.array(scene_obs, dtype=np.float64, copy=True)
            env.reset(robot_obs=np.array(robot_obs, copy=True), scene_obs=np.array(scene_obs, copy=True))
            for button in env.scene.buttons:
                button.prev_is_pressed = bool(button._is_pressed)
            chain_actions = []
            chain_counters = []
            print(f"chain_start {chain_index} {chain['chain_id'][:12]} {chain['sequence']}", flush=True)
            for task in chain["sequence"]:
                if len(filled) == len(SLOTS):
                    break
                print(f"subtask_start {task} filled={sorted(filled)}", flush=True)
                success = _run_subtask(
                    env, tasks, model, preprocess, chain, task, base_meta, filled, records, extra,
                    robot_obs, scene_obs, chain_actions, chain_counters, used_keys, chunk_anchors, factory,
                )
                print(f"subtask_end {task} success={success}", flush=True)
                if not success:
                    break
            sample = nvml_snapshot()
            if sample.get("memory_used_mib") is not None:
                peak_used = max(peak_used or 0, sample["memory_used_mib"])
        torch.cuda.synchronize()
        extra["elapsed_seconds"] = time.perf_counter() - started
        extra["chains_scanned"] = scanned
        extra["peak_nvml_used_mib"] = peak_used
        extra["torch_max_memory_allocated_mib"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
        extra["torch_max_memory_reserved_mib"] = torch.cuda.max_memory_reserved() / (1024 ** 2)
        extra["nvml_end"] = nvml_snapshot()
        summary = _summary(records, extra)
        write_json(SUMMARY_PATH, summary)
    finally:
        close_client(env)
    print(json.dumps({"summary": str(SUMMARY_PATH), "passed": summary["passed"], "n": summary["n_snapshots"]}, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-precheck", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    flower = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
    sys.path.insert(0, str(flower))
    sys.path.insert(0, str(flower / "calvin_env"))
    if args.cpu_precheck:
        run_cpu_precheck()
        return
    run_gpu()


if __name__ == "__main__":
    main()
