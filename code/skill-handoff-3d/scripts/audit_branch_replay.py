#!/usr/bin/env python3
"""Three-way restore check for 12 Train snapshots.

Phase A replays the recorded actions. Phase B restores the policy cache and
RNG, then calls model.step again. Both restores run in the same PyBullet
client that recorded the original trajectory. CPU precheck does not take a GPU.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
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
    capture_world,
    closed_pair,
    fixed_pair,
    install_link_cache_refresh,
    install_motor_recorder,
    measure_world,
    oracle_success,
)

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
REPO = Path("/home/songhaoxuan/embodied-nav")
MANIFESTS = ROOT / "outputs" / "manifests"
AUDITS = ROOT / "outputs" / "audits"
JSONL_PATH = AUDITS / "branch_replay_12.jsonl"
SUMMARY_PATH = AUDITS / "branch_replay_summary.json"
CPU_PATH = AUDITS / "branch_replay_cpu_precheck.json"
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
        "lang_text": None,
        "rollout_step_counter": None,
        "start_info_sha256": "cpu-precheck",
        "category": category,
        "oracle_at_t0": False,
        "model_input": None,
    }


def make_step(env, command, raw, meta, continuous=None, oracle=False, counter_before=None):
    return {
        "command": np.array(command, dtype=np.float64, copy=True),
        "continuous": None if continuous is None else np.array(continuous, dtype=np.float64, copy=True),
        "oracle_success": bool(oracle),
        "counter_before": counter_before,
        "measurement": measure_world(env, images=raw["rgb_obs"], meta=meta),
    }


def _brief_replay(result):
    trajectory = result["trajectory"]
    return {
        "passed": result["passed"],
        "first_divergence_step": result["first_divergence_step"],
        "steps": result["steps"],
        "t0_joint_pos": result["t0_continuous"]["joint_pos"],
        "t0_joint_vel": result["t0_continuous"]["joint_vel"],
        "t0_ee_pos": result["t0_continuous"]["ee_pos"],
        "t0_ee_orn": result["t0_continuous"]["ee_orn"],
        "t0_block_pos": result["t0_continuous"]["block_pos"],
        "t0_block_orn": result["t0_continuous"]["block_orn"],
        "t0_block_lin": result["t0_continuous"]["block_lin"],
        "t0_block_ang": result["t0_continuous"]["block_ang"],
        "t0_reasons": result["t0_discrete"]["reasons"],
        "joint_pos": trajectory["joint_pos"],
        "ee_pos": trajectory["ee_pos"],
        "ee_orn": trajectory["ee_orn"],
        "block_pos": trajectory["block_pos"],
        "block_orn": trajectory["block_orn"],
        "rgb_mae": result["rgb"]["mae"],
        "rgb_p99": result["rgb"]["p99"],
        "rgb_frac_gt2": result["rgb"]["frac_gt2"],
        "rgb_equal": result["rgb"].get("equal"),
        "action_max_abs": result.get("action_max_abs"),
        "action_mean_abs": result.get("action_mean_abs"),
        "gripper_equal": result.get("gripper_equal"),
        "oracle_equal": result.get("oracle_equal"),
        "original_first_success_step": result.get("original_first_success_step"),
        "replay_first_success_step": result.get("replay_first_success_step"),
    }


def _brief_pair(pair):
    return {
        "passed": pair["passed"],
        "restore_1": _brief_replay(pair["restore_1"]),
        "restore_2": _brief_replay(pair["restore_2"]),
    }


def run_free_motion(env):
    meta = cpu_meta("free_translate")
    initial_blocks, initial_env = contact_sets(env)
    initial_blocks = set(initial_blocks)
    initial_env = set(initial_env)
    snapshot = capture_world(env, meta=meta, images=env.get_obs()["rgb_obs"])
    directions = (
        np.array([0.02, 0.0, 0.0]),
        np.array([-0.02, 0.0, 0.0]),
        np.array([0.0, 0.02, 0.0]),
        np.array([0.0, -0.02, 0.0]),
    )
    trace = []
    chosen = None
    try:
        for direction in directions:
            snapshot.restore(env)
            trace = []
            clean = True
            for _ in range(10):
                action, raw, _info = step_delta(env, direction, 1)
                blocks, scene_parts = contact_sets(env)
                new_blocks = [item for item in blocks if item not in initial_blocks]
                new_scene = [item for item in scene_parts if item not in initial_env]
                if new_blocks or new_scene:
                    clean = False
                    break
                trace.append(make_step(env, action, raw, meta))
            if clean and len(trace) == 10:
                chosen = direction.tolist()
                break
        if chosen is None:
            raise RuntimeError(
                f"no contact-free scripted direction from tcp={_tcp(env).tolist()} "
                f"initial_contacts blocks={len(initial_blocks)} env={len(initial_env)}"
            )
        pair = fixed_pair(env, snapshot, trace)
    finally:
        snapshot.release(env)
    if not pair["passed"]:
        raise RuntimeError(f"free-motion replay failed: {sanitize(_brief_pair(pair))}")
    return {"direction": chosen, "steps": len(trace), "replay": _brief_pair(pair), "passed": True}


def run_contact(env, robot_obs, scene_obs):
    reset_to(env, robot_obs, scene_obs)
    block = next(obj for obj in env.scene.movable_objects if obj.name == "block_red")
    position, _orn = p.getBasePositionAndOrientation(block.uid, physicsClientId=env.cid)
    position = np.array(position, dtype=np.float64)
    hover = position + np.array([0.0, 0.0, 0.08])
    # The sampled block can sit on the far slider, where this arm pose cannot
    # lower the hand. Put the red block on the near table, then move onto it.
    place = np.array([0.12, -0.10, 0.48])
    orientation = p.getBasePositionAndOrientation(block.uid, physicsClientId=env.cid)[1]
    p.resetBasePositionAndOrientation(block.uid, place, orientation, physicsClientId=env.cid)
    p.resetBaseVelocity(block.uid, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=env.cid)
    position = place
    print(f"contact_target block_red={position.tolist()} tcp={_tcp(env).tolist()}", flush=True)
    above = np.array([position[0], position[1], 0.58])
    seek(env, above, gripper=1, max_steps=80, tolerance=0.025)
    touched = False
    scene_hit = []
    for lower in range(16):
        goal = np.array([position[0], position[1], float(above[2]) - 0.01 * (lower + 1)])
        for _ in range(10):
            blocks, scene_hit = contact_sets(env)
            if any(item == int(block.uid) for item in blocks):
                touched = True
                break
            step_delta(env, goal - np.asarray(env.robot.target_pos, dtype=np.float64), 1)
            if float(np.linalg.norm(_tcp(env) - goal)) < 0.02:
                break
        if touched:
            break
    if not touched:
        raise RuntimeError(
            f"scripted motion never touched block_red at {position.tolist()}; "
            f"tcp={_tcp(env).tolist()} target={np.asarray(env.robot.target_pos).tolist()} "
            f"other_contacts={scene_hit}"
        )
    meta = cpu_meta("contact_block")
    snapshot = capture_world(env, meta=meta, images=env.get_obs()["rgb_obs"])
    trace = []
    try:
        for _ in range(8):
            action, raw, _info = step_delta(env, np.array([0.01, 0.0, 0.0]), 1)
            trace.append(make_step(env, action, raw, meta))
        pair = fixed_pair(env, snapshot, trace)
    finally:
        snapshot.release(env)
    if not pair["passed"]:
        raise RuntimeError(f"contact replay failed: {sanitize(_brief_pair(pair))}")
    return {"steps": len(trace), "replay": _brief_pair(pair), "passed": True}


def _link_position(env, obj):
    state = p.getLinkState(obj.uid, obj.joint_index, physicsClientId=env.cid)
    return np.array(state[0], dtype=np.float64)


def _axis_world(env, obj):
    info = p.getJointInfo(obj.uid, obj.joint_index, physicsClientId=env.cid)
    axis = np.array(info[13], dtype=np.float64)
    parent = int(info[16])
    if parent < 0:
        orientation = p.getBasePositionAndOrientation(obj.uid, physicsClientId=env.cid)[1]
    else:
        orientation = p.getLinkState(obj.uid, parent, physicsClientId=env.cid)[1]
    world = _rotate(orientation, axis)
    norm = float(np.linalg.norm(world))
    if norm < 1e-8:
        return np.array([0.0, 0.0, -1.0])
    return world / norm


def _press_score(obj, before, after):
    delta = float(after - before)
    if obj.initial_state > obj.trigger_threshold:
        return -delta
    return delta


def choose_press_direction(env, obj, robot_obs, scene_obs):
    """Approach from the offset that reaches the part without hitting the table."""
    del robot_obs, scene_obs
    position = _link_position(env, obj)
    if obj.name == "base__button":
        offset = np.array([0.0, 0.06, 0.06])
    elif obj.name == "base__switch":
        offset = np.array([0.0, -0.06, 0.06])
    else:
        raise RuntimeError(f"no scripted approach for {obj.name}")
    start = position + offset
    start[2] = max(float(start[2]), float(position[2]) + 0.04)
    print(f"press_setup {obj.name} link={position.tolist()} start={start.tolist()}", flush=True)
    if not seek(env, start, gripper=-1, max_steps=50, tolerance=0.03):
        raise RuntimeError(f"could not approach {obj.name}; tcp={_tcp(env).tolist()} start={start.tolist()}")
    direction = position - start
    direction = direction / max(float(np.linalg.norm(direction)), 1e-8)
    return direction, -1, position, [{"offset": offset.tolist(), "start": start.tolist()}]


def run_flip(env, robot_obs, scene_obs, kind):
    reset_to(env, robot_obs, scene_obs)
    if kind == "button":
        obj = next(item for item in env.scene.buttons if item.name == "base__button")
        pre_name, post_name = "button_pre", "button_post"
    else:
        obj = next(item for item in env.scene.switches if item.name == "base__switch")
        pre_name, post_name = "switch_pre", "switch_post"
    light = obj.light
    direction, gripper, position, probes = choose_press_direction(env, obj, robot_obs, scene_obs)
    pre = None
    post = None
    pre_trace = []
    post_trace = []
    rolling = None
    try:
        for _ in range(60):
            if rolling is not None:
                rolling.release(env)
            rolling = capture_world(
                env,
                meta=cpu_meta(pre_name),
                images=env.get_obs()["rgb_obs"],
            )
            before_logical = int(obj.state.value)
            before_light = int(light.state.value)
            action, raw, _info = step_delta(
                env, _link_position(env, obj) - np.asarray(env.robot.target_pos, dtype=np.float64), gripper
            )
            flipped = int(obj.state.value) != before_logical or int(light.state.value) != before_light
            record = make_step(env, action, raw, cpu_meta(pre_name))
            if not flipped:
                continue
            pre = rolling
            rolling = None
            pre_trace.append(record)
            post = capture_world(env, meta=cpu_meta(post_name), images=raw["rgb_obs"])
            for _extra in range(8):
                action, raw, _info = step_delta(
                    env, _link_position(env, obj) - np.asarray(env.robot.target_pos, dtype=np.float64), gripper
                )
                record = make_step(env, action, raw, cpu_meta(pre_name))
                pre_trace.append(record)
                post_trace.append(make_step(env, action, raw, cpu_meta(post_name)))
            break
        else:
            raise RuntimeError(
                f"{obj.name} did not flip; joint={obj.get_state()} logical={obj.state} "
                f"light={light.state} tcp={_tcp(env).tolist()}"
            )
        if kind == "button":
            pre_prev = pre.measurement["logic"]["buttons"][obj.name]["prev_is_pressed"]
            post_prev = post.measurement["logic"]["buttons"][obj.name]["prev_is_pressed"]
            if pre_prev == post_prev:
                raise RuntimeError(f"prev_is_pressed stayed {pre_prev} across the button trigger")
        pre_rgba = pre.measurement["logic"]["lights"][light.name]["rgba"]
        post_rgba = post.measurement["logic"]["lights"][light.name]["rgba"]
        if pre_rgba == post_rgba:
            raise RuntimeError(f"{light.name} visual color did not change")
        expected = list(light.color_on if post.measurement["logic"]["lights"][light.name]["logical"] == 1 else light.color_off)
        if max(abs(float(a) - float(b)) for a, b in zip(post_rgba, expected)) > 1e-5:
            raise RuntimeError(f"{light.name} rgba {post_rgba} != logical color {expected}")
        pre_pair = fixed_pair(env, pre, pre_trace)
        post_pair = fixed_pair(env, post, post_trace)
    finally:
        if rolling is not None:
            rolling.release(env)
        if pre is not None:
            pre.release(env)
        if post is not None:
            post.release(env)
    if not pre_pair["passed"] or not post_pair["passed"]:
        raise RuntimeError(
            f"{kind} replay failed pre={sanitize(_brief_pair(pre_pair))} post={sanitize(_brief_pair(post_pair))}"
        )
    return {
        "passed": True,
        "gripper": gripper,
        "probes": probes,
        "pre_steps": len(pre_trace),
        "post_steps": len(post_trace),
        "pre_logical": pre_pair["restore_1"]["t0_discrete"]["equal"],
        "pre": _brief_pair(pre_pair),
        "post": _brief_pair(post_pair),
    }


def run_cpu_precheck():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    started = time.perf_counter()
    report = {"names": self_test_names(), "cuda_import": cuda_import_unchanged()}
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU precheck changed CUDA_VISIBLE_DEVICES")
    install_motor_recorder()
    from smoke_flower_calvin import build_env

    env, effective, _tasks = build_env()
    install_link_cache_refresh(env)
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
        report["free_motion"] = run_free_motion(env)
        print("cpu_precheck free_motion passed", flush=True)
        report["contact"] = run_contact(env, robot_obs, scene_obs)
        print("cpu_precheck contact passed", flush=True)
        report["button"] = run_flip(env, robot_obs, scene_obs, "button")
        print("cpu_precheck button passed", flush=True)
        report["switch"] = run_flip(env, robot_obs, scene_obs, "switch")
        print("cpu_precheck switch passed", flush=True)
        report["render_backend"] = effective["render_backend"]
        report["passed"] = True
    finally:
        env.close()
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


class Motion:
    def __init__(self, env):
        self.env = env
        self.tcp = []
        self.grip = []
        self.distance = []
        self.new_block = []
        self.new_env = []
        self.seen_block = False
        self.seen_env = False
        self.block_streak = 0
        self.saw_closed_block = False
        self.opened_recently = 0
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
            if "grasp_carry" not in taken and moved > 0.02:
                found.append("grasp_carry")
        return found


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


def _chunks_spanned(trace):
    if not trace:
        return 0
    chunks = 0 if trace[0]["counter_before"] % 10 == 0 else 1
    for step in trace:
        if step["counter_before"] % 10 == 0:
            chunks += 1
    return chunks


def _failure_phase(fixed, closed):
    if not fixed["passed"]:
        return "fixed_action"
    if not closed["passed"]:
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


def _event_view(snapshot):
    logic = snapshot.measurement["logic"]
    return {
        "buttons": logic["buttons"],
        "switches": logic["switches"],
        "lights": logic["lights"],
        "gripper": logic["gripper"],
        "counter": snapshot.measurement.get("counter"),
        "lang_text": snapshot.measurement.get("lang_text"),
    }


def _take(env, model, raw, base_meta, preprocess, tasks, start_info, task, category, step_index, history):
    frames = {
        "rgb_static": raw["rgb_obs"]["rgb_static"],
        "rgb_gripper": raw["rgb_obs"]["rgb_gripper"],
    }
    meta = {key: value for key, value in base_meta.items() if key != "annotations"}
    meta.update(
        {
            "category": category,
            "rollout_step_counter": int(model.rollout_step_counter),
            "oracle_at_t0": oracle_success(tasks, start_info, env.get_info(), task),
            "model_input": _clone_input(preprocess(frames)),
            "history_actions": [list(map(float, item)) for item in history],
            "remaining_steps": EP_LEN - step_index,
            "task": task,
            "step": step_index,
        }
    )
    return capture_world(env, model=model, meta=meta, images=raw["rgb_obs"])


def _replay_record(category, chain, task, step_index, snapshot, trace, fixed, closed):
    return {
        "category": category,
        "chain_id": chain["chain_id"],
        "manifest_index": chain.get("manifest_index"),
        "task": task,
        "step": step_index,
        "future_steps": len(trace),
        "chunks_spanned": _chunks_spanned(trace),
        "config_hash": snapshot.meta.get("config_hash"),
        "event": _event_view(snapshot),
        "fixed_action": _brief_pair(fixed),
        "closed_loop": _brief_pair(closed),
        "rgb_mae": max(fixed["restore_1"]["rgb"]["mae"], fixed["restore_2"]["rgb"]["mae"], closed["restore_1"]["rgb"]["mae"], closed["restore_2"]["rgb"]["mae"]),
        "rgb_p99": max(fixed["restore_1"]["rgb"]["p99"], fixed["restore_2"]["rgb"]["p99"], closed["restore_1"]["rgb"]["p99"], closed["restore_2"]["rgb"]["p99"]),
        "rgb_frac_gt2": max(
            fixed["restore_1"]["rgb"]["frac_gt2"],
            fixed["restore_2"]["rgb"]["frac_gt2"],
            closed["restore_1"]["rgb"]["frac_gt2"],
            closed["restore_2"]["rgb"]["frac_gt2"],
        ),
        "first_divergence_step": _earliest(
            fixed["restore_1"]["first_divergence_step"],
            fixed["restore_2"]["first_divergence_step"],
            closed["restore_1"]["first_divergence_step"],
            closed["restore_2"]["first_divergence_step"],
        ),
        "failure_phase": _failure_phase(fixed, closed),
        "passed": bool(fixed["passed"] and closed["passed"]),
    }


def _earliest(*steps):
    values = [step for step in steps if step is not None]
    if not values:
        return None
    return min(values)


def _summary(records, extra):
    by_slot = {record["category"]: record for record in records}
    rows = []
    for slot in SLOTS:
        record = by_slot.get(slot)
        if record is None:
            rows.append({"category": slot, "passed": False, "missing": True})
            continue
        if "fixed_action" not in record:
            rows.append(
                {
                    "category": slot,
                    "chain_id": record.get("chain_id"),
                    "task": record.get("task"),
                    "step": record.get("step"),
                    "passed": False,
                    "failure_phase": record.get("failure_phase"),
                    "error": record.get("error"),
                }
            )
            continue
        rows.append(
            {
                "category": slot,
                "chain_id": record["chain_id"],
                "task": record["task"],
                "step": record["step"],
                "chunks_spanned": record["chunks_spanned"],
                "future_steps": record["future_steps"],
                "fixed_joint_pos": max(
                    record["fixed_action"]["restore_1"]["joint_pos"],
                    record["fixed_action"]["restore_2"]["joint_pos"],
                ),
                "fixed_ee_pos": max(
                    record["fixed_action"]["restore_1"]["ee_pos"],
                    record["fixed_action"]["restore_2"]["ee_pos"],
                ),
                "fixed_block_pos": max(
                    record["fixed_action"]["restore_1"]["block_pos"],
                    record["fixed_action"]["restore_2"]["block_pos"],
                ),
                "closed_action_max_abs": max(
                    record["closed_loop"]["restore_1"]["action_max_abs"],
                    record["closed_loop"]["restore_2"]["action_max_abs"],
                ),
                "closed_action_mean_abs": max(
                    record["closed_loop"]["restore_1"]["action_mean_abs"],
                    record["closed_loop"]["restore_2"]["action_mean_abs"],
                ),
                "rgb_mae": record["rgb_mae"],
                "rgb_p99": record["rgb_p99"],
                "rgb_frac_gt2": record["rgb_frac_gt2"],
                "first_divergence_step": record["first_divergence_step"],
                "failure_phase": record["failure_phase"],
                "passed": record["passed"],
            }
        )
    payload = {
        "passed": len(records) == len(SLOTS) and all(record["passed"] for record in records),
        "n_snapshots": len(records),
        "missing_slots": [slot for slot in SLOTS if slot not in by_slot],
        "rows": rows,
        "deterministic_warnings": list(DETERMINISTIC_WARNINGS),
    }
    payload.update(extra)
    return payload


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


def _run_subtask(env, tasks, model, preprocess, chain, task, base_meta, filled, records, extra):
    import torch
    from smoke_flower_calvin import discretize_gripper

    model.reset()
    raw = env.get_obs()
    start_info = copy.deepcopy(env.get_info())
    base_meta = dict(base_meta)
    base_meta["lang_text"] = base_meta["annotations"][task][0]
    base_meta["start_info_sha256"] = canonical_hash(start_info)
    base_meta["chain_id"] = chain["chain_id"]
    motion = Motion(env)
    done = set(filled)
    committed = []
    steps = []
    history = []
    pending = []
    want_button = False
    want_switch = False
    success = False
    try:
        for step_index in range(EP_LEN):
            if want_button and "button_post" not in done:
                snap = _take(
                    env, model, raw, base_meta, preprocess, tasks, start_info, task,
                    "button_post", step_index, history,
                )
                committed.append(("button_post", snap, len(steps), step_index))
                done.add("button_post")
                want_button = False
            if want_switch and "switch_post" not in done:
                snap = _take(
                    env, model, raw, base_meta, preprocess, tasks, start_info, task,
                    "switch_post", step_index, history,
                )
                committed.append(("switch_post", snap, len(steps), step_index))
                done.add("switch_post")
                want_switch = False
            for category in motion.categories(model, done):
                snap = _take(
                    env, model, raw, base_meta, preprocess, tasks, start_info, task,
                    category, step_index, history,
                )
                committed.append((category, snap, len(steps), step_index))
                done.add(category)
                print(f"snapshot_marked {category} task={task} step={step_index}", flush=True)
            rolling_button = None
            rolling_switch = None
            if "button_pre" not in done and "led" in task and "lightbulb" not in task:
                rolling_button = _take(
                    env, model, raw, base_meta, preprocess, tasks, start_info, task,
                    "button_pre", step_index, history,
                )
            if "switch_pre" not in done and "lightbulb" in task:
                rolling_switch = _take(
                    env, model, raw, base_meta, preprocess, tasks, start_info, task,
                    "switch_pre", step_index, history,
                )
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
            oracle = oracle_success(tasks, start_info, info, task)
            record = make_step(
                env, command, raw, base_meta, continuous=values, oracle=oracle, counter_before=counter_before,
            )
            steps.append(record)
            history.append(np.array(command, dtype=np.float64, copy=True))
            motion.update()
            buttons_after, switches_after = _logic_view(env)
            if rolling_button is not None:
                if _trigger_changed(buttons_before, buttons_after) and "button_pre" not in done:
                    committed.append(("button_pre", rolling_button, len(steps) - 1, step_index))
                    done.add("button_pre")
                    want_button = "button_post" not in done
                    print(f"snapshot_marked button_pre task={task} step={step_index}", flush=True)
                else:
                    rolling_button.release(env)
            if rolling_switch is not None:
                if _trigger_changed(switches_before, switches_after) and "switch_pre" not in done:
                    committed.append(("switch_pre", rolling_switch, len(steps) - 1, step_index))
                    done.add("switch_pre")
                    want_switch = "switch_post" not in done
                    print(f"snapshot_marked switch_pre task={task} step={step_index}", flush=True)
                else:
                    rolling_switch.release(env)
            if step_index % 30 == 29:
                print(f"subtask_progress {task} steps={step_index + 1} slots={sorted(done)}", flush=True)
            if oracle:
                success = True
                if want_button and "button_post" not in done:
                    snap = _take(
                        env, model, raw, base_meta, preprocess, tasks, start_info, task,
                        "button_post", step_index + 1, history,
                    )
                    committed.append(("button_post", snap, len(steps), step_index + 1))
                    done.add("button_post")
                if want_switch and "switch_post" not in done:
                    snap = _take(
                        env, model, raw, base_meta, preprocess, tasks, start_info, task,
                        "switch_post", step_index + 1, history,
                    )
                    committed.append(("switch_post", snap, len(steps), step_index + 1))
                    done.add("switch_post")
                break
        for category, snap, start, step_index in committed:
            trace = steps[start:]
            try:
                fixed = fixed_pair(env, snap, trace, model=model)
                closed = closed_pair(
                    env, snap, trace, model, preprocess, tasks, start_info, task,
                )
                row = _replay_record(category, chain, task, step_index, snap, trace, fixed, closed)
            except Exception as exc:
                import traceback

                row = {
                    "category": category,
                    "chain_id": chain["chain_id"],
                    "task": task,
                    "step": step_index,
                    "passed": False,
                    "failure_phase": "replay_exception",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            append_jsonl(JSONL_PATH, row)
            records.append(row)
            filled[category] = row
            write_json(SUMMARY_PATH, _summary(records, extra))
            snap.release(env)
            pending.append(snap)
            print(
                f"snapshot_flushed {category} passed={row['passed']} "
                f"phase={row.get('failure_phase')} slots={len(filled)}/{len(SLOTS)}",
                flush=True,
            )
    finally:
        for category, snap, _start, _step in committed:
            if not snap.released:
                snap.release(env)
    return success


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
    install_link_cache_refresh(env)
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
            env.reset(robot_obs=np.array(robot_obs), scene_obs=np.array(scene_obs))
            for button in env.scene.buttons:
                button.prev_is_pressed = bool(button._is_pressed)
            print(f"chain_start {chain_index} {chain['chain_id'][:12]} {chain['sequence']}", flush=True)
            for task in chain["sequence"]:
                if len(filled) == len(SLOTS):
                    break
                print(f"subtask_start {task} filled={sorted(filled)}", flush=True)
                success = _run_subtask(
                    env, tasks, model, preprocess, chain, task, base_meta, filled, records, extra,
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
        env.close()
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
