"""Clean-client prefix replay.

Each compared rollout is a new PyBullet client. It is reset from the chain's
initial robot and scene observations, then advanced with the recorded action
prefix. ``saveState`` is not used to score contact or grasp branches: it does
not restore the solver warm-start. ``reset_from_storage`` is not used either.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pybullet as p

from skill_handoff_3d.scene_objects import SCENE_BLOCKS, require_movable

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


def refresh_robot_link_cache(env):
    """Write the forward-kinematics link cache that ``saveState`` actually keeps.

    After ``stepSimulation``, ``getLinkState(..., computeForwardKinematics=0)``
    can disagree with the pose Bullet restores. The gripper camera reads that
    cache, so a snapshot image only round-trips if the cache is refreshed
    before the render and again before ``saveState``.
    """
    uid = int(env.robot.robot_uid)
    cid = int(env.cid)
    for link in range(int(p.getNumJoints(uid, physicsClientId=cid))):
        p.getLinkState(uid, link, computeForwardKinematics=1, physicsClientId=cid)


def install_link_cache_refresh(env):
    """Make every gripper-camera render refresh the link cache first."""
    if getattr(env, "_skill3d_link_cache_refresh", False):
        return
    for cam in env.cameras:
        if not hasattr(cam, "gripper_cam_link"):
            continue
        original = cam.render

        def render(original=original, env=env):
            refresh_robot_link_cache(env)
            return original()

        cam.render = render
    env._skill3d_link_cache_refresh = True


def _py(env, method, *args, **kwargs):
    """Call pybullet on this client's id. env.p may be a BulletClient."""
    return getattr(p, method)(*args, physicsClientId=env.cid, **kwargs)


def install_motor_recorder():
    """Record every motor command issued through pybullet.

    Joint motor targets cannot be read back. The recorder keeps the last
    command per joint so a restore can send those commands again.
    """
    current = p.setJointMotorControl2
    if getattr(current, "_skill3d", False):
        return p._skill3d_motor_commands
    original = current
    commands = {}

    def wrapped(*args, **kwargs):
        body = kwargs.get("bodyUniqueId", kwargs.get("bodyIndex"))
        joint = kwargs.get("jointIndex")
        if len(args) > 0:
            body = args[0]
        if len(args) > 1:
            joint = args[1]
        cid = kwargs.get("physicsClientId")
        key = (None if cid is None else int(cid), int(body), int(joint))
        commands[key] = {
            "args": _freeze(args),
            "kwargs": _freeze(kwargs),
        }
        return original(*args, **kwargs)

    wrapped._skill3d = True
    wrapped._skill3d_original = original
    p.setJointMotorControl2 = wrapped
    p._skill3d_motor_commands = commands
    return commands


def _freeze(value):
    if isinstance(value, dict):
        return {str(key): _freeze(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_freeze(item) for item in value]
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _clone_np_state(state):
    if state is None:
        return None
    if isinstance(state, dict):
        return copy.deepcopy(state)
    kind, keys, pos, has_gauss, cached = state
    return (kind, np.array(keys, copy=True), int(pos), int(has_gauss), float(cached))


def _is_bit_generator(obj) -> bool:
    bit = getattr(obj, "bit_generator", None)
    return bit is not None and hasattr(bit, "state") and not isinstance(bit, type(np.random))


def _set_np_state(obj, state):
    if obj is None or state is None:
        return
    kind, payload = state
    if kind == "generator":
        obj.bit_generator.state = copy.deepcopy(payload)
        return
    obj.set_state(_clone_np_state(payload))


def _read_np_state(obj):
    if obj is None:
        return None
    if _is_bit_generator(obj):
        return ("generator", copy.deepcopy(obj.bit_generator.state))
    return ("legacy", _clone_np_state(obj.get_state()))


def _quat_angle(left, right) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("inf")
    dot = float(np.clip(abs(np.dot(a / na, b / nb)), 0.0, 1.0))
    return float(2.0 * np.arccos(dot))


def _max_abs(left, right) -> float:
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    if delta.size == 0:
        return 0.0
    return float(np.max(np.abs(delta)))


def rgb_metrics(left, right) -> Dict[str, Any]:
    a = np.asarray(left)
    b = np.asarray(right)
    if a.shape != b.shape or a.dtype != b.dtype or a.ndim != 3 or a.shape[-1] != 3:
        return {
            "passed": False,
            "reason": "shape_dtype_or_channels",
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "other_shape": list(b.shape),
            "other_dtype": str(b.dtype),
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
        "dtype": str(a.dtype),
        "channels": "RGB",
    }


def _engine_parameters(env):
    params = _py(env, "getPhysicsEngineParameters")
    return _freeze(params)


def _body_ids(env):
    count = int(_py(env, "getNumBodies"))
    return [int(_py(env, "getBodyUniqueId", index)) for index in range(count)]


def _visual_rgba(env, uid, link_id):
    data = _py(env, "getVisualShapeData", int(uid))
    for item in data:
        if int(item[1]) == int(link_id):
            return [float(channel) for channel in item[7]]
    return None


def _logic_snapshot(env):
    buttons = {}
    for button in env.scene.buttons:
        buttons[button.name] = {
            "logical": int(button.state.value),
            "prev_is_pressed": bool(button.prev_is_pressed),
            "joint": float(button.get_state()),
            "pressed": bool(button._is_pressed),
        }
    switches = {}
    for switch in env.scene.switches:
        switches[switch.name] = {
            "logical": int(switch.state.value),
            "joint": float(switch.get_state()),
            "pressed": bool(switch.is_pressed),
        }
    lights = {}
    for light in env.scene.lights:
        lights[light.name] = {
            "logical": int(light.state.value),
            "rgba": _visual_rgba(env, light.uid, light.link_id),
        }
    gripper = env.robot.gripper_action
    gripper_value = int(gripper) if not isinstance(gripper, (list, tuple, np.ndarray)) else int(np.asarray(gripper).reshape(-1)[0])
    return {"buttons": buttons, "switches": switches, "lights": lights, "gripper": gripper_value}


def measure_world(env, images=None, model=None, meta=None) -> Dict[str, Any]:
    """Read poses, velocities, joints, lights, and cameras without stepping.

    The read does not refresh forward kinematics. A refresh rewrites the link
    cache the next physics step would see, so the three clean clients would no
    longer be executing the same world they just replayed.
    """
    if images is None:
        images, _depth = env.get_camera_obs()
    rgb = {
        key: np.array(images[key], dtype=np.uint8, copy=True)
        for key in ("rgb_static", "rgb_gripper")
    }
    cid = env.cid
    bodies = []
    joint_pos = []
    joint_vel = []
    for uid in sorted(_body_ids(env)):
        pos, orn = p.getBasePositionAndOrientation(uid, physicsClientId=cid)
        lin, ang = p.getBaseVelocity(uid, physicsClientId=cid)
        bodies.append(
            {
                "uid": int(uid),
                "pos": [float(value) for value in pos],
                "orn": [float(value) for value in orn],
                "lin": [float(value) for value in lin],
                "ang": [float(value) for value in ang],
            }
        )
        for joint in range(int(p.getNumJoints(uid, physicsClientId=cid))):
            state = p.getJointState(uid, joint, physicsClientId=cid)
            joint_pos.append(float(state[0]))
            joint_vel.append(float(state[1]))
    robot = env.robot
    link = p.getLinkState(
        robot.robot_uid,
        robot.tcp_link_id,
        computeForwardKinematics=0,
        physicsClientId=cid,
    )
    info = env.get_info()
    blocks = {}
    for name in SCENE_BLOCKS:
        obj = require_movable(info, name)
        blocks[name] = {
            "pos": [float(value) for value in obj["current_pos"]],
            "orn": [float(value) for value in obj["current_orn"]],
            "lin": [float(value) for value in obj["current_lin_vel"]],
            "ang": [float(value) for value in obj["current_ang_vel"]],
        }
    measured = {
        "bodies": bodies,
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "ee_pos": [float(value) for value in link[0]],
        "ee_orn": [float(value) for value in link[1]],
        "blocks": blocks,
        "logic": _logic_snapshot(env),
        "engine": _engine_parameters(env),
        "rgb": rgb,
    }
    if model is not None:
        measured["counter"] = int(model.rollout_step_counter)
    else:
        measured["counter"] = None if meta is None else meta.get("rollout_step_counter")
    if meta is not None:
        measured["lang_text"] = meta.get("lang_text")
        measured["start_info_sha256"] = meta.get("start_info_sha256")
    return measured


def _motor_commands_for(env):
    if not hasattr(p, "_skill3d_motor_commands"):
        raise RuntimeError("motor recorder is not installed")
    cid = int(env.cid)
    saved = {}
    for key, payload in p._skill3d_motor_commands.items():
        if key[0] == cid:
            saved[key] = copy.deepcopy(payload)
    return saved


def _capture_policy(model):
    if model is None:
        return None
    import torch

    seq = model.pred_action_seq
    generators = []
    seen = set()
    for module in model.modules():
        for key, value in vars(module).items():
            if isinstance(value, torch.Generator) and id(value) not in seen:
                seen.add(id(value))
                generators.append((module, key, value.get_state().detach().cpu().numpy().copy()))
    sequence = None
    if seq is not None:
        sequence = seq.detach().float().cpu().numpy().copy()
    return {
        "pred_action_seq": sequence,
        "rollout_step_counter": int(model.rollout_step_counter),
        "generators": generators,
    }


def _capture_rng():
    import torch

    bundle = {
        "python": copy.deepcopy(random.getstate()),
        "numpy": _read_np_state(np.random),
        "torch": torch.get_rng_state().detach().clone(),
        "cuda": None,
        "cuda_devices": 0,
    }
    if torch.cuda.is_available():
        bundle["cuda"] = [state.detach().clone() for state in torch.cuda.get_rng_state_all()]
        bundle["cuda_devices"] = len(bundle["cuda"])
    return bundle


def _restore_rng(bundle, env):
    import torch

    random.setstate(copy.deepcopy(bundle["python"]))
    _set_np_state(np.random, bundle["numpy"])
    _set_np_state(env.np_random, bundle["env"])
    if env.scene.np_random is not env.np_random:
        _set_np_state(env.scene.np_random, bundle["scene"])
    torch.set_rng_state(bundle["torch"].detach().clone())
    if bundle["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.detach().clone() for state in bundle["cuda"]])


def _restore_motors(saved):
    original = p.setJointMotorControl2._skill3d_original
    live = p._skill3d_motor_commands
    cids = {key[0] for key in saved}
    for key in list(live):
        if key[0] in cids:
            del live[key]
    for key, payload in saved.items():
        args = payload["args"]
        kwargs = dict(payload["kwargs"])
        original(*args, **kwargs)
        live[key] = copy.deepcopy(payload)


def _restore_logic(env, logic):
    for button in env.scene.buttons:
        saved = logic["buttons"][button.name]
        button.state = type(button.state)(int(saved["logical"]))
        button.prev_is_pressed = bool(saved["prev_is_pressed"])
    for switch in env.scene.switches:
        saved = logic["switches"][switch.name]
        switch.state = type(switch.state)(int(saved["logical"]))
    for light in env.scene.lights:
        saved = logic["lights"][light.name]
        # turn_on / turn_off call changeVisualShape. saveState does not keep
        # the Python color in sync with the logical light, so write it again.
        if int(saved["logical"]) == 1:
            light.turn_on()
        else:
            light.turn_off()


def _restore_robot(env, robot_state):
    robot = env.robot
    robot.target_pos = np.array(robot_state["target_pos"], dtype=np.float64, copy=True)
    robot.target_orn = np.array(robot_state["target_orn"], dtype=np.float64, copy=True)
    robot.prev_ee_orn = robot_state["prev_ee_orn"]
    robot.gripper_action = robot_state["gripper_action"]
    robot.mixed_ik.is_using_IK_fast = bool(robot_state["is_using_IK_fast"])


def _restore_policy(model, policy):
    if model is None or policy is None:
        return
    import torch

    model.eval()
    seq = policy["pred_action_seq"]
    if seq is None:
        model.pred_action_seq = None
    else:
        restored = torch.from_numpy(np.array(seq, dtype=np.float32, copy=True)).to(device=model.device)
        model.pred_action_seq = restored
    model.rollout_step_counter = int(policy["rollout_step_counter"])
    for module, key, state in policy["generators"]:
        restored_state = torch.from_numpy(np.array(state, copy=True))
        getattr(module, key).set_state(restored_state)


class WorldSnapshot:
    """One physics state id plus the Python state Bullet does not restore."""

    def __init__(self, env, state_id, robot_state, logic, motors, rng, policy, measurement, meta):
        self.env_cid = int(env.cid)
        self.state_id = state_id
        self.robot_state = robot_state
        self.logic = logic
        self.motors = motors
        self.rng = rng
        self.policy = policy
        self.measurement = measurement
        self.meta = meta
        self.released = False

    def restore(self, env, model=None):
        if self.released or self.state_id is None:
            raise RuntimeError("snapshot state id has already been removed")
        if int(env.cid) != self.env_cid:
            raise RuntimeError(f"snapshot client {self.env_cid} is not the live client {env.cid}")
        _py(env, "restoreState", stateId=self.state_id)
        _restore_robot(env, self.robot_state)
        _restore_logic(env, self.logic)
        _restore_motors(self.motors)
        _restore_policy(model, self.policy)
        _restore_rng(self.rng, env)

    def release(self, env):
        if self.released:
            return
        _py(env, "removeState", self.state_id)
        self.released = True
        self.state_id = None


def capture_world(env, model=None, meta=None, images=None) -> WorldSnapshot:
    robot = env.robot
    gripper = robot.gripper_action
    if isinstance(gripper, np.ndarray):
        gripper = gripper.reshape(-1)[0]
        gripper = int(gripper) if float(gripper) in (-1.0, 1.0) else gripper
    prev = robot.prev_ee_orn
    if isinstance(prev, np.ndarray):
        prev_saved = np.array(prev, dtype=np.float64, copy=True)
    else:
        prev_saved = tuple(float(value) for value in prev)
    robot_state = {
        "target_pos": np.array(robot.target_pos, dtype=np.float64, copy=True),
        "target_orn": np.array(robot.target_orn, dtype=np.float64, copy=True),
        "prev_ee_orn": prev_saved,
        "gripper_action": int(gripper) if isinstance(gripper, (int, np.integer)) or float(gripper) in (-1.0, 1.0) else gripper,
        "is_using_IK_fast": bool(robot.mixed_ik.is_using_IK_fast),
    }
    logic = _logic_snapshot(env)
    motors = _motor_commands_for(env)
    policy = _capture_policy(model)
    rng = _capture_rng()
    rng["env"] = _read_np_state(env.np_random)
    rng["scene"] = _read_np_state(env.scene.np_random)
    refresh_robot_link_cache(env)
    state_id = _py(env, "saveState")
    if state_id is None or int(state_id) < 0:
        raise RuntimeError(f"saveState failed: {state_id}")
    measurement = measure_world(env, images=images, model=model, meta=meta)
    return WorldSnapshot(
        env,
        int(state_id),
        robot_state,
        logic,
        motors,
        rng,
        policy,
        measurement,
        copy.deepcopy(meta) if meta is not None else {},
    )


def _logic_errors(current, reference, include_policy: bool = True) -> Dict[str, Any]:
    reasons = []
    for name, saved in reference["logic"]["buttons"].items():
        live = current["logic"]["buttons"][name]
        if live["logical"] != saved["logical"] or live["prev_is_pressed"] != saved["prev_is_pressed"]:
            reasons.append(f"button {name}")
    for name, saved in reference["logic"]["switches"].items():
        live = current["logic"]["switches"][name]
        if live["logical"] != saved["logical"]:
            reasons.append(f"switch {name}")
    for name, saved in reference["logic"]["lights"].items():
        live = current["logic"]["lights"][name]
        rgba_error = None
        if live["rgba"] is None or saved["rgba"] is None:
            reasons.append(f"light {name} rgba missing")
        else:
            rgba_error = _max_abs(live["rgba"], saved["rgba"])
            if rgba_error > 1e-6:
                reasons.append(f"light {name} rgba")
        if live["logical"] != saved["logical"]:
            reasons.append(f"light {name} logical")
    if current["logic"]["gripper"] != reference["logic"]["gripper"]:
        reasons.append("gripper")
    if include_policy:
        if current.get("counter") != reference.get("counter"):
            reasons.append("counter")
        if current.get("lang_text") != reference.get("lang_text"):
            reasons.append("lang_text")
        if current.get("start_info_sha256") != reference.get("start_info_sha256"):
            reasons.append("start_info")
    return {"equal": not reasons, "reasons": reasons}


def _engine_delta(left, right) -> float:
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict) or set(left) != set(right):
            return float("inf")
        return max((_engine_delta(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if (
            not isinstance(left, (list, tuple))
            or not isinstance(right, (list, tuple))
            or len(left) != len(right)
        ):
            return float("inf")
        return max((_engine_delta(a, b) for a, b in zip(left, right)), default=0.0)
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left == right else float("inf")
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right))
    return 0.0 if left == right else float("inf")


def _continuous_errors(current, reference, kind: str) -> Dict[str, float]:
    joint_pos = _max_abs(current["joint_pos"], reference["joint_pos"])
    joint_vel = _max_abs(current["joint_vel"], reference["joint_vel"])
    ee_pos = _max_abs(current["ee_pos"], reference["ee_pos"])
    ee_orn = _quat_angle(current["ee_orn"], reference["ee_orn"])
    block_pos = 0.0
    block_orn = 0.0
    block_lin = 0.0
    block_ang = 0.0
    for name in SCENE_BLOCKS:
        block_pos = max(block_pos, _max_abs(current["blocks"][name]["pos"], reference["blocks"][name]["pos"]))
        block_orn = max(block_orn, _quat_angle(current["blocks"][name]["orn"], reference["blocks"][name]["orn"]))
        block_lin = max(block_lin, _max_abs(current["blocks"][name]["lin"], reference["blocks"][name]["lin"]))
        block_ang = max(block_ang, _max_abs(current["blocks"][name]["ang"], reference["blocks"][name]["ang"]))
    body_pos = 0.0
    body_orn = 0.0
    body_lin = 0.0
    body_ang = 0.0
    if len(current["bodies"]) != len(reference["bodies"]):
        body_pos = float("inf")
    else:
        for live, saved in zip(current["bodies"], reference["bodies"]):
            if live["uid"] != saved["uid"]:
                body_pos = float("inf")
                break
            body_pos = max(body_pos, _max_abs(live["pos"], saved["pos"]))
            body_orn = max(body_orn, _quat_angle(live["orn"], saved["orn"]))
            body_lin = max(body_lin, _max_abs(live["lin"], saved["lin"]))
            body_ang = max(body_ang, _max_abs(live["ang"], saved["ang"]))
    engine = _engine_delta(current["engine"], reference["engine"])
    errors = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "ee_pos": ee_pos,
        "ee_orn": ee_orn,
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
            and block_pos <= TRAJ_BLOCK_POS
            and block_orn <= TRAJ_BLOCK_ORN
        )
    return errors


def _numeric_leaves(value):
    if isinstance(value, dict):
        leaves = []
        for item in value.values():
            leaves.extend(_numeric_leaves(item))
        return leaves
    if isinstance(value, (list, tuple)):
        leaves = []
        for item in value:
            leaves.extend(_numeric_leaves(item))
        return leaves
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [float(value)]
    return []


def _worst_rgb(images) -> Dict[str, Any]:
    if not images:
        return {"passed": True, "mae": 0.0, "p99": 0.0, "frac_gt2": 0.0, "equal": True, "cameras": {}}
    mae = max(item["mae"] or 0.0 for item in images)
    p99 = max(item["p99"] or 0.0 for item in images)
    frac = max(item["frac_gt2"] or 0.0 for item in images)
    return {
        "passed": all(item["passed"] for item in images),
        "mae": mae,
        "p99": p99,
        "frac_gt2": frac,
        "equal": all(item.get("equal") for item in images),
        "n": len(images),
    }


def _accumulate(current, update):
    for key, value in update.items():
        if key == "passed":
            continue
        if isinstance(value, float):
            current[key] = max(current.get(key, 0.0), value)
    current["passed"] = bool(current.get("passed", True) and update["passed"])


def replay_fixed(env, snapshot: WorldSnapshot, trace, model=None) -> Dict[str, Any]:
    """Replay recorded commands from a fresh restore. Does not step before t=0."""
    snapshot.restore(env, model)
    current = measure_world(env, model=model, meta=snapshot.meta)
    discrete = _logic_errors(current, snapshot.measurement)
    continuous = _continuous_errors(current, snapshot.measurement, "t0")
    rgb_rows = []
    for camera in ("rgb_static", "rgb_gripper"):
        rgb_rows.append(rgb_metrics(current["rgb"][camera], snapshot.measurement["rgb"][camera]))
    first = None if discrete["equal"] and continuous["passed"] and all(row["passed"] for row in rgb_rows) else -1
    worst = {key: value for key, value in continuous.items() if key != "passed"}
    worst["passed"] = True
    logic_ok = True
    for index, step in enumerate(trace):
        action = np.array(step["command"], dtype=np.float64, copy=True)
        raw, _reward, _done, _info = env.step(action)
        after = measure_world(env, images=raw["rgb_obs"], model=model, meta=snapshot.meta)
        errors = _continuous_errors(after, step["measurement"], "traj")
        logic = _logic_errors(after, step["measurement"], include_policy=False)
        _accumulate(worst, errors)
        for camera in ("rgb_static", "rgb_gripper"):
            rgb_rows.append(rgb_metrics(after["rgb"][camera], step["measurement"]["rgb"][camera]))
        if not logic["equal"]:
            logic_ok = False
        if first is None and (
            not errors["passed"] or not logic["equal"] or not rgb_rows[-1]["passed"] or not rgb_rows[-2]["passed"]
        ):
            first = index
    rgb = _worst_rgb(rgb_rows)
    passed = bool(discrete["equal"] and continuous["passed"] and worst["passed"] and rgb["passed"] and logic_ok)
    return {
        "passed": passed,
        "first_divergence_step": first,
        "t0_discrete": discrete,
        "t0_continuous": {key: value for key, value in continuous.items()},
        "trajectory": worst,
        "trajectory_logic_equal": logic_ok,
        "rgb": rgb,
        "steps": len(trace),
    }


def _inputs_match(fresh, saved) -> bool:
    if saved is None:
        return True
    import torch

    for camera in ("rgb_static", "rgb_gripper"):
        left = fresh["rgb_obs"][camera].detach().cpu().float()
        right = saved["rgb_obs"][camera]
        if isinstance(right, np.ndarray):
            right_tensor = torch.from_numpy(np.array(right, dtype=np.float32, copy=False))
        else:
            right_tensor = right.detach().cpu().float()
        if tuple(left.shape) != tuple(right_tensor.shape) or not torch.equal(left, right_tensor):
            return False
    return True


def _discretize(values):
    command = np.array(values, dtype=np.float64, copy=True).reshape(-1)
    if command.shape != (7,):
        raise RuntimeError(f"expected 7 actions, got {command.shape}")
    command[-1] = 1.0 if command[-1] > 0 else -1.0
    return command


def oracle_success(tasks, start_info, info, task_name: str) -> bool:
    return len(tasks.get_task_info_for_set(start_info, info, {task_name})) > 0


def replay_closed_loop_oracle(env, snapshot, trace, model, preprocess, tasks, start_info, task_name):
    """Closed-loop replay that also checks the task oracle step by step."""
    import torch

    snapshot.restore(env, model)
    goal = {"lang_text": snapshot.meta.get("lang_text")}
    current = measure_world(env, model=model, meta=snapshot.meta)
    info = env.get_info()
    discrete = _logic_errors(current, snapshot.measurement)
    continuous = _continuous_errors(current, snapshot.measurement, "t0")
    rgb_rows = []
    for camera in ("rgb_static", "rgb_gripper"):
        rgb_rows.append(rgb_metrics(current["rgb"][camera], snapshot.measurement["rgb"][camera]))
    frames = {"rgb_static": current["rgb"]["rgb_static"], "rgb_gripper": current["rgb"]["rgb_gripper"]}
    fresh = preprocess(frames)
    input_ok = _inputs_match(fresh, snapshot.meta.get("model_input"))
    t0_oracle = oracle_success(tasks, start_info, info, task_name)
    saved_t0 = bool(snapshot.meta.get("oracle_at_t0", False))
    first = None
    if not (discrete["equal"] and continuous["passed"] and all(row["passed"] for row in rgb_rows) and input_ok):
        first = -1
    if t0_oracle != saved_t0 and first is None:
        first = -1
    abs_errors = []
    grippers = []
    replay_flags = []
    worst = {key: value for key, value in continuous.items() if key != "passed"}
    worst["passed"] = True
    raw = {"rgb_obs": frames}
    with torch.inference_mode():
        for index, step in enumerate(trace):
            obs = preprocess(
                {
                    "rgb_static": raw["rgb_obs"]["rgb_static"],
                    "rgb_gripper": raw["rgb_obs"]["rgb_gripper"],
                }
            )
            action = model.step(obs, goal)
            values = action.detach().float().cpu().numpy().reshape(-1)
            reference = np.asarray(step["continuous"], dtype=np.float64).reshape(-1)
            delta = np.abs(values - reference) if values.shape == reference.shape else np.array([np.inf])
            abs_errors.append(float(np.max(delta)))
            command = _discretize(values)
            saved_command = np.asarray(step["command"], dtype=np.float64).reshape(-1)
            grippers.append(int(command[-1]) == int(saved_command[-1]))
            raw, _reward, _done, info = env.step(command)
            after = measure_world(env, images=raw["rgb_obs"], model=model, meta=snapshot.meta)
            errors = _continuous_errors(after, step["measurement"], "traj")
            _accumulate(worst, errors)
            for camera in ("rgb_static", "rgb_gripper"):
                rgb_rows.append(rgb_metrics(after["rgb"][camera], step["measurement"]["rgb"][camera]))
            replay_flags.append(oracle_success(tasks, start_info, info, task_name))
            diverged = (
                abs_errors[-1] > ACTION_MAX
                or not grippers[-1]
                or not errors["passed"]
                or not rgb_rows[-1]["passed"]
                or not rgb_rows[-2]["passed"]
            )
            if first is None and diverged:
                first = index
    mean_error = float(np.mean(abs_errors)) if abs_errors else 0.0
    max_error = float(np.max(abs_errors)) if abs_errors else 0.0
    action_ok = bool(max_error <= ACTION_MAX and mean_error <= ACTION_MEAN)
    gripper_ok = all(grippers) if grippers else True
    original_flags = [bool(step["oracle_success"]) for step in trace]
    oracle_ok = original_flags == replay_flags and t0_oracle == saved_t0
    original_first = _first_true(original_flags)
    replay_first = _first_true(replay_flags)
    if original_first != replay_first:
        oracle_ok = False
    rgb = _worst_rgb(rgb_rows)
    if not action_ok and first is None:
        first = 0
    if not oracle_ok and first is None:
        first = original_first if original_first is not None else -1
    passed = bool(
        discrete["equal"]
        and continuous["passed"]
        and worst["passed"]
        and rgb["passed"]
        and action_ok
        and gripper_ok
        and input_ok
        and oracle_ok
    )
    return {
        "passed": passed,
        "first_divergence_step": first,
        "t0_discrete": discrete,
        "t0_continuous": {key: value for key, value in continuous.items()},
        "trajectory": worst,
        "rgb": rgb,
        "action_max_abs": max_error,
        "action_mean_abs": mean_error,
        "gripper_equal": gripper_ok,
        "input_equal": input_ok,
        "oracle_equal": oracle_ok,
        "oracle_t0": t0_oracle,
        "original_first_success_step": original_first,
        "replay_first_success_step": replay_first,
        "steps": len(trace),
    }


def _first_true(flags):
    for index, flag in enumerate(flags):
        if flag:
            return index
    return None


def fixed_pair(env, snapshot, trace, model=None):
    restore_1 = replay_fixed(env, snapshot, trace, model=model)
    restore_2 = replay_fixed(env, snapshot, trace, model=model)
    return {
        "restore_1": restore_1,
        "restore_2": restore_2,
        "passed": bool(restore_1["passed"] and restore_2["passed"]),
    }


def closed_pair(env, snapshot, trace, model, preprocess, tasks, start_info, task_name):
    restore_1 = replay_closed_loop_oracle(
        env, snapshot, trace, model, preprocess, tasks, start_info, task_name
    )
    restore_2 = replay_closed_loop_oracle(
        env, snapshot, trace, model, preprocess, tasks, start_info, task_name
    )
    return {
        "restore_1": restore_1,
        "restore_2": restore_2,
        "passed": bool(restore_1["passed"] and restore_2["passed"]),
    }


def close_client(env) -> int:
    """Disconnect one client and refuse to leave its id connected.

    Disconnect through the environment's BulletClient. That wrapper clears its
    stored id when ``disconnect`` is looked up, so a later destructor cannot
    disconnect a new client that reused the same id.
    """
    cid = int(env.cid)
    owns = bool(getattr(env, "ownsPhysicsClient", True))
    env.ownsPhysicsClient = False
    if owns and p.isConnected(cid):
        try:
            env.p.disconnect(physicsClientId=cid)
        except Exception:
            try:
                p.disconnect(physicsClientId=cid)
            except Exception:
                pass
        if hasattr(env.p, "_client"):
            env.p._client = -1
    try:
        env.close()
    except Exception:
        pass
    if p.isConnected(cid):
        raise RuntimeError(f"physics client {cid} is still connected")
    return cid


def prepare_chain_start(env, robot_obs, scene_obs) -> None:
    env.reset(
        robot_obs=np.array(robot_obs, dtype=np.float64, copy=True),
        scene_obs=np.array(scene_obs, dtype=np.float64, copy=True),
    )
    for button in env.scene.buttons:
        button.prev_is_pressed = bool(button._is_pressed)


def replay_actions(env, actions):
    last = None
    for action in actions:
        last, _reward, _done, _info = env.step(np.asarray(action, dtype=np.float64))
    return last


def actions_hash(actions) -> str:
    """Hash the decimal form that JSON stores, so a disk round-trip matches."""
    array = np.asarray(json.loads(json.dumps(np.asarray(list(actions), dtype=np.float64).tolist())), dtype=np.float64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def _json_hash(payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def measurement_hash(measurement) -> str:
    slim = {
        "joint_pos": measurement["joint_pos"],
        "joint_vel": measurement["joint_vel"],
        "ee_pos": measurement["ee_pos"],
        "ee_orn": measurement["ee_orn"],
        "blocks": measurement["blocks"],
        "logic": measurement["logic"],
        "bodies": [
            {key: body[key] for key in ("uid", "pos", "orn", "lin", "ang")}
            for body in measurement["bodies"]
        ],
        "engine": measurement["engine"],
    }
    return _json_hash(slim)


def motor_cmd_hash(env) -> str:
    """Hash motor targets. The client id is not part of the command."""
    commands = _motor_commands_for(env)
    payload = []
    for key in sorted(commands, key=lambda item: (item[1], item[2])):
        command = commands[key]
        kwargs = {
            name: value
            for name, value in command["kwargs"].items()
            if name != "physicsClientId"
        }
        payload.append(
            {
                "body": int(key[1]),
                "joint": int(key[2]),
                "args": command["args"],
                "kwargs": kwargs,
            }
        )
    return _json_hash(payload)


def env_config_hash(effective) -> str:
    return _json_hash(effective)


def _encode_np(state):
    if state is None:
        return None
    kind, payload = state
    if kind == "generator":
        return {"kind": "generator", "state": _freeze(payload)}
    name, keys, pos, has_gauss, cached = payload
    return {
        "kind": "legacy",
        "name": str(name),
        "keys": [int(item) for item in np.asarray(keys).reshape(-1).tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached": float(cached),
    }


def _decode_np(encoded):
    if encoded is None:
        return None
    if encoded["kind"] == "generator":
        return ("generator", copy.deepcopy(encoded["state"]))
    keys = np.array(encoded["keys"], dtype=np.uint32)
    return (
        "legacy",
        (encoded["name"], keys, int(encoded["pos"]), int(encoded["has_gauss"]), float(encoded["cached"])),
    )


def _encode_python_rng(state):
    version, inner, gauss = state
    return [int(version), [int(item) for item in inner], None if gauss is None else float(gauss)]


def _decode_python_rng(encoded):
    version, inner, gauss = encoded
    return (int(version), tuple(int(item) for item in inner), None if gauss is None else float(gauss))


def capture_controller(model, env):
    """Copy the policy cache and every RNG as plain lists."""
    import torch

    sequence = None
    if model is not None and model.pred_action_seq is not None:
        sequence = model.pred_action_seq.detach().float().cpu().numpy().tolist()
    generators = []
    seen = set()
    if model is not None:
        for module in model.modules():
            for key, value in vars(module).items():
                if isinstance(value, torch.Generator) and id(value) not in seen:
                    seen.add(id(value))
                    generators.append(
                        {
                            "key": str(key),
                            "state": value.get_state().detach().cpu().numpy().astype(np.int64).reshape(-1).tolist(),
                        }
                    )
    cuda = None
    if torch.cuda.is_available():
        cuda = [
            state.detach().cpu().numpy().astype(np.int64).reshape(-1).tolist()
            for state in torch.cuda.get_rng_state_all()
        ]
    policy = {
        "pred_action_seq": sequence,
        "rollout_step_counter": 0 if model is None else int(model.rollout_step_counter),
        "generators": generators,
    }
    rng = {
        "python": _encode_python_rng(random.getstate()),
        "numpy": _encode_np(_read_np_state(np.random)),
        "torch": torch.get_rng_state().detach().cpu().numpy().astype(np.int64).reshape(-1).tolist(),
        "cuda": cuda,
        "env": _encode_np(_read_np_state(env.np_random)),
        "scene": _encode_np(_read_np_state(env.scene.np_random)),
    }
    return policy, rng


def restore_controller(model, env, policy, rng) -> None:
    """Restore one independent copy of the policy cache and RNG."""
    import torch

    if model is not None and policy is not None:
        model.eval()
        sequence = policy.get("pred_action_seq")
        if sequence is None:
            model.pred_action_seq = None
        else:
            model.pred_action_seq = torch.tensor(sequence, dtype=torch.float32, device=model.device)
        model.rollout_step_counter = int(policy["rollout_step_counter"])
        expected = list(policy.get("generators") or [])
        index = 0
        seen = set()
        for module in model.modules():
            for key, value in vars(module).items():
                if isinstance(value, torch.Generator) and id(value) not in seen:
                    seen.add(id(value))
                    if index >= len(expected) or expected[index]["key"] != key:
                        raise RuntimeError("torch.Generator layout does not match the snapshot")
                    value.set_state(torch.tensor(expected[index]["state"], dtype=torch.uint8))
                    index += 1
        if index != len(expected):
            raise RuntimeError(f"restored {index} generators, snapshot has {len(expected)}")
    random.setstate(_decode_python_rng(copy.deepcopy(rng["python"])))
    _set_np_state(np.random, _decode_np(rng["numpy"]))
    _set_np_state(env.np_random, _decode_np(rng["env"]))
    if env.scene.np_random is not env.np_random:
        _set_np_state(env.scene.np_random, _decode_np(rng["scene"]))
    torch.set_rng_state(torch.tensor(rng["torch"], dtype=torch.uint8))
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([torch.tensor(item, dtype=torch.uint8) for item in rng["cuda"]])


def _rgb_pair(current, reference):
    rows = []
    for camera in ("rgb_static", "rgb_gripper"):
        rows.append(rgb_metrics(current["rgb"][camera], reference["rgb"][camera]))
    return rows


def prefix_gate(current, reference) -> Dict[str, Any]:
    discrete = _logic_errors(current, reference, include_policy=True)
    continuous = _continuous_errors(current, reference, "t0")
    return {
        "passed": bool(discrete["equal"] and continuous["passed"]),
        "discrete": discrete,
        "continuous": continuous,
        "rgb": _worst_rgb(_rgb_pair(current, reference)),
    }


def _step_gate(current, reference) -> Dict[str, Any]:
    discrete = _logic_errors(current, reference, include_policy=False)
    continuous = _continuous_errors(current, reference, "traj")
    rgb = _worst_rgb(_rgb_pair(current, reference))
    return {
        "passed": bool(discrete["equal"] and continuous["passed"] and rgb["passed"]),
        "discrete": discrete,
        "continuous": continuous,
        "rgb": rgb,
    }


def _action_errors(candidate_steps, reference_steps):
    per_step = []
    elements = []
    grippers = []
    for candidate, reference in zip(candidate_steps, reference_steps):
        left = np.asarray(candidate["continuous"], dtype=np.float64).reshape(-1)
        right = np.asarray(reference["continuous"], dtype=np.float64).reshape(-1)
        if left.shape != right.shape or left.shape != (7,):
            per_step.append(float("inf"))
            elements.append(float("inf"))
        else:
            delta = np.abs(left[:6] - right[:6])
            per_step.append(float(np.max(delta)) if delta.size else 0.0)
            elements.extend(float(item) for item in delta.tolist())
        grippers.append(int(np.asarray(candidate["command"]).reshape(-1)[-1]) == int(np.asarray(reference["command"]).reshape(-1)[-1]))
    max_error = float(np.max(per_step)) if per_step else 0.0
    mean_error = float(np.mean(elements)) if elements else 0.0
    return {
        "max_abs": max_error,
        "mean_abs": mean_error,
        "passed": bool(max_error <= ACTION_MAX and mean_error <= ACTION_MEAN and all(grippers)),
        "gripper_equal": bool(all(grippers)) if grippers else True,
    }


def _oracle_agreement(candidate_steps, reference_steps, candidate_t0, reference_t0):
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
    }


def _brief_from_compare(prefix, steps_passed, first, worst, rgb, actions, oracle) -> Dict[str, Any]:
    continuous = prefix["continuous"]
    return {
        "passed": bool(prefix["passed"] and steps_passed and (actions is None or actions["passed"]) and (oracle is None or oracle["equal"])),
        "prefix_passed": bool(prefix["passed"]),
        "first_divergence_step": first,
        "steps": len(worst.get("_count", [])) if False else None,
        "t0_joint_pos": continuous["joint_pos"],
        "t0_joint_vel": continuous["joint_vel"],
        "t0_ee_pos": continuous["ee_pos"],
        "t0_ee_orn": continuous["ee_orn"],
        "t0_block_pos": continuous["block_pos"],
        "t0_block_orn": continuous["block_orn"],
        "t0_block_lin": continuous["block_lin"],
        "t0_block_ang": continuous["block_ang"],
        "t0_reasons": prefix["discrete"]["reasons"],
        "joint_pos": worst["joint_pos"],
        "ee_pos": worst["ee_pos"],
        "ee_orn": worst["ee_orn"],
        "block_pos": worst["block_pos"],
        "block_orn": worst["block_orn"],
        "rgb_mae": rgb["mae"],
        "rgb_p99": rgb["p99"],
        "rgb_frac_gt2": rgb["frac_gt2"],
        "rgb_equal": rgb.get("equal"),
        "action_max_abs": None if actions is None else actions["max_abs"],
        "action_mean_abs": None if actions is None else actions["mean_abs"],
        "gripper_equal": True if actions is None else actions["gripper_equal"],
        "oracle_equal": None if oracle is None else oracle["equal"],
        "original_first_success_step": None if oracle is None else oracle["reference_first"],
        "replay_first_success_step": None if oracle is None else oracle["candidate_first"],
    }


def compare_clients(reference, candidate, phase: str) -> Dict[str, Any]:
    """Compare one clean client with the clean original client."""
    prefix = prefix_gate(candidate["snap"], reference["snap"])
    rgb_rows = list(_rgb_pair(candidate["snap"], reference["snap"]))
    worst = {key: value for key, value in prefix["continuous"].items() if key != "passed"}
    worst["passed"] = True
    first = None if prefix["passed"] else -1
    if prefix["passed"] and not _worst_rgb(rgb_rows)["passed"]:
        first = -1
    step_count = min(len(candidate["steps"]), len(reference["steps"]))
    length_ok = len(candidate["steps"]) == len(reference["steps"])
    logic_ok = True
    for index in range(step_count):
        gate = _step_gate(candidate["steps"][index]["measurement"], reference["steps"][index]["measurement"])
        _accumulate(worst, gate["continuous"])
        rgb_rows.extend(_rgb_pair(candidate["steps"][index]["measurement"], reference["steps"][index]["measurement"]))
        if not gate["discrete"]["equal"]:
            logic_ok = False
        if first is None and not gate["passed"]:
            first = index
    if not length_ok and first is None:
        first = step_count
    actions = None
    oracle = None
    if phase == "closed" and prefix["passed"]:
        actions = _action_errors(candidate["steps"], reference["steps"])
        oracle = _oracle_agreement(
            candidate["steps"],
            reference["steps"],
            candidate["oracle_t0"],
            reference["oracle_t0"],
        )
        if first is None and not actions["passed"]:
            first = 0
        if first is None and not oracle["equal"]:
            first = 0 if oracle["candidate_first"] is None else oracle["candidate_first"]
    rgb = _worst_rgb(rgb_rows)
    steps_passed = bool(length_ok and worst["passed"] and logic_ok and rgb["passed"] and first != -1)
    if phase == "fixed":
        passed_steps = bool(prefix["passed"] and steps_passed)
    else:
        passed_steps = bool(prefix["passed"] and steps_passed and actions is not None and actions["passed"] and oracle is not None and oracle["equal"])
    brief = _brief_from_compare(prefix, passed_steps, first, worst, rgb, actions, oracle)
    brief["steps"] = step_count
    brief["passed"] = passed_steps
    brief["motor_hash_equal"] = candidate["motor_hash"] == reference["motor_hash"]
    brief["env_config_hash_equal"] = candidate["env_config_hash"] == reference["env_config_hash"]
    if not brief["motor_hash_equal"] or not brief["env_config_hash_equal"]:
        brief["passed"] = False
        brief["prefix_passed"] = False
        if brief["first_divergence_step"] is None:
            brief["first_divergence_step"] = -1
    return brief


def _drop_images(rollout) -> None:
    rollout["snap"].pop("rgb", None)
    for step in rollout["steps"]:
        step["measurement"].pop("rgb", None)


def _open_clean(factory, robot_obs, scene_obs, prefix, setup):
    env, effective, tasks = factory()
    cid = int(env.cid)
    try:
        prepare_chain_start(env, robot_obs, scene_obs)
        if setup is not None:
            setup(env)
        last = replay_actions(env, prefix)
        if last is None:
            last = env.get_obs()
        return env, effective, tasks, cid, last
    except Exception:
        close_client(env)
        raise


def _roll_fixed(factory, robot_obs, scene_obs, prefix, future, meta, setup, tasks_for_oracle, task_name, start_info):
    env, effective, tasks, cid, last = _open_clean(factory, robot_obs, scene_obs, prefix, setup)
    try:
        snap = measure_world(env, images=last["rgb_obs"], meta=meta)
        motor_hash = motor_cmd_hash(env)
        oracle_t0 = False
        if tasks_for_oracle is not None and task_name is not None:
            oracle_t0 = oracle_success(tasks, start_info, env.get_info(), task_name)
        steps = []
        for action in future:
            raw, _reward, _done, info = env.step(np.asarray(action, dtype=np.float64))
            command = np.asarray(action, dtype=np.float64).reshape(-1).copy()
            steps.append(
                {
                    "command": command,
                    "continuous": command.copy(),
                    "oracle": False if task_name is None else oracle_success(tasks, start_info, info, task_name),
                    "measurement": measure_world(env, images=raw["rgb_obs"], meta=meta),
                }
            )
        return {
            "snap": snap,
            "steps": steps,
            "motor_hash": motor_hash,
            "env_config_hash": env_config_hash(effective),
            "state_hash": measurement_hash(snap),
            "oracle_t0": oracle_t0,
            "cid": cid,
        }
    finally:
        close_client(env)
        if p.isConnected(cid):
            raise RuntimeError(f"fixed client {cid} leaked")


def _roll_closed(factory, robot_obs, scene_obs, prefix, future, meta, setup, model, preprocess, policy, rng, task_name, start_info):
    import torch

    env, effective, tasks, cid, last = _open_clean(factory, robot_obs, scene_obs, prefix, setup)
    try:
        snap = measure_world(env, images=last["rgb_obs"], meta=meta)
        motor_hash = motor_cmd_hash(env)
        state_hash = measurement_hash(snap)
        oracle_t0 = oracle_success(tasks, start_info, env.get_info(), task_name)
        restore_controller(model, env, copy.deepcopy(policy), copy.deepcopy(rng))
        if int(model.rollout_step_counter) != int(meta.get("rollout_step_counter") or 0):
            raise RuntimeError("restored rollout_step_counter does not match the snapshot")
        raw = last
        goal = {"lang_text": meta.get("lang_text")}
        steps = []
        with torch.inference_mode():
            for _action in future:
                obs = preprocess(
                    {
                        "rgb_static": raw["rgb_obs"]["rgb_static"],
                        "rgb_gripper": raw["rgb_obs"]["rgb_gripper"],
                    }
                )
                predicted = model.step(obs, goal)
                values = predicted.detach().float().cpu().numpy().reshape(-1)
                command = _discretize(values)
                raw, _reward, _done, info = env.step(command)
                steps.append(
                    {
                        "command": command,
                        "continuous": np.asarray(values, dtype=np.float64).copy(),
                        "oracle": oracle_success(tasks, start_info, info, task_name),
                        "measurement": measure_world(env, images=raw["rgb_obs"], model=model, meta=meta),
                    }
                )
        return {
            "snap": snap,
            "steps": steps,
            "motor_hash": motor_hash,
            "env_config_hash": env_config_hash(effective),
            "state_hash": state_hash,
            "oracle_t0": oracle_t0,
            "cid": cid,
        }
    finally:
        close_client(env)
        if p.isConnected(cid):
            raise RuntimeError(f"closed client {cid} leaked")


def _trio(roll) -> Dict[str, Any]:
    clients = [roll() for _name in ("clean_orig", "clean_restore_1", "clean_restore_2")]
    try:
        restore_1 = compare_clients(clients[0], clients[1], "fixed")
        restore_2 = compare_clients(clients[0], clients[2], "fixed")
        return {
            "clients": clients,
            "restore_1": restore_1,
            "restore_2": restore_2,
            "passed": bool(restore_1["passed"] and restore_2["passed"]),
            "prefix_passed": bool(restore_1["prefix_passed"] and restore_2["prefix_passed"]),
            "cids": [int(item["cid"]) for item in clients],
            "env_config_hash": [item["env_config_hash"] for item in clients],
            "motor_cmd_hash": [item["motor_hash"] for item in clients],
            "snapshot_state_hash": [item["state_hash"] for item in clients],
        }
    finally:
        for item in clients:
            _drop_images(item)


def run_fixed_trio(factory, robot_obs, scene_obs, prefix, future, meta, setup=None, task_name=None, start_info=None):
    def roll():
        return _roll_fixed(
            factory, robot_obs, scene_obs, prefix, future, meta, setup, task_name is not None, task_name, start_info
        )

    result = _trio(roll)
    result["phase"] = "fixed"
    return result


def run_closed_trio(factory, robot_obs, scene_obs, prefix, future, meta, model, preprocess, policy, rng, task_name, start_info, setup=None):
    def roll():
        return _roll_closed(
            factory,
            robot_obs,
            scene_obs,
            prefix,
            future,
            meta,
            setup,
            model,
            preprocess,
            policy,
            rng,
            task_name,
            start_info,
        )

    clients = [roll() for _name in ("clean_orig", "clean_restore_1", "clean_restore_2")]
    try:
        restore_1 = compare_clients(clients[0], clients[1], "closed")
        restore_2 = compare_clients(clients[0], clients[2], "closed")
        return {
            "phase": "closed",
            "restore_1": restore_1,
            "restore_2": restore_2,
            "passed": bool(restore_1["passed"] and restore_2["passed"]),
            "prefix_passed": bool(restore_1["prefix_passed"] and restore_2["prefix_passed"]),
            "cids": [int(item["cid"]) for item in clients],
            "env_config_hash": [item["env_config_hash"] for item in clients],
            "motor_cmd_hash": [item["motor_hash"] for item in clients],
            "snapshot_state_hash": [item["state_hash"] for item in clients],
            "steps": len(clients[0]["steps"]),
        }
    finally:
        for item in clients:
            _drop_images(item)
