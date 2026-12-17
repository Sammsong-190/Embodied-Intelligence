#!/usr/bin/env python3
"""One PlayTableSimEnv, and nothing else, in this process.

Locked CALVIN creates the robot base cylinder without a physics client id, so
that body lands on the default client. This process connects exactly one
client and exits when the rollout is done. stdout is reserved for framed
messages; PyBullet's own prints go to stderr.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import struct
import sys
import traceback
from pathlib import Path

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "pybullet_direct"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
if BACKEND == "mesa_surfaceless_egl":
    os.environ["EGL_PLATFORM"] = "surfaceless"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"

PROTO = os.dup(1)
os.dup2(2, 1)

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(FLOWER))
sys.path.insert(0, str(FLOWER / "calvin_env"))
sys.path.insert(0, str(FLOWER / "calvin"))

import numpy as np
import pybullet as p

PLUGIN_LOG = []
_LOAD_PLUGIN = p.loadPlugin
# hardware: Mesa worker supplies ER_BULLET_HARDWARE_OPENGL when CALVIN omits renderer.
# passthrough: forward the upstream getCameraImage arguments unchanged.
_REQUESTED_RENDERER_MODE = os.environ.get("SKILL3D_RENDERER_MODE", "")
if _REQUESTED_RENDERER_MODE not in ("", "hardware", "passthrough"):
    raise RuntimeError(f"unknown SKILL3D_RENDERER_MODE {_REQUESTED_RENDERER_MODE}")
# Unset keeps the accepted pair-eval path: Mesa injects the hardware renderer,
# and DIRECT still records the untouched TinyRenderer default.
if _REQUESTED_RENDERER_MODE == "":
    RENDERER_MODE = "hardware" if BACKEND == "mesa_surfaceless_egl" else "default"
else:
    RENDERER_MODE = _REQUESTED_RENDERER_MODE
RENDERER = {
    "effective": None,
    "enum": None,
    "calls": 0,
    "mode": RENDERER_MODE,
    "injected": False,
    "argument": None,
}
_GET_CAMERA_IMAGE = p.getCameraImage


def _load_plugin(*args, **kwargs):
    value = _LOAD_PLUGIN(*args, **kwargs)
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        numeric = None
    PLUGIN_LOG.append({"args": [str(item) for item in args], "return": numeric})
    return value


def _camera_image(*args, **kwargs):
    """Record the renderer. Only the hardware mode adds an argument CALVIN omitted."""
    supplied = "renderer" in kwargs
    renderer = kwargs.get("renderer")
    hardware = int(p.ER_BULLET_HARDWARE_OPENGL)
    tiny = int(p.ER_TINY_RENDERER)
    injected = False
    if not supplied and RENDERER_MODE == "hardware" and BACKEND == "mesa_surfaceless_egl":
        kwargs = dict(kwargs)
        kwargs["renderer"] = hardware
        renderer = hardware
        injected = True
    if not supplied and not injected:
        if RENDERER_MODE == "passthrough":
            effective, enum = "renderer_argument_omitted", None
        else:
            # DIRECT, or hardware mode that did not inject. PyBullet's own default is TinyRenderer.
            effective, enum = "ER_TINY_RENDERER", tiny
    elif int(renderer) == hardware:
        effective, enum = "ER_BULLET_HARDWARE_OPENGL", hardware
    elif int(renderer) == tiny:
        effective, enum = "ER_TINY_RENDERER", tiny
    else:
        enum = int(renderer)
        effective = f"renderer_{enum}"
    RENDERER["effective"] = effective
    RENDERER["enum"] = enum
    RENDERER["calls"] = int(RENDERER["calls"]) + 1
    RENDERER["mode"] = RENDERER_MODE
    RENDERER["injected"] = injected
    RENDERER["argument"] = "omitted" if not supplied else "supplied"
    return _GET_CAMERA_IMAGE(*args, **kwargs)


p.loadPlugin = _load_plugin
if RENDERER_MODE == "passthrough":
    # Leave calvin_env's getCameraImage call untouched. The EGL plugin may still load.
    RENDERER["effective"] = "renderer_argument_omitted"
    RENDERER["argument"] = "not_intercepted"
    RENDERER["injected"] = False
else:
    p.getCameraImage = _camera_image

from skill_handoff_3d.env_action import command_from_bits, command_sha256, env_command, pack_f64
from skill_handoff_3d.rng_codec import apply_np_random, pack_np_random
from skill_handoff_3d.scene_objects import SCENE_BLOCKS, require_movable
from smoke_flower_calvin import build_env

MAGIC = b"S3D1"


def _write_all(payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(PROTO, view)
        if written <= 0:
            raise RuntimeError("protocol write failed")
        view = view[written:]


def _send(header: dict, payload: bytes = b"") -> None:
    body = json.dumps(header, separators=(",", ":")).encode("utf-8")
    frame = MAGIC + struct.pack("<I", len(body)) + body + struct.pack("<I", len(payload)) + payload
    _write_all(frame)


def _freeze(value):
    if isinstance(value, dict):
        return {str(key): _freeze(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_freeze(item) for item in value]
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value if value is None or isinstance(value, str) else str(value)


def _gl_strings():
    try:
        lib = ctypes.CDLL("libGL.so.1")
    except OSError as exc:
        return {"error": str(exc)}
    lib.glGetString.restype = ctypes.c_char_p
    lib.glGetString.argtypes = [ctypes.c_uint]
    found = {}
    for name, enum in (("GL_VENDOR", 0x1F00), ("GL_RENDERER", 0x1F01), ("GL_VERSION", 0x1F02)):
        value = lib.glGetString(enum)
        found[name] = None if not value else value.decode("utf-8", "replace")
    return found


def _other_clients():
    return [index for index in range(1, 16) if p.isConnected(index)]


def _body_ids(cid):
    return [int(p.getBodyUniqueId(index, physicsClientId=cid)) for index in range(int(p.getNumBodies(physicsClientId=cid)))]


def _decode(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _link_maps(cid):
    body_names = {}
    link_names = {}
    joint_names = {}
    for uid in _body_ids(cid):
        info = p.getBodyInfo(uid, physicsClientId=cid)
        body_names[uid] = _decode(info[1]) or _decode(info[0]) or f"body{uid}"
        link_names[(uid, -1)] = "base_link"
        joint_names[(uid, -1)] = ""
        for joint in range(int(p.getNumJoints(uid, physicsClientId=cid))):
            meta = p.getJointInfo(uid, joint, physicsClientId=cid)
            link_names[(uid, joint)] = _decode(meta[12]) or f"link{joint}"
            joint_names[(uid, joint)] = _decode(meta[1]) or ""
    return body_names, link_names, joint_names


def _overlay_scene_names(env, body_names):
    """Keep the fixed table's name. Buttons, switches and lights share its UID."""
    table_uids = {int(obj.uid) for obj in env.scene.fixed_objects}
    for obj in env.scene.fixed_objects:
        body_names[int(obj.uid)] = obj.name
    for obj in env.scene.movable_objects:
        body_names[int(obj.uid)] = obj.name
    for obj in env.scene.doors:
        uid = getattr(obj, "uid", None)
        if uid is not None and int(uid) not in table_uids:
            body_names[int(uid)] = obj.name
    body_names[int(env.robot.robot_uid)] = "robot"


def _pair(body_names, link_names, joint_names, uid, link):
    uid = int(uid)
    link = int(link)
    return {
        "body_name": body_names.get(uid, f"body{uid}"),
        "body_uid": uid,
        "link_index": link,
        "link_name": link_names.get((uid, link), f"link{link}"),
        "joint_name": joint_names.get((uid, link), ""),
    }


def _row_key(row):
    return (
        row.get("body_name"),
        row.get("body_uid"),
        row.get("link_index"),
        row.get("link_name"),
        row.get("joint_name") or "",
        row.get("other_body"),
        row.get("other_body_uid"),
        row.get("other_link_index"),
        row.get("other_link"),
        row.get("other_joint") or "",
        row.get("robot_link_index"),
        row.get("robot_link_name") or "",
    )


def _unique(rows):
    found = []
    seen = set()
    for row in rows:
        key = _row_key(row)
        if key in seen:
            continue
        seen.add(key)
        found.append(row)
    found.sort(key=_row_key)
    return found


def _logical_parts(env, body_names, link_names, joint_names):
    """Names of lights and switches that must not replace the table body name."""
    rows = []
    specs = (
        ("button", env.scene.buttons, "joint_index"),
        ("switch", env.scene.switches, "joint_index"),
        ("light", env.scene.lights, "link_id"),
    )
    for kind, group, index_attr in specs:
        for obj in group:
            uid = int(obj.uid)
            link = int(getattr(obj, index_attr))
            rows.append(
                {
                    "kind": kind,
                    "name": obj.name,
                    "body_uid": uid,
                    "body_name": body_names.get(uid, f"body{uid}"),
                    "link_index": link,
                    "link_name": link_names.get((uid, link), getattr(obj, "link", None)),
                    "joint_name": joint_names.get((uid, link), ""),
                }
            )
    rows.sort(key=lambda item: (item["kind"], item["name"]))
    return rows


def _link_identity(body_names, link_names, joint_names):
    rows = []
    for (uid, link), link_name in link_names.items():
        if int(link) < 0:
            continue
        rows.append(
            {
                "body_uid": int(uid),
                "body_name": body_names.get(uid),
                "link_index": int(link),
                "link_name": link_name,
                "joint_name": joint_names.get((uid, link), ""),
            }
        )
    rows.sort(key=lambda item: (item["body_name"] or "", item["link_name"], item["link_index"]))
    return rows


def _table_links(env, body_names, link_names, joint_names):
    wanted = {"plank_link", "drawer_link"}
    found = {}
    for (uid, link), link_name in link_names.items():
        if link_name not in wanted or int(link) < 0:
            continue
        state = p.getLinkState(int(uid), int(link), computeForwardKinematics=0, physicsClientId=env.cid)
        found[link_name] = {
            "body_name": body_names.get(uid),
            "body_uid": int(uid),
            "link_index": int(link),
            "link_name": link_name,
            "joint_name": joint_names.get((uid, link), ""),
            "pos": [float(value) for value in state[0]],
            "orn": [float(value) for value in state[1]],
        }
    return found


def _robot_contacts(env, body_names, link_names, joint_names):
    robot = int(env.robot.robot_uid)
    cid = env.cid
    points = list(p.getContactPoints(bodyA=robot, physicsClientId=cid))
    points.extend(p.getContactPoints(bodyB=robot, physicsClientId=cid))
    rows = []
    for point in points:
        body_a = int(point[1])
        body_b = int(point[2])
        if body_a == robot and body_b != robot:
            other, link, robot_link = body_b, int(point[4]), int(point[3])
        elif body_b == robot and body_a != robot:
            other, link, robot_link = body_a, int(point[3]), int(point[4])
        else:
            continue
        pair = _pair(body_names, link_names, joint_names, other, link)
        finger = _pair(body_names, link_names, joint_names, robot, robot_link)
        pair["robot_body_name"] = finger["body_name"]
        pair["robot_link_index"] = finger["link_index"]
        pair["robot_link_name"] = finger["link_name"]
        pair["robot_joint_name"] = finger["joint_name"]
        rows.append(pair)
    return _unique(rows)


def _support_contacts(env, body_names, link_names, joint_names):
    cid = env.cid
    rows = []
    for obj in env.scene.movable_objects:
        uid = int(obj.uid)
        for point in p.getContactPoints(bodyA=uid, physicsClientId=cid):
            other = int(point[2])
            if other == uid:
                continue
            self_link = int(point[3])
            other_link = int(point[4])
            self_pair = _pair(body_names, link_names, joint_names, uid, self_link)
            other_pair = _pair(body_names, link_names, joint_names, other, other_link)
            rows.append(
                {
                    "body_name": obj.name,
                    "body_uid": self_pair["body_uid"],
                    "link_index": self_pair["link_index"],
                    "link_name": self_pair["link_name"],
                    "joint_name": self_pair["joint_name"],
                    "other_body": other_pair["body_name"],
                    "other_body_uid": other_pair["body_uid"],
                    "other_link_index": other_pair["link_index"],
                    "other_link": other_pair["link_name"],
                    "other_joint": other_pair["joint_name"],
                }
            )
    return _unique(rows)


def _rgba(cid, uid, link_id):
    data = p.getVisualShapeData(int(uid), physicsClientId=cid)
    for item in data:
        if int(item[1]) == int(link_id):
            return [float(channel) for channel in item[7]]
    return None


def _logic(env):
    cid = env.cid
    buttons = {}
    for obj in env.scene.buttons:
        state = p.getLinkState(obj.uid, obj.joint_index, computeForwardKinematics=0, physicsClientId=cid)
        buttons[obj.name] = {
            "logical": int(obj.state.value),
            "prev_is_pressed": bool(obj.prev_is_pressed),
            "joint": float(obj.get_state()),
            "pos": [float(value) for value in state[0]],
        }
    switches = {}
    for obj in env.scene.switches:
        state = p.getLinkState(obj.uid, obj.joint_index, computeForwardKinematics=0, physicsClientId=cid)
        switches[obj.name] = {
            "logical": int(obj.state.value),
            "joint": float(obj.get_state()),
            "pos": [float(value) for value in state[0]],
        }
    lights = {}
    for obj in env.scene.lights:
        lights[obj.name] = {
            "logical": int(obj.state.value),
            "rgba": _rgba(cid, obj.uid, obj.link_id),
        }
    gripper = int(np.asarray(env.robot.gripper_action).reshape(-1)[0])
    return {"buttons": buttons, "switches": switches, "lights": lights, "gripper": gripper}


def _physics(env):
    cid = env.cid
    bodies = []
    joint_pos = []
    joint_vel = []
    for uid in sorted(_body_ids(cid)):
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
    link = p.getLinkState(robot.robot_uid, robot.tcp_link_id, computeForwardKinematics=0, physicsClientId=cid)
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
    target_pos = [float(value) for value in np.asarray(robot.target_pos).reshape(-1)]
    target_orn = [float(value) for value in np.asarray(robot.target_orn).reshape(-1)]
    return {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "ee_pos": [float(value) for value in link[0]],
        "ee_orn": [float(value) for value in link[1]],
        "blocks": blocks,
        "bodies": bodies,
        "targets": {"target_pos": target_pos, "target_orn": target_orn, "gripper": int(np.asarray(robot.gripper_action).reshape(-1)[0])},
        "engine": _freeze(p.getPhysicsEngineParameters(physicsClientId=cid)),
    }


def _catalog(env):
    cid = env.cid
    rows = []
    for obj in env.scene.fixed_objects:
        links = []
        count = int(p.getNumJoints(obj.uid, physicsClientId=cid))
        for index in range(count):
            meta = p.getJointInfo(obj.uid, index, physicsClientId=cid)
            links.append(
                {
                    "index": index,
                    "joint_name": _decode(meta[1]),
                    "link_name": _decode(meta[12]),
                }
            )
        rows.append({"body_name": obj.name, "links": links})
    return rows


def _oracle(state):
    if not state["task"] or state["start_info"] is None:
        return False
    info = state["tasks"].get_task_info_for_set(state["start_info"], state["env"].get_info(), {state["task"]})
    return bool(info)


def _images(rgb_obs):
    static = np.array(rgb_obs["rgb_static"], dtype=np.uint8, copy=True)
    gripper = np.array(rgb_obs["rgb_gripper"], dtype=np.uint8, copy=True)
    if static.ndim != 3 or static.shape[-1] < 3 or gripper.ndim != 3 or gripper.shape[-1] < 3:
        raise RuntimeError(f"camera frame is not RGB: {static.shape} {gripper.shape}")
    static = np.ascontiguousarray(static[:, :, :3])
    gripper = np.ascontiguousarray(gripper[:, :, :3])
    payload = static.tobytes() + gripper.tobytes()
    hashes = {
        "rgb_static": hashlib.sha256(static.tobytes()).hexdigest(),
        "rgb_gripper": hashlib.sha256(gripper.tobytes()).hexdigest(),
    }
    stats = {
        "rgb_static": {"shape": list(static.shape), "std": float(static.std()), "max": int(static.max())},
        "rgb_gripper": {"shape": list(gripper.shape), "std": float(gripper.std()), "max": int(gripper.max())},
    }
    return payload, hashes, stats, list(static.shape), list(gripper.shape), static.nbytes


def _events(state):
    """Discrete scene events. Joint floats stay out of this record."""
    logic = _logic(state["env"])
    achieved = []
    if state.get("tasks") is not None and state.get("start_info") is not None:
        achieved = sorted(state["tasks"].get_task_info(state["start_info"], state["env"].get_info()))
    return {
        "achieved_tasks": achieved,
        "buttons": {name: int(item["logical"]) for name, item in sorted(logic["buttons"].items())},
        "switches": {name: int(item["logical"]) for name, item in sorted(logic["switches"].items())},
        "lights": {name: int(item["logical"]) for name, item in sorted(logic["lights"].items())},
        "gripper": int(logic["gripper"]),
    }


def _public_and_privileged(state):
    """Public robot observation stays apart from scene and task-oracle fields.

    ``robot_obs`` comes from the environment's public state observation.
    Scene state, contacts, physics, logic, events, and the oracle are not
    copied into ``public_obs``. The scene hash is an audit field only.
    """
    env = state.get("env")
    if env is None:
        return None, None
    state_obs = env.get_state_obs()
    robot = np.ascontiguousarray(np.array(state_obs["robot_obs"], copy=True), dtype=np.float64).reshape(-1)
    scene = np.ascontiguousarray(np.array(state_obs["scene_obs"], copy=True), dtype=np.float64).reshape(-1)
    lang = state.get("lang_text")
    public = {
        "robot_obs_dtype": "float64",
        "robot_obs_shape": [int(robot.shape[0])],
        "robot_obs_sha256": hashlib.sha256(robot.tobytes()).hexdigest(),
        "robot_obs_b64": pack_f64(robot),
        "lang_text": None if lang is None else str(lang),
    }
    privileged = {
        "scene_obs_dtype": "float64",
        "scene_obs_shape": [int(scene.shape[0])],
        "scene_obs_sha256": hashlib.sha256(scene.tobytes()).hexdigest(),
    }
    return public, privileged


def _header(state, include_images: bool, rgb_obs=None, command=None):
    env = state["env"]
    body_names, link_names, joint_names = _link_maps(env.cid)
    _overlay_scene_names(env, body_names)
    payload = b""
    hashes = None
    stats = None
    static_shape = None
    gripper_shape = None
    static_nbytes = 0
    if include_images:
        if rgb_obs is None:
            rgb_obs = env.get_obs()["rgb_obs"]
        payload, hashes, stats, static_shape, gripper_shape, static_nbytes = _images(rgb_obs)
    command_record = None
    if command is not None:
        array = np.ascontiguousarray(command, dtype=np.float32)
        command_record = {
            "dtype": "float32",
            "shape": [7],
            "bits": array.view(np.uint32).tolist(),
            "sha256": command_sha256(array),
            "values": [float(value) for value in array],
        }
    header = {
        "ok": True,
        "cid": int(env.cid),
        "pid": os.getpid(),
        "include_images": bool(include_images),
        "static_shape": static_shape,
        "gripper_shape": gripper_shape,
        "static_nbytes": static_nbytes,
        "rgb_sha256": hashes,
        "rgb_stats": stats,
        "physics": _physics(env),
        "logic": _logic(env),
        "contacts": _robot_contacts(env, body_names, link_names, joint_names),
        "support_contacts": _support_contacts(env, body_names, link_names, joint_names),
        "table_links": _table_links(env, body_names, link_names, joint_names),
        "logical_parts": _logical_parts(env, body_names, link_names, joint_names),
        "image_path": {
            "effective": RENDERER["effective"],
            "enum": RENDERER["enum"],
            "calls": RENDERER["calls"],
            "mode": RENDERER["mode"],
            "injected": RENDERER["injected"],
            "argument": RENDERER["argument"],
        },
        "oracle": _oracle(state),
        "events": _events(state),
        "task": state["task"],
        "command": command_record,
        "env_rng": pack_np_random(env.np_random),
        "scene_rng": pack_np_random(env.scene.np_random),
    }
    public_obs, privileged = _public_and_privileged(state)
    header["public_obs"] = public_obs
    header["privileged"] = privileged
    return header, payload


def _sync_buttons(env):
    for button in env.scene.buttons:
        button.prev_is_pressed = bool(button._is_pressed)


def _boot(state):
    if state["env"] is not None:
        raise RuntimeError("worker already booted")
    held_exit = sys.exit

    def _refuse(code=0):
        raise RuntimeError(f"sys.exit({code}) during env build")

    sys.exit = _refuse
    try:
        env, effective, tasks = build_env(BACKEND)
    finally:
        sys.exit = held_exit
    state["env"] = env
    state["tasks"] = tasks
    state["effective"] = _freeze(effective)
    if int(env.cid) != 0:
        raise RuntimeError(f"client id is {env.cid}")
    env.reset()
    _sync_buttons(env)
    obs = env.get_obs()
    gl_strings = _gl_strings()
    header, payload = _header(state, True, rgb_obs=obs["rgb_obs"])
    names, links, joints = _link_maps(env.cid)
    _overlay_scene_names(env, names)
    state_obs = env.get_state_obs()
    sample = env_command(np.array([0.2, -0.1, 0.0, 0.0, 0.0, 0.0, 0.4], dtype=np.float64))
    if sample.dtype != np.float32 or sample.tobytes() != env_command(sample).tobytes():
        raise RuntimeError("float32 entry is not idempotent")
    header.update(
        {
            "backend": BACKEND,
            "effective": state["effective"],
            "other_clients": _other_clients(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "plugins": list(PLUGIN_LOG),
            "gl": gl_strings,
            "fixed_links": _catalog(env),
            "scales": {
                "max_rel_pos": float(env.robot.max_rel_pos),
                "max_rel_orn": float(env.robot.max_rel_orn),
                "magic_pos": float(env.robot.magic_scaling_factor_pos),
                "magic_orn": float(env.robot.magic_scaling_factor_orn),
            },
            "float32_entry": True,
            "warm_starting_factor": (header["physics"].get("engine") or {}).get("warmStartingFactor"),
            "robot_b64": pack_f64(state_obs["robot_obs"]),
            "scene_b64": pack_f64(state_obs["scene_obs"]),
            "link_identity": _link_identity(names, links, joints),
            "lp_num_threads": os.environ.get("LP_NUM_THREADS"),
        }
    )
    return header, payload


def _reset(state, cmd):
    from skill_handoff_3d.env_action import unpack_f64

    robot = unpack_f64(cmd["robot_b64"])
    scene = unpack_f64(cmd["scene_b64"])
    state["env"].reset(robot_obs=np.array(robot, copy=True), scene_obs=np.array(scene, copy=True))
    _sync_buttons(state["env"])
    state["task"] = None
    state["lang_text"] = None
    state["start_info"] = None
    return _header(state, False)


def _place_red(state):
    env = state["env"]
    block = next(obj for obj in env.scene.movable_objects if obj.name == "block_red")
    _pos, orn = p.getBasePositionAndOrientation(block.uid, physicsClientId=env.cid)
    p.resetBasePositionAndOrientation(block.uid, [0.12, -0.10, 0.48], orn, physicsClientId=env.cid)
    p.resetBaseVelocity(block.uid, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=env.cid)
    return _header(state, False)


def _begin_task(state, cmd):
    state["task"] = str(cmd["task"])
    lang = cmd.get("lang_text")
    state["lang_text"] = None if lang is None else str(lang)
    state["start_info"] = state["env"].get_info()
    return _header(state, False)


def _apply_physics(env, actual):
    """Apply one control command with Bullet stepping, without camera render."""
    if env.use_vr:
        raise RuntimeError("physics-only step is not supported in VR mode")
    env.robot.apply_action(actual)
    for _ in range(env.action_repeat):
        env.p.stepSimulation(physicsClientId=env.cid)
    env.scene.step()


def _step(state, cmd):
    requested = [int(item) for item in cmd["bits"]]
    command = command_from_bits(requested)
    actual = np.ascontiguousarray(command, dtype=np.float32)
    if actual.view(np.uint32).tolist() != requested:
        raise RuntimeError("float32 entry changed the command bits before env.step")
    before = actual.tobytes()
    skip_render = bool(cmd.get("skip_render", False))
    include = bool(cmd.get("include_images", True)) and not skip_render
    if skip_render:
        _apply_physics(state["env"], actual)
        if actual.tobytes() != before:
            raise RuntimeError("physics-only step mutated the float32 command buffer")
        return _header(state, False, rgb_obs=None, command=command)
    raw, _reward, _done, _info = state["env"].step(actual)
    if actual.tobytes() != before:
        raise RuntimeError("env.step mutated the float32 command buffer")
    rgb = raw["rgb_obs"] if include else None
    return _header(state, include, rgb_obs=rgb, command=command)


def _handle(state, cmd):
    op = cmd.get("op")
    if op == "boot":
        if cmd.get("backend") != BACKEND:
            raise RuntimeError(f"boot backend {cmd.get('backend')} != process backend {BACKEND}")
        return _boot(state)
    if state["env"] is None:
        raise RuntimeError(f"{op} before boot")
    if op == "reset":
        return _reset(state, cmd)
    if op == "place_red":
        return _place_red(state)
    if op == "begin_task":
        return _begin_task(state, cmd)
    if op == "observe":
        return _header(state, bool(cmd.get("include_images", True)))
    if op == "rng":
        return {"ok": True, "env_rng": pack_np_random(state["env"].np_random), "scene_rng": pack_np_random(state["env"].scene.np_random)}, b""
    if op == "restore_rng":
        apply_np_random(state["env"].np_random, cmd.get("env"))
        apply_np_random(state["env"].scene.np_random, cmd.get("scene"))
        return {"ok": True}, b""
    if op == "step":
        return _step(state, cmd)
    if op == "shutdown":
        return {"ok": True, "shutdown": True}, b""
    raise RuntimeError(f"unknown op {op}")


def main():
    state = {"env": None, "tasks": None, "effective": None, "task": None, "lang_text": None, "start_info": None}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            os._exit(0)
        try:
            cmd = json.loads(line)
            header, payload = _handle(state, cmd)
            _send(header, payload)
            if cmd.get("op") == "shutdown":
                os._exit(0)
        except Exception as exc:
            try:
                _send({"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})
            except Exception:
                pass
            os._exit(1)


if __name__ == "__main__":
    main()
