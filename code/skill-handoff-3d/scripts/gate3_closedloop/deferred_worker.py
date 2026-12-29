"""Gate 3 protocol adapter with deferred, child-local Oracle evaluation.

The adapter imports the established CALVIN worker implementation but does not
use its request handler or header sender. It reuses only environment boot,
reset, action conversion, physics stepping and observation/render helpers.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

# The original worker is imported as an implementation library. Running this
# adapter as __main__ ensures its normal protocol loop is never entered.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bullet_worker as base
from gate3_closedloop import oracle_guard

PUBLIC_FIELDS = frozenset({
    "ok", "backend", "effective", "other_clients", "cuda_visible_devices",
    "plugins", "gl", "fixed_links", "scales", "float32_entry",
    "warm_starting_factor", "link_identity", "lp_num_threads", "cid", "pid",
    "include_images", "static_shape", "gripper_shape", "static_nbytes",
    "rgb_sha256", "rgb_stats", "image_path", "public_obs", "command",
    "rgb", "deferred_evaluation",
})


def _filter_for_ipc(header: dict) -> dict:
    if not isinstance(header, dict) or not header.get("ok", False):
        raise RuntimeError("invalid worker response")
    leaked = set(header) - PUBLIC_FIELDS
    if leaked:
        raise RuntimeError("worker response contains non-public fields: " + ",".join(sorted(leaked)))
    return header


def install(worker, guard):
    handle, original_header = worker._handle, worker._header
    boot_active = False
    frames = []
    active = False
    finished = False
    elapsed = {"physics_only_s": 0., "render_step_s": 0., "n_physics_only": 0, "n_render": 0}

    def header(state, include_images, rgb_obs=None, command=None):
        payload = b""
        result = {"ok": True, "include_images": bool(include_images)}
        if command is not None:
            actual = np.ascontiguousarray(command, dtype=np.float32)
            result["command"] = dict(dtype="float32", shape=[7],
                bits=actual.view(np.uint32).tolist(),
                sha256=worker.command_sha256(actual))
            if active:
                # Only child-local info snapshots are retained for delayed truth.
                frames.append(copy.deepcopy(state["env"].get_info()))
        if include_images:
            if rgb_obs is None:
                rgb_obs = state["env"].get_obs()["rgb_obs"]
            payload, hashes, stats, static_shape, gripper_shape, nbytes = worker._images(rgb_obs)
            public, _private = worker._public_and_privileged(state)
            result.update(public_obs=public, rgb_sha256=hashes, rgb_stats=stats,
                          static_nbytes=nbytes, static_shape=static_shape,
                          gripper_shape=gripper_shape)
            result["rgb"] = True
        if not include_images:
            public, _private = worker._public_and_privileged(state)
            result["public_obs"] = public
        result["deferred_evaluation"] = True
        return _filter_for_ipc(result), payload

    def dispatch(state, cmd):
        nonlocal active, finished, boot_active
        if not isinstance(cmd, dict) or not isinstance(cmd.get("op"), str):
            raise RuntimeError("invalid request")
        op = cmd["op"]
        if op == "finish_subtask":
            if set(cmd) != {"op", "steps", "stop"}:
                raise RuntimeError("finish request has unexpected fields")
            n, stop = cmd["steps"], cmd["stop"]
            if (not active or finished or type(n) is not int or n != len(frames)
                    or not 0 < n <= 360 or stop not in ("handoff", "timeout")
                    or (stop == "timeout" and n != 360)):
                raise RuntimeError("unmatched evaluation or physical clock")
            active = False
            try:
                with guard.eval_only_oracle_context():
                    truth = [bool(state["tasks"].get_task_info_for_set(
                        state["start_info"], frame, {state["task"]})) for frame in frames]
            finally:
                frames.clear()
                finished = True
            return dict(ok=True, oracle_steps=truth, online_reads=guard.online_reads(),
                        timing=elapsed.copy()), b""
        if op == "begin_task" and (active or frames):
            raise RuntimeError("previous subtask has not ended")
        if op in ("step", "observe") and not active:
            raise RuntimeError("no active subtask")
        if op not in ("boot", "reset", "begin_task", "step", "observe", "shutdown"):
            raise RuntimeError("unsupported operation")
        started = __import__("time").perf_counter()
        if op == "boot":
            # Original boot constructs the environment and calls its full header,
            # including private state. It stays inside this process and is never
            # sent. Mark ready before using the Gate 3 public header.
            boot_active = True
            try:
                result, payload = handle(state, cmd)
            finally:
                boot_active = False
            state["gate3_ready"] = True
            state["tasks"] = guard.OracleGuard(state["tasks"])
            safe = {k: result[k] for k in PUBLIC_FIELDS if k in result}
            safe["deferred_evaluation"] = True
            return safe, payload
        if op == "begin_task":
            if set(cmd) - {"op", "task", "lang_text"} or "task" not in cmd:
                raise RuntimeError("invalid begin_task request")
            if finished:
                frames.clear()
                finished = False
            # Set identity first, then construct start_info without invoking the
            # legacy header or any task oracle method.
            state["task"] = str(cmd["task"])
            state["lang_text"] = None if cmd.get("lang_text") is None else str(cmd["lang_text"])
            state["start_info"] = copy.deepcopy(state["env"].get_info())
            active = True
            public, _private = worker._public_and_privileged(state)
            result = {"ok": True, "public_obs": public, "deferred_evaluation": True}
            return _filter_for_ipc(result), b""
        if op == "reset":
            if active or frames:
                raise RuntimeError("cannot reset during active subtask")
            if set(cmd) != {"op", "robot_b64", "scene_b64"}:
                raise RuntimeError("invalid reset request")
            # Reset implementation is reused directly. Do not call legacy _header.
            from skill_handoff_3d.env_action import unpack_f64
            robot = unpack_f64(cmd["robot_b64"])
            scene = unpack_f64(cmd["scene_b64"])
            state["env"].reset(robot_obs=np.array(robot, copy=True), scene_obs=np.array(scene, copy=True))
            worker._sync_buttons(state["env"])
            state["task"] = state["lang_text"] = state["start_info"] = None
            public, _private = worker._public_and_privileged(state)
            return _filter_for_ipc({"ok": True, "public_obs": public,
                                    "deferred_evaluation": True}), b""
        if op == "step":
            if set(cmd) - {"op", "bits", "include_images", "skip_render"} or "bits" not in cmd:
                raise RuntimeError("invalid step request")
            # Match established command conversion and physical stepping, while
            # bypassing the legacy response header that evaluates Oracle.
            requested = [int(item) for item in cmd["bits"]]
            command = worker.command_from_bits(requested)
            actual = np.ascontiguousarray(command, dtype=np.float32)
            if actual.view(np.uint32).tolist() != requested:
                raise RuntimeError("float32 entry changed the command bits")
            before = actual.tobytes()
            skip = bool(cmd.get("skip_render", False))
            include = bool(cmd.get("include_images", True)) and not skip
            if skip:
                worker._apply_physics(state["env"], actual)
                rgb_obs = None
            else:
                raw, _reward, _done, _info = state["env"].step(actual)
                rgb_obs = raw["rgb_obs"] if include else None
            if actual.tobytes() != before:
                raise RuntimeError("environment mutated the command buffer")
            result, payload = header(state, include, rgb_obs, command)
        elif op == "observe":
            rgb_obs = state["env"].get_obs()["rgb_obs"] if cmd.get("include_images", True) else None
            return header(state, bool(cmd.get("include_images", True)), rgb_obs)
        else:
            return {"ok": True, "shutdown": op == "shutdown"}, b""
        if op == "step":
            elapsed["physics_only_s" if skip else "render_step_s"] += __import__("time").perf_counter() - started
            elapsed["n_physics_only" if skip else "n_render"] += 1
        return _filter_for_ipc(result), payload

    def wrapped_header(state, include_images, rgb_obs=None, command=None):
        if boot_active:
            return original_header(state, include_images, rgb_obs, command)
        return header(state, include_images, rgb_obs, command)

    worker._handle = dispatch
    worker._header = wrapped_header


def main():
    # Importing bullet_worker above performs no environment construction.
    worker = base
    install(worker, oracle_guard)
    state = {"env": None, "tasks": None, "effective": None, "task": None,
             "lang_text": None, "start_info": None}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            os._exit(0)
        try:
            cmd = json.loads(line)
            response, payload = worker._handle(state, cmd)
            # Final allowlist check at the IPC boundary, after response creation.
            if cmd.get("op") != "finish_subtask":
                response = _filter_for_ipc(response)
            worker._send(response, payload)
            if cmd.get("op") == "shutdown":
                os._exit(0)
        except Exception as exc:
            try:
                worker._send({"ok": False, "error": f"{type(exc).__name__}: {exc}",
                              "trace": traceback.format_exc()}, b"")
            except Exception:
                pass
            os._exit(1)


if __name__ == "__main__":
    main()
