#!/usr/bin/env python3
"""Paired DIRECT vs Mesa Surfaceless EGL evaluation for 11 Gate-Dev chains.

The parent holds FLOWER and never imports PyBullet. Every chain, backend,
seed, and replay is a fresh worker process whose only physics client is
client 0. CPU rendering is either PyBullet's TinyRenderer or Mesa llvmpipe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np

from skill_handoff_3d.env_action import command_bits, command_from_bits, env_command, pack_f64, relative_command
from skill_handoff_3d.replay_metrics import _continuous, _first_true, _logic_reasons
from skill_handoff_3d.scene_objects import SCENE_BLOCKS
from skill_handoff_3d.worker_session import WorkerSession

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
REPO = Path("/home/songhaoxuan/embodied-nav")
AUDITS = ROOT / "outputs" / "audits"
PRECHECK_PATH = AUDITS / "mesa_pair_cpu_precheck.json"
OUT_DIR = AUDITS / "mesa_direct_11"
JSONL_PATH = OUT_DIR / "chains.jsonl"
SUMMARY_PATH = OUT_DIR / "summary.json"
MANIFEST = ROOT / "outputs" / "manifests" / "gate_dev.json"
REF24 = ROOT / "outputs" / "smoke" / "ref24_direct_summary.json"
GATE_SHA = "70f9efa3910272b2aaa60beed5bad586f8dfbc3a1fba81b5656cd73691d7c5e1"
EP_LEN = 360
ORDER = (0, 1, 3, 5, 9, 12, 13, 17, 19, 20, 23)
PLACE_FAIL = {1, 3, 13, 19, 20}
PLACE_CONTROL = {5, 9, 17}
ROTATE_TASK = {
    0: "rotate_pink_block_right",
    12: "rotate_pink_block_right",
    23: "rotate_pink_block_left",
    9: "rotate_red_block_right",
}
ROTATE_FAIL = {0, 12}
ROTATE_CONTROL = {23, 9}
STATIC_SHAPE = (200, 200, 3)
GRIPPER_SHAPE = (84, 84, 3)

from audit_branch_replay import DETERMINISTIC_WARNINGS, _enable_deterministic, append_jsonl, holders, write_json, write_png
from smoke_flower_calvin import reference_chains


def manifest_ok() -> str:
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if digest != GATE_SHA:
        raise RuntimeError(f"gate_dev.json hash is {digest}")
    return digest


def code_dirty():
    text = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True)
    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    bad = []
    for line in text.splitlines():
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip().strip('"')
        if path.startswith("code/skill-handoff-3d/logs/") or path.startswith("logs/"):
            continue
        bad.append(line)
    return revision, bad


def holder_pids():
    found = []
    for item in holders():
        if "hold_gpu.py" in item["cmdline"]:
            found.append(int(item["pid"]))
    return tuple(sorted(found))


def gpu_row():
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--id=2", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"error": str(exc)}
    used, free = [int(part.strip()) for part in text.split(",")]
    return {"used_mib": used, "free_mib": free}


def chain_state(chain):
    from flower.evaluation.utils import get_env_state_for_initial_condition
    from skill_handoff_3d.initial_condition import OFFICIAL_KEY_ORDER, rebuild_initial_condition

    condition = rebuild_initial_condition(chain["initial_condition"])
    if list(condition) != OFFICIAL_KEY_ORDER:
        raise RuntimeError(f"initial condition order {list(condition)}")
    robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
    return pack_f64(np.array(robot_obs, dtype=np.float64, copy=True)), pack_f64(
        np.array(scene_obs, dtype=np.float64, copy=True)
    )


def worker_card(session) -> dict:
    boot = session.boot or {}
    proc = session.proc
    return {
        "pid": None if proc is None else int(proc.pid),
        "cid": boot.get("cid"),
        "backend": boot.get("backend"),
        "plugins": boot.get("plugins"),
        "gl": boot.get("gl"),
        "image_path": boot.get("image_path"),
        "lp_num_threads": boot.get("lp_num_threads"),
        "other_clients": boot.get("other_clients"),
        "link_identity": boot.get("link_identity"),
        "logical_parts": boot.get("logical_parts"),
        "cuda_visible_devices": boot.get("cuda_visible_devices"),
    }


def shutdown(session, card: dict) -> dict:
    proc = session.proc
    session.close()
    card["exit"] = None if proc is None else proc.returncode
    card.pop("link_identity", None)
    card.pop("logical_parts", None)
    return card


def open_worker(backend: str, threads):
    extra = {}
    if backend == "mesa_surfaceless_egl" and threads not in (None, "", "default"):
        extra["LP_NUM_THREADS"] = str(threads)
    session = WorkerSession(backend, extra_env=extra)
    return session, worker_card(session)


def link_assertion(identity, logical) -> list:
    reasons = []
    wanted = {"plank_link": "base__plank", "drawer_link": "base__drawer"}
    found = {name: [] for name in wanted}
    for row in identity or []:
        if row.get("link_name") in wanted:
            found[row["link_name"]].append(row)
    for link_name, joint_name in wanted.items():
        rows = found[link_name]
        if len(rows) != 1:
            reasons.append(f"{link_name}_count_{len(rows)}")
            continue
        row = rows[0]
        if row.get("body_name") != "table" or row.get("joint_name") != joint_name:
            reasons.append(f"{link_name}->{row.get('body_name')}/{row.get('joint_name')}")
    names = {row.get("name") for row in logical or []}
    if "led" not in names or "lightbulb" not in names:
        reasons.append(f"logical_parts={sorted(names)}")
    for row in logical or []:
        if row.get("body_name") != "table":
            reasons.append(f"logical_{row.get('name')}_body={row.get('body_name')}")
    return reasons


def sensible(image, shape) -> bool:
    array = np.asarray(image)
    return list(array.shape) == list(shape) and int(array.size) > 0 and int(array.max()) > 10 and float(array.std()) > 1.0


def channel_metrics(left, right) -> dict:
    first = np.asarray(left)
    second = np.asarray(right)
    if first.shape != second.shape or first.size == 0 or first.ndim != 3:
        return {"empty": True, "mae": [None, None, None], "mae_mean": None, "obvious": False, "sensible": False}
    diff = np.abs(first.astype(np.int16) - second.astype(np.int16))
    mae = [float(diff[:, :, channel].mean()) for channel in range(3)]
    p99 = [float(np.percentile(diff[:, :, channel], 99)) for channel in range(3)]
    frac = [float(np.mean(diff[:, :, channel] > 2)) for channel in range(3)]
    max_frac = float(np.mean(diff.max(axis=2) > 2))
    gray = float(diff.mean())
    return {
        "empty": False,
        "shape": list(first.shape),
        "mae": mae,
        "mae_mean": float(np.mean(mae)),
        "p99": p99,
        "frac_gt2": frac,
        "frac_gt2_max": max_frac,
        "obvious": bool(gray > 0.5 or max(p99) > 2.0 or max_frac > 0.001),
        "sensible": bool(sensible(first, first.shape) and sensible(second, second.shape)),
        "std": [float(first.std()), float(second.std())],
    }


def frames_equal(left, right) -> bool:
    if len(left) != len(right):
        return False
    for one, other in zip(left, right):
        for key in ("rgb_static", "rgb_gripper"):
            if not np.array_equal(one[key], other[key]):
                return False
    return True


def copy_rgb(rgb) -> dict:
    return {key: np.array(rgb[key], dtype=np.uint8, copy=True) for key in ("rgb_static", "rgb_gripper")}


def drop_rgb(obs) -> dict:
    kept = dict(obs)
    kept.pop("rgb", None)
    return kept


def tape_sha256(steps) -> str:
    raw = b"".join(np.ascontiguousarray(command_from_bits(step["command"]["bits"]), dtype=np.float32).tobytes() for step in steps)
    return hashlib.sha256(raw).hexdigest()


def slim_step(obs) -> dict:
    physics = obs["physics"]
    return {
        "subtask_idx": obs.get("subtask_idx"),
        "step": obs.get("step"),
        "bits": obs["command"]["bits"],
        "oracle": bool(obs["oracle"]),
        "gripper": int(obs["logic"]["gripper"]),
        "contacts": obs["contacts"],
        "support_contacts": obs["support_contacts"],
        "joint_pos": physics["joint_pos"],
        "ee_pos": physics["ee_pos"],
        "ee_orn": physics["ee_orn"],
        "blocks": {
            name: {"pos": physics["blocks"][name]["pos"], "orn": physics["blocks"][name]["orn"]}
            for name in SCENE_BLOCKS
        },
        "table_links": {
            name: {"body_name": link["body_name"], "joint_name": link["joint_name"], "pos": link["pos"]}
            for name, link in (obs.get("table_links") or {}).items()
        },
        "image_path": obs.get("image_path"),
        "noise": obs.get("noise"),
    }


def start_marker(obs, task, index) -> dict:
    payload = {
        "task": task,
        "subtask_idx": index,
        "blocks": {name: obs["physics"]["blocks"][name] for name in SCENE_BLOCKS},
        "logic": obs["logic"],
        "table_links": obs.get("table_links"),
        "contacts": obs["contacts"],
        "support_contacts": obs["support_contacts"],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return {"task": task, "subtask_idx": index, "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(), "state": payload}


RGBA_NOTE_MEANING = "视觉形状 RGBA 元数据差异（getVisualShapeData()[7]）"


def _rgba_note(by_light) -> dict:
    return {"meaning": RGBA_NOTE_MEANING, "by_light": by_light}


def _state_logic(current, reference):
    """Separate simulator logic from visual-shape RGBA metadata.

    The RGBA values come from getVisualShapeData()[7]. They are not camera pixels.
    """
    reasons = []
    rgba = {}
    for item in _logic_reasons(current, reference):
        if item.endswith(" rgba"):
            name = item.split()[1]
            saved = reference["logic"]["lights"][name]
            live = current["logic"]["lights"][name]
            rgba[name] = {"reference": saved.get("rgba"), "candidate": live.get("rgba")}
        else:
            reasons.append(item)
    return reasons, rgba


def physics_gate(reference_entry, candidate_entry, reference_steps, candidate_steps) -> dict:
    reasons = []
    t0 = _continuous(candidate_entry, reference_entry, "t0")
    logic0, rgba0 = _state_logic(candidate_entry, reference_entry)
    if not t0["passed"]:
        reasons.append("t0")
    if logic0:
        reasons.append("t0_logic")
    maximum = {key: float(value) for key, value in t0.items() if key != "passed"}
    first = None
    rgba_steps = 1 if rgba0 else 0
    if len(reference_steps) != len(candidate_steps):
        reasons.append("length")
    count = min(len(reference_steps), len(candidate_steps))
    for index in range(count):
        ref = reference_steps[index]
        live = candidate_steps[index]
        if list(ref["command"]["bits"]) != list(live["command"]["bits"]):
            reasons.append("action_bits")
            if first is None:
                first = {"step": index, "kind": "action_bits"}
        traj = _continuous(live, ref, "traj")
        for key, value in traj.items():
            if key == "passed":
                continue
            maximum[key] = max(float(maximum.get(key, 0.0)), float(value))
        logic, rgba = _state_logic(live, ref)
        if rgba:
            rgba_steps += 1
        if not traj["passed"] or logic:
            if first is None:
                first = {
                    "step": index,
                    "kind": "logic" if traj["passed"] else "traj",
                    "logic": logic,
                    "joint_pos": traj["joint_pos"],
                    "ee_pos": traj["ee_pos"],
                    "block_pos": traj["block_pos"],
                }
            if not traj["passed"]:
                reasons.append("traj")
            if logic:
                reasons.append("logic")
    ref_success = first_successes(reference_steps[:count])
    live_success = first_successes(candidate_steps[:count])
    if ref_success != live_success:
        reasons.append("first_success")
    return {
        "passed": not reasons and len(reference_steps) == len(candidate_steps),
        "reasons": sorted(set(reasons)),
        "max": maximum,
        "first": first,
        "t0_logic": logic0,
        "rgba_note": _rgba_note(rgba0),
        "rgba_mismatch_steps": rgba_steps,
        "first_success": {"reference": ref_success, "candidate": live_success},
        "n_steps": len(candidate_steps),
    }


def first_successes(steps) -> dict:
    grouped = {}
    for step in steps:
        grouped.setdefault(int(step["subtask_idx"]), []).append(bool(step["oracle"]))
    return {str(index): _first_true(flags) for index, flags in sorted(grouped.items())}


def empty_rgb():
    return {
        camera: {"mae_sum": [0.0, 0.0, 0.0], "p99_max": [0.0, 0.0, 0.0], "frac_sum": [0.0, 0.0, 0.0], "n": 0}
        for camera in ("rgb_static", "rgb_gripper")
    }


def fold_rgb(bucket, metrics) -> None:
    slot = bucket[metrics["camera"]]
    slot["n"] += 1
    for channel in range(3):
        slot["mae_sum"][channel] += metrics["mae"][channel]
        slot["p99_max"][channel] = max(slot["p99_max"][channel], metrics["p99"][channel])
        slot["frac_sum"][channel] += metrics["frac_gt2"][channel]


def rgb_summary(bucket) -> dict:
    out = {}
    for camera, slot in bucket.items():
        count = max(int(slot["n"]), 1)
        out[camera] = {
            "n": int(slot["n"]),
            "mae": [value / count for value in slot["mae_sum"]],
            "p99_max": list(slot["p99_max"]),
            "frac_gt2_mean": [value / count for value in slot["frac_sum"]],
        }
    return out


def save_pair(folder: Path, tag: str, direct_rgb, mesa_rgb) -> dict:
    paths = {}
    for camera, key in (("static", "rgb_static"), ("gripper", "rgb_gripper")):
        direct_path = folder / f"{tag}_{camera}_direct.png"
        mesa_path = folder / f"{tag}_{camera}_mesa.png"
        write_png(direct_path, direct_rgb[key])
        write_png(mesa_path, mesa_rgb[key])
        paths[f"{tag}_{camera}_direct"] = str(direct_path.relative_to(ROOT))
        paths[f"{tag}_{camera}_mesa"] = str(mesa_path.relative_to(ROOT))
    return paths


def yaw_of(orn) -> float:
    x_value, y_value, z_value, w_value = [float(item) for item in orn]
    return math.atan2(2.0 * (w_value * z_value + x_value * y_value), 1.0 - 2.0 * (y_value * y_value + z_value * z_value))


def wrap_angle(delta: float) -> float:
    return (delta + math.pi) % (2.0 * math.pi) - math.pi


def target_block(task: str, predecessor: str) -> str:
    source = predecessor if task == "place_in_slider" else task
    for color in ("pink", "blue", "red"):
        if color in source:
            return f"block_{color}"
    raise RuntimeError(f"no block color in {task} / {predecessor}")


def pose_of(obs, block: str) -> dict:
    pos = [float(value) for value in obs["physics"]["blocks"][block]["pos"]]
    orn = [float(value) for value in obs["physics"]["blocks"][block]["orn"]]
    plank = obs["table_links"]["plank_link"]["pos"]
    return {
        "pos": pos,
        "orn": orn,
        "yaw": yaw_of(orn),
        "rel_plank": [pos[index] - float(plank[index]) for index in range(3)],
    }


def finger_names(obs, block: str) -> list:
    found = []
    for row in obs.get("contacts") or []:
        if row.get("body_name") == block and "finger" in str(row.get("robot_link_name") or ""):
            found.append(row.get("robot_link_name"))
    return sorted(set(found))


def support_flags(obs, block: str) -> dict:
    plank = False
    table = False
    for row in obs.get("support_contacts") or []:
        if row.get("body_name") != block or row.get("other_body") != "table":
            continue
        table = True
        if row.get("other_link") == "plank_link":
            plank = True
    return {"fingers": finger_names(obs, block), "table": table, "plank_link": plank}


def diagnose(task: str, predecessor: str, entry, steps) -> dict:
    """Release is the first open after the fingers touch the block, not the initial open."""
    block = target_block(task, predecessor)
    grippers = [int(entry["logic"]["gripper"])] + [int(step["logic"]["gripper"]) for step in steps]
    first_contact = None
    release = None
    touched = False
    for index, step in enumerate(steps):
        if finger_names(step, block):
            if first_contact is None:
                first_contact = index
            touched = True
        if touched and grippers[index] == -1 and grippers[index + 1] == 1 and release is None:
            release = index
    final = steps[-1] if steps else entry
    if release is not None:
        release_obs = steps[release]
        kind = "open_after_contact"
    elif steps and bool(steps[-1].get("oracle")):
        release_obs = final
        release = len(steps) - 1
        kind = "success_step"
    else:
        release_obs = final
        kind = "final_step"
    entry_pose = pose_of(entry, block)
    release_pose = pose_of(release_obs, block)
    final_pose = pose_of(final, block)
    return {
        "block": block,
        "predecessor": predecessor,
        "entry": {**entry_pose, "support": support_flags(entry, block), "gripper": int(entry["logic"]["gripper"])},
        "release": {
            "step": release,
            "kind": kind,
            **release_pose,
            "support": support_flags(release_obs, block),
            "gripper": int(release_obs["logic"]["gripper"]),
        },
        "final": {**final_pose, "support": support_flags(final, block), "gripper": int(final["logic"]["gripper"])},
        "signed_yaw_delta": wrap_angle(final_pose["yaw"] - entry_pose["yaw"]),
        "first_finger_contact_step": first_contact,
        "gripper_open_steps": int(sum(value == 1 for value in grippers[1:])),
        "gripper_close_steps": int(sum(value == -1 for value in grippers[1:])),
        "gripper_transitions": int(sum(left != right for left, right in zip(grippers, grippers[1:]))),
    }


def seed_chunk(seed: int, chain_id: str, subtask_idx: int, chunk_idx: int) -> dict:
    import torch

    material = f"{seed}|{chain_id}|{subtask_idx}|{chunk_idx}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    value = int(digest[:16], 16) % (2**31 - 1)
    torch.manual_seed(value)
    cuda_hash = None
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
        cuda_hash = hashlib.sha256(torch.cuda.get_rng_state().detach().cpu().numpy().tobytes()).hexdigest()
    cpu_hash = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    return {
        "material": material,
        "material_sha256": digest,
        "torch_seed": int(value),
        "cpu_rng_sha256": cpu_hash,
        "cuda_rng_sha256": cuda_hash,
        "subtask_idx": int(subtask_idx),
        "chunk_idx": int(chunk_idx),
    }


def policy_step(model, preprocess, annotations, obs, task, seed, chain_id, subtask_idx, chunk_idx):
    import torch

    noise = None
    if int(model.rollout_step_counter) % int(model.multistep) == 0:
        noise = seed_chunk(seed, chain_id, subtask_idx, chunk_idx)
        chunk_idx += 1
    action = model.step(preprocess(obs["rgb"]), {"lang_text": annotations[task][0]})
    values = action.detach().float().cpu().numpy().reshape(-1)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise RuntimeError(f"non-finite action on {task}")
    return values, noise, chunk_idx


def run_skill(session, model, preprocess, annotations, chain_id, seed, subtask_idx, task, entry):
    import torch

    with torch.inference_mode():
        model.reset()
        if int(model.rollout_step_counter) != 0 or int(model.multistep) != 10:
            raise RuntimeError(f"policy chunk state {model.rollout_step_counter} / {model.multistep}")
        obs = entry
        steps = []
        noises = []
        chunk_idx = 0
        success = False
        reason = None
        for step_index in range(EP_LEN):
            values, noise, chunk_idx = policy_step(
                model, preprocess, annotations, obs, task, seed, chain_id, subtask_idx, chunk_idx
            )
            if noise is not None:
                noises.append(noise)
            command = env_command(values)
            obs = session.step(command, include_images=True, timeout=300)
            obs["subtask_idx"] = subtask_idx
            obs["step"] = step_index
            obs["noise"] = noise
            steps.append(obs)
            if bool(obs["oracle"]):
                success = True
                break
            if (step_index + 1) % 60 == 0:
                print(f"skill_progress {task} steps={step_index + 1}", flush=True)
        if not success and reason is None:
            reason = "timeout_360"
    return {"success": success, "reason": reason, "steps": steps, "noises": noises, "n_steps": len(steps)}


def natural_rollout(session, robot, scene, model, preprocess, annotations, chain, seed):
    session.reset(robot, scene)
    chain_entry = session.observe(True)
    events = []
    steps = []
    starts = []
    tasks = []
    completed = 0
    for subtask_idx, name in enumerate(chain["sequence"]):
        session.begin_task(name)
        start = session.observe(True)
        starts.append(start)
        events.append({"op": "begin_task", "task": name, "subtask_idx": subtask_idx})
        print(f"chain {chain['chain_id'][:8]} seed {seed} subtask_start {name}", flush=True)
        result = run_skill(session, model, preprocess, annotations, chain["chain_id"], seed, subtask_idx, name, start)
        for step in result["steps"]:
            events.append(
                {
                    "op": "step",
                    "bits": step["command"]["bits"],
                    "subtask_idx": subtask_idx,
                    "step": step["step"],
                }
            )
        steps.extend(result["steps"])
        tasks.append(
            {
                "name": name,
                "index": subtask_idx,
                "success": result["success"],
                "reason": result["reason"],
                "n_steps": result["n_steps"],
                "noises": result["noises"],
                "first_success_step": _first_true([bool(step["oracle"]) for step in result["steps"]]),
            }
        )
        print(f"subtask_end {name} success={result['success']} steps={result['n_steps']}", flush=True)
        if result["success"]:
            completed += 1
        else:
            break
    return {
        "entry": chain_entry,
        "starts": starts,
        "steps": steps,
        "events": events,
        "tasks": tasks,
        "completed_prefix": completed,
    }


def replay_tape(session, robot, scene, events, keep_frames: bool):
    session.reset(robot, scene)
    entry = session.observe(True, timeout=300)
    frames = [copy_rgb(entry["rgb"])] if keep_frames else None
    steps = []
    for event in events:
        if event["op"] == "begin_task":
            session.begin_task(event["task"])
            continue
        obs = session.step_bits(event["bits"], include_images=keep_frames, timeout=300)
        obs["subtask_idx"] = event["subtask_idx"]
        obs["step"] = event["step"]
        if keep_frames:
            frames.append(copy_rgb(obs["rgb"]))
        obs.pop("rgb", None)
        steps.append(obs)
    return entry, steps, frames


def compare_frames(direct_frames, mesa_frames):
    bucket = empty_rgb()
    first = None
    entry = None
    last = None
    count = min(len(direct_frames), len(mesa_frames))
    for index in range(count):
        metrics = {}
        obvious = False
        for camera in ("rgb_static", "rgb_gripper"):
            item = channel_metrics(direct_frames[index][camera], mesa_frames[index][camera])
            item["camera"] = camera
            metrics[camera] = item
            if not item["empty"]:
                fold_rgb(bucket, item)
            obvious = obvious or bool(item.get("obvious"))
        if index == 0:
            entry = metrics
        last = metrics
        if obvious and first is None:
            first = index
    return rgb_summary(bucket), entry, last, first, count


def targets_for(index: int, sequence) -> list:
    rows = []
    if index in PLACE_FAIL or index in PLACE_CONTROL:
        position = sequence.index("place_in_slider")
        predecessor = sequence[position - 1]
        if index in PLACE_FAIL and "table" not in predecessor:
            raise RuntimeError(f"chain {index} place predecessor {predecessor}")
        if index in PLACE_CONTROL and "slider" not in predecessor:
            raise RuntimeError(f"chain {index} place control predecessor {predecessor}")
        rows.append(
            {
                "family": "place",
                "task": "place_in_slider",
                "index": position,
                "predecessor": predecessor,
                "role": "historical_failure" if index in PLACE_FAIL else "success_control",
                "stratum": predecessor,
            }
        )
    if index in ROTATE_TASK:
        task = ROTATE_TASK[index]
        position = sequence.index(task)
        predecessor = None if position == 0 else sequence[position - 1]
        rows.append(
            {
                "family": "rotate",
                "task": task,
                "index": position,
                "predecessor": predecessor,
                "role": "historical_failure" if index in ROTATE_FAIL else "success_control",
                "stratum": predecessor,
            }
        )
    if not rows:
        raise RuntimeError(f"chain {index} has no paired target")
    return rows


def historical_label(record, task_index: int) -> str:
    prefix = int(record["completed_prefix"])
    if task_index < prefix:
        return "success"
    if task_index == prefix:
        return "failure"
    return "not_reached"


def mode_a_rows(sequence, direct_tasks, mesa_tasks) -> list:
    rows = []
    direct_stop = next((task["reason"] for task in direct_tasks if not task["success"]), None)
    mesa_stop = next((task["reason"] for task in mesa_tasks if not task["success"]), None)
    for index, name in enumerate(sequence):
        direct = direct_tasks[index] if index < len(direct_tasks) else None
        mesa = mesa_tasks[index] if index < len(mesa_tasks) else None
        if direct is None or mesa is None:
            reason = direct_stop if direct is None else mesa_stop
            side = "direct" if direct is None else "mesa"
            rows.append(
                {
                    "name": name,
                    "index": index,
                    "paired": "not_reached",
                    "reason": f"{side}_stopped:{reason}",
                    "direct_success": None if direct is None else direct["success"],
                    "mesa_success": None if mesa is None else mesa["success"],
                    "direct_reason": None if direct is None else direct["reason"],
                    "mesa_reason": None if mesa is None else mesa["reason"],
                }
            )
            continue
        paired = "agree" if bool(direct["success"]) == bool(mesa["success"]) else "outcome_differs"
        rows.append(
            {
                "name": name,
                "index": index,
                "paired": paired,
                "reason": None if paired == "agree" else "full_chain_outcome_differs",
                "direct_success": direct["success"],
                "mesa_success": mesa["success"],
                "direct_reason": direct["reason"],
                "mesa_reason": mesa["reason"],
            }
        )
    return rows


def prefix_events(events, target_index: int) -> list:
    return [event for event in events if int(event["subtask_idx"]) < int(target_index)]


def same_entry(reference, candidate) -> dict:
    traj = _continuous(candidate, reference, "traj")
    logic, rgba = _state_logic(candidate, reference)
    return {
        "same_entry": bool(traj["passed"] and not logic),
        "logic": logic,
        "rgba_note": _rgba_note(rgba),
        "joint_pos": traj["joint_pos"],
        "ee_pos": traj["ee_pos"],
        "ee_orn": traj["ee_orn"],
        "block_pos": traj["block_pos"],
        "block_orn": traj["block_orn"],
    }


def run_mode_b(backend, threads, robot, scene, events, model, preprocess, annotations, chain, seed, target, recorded_start):
    session, card = open_worker(backend, threads)
    try:
        if events:
            entry, _steps, _frames = replay_tape(session, robot, scene, events, keep_frames=False)
            del entry
        else:
            session.reset(robot, scene)
        session.begin_task(target["task"])
        start = session.observe(True, timeout=300)
        agreement = same_entry(recorded_start, start)
        result = run_skill(
            session,
            model,
            preprocess,
            annotations,
            chain["chain_id"],
            seed,
            target["index"],
            target["task"],
            start,
        )
        diagnosis = diagnose(target["task"], target["predecessor"] or "", start, result["steps"])
        return {
            "backend": backend,
            "worker": card,
            "same_entry": agreement,
            "success": result["success"],
            "reason": result["reason"],
            "n_steps": result["n_steps"],
            "noises": result["noises"],
            "diagnostics": diagnosis,
        }
    finally:
        shutdown(session, card)


def protocol_reasons(row) -> list:
    reasons = []
    if not row["fixed_direct"]["passed"]:
        reasons.append("direct_self_replay")
    if not row["fixed_mesa"]["passed"]:
        reasons.append("mesa_fixed_replay")
    for camera in ("rgb_static", "rgb_gripper"):
        entry = row["rgb"]["entry"][camera]
        if not entry or entry.get("empty") or not (entry.get("mae_mean") or 0) > 0:
            reasons.append(f"{camera}_mae_zero")
        if not entry or not entry.get("sensible"):
            reasons.append(f"{camera}_not_sensible")
    if row["rgb"]["direct_renderer"] != "ER_TINY_RENDERER":
        reasons.append("direct_renderer")
    if row["rgb"]["mesa_renderer"] != "ER_BULLET_HARDWARE_OPENGL":
        reasons.append("mesa_renderer")
    renderer = ((row["workers"]["mesa_replay"].get("gl") or {}).get("GL_RENDERER") or "")
    if "llvmpipe" not in renderer:
        reasons.append("mesa_gl")
    return reasons


def evaluate_chain(chain, index, seed, model, preprocess, annotations, threads, historical, fixed_action: bool):
    robot, scene = chain_state(chain)
    targets = targets_for(index, chain["sequence"])
    folder = OUT_DIR / f"chain_{index:02d}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    workers = {}
    session, card = open_worker("pybullet_direct", None)
    workers["direct_natural"] = card
    try:
        recorded = natural_rollout(session, robot, scene, model, preprocess, annotations, chain, seed)
    finally:
        shutdown(session, card)
    for obs in (recorded["entry"], *recorded["starts"], *recorded["steps"]):
        obs.pop("rgb", None)
    row = {
        "chain_index": index,
        "chain_id": chain["chain_id"],
        "seed": seed,
        "sequence": list(chain["sequence"]),
        "targets_declared": targets,
        "completed_prefix_direct": recorded["completed_prefix"],
        "direct_tasks": recorded["tasks"],
        "tape_sha256": tape_sha256(recorded["steps"]),
        "tape_n": len(recorded["steps"]),
        "command_bits": [list(step["command"]["bits"]) for step in recorded["steps"]],
        "boundaries": [start_marker(start, chain["sequence"][pos], pos) for pos, start in enumerate(recorded["starts"])],
        "workers": workers,
        "historical": {
            "completed_prefix": historical["completed_prefix"],
            "first_failure": None if not historical.get("first_failure") else historical["first_failure"].get("name"),
            "historical_seed": historical.get("seed"),
            "note": "24-chain DIRECT reference, listed separately from this paired seed",
        },
    }
    if fixed_action:
        direct_session, direct_card = open_worker("pybullet_direct", None)
        workers["direct_replay"] = direct_card
        try:
            direct_entry, direct_steps, direct_frames = replay_tape(
                direct_session, robot, scene, recorded["events"], keep_frames=True
            )
        finally:
            shutdown(direct_session, direct_card)
        row["fixed_direct"] = physics_gate(recorded["entry"], direct_entry, recorded["steps"], direct_steps)
        mesa_session, mesa_card = open_worker("mesa_surfaceless_egl", threads)
        workers["mesa_replay"] = mesa_card
        try:
            mesa_entry, mesa_steps, mesa_frames = replay_tape(
                mesa_session, robot, scene, recorded["events"], keep_frames=True
            )
        finally:
            shutdown(mesa_session, mesa_card)
        row["fixed_mesa"] = physics_gate(recorded["entry"], mesa_entry, recorded["steps"], mesa_steps)
        summary, entry_metrics, last_metrics, first, count = compare_frames(direct_frames, mesa_frames)
        pngs = save_pair(folder, "entry", direct_frames[0], mesa_frames[0])
        pngs.update(save_pair(folder, "final", direct_frames[count - 1], mesa_frames[count - 1]))
        if first not in (None, 0, count - 1):
            pngs.update(save_pair(folder, "diverge", direct_frames[first], mesa_frames[first]))
        row["rgb"] = {
            "summary": summary,
            "entry": entry_metrics,
            "final": last_metrics,
            "first_obvious_step": first,
            "n_frames": count,
            "pngs": pngs,
            "direct_renderer": (direct_entry.get("image_path") or {}).get("effective"),
            "mesa_renderer": (mesa_entry.get("image_path") or {}).get("effective"),
        }
        del direct_frames, mesa_frames, direct_steps, mesa_steps
        direct_entry.pop("rgb", None)
        mesa_entry.pop("rgb", None)
        row["protocol_reasons"] = protocol_reasons(row)
        row["passed_protocol"] = not row["protocol_reasons"]
        if index == 0 and row["protocol_reasons"]:
            row["mode_a"] = None
            row["mode_b"] = []
            row["closed_loop"] = "skipped_fail_fast"
            return row
    else:
        row["fixed_direct"] = {"passed": None, "skipped": "seed_review"}
        row["fixed_mesa"] = {"passed": None, "skipped": "seed_review"}
        row["rgb"] = None
    mesa_natural, mesa_card = open_worker("mesa_surfaceless_egl", threads)
    workers["mesa_natural"] = mesa_card
    try:
        mesa_run = natural_rollout(mesa_natural, robot, scene, model, preprocess, annotations, chain, seed)
    finally:
        shutdown(mesa_natural, mesa_card)
    row["mesa_tasks"] = mesa_run["tasks"]
    row["completed_prefix_mesa"] = mesa_run["completed_prefix"]
    row["mode_a"] = mode_a_rows(chain["sequence"], recorded["tasks"], mesa_run["tasks"])
    mode_b = []
    upstream = next((task for task in recorded["tasks"] if not task["success"]), None)
    for target in targets:
        if target["index"] >= len(recorded["starts"]):
            mode_b.append(
                {
                    "task": target["task"],
                    "family": target["family"],
                    "role": target["role"],
                    "predecessor": target["predecessor"],
                    "stratum": target["stratum"],
                    "paired": "not_reached",
                    "reason": None if upstream is None else f"{upstream['name']}:{upstream['reason']}",
                    "flip": False,
                    "historical": historical_label(historical, target["index"]),
                    "this_round_direct_natural": "not_reached",
                }
            )
            continue
        direct_b = run_mode_b(
            "pybullet_direct",
            None,
            robot,
            scene,
            prefix_events(recorded["events"], target["index"]),
            model,
            preprocess,
            annotations,
            chain,
            seed,
            target,
            recorded["starts"][target["index"]],
        )
        mesa_b = run_mode_b(
            "mesa_surfaceless_egl",
            threads,
            robot,
            scene,
            prefix_events(recorded["events"], target["index"]),
            model,
            preprocess,
            annotations,
            chain,
            seed,
            target,
            recorded["starts"][target["index"]],
        )
        both_same = bool(direct_b["same_entry"]["same_entry"] and mesa_b["same_entry"]["same_entry"])
        flip = bool(both_same and bool(direct_b["success"]) != bool(mesa_b["success"]))
        if not both_same:
            paired = "entry_mismatch"
        elif flip:
            paired = "flip"
        else:
            paired = "agree"
        natural = next(task for task in recorded["tasks"] if task["index"] == target["index"])
        mode_b.append(
            {
                "task": target["task"],
                "family": target["family"],
                "role": target["role"],
                "predecessor": target["predecessor"],
                "stratum": target["stratum"],
                "paired": paired,
                "flip": flip,
                "reason": None if paired != "entry_mismatch" else "prefix_replay_left_the_recorded_entry",
                "direct": {key: direct_b[key] for key in ("success", "reason", "n_steps", "noises", "same_entry", "diagnostics")},
                "mesa": {key: mesa_b[key] for key in ("success", "reason", "n_steps", "noises", "same_entry", "diagnostics")},
                "workers": {"direct": direct_b["worker"], "mesa": mesa_b["worker"]},
                "historical": historical_label(historical, target["index"]),
                "this_round_direct_natural": {
                    "success": natural["success"],
                    "reason": natural["reason"],
                    "n_steps": natural["n_steps"],
                },
            }
        )
    row["mode_b"] = mode_b
    if not fixed_action:
        row["protocol_reasons"] = []
        row["passed_protocol"] = None
    return row


def flush_all(rows, summary) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(SUMMARY_PATH, summary)
    for row in rows:
        write_json(OUT_DIR / f"chain_{row['chain_index']:02d}_seed{row['seed']}.json", row)


def load_historical():
    data = json.loads(REF24.read_text(encoding="utf-8"))
    return {int(chain["chain_index"]): chain for chain in data["chains"]}


def assert_catalog(chains, historical) -> None:
    if len(chains) != 24:
        raise RuntimeError(f"reference catalog has {len(chains)} chains")
    for index in ORDER:
        chain = chains[index]
        prior = historical[index]
        if chain["chain_id"] != prior["chain_id"] or list(chain["sequence"]) != list(prior["sequence"]):
            raise RuntimeError(f"chain {index} does not match the sealed 24-chain reference")
        targets_for(index, chain["sequence"])


def locked_threads():
    if not PRECHECK_PATH.exists():
        raise RuntimeError("mesa pair CPU precheck json is missing")
    data = json.loads(PRECHECK_PATH.read_text(encoding="utf-8"))
    if not data.get("passed"):
        raise RuntimeError("mesa pair CPU precheck did not pass")
    value = data["locked"]["LP_NUM_THREADS"]
    return None if value in (None, "", "default") else str(value)


def build_model():
    import torch
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import load_annotations, nvml_snapshot, official_preprocess, val_transforms
    from transformers import AutoModelForCausalLM, AutoProcessor

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("paired eval must see only physical GPU 2")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG is not :4096:8")
    if "pybullet" in sys.modules:
        raise RuntimeError("parent imported pybullet")
    _enable_deterministic()
    identity = nvml_snapshot()
    if identity["uuid"] != "GPU-3da2d8bd-25d0-349b-f88c-da4e93c7b230":
        raise RuntimeError(f"unexpected GPU uuid {identity['uuid']}")
    if identity["pci_bus_id"] != "00000000:38:00.0":
        raise RuntimeError(f"unexpected GPU pci {identity['pci_bus_id']}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("cuda:0 is not the single visible device")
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

    return model, preprocess, load_annotations(), identity


def classify_flip(seed0, seed1) -> str:
    if not seed0.get("flip"):
        return "no_flip"
    if seed1 is None:
        return "missing_seed1"
    if seed1.get("paired") == "not_reached":
        return "seed1_not_reached"
    if seed1.get("paired") == "entry_mismatch":
        return "seed1_entry_mismatch"
    same = bool(seed0["direct"]["success"]) == bool(seed1["direct"]["success"]) and bool(seed0["mesa"]["success"]) == bool(
        seed1["mesa"]["success"]
    )
    if seed1.get("flip") and same:
        return "repeatable_backend_sensitivity"
    return "seed_related"


def run_gpu() -> int:
    import torch

    manifest_ok()
    revision, dirty = code_dirty()
    if dirty:
        raise RuntimeError("refusing to start GPU with a dirty tree: " + " | ".join(dirty[:12]))
    threads = locked_threads()
    historical = load_historical()
    chains = reference_chains(24)
    assert_catalog(chains, historical)
    model, preprocess, annotations, identity = build_model()
    if JSONL_PATH.exists():
        JSONL_PATH.unlink()
    rows = []
    started = time.perf_counter()
    peak = identity.get("memory_used_mib") or 0
    summary = {
        "gate1": "paused",
        "backend_selection": "Gate 1 stays on DIRECT. This 11-chain pair does not choose a backend.",
        "git_revision": revision,
        "git_dirty": False,
        "git_dirty_scope": "code and outputs at process start; logs ignored",
        "lp_num_threads": threads,
        "physical_gpu_uuid": identity["uuid"],
        "physical_gpu_pci": identity["pci_bus_id"],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "manifest_sha256": GATE_SHA,
    }

    def publish(stopped=None):
        torch.cuda.synchronize()
        sample = identity
        try:
            from smoke_flower_calvin import nvml_snapshot

            sample = nvml_snapshot()
        except Exception as exc:
            sample = {"error": str(exc)}
        used = sample.get("memory_used_mib")
        nonlocal peak
        if isinstance(used, int):
            peak = max(peak, used)
        summary.update(
            {
                "n_records": len(rows),
                "elapsed_seconds": time.perf_counter() - started,
                "peak_nvml_used_mib": peak,
                "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024**2),
                "torch_max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024**2),
                "nvml": sample,
                "stopped": stopped,
                "protocol_passed": all(row.get("passed_protocol") is not False for row in rows if row["seed"] == 0),
                "chains_done": [row["chain_index"] for row in rows if row["seed"] == 0],
            }
        )
        flush_all(rows, summary)

    for position, index in enumerate(ORDER):
        print(f"pair_start chain {index} seed 0", flush=True)
        try:
            row = evaluate_chain(
                chains[index], index, 0, model, preprocess, annotations, threads, historical[index], fixed_action=True
            )
        except Exception as exc:
            failed = {
                "chain_index": index,
                "seed": 0,
                "passed_protocol": False,
                "protocol_reasons": ["exception"],
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            rows.append(failed)
            append_jsonl(JSONL_PATH, failed)
            publish(stopped=f"exception_chain_{index}")
            print(f"pair_exception chain {index}: {exc}", flush=True)
            return 1
        rows.append(row)
        append_jsonl(JSONL_PATH, row)
        publish()
        print(
            f"pair_flushed chain {index} protocol={row['passed_protocol']} reasons={row['protocol_reasons']}",
            flush=True,
        )
        if index == 0 and row["protocol_reasons"]:
            publish(stopped="chain0_fail_fast")
            return 1
        if position == 0 and index != 0:
            raise RuntimeError("chain 0 was not first")
    flips = []
    for row in rows:
        for target in row.get("mode_b") or []:
            if target.get("flip"):
                flips.append({"chain_index": row["chain_index"], "task": target["task"], "family": target["family"]})
    summary["seed0_flips"] = flips
    review = set()
    families = {item["family"] for item in flips}
    for item in flips:
        review.add(item["chain_index"])
        if item["family"] == "place":
            review.update(PLACE_CONTROL)
        if item["family"] == "rotate":
            review.update(ROTATE_CONTROL)
    summary["seed1_chains"] = sorted(review)
    for index in sorted(review):
        print(f"pair_start chain {index} seed 1", flush=True)
        try:
            row = evaluate_chain(
                chains[index], index, 1, model, preprocess, annotations, threads, historical[index], fixed_action=False
            )
        except Exception as exc:
            failed = {
                "chain_index": index,
                "seed": 1,
                "passed_protocol": None,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            rows.append(failed)
            append_jsonl(JSONL_PATH, failed)
            publish(stopped=f"exception_seed1_chain_{index}")
            print(f"pair_exception seed1 chain {index}: {exc}", flush=True)
            return 1
        row["seed1_families"] = sorted(families)
        rows.append(row)
        append_jsonl(JSONL_PATH, row)
        publish()
    reviews = []
    seed1 = {(row["chain_index"], target["task"]): target for row in rows if row["seed"] == 1 for target in row.get("mode_b") or []}
    for row in rows:
        if row["seed"] != 0:
            continue
        for target in row.get("mode_b") or []:
            if not target.get("flip") and target["family"] not in families:
                continue
            if target["family"] not in families:
                continue
            match = seed1.get((row["chain_index"], target["task"]))
            reviews.append(
                {
                    "chain_index": row["chain_index"],
                    "task": target["task"],
                    "family": target["family"],
                    "role": target["role"],
                    "seed0": target.get("paired"),
                    "seed1": None if match is None else match.get("paired"),
                    "classification": classify_flip(target, match) if target.get("flip") else "control",
                    "seed0_direct": None if "direct" not in target else target["direct"]["success"],
                    "seed0_mesa": None if "mesa" not in target else target["mesa"]["success"],
                    "seed1_direct": None if match is None or "direct" not in match else match["direct"]["success"],
                    "seed1_mesa": None if match is None or "mesa" not in match else match["mesa"]["success"],
                }
            )
    summary["seed1_review"] = reviews
    publish(stopped=None)
    print(json.dumps({"summary": str(SUMMARY_PATH), "protocol_passed": summary["protocol_passed"]}, indent=2), flush=True)
    return 0 if summary["protocol_passed"] else 1


def grab_frames(backend, extra, robot, scene, bits, steps: int):
    session = WorkerSession(backend, extra_env=extra)
    card = worker_card(session)
    frames = []
    try:
        session.reset(robot, scene)
        obs = session.observe(True, timeout=300)
        frames.append(copy_rgb(obs["rgb"]))
        started = time.perf_counter()
        for _ in range(steps):
            obs = session.step_bits(bits, include_images=True, timeout=300)
            frames.append(copy_rgb(obs["rgb"]))
        elapsed = time.perf_counter() - started
        card["image_path_last"] = obs.get("image_path")
    finally:
        shutdown(session, card)
    return elapsed, frames, card


def one_shot(backend, extra, robot, scene):
    session = WorkerSession(backend, extra_env=extra)
    card = worker_card(session)
    try:
        session.reset(robot, scene)
        obs = session.observe(True, timeout=300)
        rgb = copy_rgb(obs["rgb"])
        card["image_path_obs"] = obs.get("image_path")
        identity = list(session.boot.get("link_identity") or [])
        logical = list(obs.get("logical_parts") or [])
    finally:
        shutdown(session, card)
    return rgb, card, identity, logical


def run_cpu_precheck() -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        raise RuntimeError("CPU precheck must start with an empty CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("LP_NUM_THREADS", None)
    before = holder_pids()
    if not before:
        raise RuntimeError("hold_gpu.py is not running")
    manifest_ok()
    report = {
        "passed": False,
        "holders_before": list(before),
        "gpu2_before": gpu_row(),
        "script3_rerun": False,
    }
    reasons = []
    test = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "test_cuda_visible_unchanged.py")],
        cwd=str(ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "99"},
        text=True,
        capture_output=True,
    )
    report["import_test"] = {"exit": test.returncode, "stdout": test.stdout[-500:], "stderr": test.stderr[-800:]}
    if test.returncode != 0 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        reasons.append("import_or_parent_cuda")
    if "pybullet" in sys.modules:
        reasons.append("parent_imported_pybullet")
    try:
        chain = reference_chains(24)[0]
        robot, scene = chain_state(chain)
        report["chain0"] = {"chain_id": chain["chain_id"], "sequence": list(chain["sequence"])}
        direct_rgb, direct_card, direct_links, direct_logical = one_shot("pybullet_direct", {}, robot, scene)
        mesa_rgb, mesa_card, mesa_links, mesa_logical = one_shot("mesa_surfaceless_egl", {}, robot, scene)
        report["direct_worker"] = {key: direct_card[key] for key in ("pid", "exit", "cid", "backend", "plugins", "gl", "image_path", "image_path_obs")}
        report["mesa_worker"] = {key: mesa_card[key] for key in ("pid", "exit", "cid", "backend", "plugins", "gl", "image_path", "image_path_obs", "lp_num_threads")}
        report["table_link_rows"] = {
            "direct": [row for row in direct_links if row.get("link_name") in ("plank_link", "drawer_link")],
            "mesa": [row for row in mesa_links if row.get("link_name") in ("plank_link", "drawer_link")],
        }
        report["link_reasons"] = {"direct": link_assertion(direct_links, direct_logical), "mesa": link_assertion(mesa_links, mesa_logical)}
        if report["link_reasons"]["direct"] or report["link_reasons"]["mesa"]:
            reasons.append("link_identity")
        metrics = {
            "rgb_static": channel_metrics(direct_rgb["rgb_static"], mesa_rgb["rgb_static"]),
            "rgb_gripper": channel_metrics(direct_rgb["rgb_gripper"], mesa_rgb["rgb_gripper"]),
        }
        report["one_shot"] = metrics
        report["renderers"] = {
            "direct": (direct_card.get("image_path_obs") or {}).get("effective"),
            "mesa": (mesa_card.get("image_path_obs") or {}).get("effective"),
        }
        if report["renderers"]["direct"] != "ER_TINY_RENDERER" or report["renderers"]["mesa"] != "ER_BULLET_HARDWARE_OPENGL":
            reasons.append("renderer_path")
        gl = (mesa_card.get("gl") or {}).get("GL_RENDERER") or ""
        if "llvmpipe" not in gl or "Mesa" not in ((mesa_card.get("gl") or {}).get("GL_VENDOR") or ""):
            reasons.append("gl_strings")
        plugins = mesa_card.get("plugins") or []
        if not plugins or any(item.get("return") is None or int(item["return"]) < 0 for item in plugins):
            reasons.append("egl_plugin")
        for camera, shape in (("rgb_static", STATIC_SHAPE), ("rgb_gripper", GRIPPER_SHAPE)):
            item = metrics[camera]
            if item.get("empty") or not item.get("sensible") or not item["shape"] == list(shape):
                reasons.append(f"{camera}_frame")
            if not item.get("mae_mean") or item["mae_mean"] <= 0:
                reasons.append(f"{camera}_mae_zero")
        render_blocked = any(
            reason.endswith("mae_zero") or reason in {"renderer_path", "gl_strings", "egl_plugin"} for reason in reasons
        )
        if render_blocked:
            report["speed_skipped"] = list(reasons)
        else:
            scales = None
            probe = WorkerSession("pybullet_direct")
            try:
                scales = probe.boot["scales"]
            finally:
                probe.close()
            command = relative_command([0.02, 0.0, 0.01], 1.0, scales["max_rel_pos"], scales["magic_pos"])
            bits = command_bits(command)
            timings = []
            stored = {}
            for name, extra in (("default", {}), ("4", {"LP_NUM_THREADS": "4"}), ("8", {"LP_NUM_THREADS": "8"})):
                elapsed, frames, card = grab_frames("mesa_surfaceless_egl", extra, robot, scene, bits, 30)
                stored[name] = frames
                timings.append(
                    {
                        "name": name,
                        "LP_NUM_THREADS": extra.get("LP_NUM_THREADS"),
                        "elapsed_seconds": elapsed,
                        "seconds_per_step": elapsed / 30.0,
                        "renderer": (card.get("image_path_last") or {}).get("effective"),
                        "gl": card.get("gl"),
                        "exit": card.get("exit"),
                        "pid": card.get("pid"),
                        "lp_num_threads_seen": card.get("lp_num_threads"),
                    }
                )
                print(f"mesa_30 {name} {elapsed:.2f}s", flush=True)
                if (card.get("image_path_last") or {}).get("effective") != "ER_BULLET_HARDWARE_OPENGL":
                    reasons.append(f"speed_renderer_{name}")
            report["timings"] = timings
            ranked = sorted(timings, key=lambda item: item["elapsed_seconds"])
            locked = None
            checks = []
            for item in ranked:
                _elapsed, again, _card = grab_frames(
                    "mesa_surfaceless_egl",
                    {} if item["LP_NUM_THREADS"] is None else {"LP_NUM_THREADS": item["LP_NUM_THREADS"]},
                    robot,
                    scene,
                    bits,
                    30,
                )
                equal = frames_equal(stored[item["name"]], again)
                checks.append({"name": item["name"], "pixel_equal": equal, "second_elapsed_seconds": _elapsed})
                del again
                if equal:
                    locked = item
                    break
            report["determinism"] = checks
            if locked is None:
                reasons.append("no_deterministic_thread_config")
            else:
                report["locked"] = {
                    "name": locked["name"],
                    "LP_NUM_THREADS": locked["LP_NUM_THREADS"],
                    "elapsed_seconds": locked["elapsed_seconds"],
                    "seconds_per_step": locked["seconds_per_step"],
                    "pixel_equal": True,
                }
            del stored
    except Exception as exc:
        reasons.append(f"exception:{type(exc).__name__}:{exc}")
        report["traceback"] = traceback.format_exc()
    after = holder_pids()
    report["holders_after"] = list(after)
    report["gpu2_after"] = gpu_row()
    if before != after:
        reasons.append("holder_pid_changed")
    report["reasons"] = reasons
    report["passed"] = not reasons
    write_json(PRECHECK_PATH, report)
    print(json.dumps({"passed": report["passed"], "reasons": reasons, "locked": report.get("locked")}, indent=2), flush=True)
    return 0 if report["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-precheck", action="store_true")
    args = parser.parse_args()
    if args.cpu_precheck:
        return run_cpu_precheck()
    return run_gpu()


if __name__ == "__main__":
    raise SystemExit(main())
