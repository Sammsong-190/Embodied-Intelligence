#!/usr/bin/env python3
"""Script 3: discovery and replay never share a PyBullet process.

The parent keeps the FLOWER policy and does not import PyBullet. Every
PlayTableSimEnv is a fresh subprocess whose only physics client is client 0.
Discovery, prefix replay, and closed-loop replay all send the same float32
7-vector from env_command().
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np

from skill_handoff_3d.env_action import command_from_bits, env_command, pack_f64, relative_command
from skill_handoff_3d.policy_state import capture_parent_rng, capture_policy, restore_parent_rng, restore_policy
from skill_handoff_3d.replay_metrics import compare_rollout
from skill_handoff_3d.scene_objects import SCENE_BLOCKS
from skill_handoff_3d.worker_session import WorkerSession

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
REPO = Path("/home/songhaoxuan/embodied-nav")
MANIFESTS = ROOT / "outputs" / "manifests"
AUDITS = ROOT / "outputs" / "audits"
JSONL_PATH = AUDITS / "branch_replay_v2_12.jsonl"
SUMMARY_PATH = AUDITS / "branch_replay_v2_summary.json"
CPU_PATH = AUDITS / "branch_replay_cpu_precheck.json"
MESA_PATH = AUDITS / "mesa_egl_cpu_precheck.json"
MESA_DIR = AUDITS / "mesa_egl_samples"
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
REPLAY_NAMES = ("clean_orig", "restore_1", "restore_2")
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
        raise TypeError("numpy array leaked into an audit record")
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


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


def holders():
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        path = Path("/proc") / entry / "cmdline"
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        text = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        if "hold_gpu.py" in text or "hold_gpu2" in text:
            found.append({"pid": int(entry), "cmdline": text})
    found.sort(key=lambda item: item["pid"])
    return found


def gpu_memory():
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free", "--format=csv,noheader"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"error": str(exc)}
    return {"rows": [line.strip() for line in text.splitlines() if line.strip()]}


def write_png(path: Path, rgb) -> None:
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise RuntimeError(f"cannot write RGB png from shape {image.shape}")
    height, width, _channels = image.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def store_obs(obs) -> dict:
    kept = {}
    for key in (
        "physics",
        "logic",
        "contacts",
        "support_contacts",
        "oracle",
        "command",
        "rgb_sha256",
        "cid",
        "env_rng",
        "scene_rng",
        "task",
    ):
        if key in obs and obs[key] is not None:
            kept[key] = copy.deepcopy(obs[key])
    rgb = obs.get("rgb")
    if rgb is not None:
        kept["rgb"] = {name: np.array(image, dtype=np.uint8, copy=True) for name, image in rgb.items()}
    return kept


def release_images(bundle) -> None:
    bundle.get("snap", {}).pop("rgb", None)
    for step in bundle.get("future", []):
        step.pop("rgb", None)


def _scales(session):
    scales = session.boot["scales"]
    return float(scales["max_rel_pos"]), float(scales["magic_pos"])


def _move(session, delta, gripper, images: bool):
    max_rel, magic = _scales(session)
    action = relative_command(delta, gripper, max_rel, magic)
    return session.step(action, include_images=images)


def _seek(session, target, gripper, limit, tolerance, images: bool):
    target = np.asarray(target, dtype=np.float64)
    obs = session.observe(False)
    for _ in range(limit):
        tcp = np.asarray(obs["physics"]["ee_pos"], dtype=np.float64)
        if float(np.linalg.norm(target - tcp)) <= tolerance:
            return obs
        origin = np.asarray(obs["physics"]["targets"]["target_pos"], dtype=np.float64)
        delta = target - origin
        if float(np.linalg.norm(delta)) < 0.004:
            delta = np.zeros(3, dtype=np.float64)
        obs = _move(session, delta, gripper, images)
    tcp = np.asarray(obs["physics"]["ee_pos"], dtype=np.float64)
    if float(np.linalg.norm(target - tcp)) > tolerance:
        raise RuntimeError(f"seek failed at tcp={tcp.tolist()} target={target.tolist()}")
    return obs


def _advance_action(session, action):
    stepped = session.step(action, include_images=False)
    obs = session.observe(True)
    obs["command"] = stepped["command"]
    return obs


def _advance_bits(session, bits):
    stepped = session.step_bits(bits, include_images=False)
    obs = session.observe(True)
    obs["command"] = stepped["command"]
    return obs


def _play_prefix(session, prefix):
    for event in prefix:
        if event["op"] == "begin_task":
            session.begin_task(event["task"])
        elif event["op"] == "step":
            session.step_bits(event["bits"], include_images=False)
        else:
            raise RuntimeError(f"bad prefix op {event['op']}")
    return session.observe(True)


def _replay_future(session, bundle, mode, model, preprocess, action_source):
    steps = []
    obs = bundle["_snap_live"]
    if mode == "fixed":
        for item in bundle["future"]:
            steps.append(_advance_bits(session, item["command"]["bits"]))
        return steps
    restore_policy(model, bundle.get("policy"))
    restore_parent_rng(model, bundle.get("parent_rng"))
    clock = None
    if bundle.get("lock_chunk_rng"):
        clock = ChunkClock(bundle["chain_id"], int(bundle.get("policy_seed") or 0))
        clock.subtask_idx = int(bundle["subtask_idx"])
        clock.chunk_idx = int(bundle["chunk_idx"])
    for _item in bundle["future"]:
        if action_source is not None:
            action = action_source(obs)
        else:
            if clock is not None:
                clock.before_step(model)
            action = _policy_action(model, preprocess, obs, bundle["lang_text"])
        obs = _advance_action(session, action)
        steps.append(obs)
    return steps


def _policy_action(model, preprocess, obs, lang):
    import torch

    frames = obs.get("rgb")
    if frames is None:
        raise RuntimeError("closed loop is missing the boundary image")
    processed = preprocess({"rgb_static": frames["rgb_static"], "rgb_gripper": frames["rgb_gripper"]})
    with torch.inference_mode():
        return model.step(processed, {"lang_text": lang})


def _open_replay(bundle, mode, model, preprocess, action_source, *, backend="pybullet_direct", extra_env=None):
    session = WorkerSession(backend, extra_env=extra_env)
    try:
        if backend != "pybullet_direct":
            _assert_requested_mesa(session.boot, extra_env)
        session.reset(bundle["robot_b64"], bundle["scene_b64"])
        if bundle.get("place_red"):
            session.place_red()
        snap = _play_prefix(session, bundle["prefix_script"])
        session.restore_rng(bundle["snap"].get("env_rng"), bundle["snap"].get("scene_rng"))
        bundle["_snap_live"] = snap
        steps = _replay_future(session, bundle, mode, model, preprocess, action_source)
        return {"snap": snap, "steps": steps}
    finally:
        bundle.pop("_snap_live", None)
        session.close()


def _layer(reference, replays, phase):
    compared = {name: compare_rollout(reference, replays[name], phase) for name in REPLAY_NAMES}
    restore = compare_rollout(replays["restore_1"], replays["restore_2"], phase)
    passed = all(item["passed"] for item in compared.values()) and restore["passed"]
    prefix = all(item["prefix_passed"] for item in compared.values()) and restore["prefix_passed"]
    return {"passed": passed, "prefix_passed": prefix, "discovery_vs": compared, "restore_vs": restore}


def _replay_bundle(bundle, model, preprocess, source_factory=None, closed=True, *, backend="pybullet_direct", extra_env=None):
    reference = {"snap": bundle["snap"], "steps": bundle["future"]}
    fixed_runs = {
        name: _open_replay(bundle, "fixed", None, None, None, backend=backend, extra_env=extra_env) for name in REPLAY_NAMES
    }
    fixed = _layer(reference, fixed_runs, "fixed")
    closed_layer = None
    if closed and fixed["prefix_passed"] and fixed["passed"]:
        closed_runs = {}
        for name in REPLAY_NAMES:
            source = None if source_factory is None else source_factory()
            closed_runs[name] = _open_replay(
                bundle, "closed", model, preprocess, source, backend=backend, extra_env=extra_env
            )
        closed_layer = _layer(reference, closed_runs, "closed")
    elif closed:
        closed_layer = {"passed": False, "prefix_passed": False, "skipped": True}
    return fixed, closed_layer


def _max_brief(layer, key):
    if not layer or layer.get("skipped"):
        return None
    values = [item.get(key) for item in layer["discovery_vs"].values()]
    values.append(layer["restore_vs"].get(key))
    numbers = [float(value) for value in values if isinstance(value, (int, float))]
    return None if not numbers else max(numbers)


def _firsts(layer):
    if not layer or layer.get("skipped") or "discovery_vs" not in layer:
        return None
    clean = layer["discovery_vs"]["clean_orig"]
    return {
        "discovery": clean.get("first_success_step_reference"),
        "clean_orig": layer["discovery_vs"]["clean_orig"].get("first_success_step_candidate"),
        "restore_1": layer["discovery_vs"]["restore_1"].get("first_success_step_candidate"),
        "restore_2": layer["discovery_vs"]["restore_2"].get("first_success_step_candidate"),
        "restore_pair": layer["restore_vs"].get("first_success_step_candidate"),
        "oracle_t0_discovery": clean.get("oracle_t0_reference"),
        "oracle_equal": all(item.get("oracle_equal") for item in layer["discovery_vs"].values())
        and layer["restore_vs"].get("oracle_equal"),
    }


def _chunks_spanned(counters):
    if not counters:
        return 0
    chunks = 0 if int(counters[0]) % 10 == 0 else 1
    for value in counters:
        if int(value) % 10 == 0:
            chunks += 1
    return chunks


def _lift_block_task(task: str) -> bool:
    return re.fullmatch(r"lift_(red|blue|pink)_block_.+", task or "") is not None


def _constraint_ok(record) -> bool:
    if int(record.get("future_steps") or 0) < MIN_FUTURE:
        return False
    if record.get("post_event_probe") and int(record.get("post_event_probe_steps") or 0) < MIN_PROBE:
        return False
    if record.get("category") == "grasp_carry":
        evidence = record.get("grasp_carry") or {}
        if not _lift_block_task(record.get("task", "")) or evidence.get("gripper") != -1 or not evidence.get("block_contact"):
            return False
    if record.get("category") == "contact_block":
        if not _new_pairs(record, blocks=True):
            return False
    if record.get("category") == "chunk_mid" and record.get("rollout_step_counter") not in (None, 5):
        return False
    if record.get("category") == "contact_env":
        if not _new_pairs(record, blocks=False):
            return False
    if record.get("category") == "switch_post" and record.get("require_camera_bulb"):
        yellow = record.get("bulb_yellow") or {}
        if yellow.get("source") != "camera_rgb":
            return False
        if not _visible(int(yellow.get("before") or 0), int(yellow.get("after") or 0), bool(yellow.get("turned_on"))):
            return False
    return True


def _pair_set(rows, blocks):
    found = set()
    for item in rows or []:
        name = item.get("body_name")
        is_block = name in SCENE_BLOCKS or str(name).startswith("block_")
        if is_block == blocks:
            found.add((item.get("body_name"), item.get("link_name"), item.get("joint_name") or ""))
    return found


def _new_pairs(record, blocks: bool) -> bool:
    before = _pair_set((record.get("contacts_before") or {}).get("pairs"), blocks)
    after = _pair_set((record.get("contacts_after") or {}).get("pairs"), blocks)
    return bool(after - before)


def _failure_phase(fixed, closed):
    if fixed is None or not fixed.get("prefix_passed", False):
        return "物理不可复现"
    if not fixed.get("passed", False):
        return "fixed_action"
    if closed is None or not closed.get("passed", False):
        return "closed_loop"
    return None


def make_record(bundle, fixed, closed) -> dict:
    phase = _failure_phase(fixed, closed)
    record = {
        "category": bundle["category"],
        "chain_id": bundle["chain_id"],
        "manifest_index": bundle.get("manifest_index"),
        "task": bundle["task"],
        "step": bundle["step"],
        "future_steps": len(bundle["future"]),
        "chunks_spanned": _chunks_spanned(bundle.get("counters") or []),
        "post_event_probe": bool(bundle.get("post_event_probe")),
        "post_event_probe_steps": len(bundle["future"]) if bundle.get("post_event_probe") else 0,
        "grasp_carry": bundle.get("carry"),
        "bulb_yellow": bundle.get("bulb_yellow"),
        "require_camera_bulb": bool(bundle.get("require_camera_bulb")),
        "policy_seed": bundle.get("policy_seed"),
        "subtask_idx": bundle.get("subtask_idx"),
        "chunk_idx": bundle.get("chunk_idx"),
        "lock_chunk_rng": bool(bundle.get("lock_chunk_rng")),
        "rollout_step_counter": bundle.get("rollout_step_counter"),
        "contacts_before": bundle.get("contacts_before"),
        "contacts_after": bundle.get("contacts_after"),
        "snap_contacts": bundle["snap"].get("contacts"),
        "snap_support_contacts": bundle["snap"].get("support_contacts"),
        "protocol": "subprocess_client0_float32",
        "fixed_action": _public_layer(fixed),
        "closed_loop": _public_layer(closed),
        "fixed_first_success_step": _firsts(fixed),
        "closed_first_success_step": _firsts(closed),
        "discovery_to_replay": bool(fixed and fixed.get("passed") and closed and closed.get("passed")),
        "restore_to_restore": bool(
            fixed
            and not fixed.get("skipped")
            and fixed["restore_vs"]["passed"]
            and closed
            and not closed.get("skipped")
            and closed["restore_vs"]["passed"]
        ),
        "prefix_joint_pos": _max_brief(fixed, "t0_joint_pos"),
        "prefix_ee_pos": _max_brief(fixed, "t0_ee_pos"),
        "prefix_ee_orn": _max_brief(fixed, "t0_ee_orn"),
        "prefix_block_pos": _max_brief(fixed, "t0_block_pos"),
        "prefix_block_orn": _max_brief(fixed, "t0_block_orn"),
        "fixed_joint_pos": _max_brief(fixed, "joint_pos"),
        "fixed_ee_pos": _max_brief(fixed, "ee_pos"),
        "fixed_ee_orn": _max_brief(fixed, "ee_orn"),
        "fixed_block_pos": _max_brief(fixed, "block_pos"),
        "fixed_block_orn": _max_brief(fixed, "block_orn"),
        "closed_action_max_abs": _max_brief(closed, "action_max_abs"),
        "closed_action_mean_abs": _max_brief(closed, "action_mean_abs"),
        "rgb_mae": _max_number(_max_brief(fixed, "rgb_mae"), _max_brief(closed, "rgb_mae")),
        "rgb_p99": _max_number(_max_brief(fixed, "rgb_p99"), _max_brief(closed, "rgb_p99")),
        "rgb_frac_gt2": _max_number(_max_brief(fixed, "rgb_frac_gt2"), _max_brief(closed, "rgb_frac_gt2")),
        "gripper_equal": None if not closed or closed.get("skipped") else _all_true(closed, "gripper_equal"),
        "oracle_equal": None if not closed or closed.get("skipped") else _all_true(closed, "oracle_equal"),
        "command_float32": _all_true(fixed, "command_float32") and _all_true(closed, "command_float32"),
        "failure_phase": phase,
        "physically_irreproducible": phase == "物理不可复现",
        "passed": False,
    }
    constraint = _constraint_ok(record)
    if phase is None and not constraint:
        record["failure_phase"] = "camera_bulb" if record.get("category") == "switch_post" else "snapshot_constraint"
    record["passed"] = phase is None and constraint and record["discovery_to_replay"] and record["restore_to_restore"]
    return record


def _max_number(*values):
    numbers = [float(value) for value in values if isinstance(value, (int, float))]
    return None if not numbers else max(numbers)


def _all_true(layer, key) -> bool:
    if not layer or layer.get("skipped") or "discovery_vs" not in layer:
        return False
    return all(bool(item.get(key)) for item in layer["discovery_vs"].values()) and bool(layer["restore_vs"].get(key))


def _public_layer(layer):
    if layer is None:
        return None
    if layer.get("skipped"):
        return {"passed": False, "skipped": True, "prefix_passed": False}
    return {
        "passed": layer["passed"],
        "prefix_passed": layer["prefix_passed"],
        "discovery_vs": layer["discovery_vs"],
        "restore_vs": layer["restore_vs"],
    }


def _summary(records, extra) -> dict:
    by_slot = {record["category"]: record for record in records}
    keys = [(row.get("chain_id"), row.get("task"), row.get("step")) for row in records]
    translate = by_slot.get("free_translate")
    chunk = by_slot.get("chunk_mid")
    same_chunk = False
    if translate and chunk and translate.get("chain_id") == chunk.get("chain_id") and translate.get("task") == chunk.get("task"):
        if int(translate.get("step", -1)) // 10 == int(chunk.get("step", -2)) // 10:
            same_chunk = True
    rows = []
    for slot in SLOTS:
        record = by_slot.get(slot)
        if record is None:
            continue
        rows.append(
            {
                "category": slot,
                "chain_id": record.get("chain_id"),
                "task": record.get("task"),
                "step": record.get("step"),
                "future_steps": record.get("future_steps"),
                "chunks_spanned": record.get("chunks_spanned"),
                "post_event_probe_steps": record.get("post_event_probe_steps"),
                "fixed_first_success_step": record.get("fixed_first_success_step"),
                "closed_first_success_step": record.get("closed_first_success_step"),
                "discovery_to_replay": record.get("discovery_to_replay"),
                "restore_to_restore": record.get("restore_to_restore"),
                "snap_contacts": record.get("snap_contacts"),
                "grasp_carry": record.get("grasp_carry"),
                "contacts_before": record.get("contacts_before"),
                "contacts_after": record.get("contacts_after"),
                "prefix_ee_pos": record.get("prefix_ee_pos"),
                "fixed_block_orn": record.get("fixed_block_orn"),
                "closed_action_max_abs": record.get("closed_action_max_abs"),
                "closed_action_mean_abs": record.get("closed_action_mean_abs"),
                "rgb_mae": record.get("rgb_mae"),
                "rgb_p99": record.get("rgb_p99"),
                "rgb_frac_gt2": record.get("rgb_frac_gt2"),
                "failure_phase": record.get("failure_phase"),
                "passed": bool(record.get("passed")),
            }
        )
    payload = {
        "passed": bool(len(by_slot) == len(SLOTS) and len(keys) == len(set(keys)) and not same_chunk and all(row["passed"] for row in rows)),
        "n_snapshots": len(records),
        "keys_unique": len(keys) == len(set(keys)),
        "free_translate_same_chunk_as_chunk_mid": same_chunk,
        "missing_slots": [slot for slot in SLOTS if slot not in by_slot],
        "rows": rows,
        "deterministic_warnings": list(DETERMINISTIC_WARNINGS),
        "protocol": "subprocess_client0_float32_discovery_replay",
    }
    payload.update(extra)
    return payload


def _minimum_future(category):
    if category in ("button_post", "switch_post"):
        return MIN_PROBE
    return MIN_FUTURE


def _contact_view(rows):
    return {
        "pairs": [
            {
                "body_name": item.get("body_name"),
                "link_name": item.get("link_name"),
                "joint_name": item.get("joint_name") or "",
            }
            for item in rows or []
        ]
    }


class Motion:
    def __init__(self, task):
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
        self.initial_blocks = set()
        self.initial_env = set()
        self._speed = 0.0
        self._latest_contacts = []

    def update(self, obs, initial=False):
        tcp = np.asarray(obs["physics"]["ee_pos"], dtype=np.float64)
        grip = int(obs["logic"]["gripper"])
        blocks, scene_parts = _split_contacts(obs["contacts"])
        if initial:
            self.initial_blocks = set(blocks)
            self.initial_env = set(scene_parts)
        new_blocks = [item for item in blocks if item not in self.initial_blocks]
        new_scene = [item for item in scene_parts if item not in self.initial_env]
        positions = {
            name: np.asarray(obs["physics"]["blocks"][name]["pos"], dtype=np.float64) for name in SCENE_BLOCKS
        }
        self.tcp.append(tcp)
        self.grip.append(grip)
        self.new_block.append(bool(new_blocks))
        self.new_env.append(bool(new_scene))
        self.block_pos.append(positions)
        self.distance.append(_nearest(tcp, positions))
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
        sequence = None if model is None else getattr(model, "pred_action_seq", None)
        counter = 0 if model is None else int(model.rollout_step_counter)
        if "chunk_mid" not in taken and counter == 5 and sequence is not None:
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
            if "free_post_release" not in taken and self.opened_recently > 0 and self.saw_closed_block and horizontal > 0.01:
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
            speed = self._speed
            moved = float(np.linalg.norm(delta))
            if "grasp_stable" not in taken and speed < 0.02 and moved < 0.01:
                found.append("grasp_stable")
            if "grasp_carry" not in taken and self._carrying(delta):
                found.append("grasp_carry")
        return found

    def note_speed(self, obs):
        fastest = 0.0
        for name in SCENE_BLOCKS:
            velocity = np.asarray(obs["physics"]["blocks"][name]["lin"], dtype=np.float64)
            fastest = max(fastest, float(np.linalg.norm(velocity)))
        self._speed = fastest

    def _carrying(self, delta):
        if not _lift_block_task(self.task) or float(np.linalg.norm(delta)) <= 0.02:
            return False
        if len(self.block_pos) <= 5:
            return False
        current_names = {item[0] for item in _split_contacts(self._latest_contacts)[0]}
        for name, pos in self.block_pos[-1].items():
            if name not in current_names:
                continue
            disp = pos - self.block_pos[-6][name]
            if float(np.linalg.norm(disp)) > 0.01 and float(np.dot(disp, delta)) > 0.0:
                self.carry_evidence = {
                    "task": self.task,
                    "gripper": -1,
                    "block_name": name,
                    "block_contact": True,
                    "block_displacement_m": [float(value) for value in disp],
                    "tcp_displacement_m": [float(value) for value in delta],
                    "contact_names": sorted(current_names),
                }
                return True
        return False


def _split_contacts(rows):
    blocks = []
    scene = []
    for item in rows or []:
        pair = (item.get("body_name"), item.get("link_name"), item.get("joint_name") or "")
        name = item.get("body_name")
        if name in SCENE_BLOCKS or str(name).startswith("block_"):
            blocks.append(pair)
        else:
            scene.append(pair)
    return blocks, scene


def _nearest(tcp, positions):
    if not positions:
        return 0.0
    return min(float(np.linalg.norm(tcp - pos)) for pos in positions.values())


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


def _flipped(before, after, kind):
    if kind == "button":
        part = "buttons"
        name = "base__button"
        light = "led"
    else:
        part = "switches"
        name = "base__switch"
        light = "lightbulb"
    return int(before["logic"][part][name]["logical"]) != int(after["logic"][part][name]["logical"]) or int(
        before["logic"]["lights"][light]["logical"]
    ) != int(after["logic"]["lights"][light]["logical"])


class Scan:
    def __init__(
        self,
        session,
        model,
        preprocess,
        annotations,
        skip,
        used_keys,
        chunk_anchors,
        stop_on,
        wanted,
        clock_factory=None,
        require_camera_bulb=False,
    ):
        self.session = session
        self.model = model
        self.preprocess = preprocess
        self.annotations = annotations
        self.skip = set(skip)
        self.used_keys = used_keys
        self.chunk_anchors = chunk_anchors
        self.stop_on = stop_on
        self.wanted = set(wanted or [])
        self.clock_factory = clock_factory
        self.clock = None
        self.require_camera_bulb = bool(require_camera_bulb)
        self._subtask_idx = 0
        self._bulb_rgb = None
        self.bundles = {}
        self.provisional = {}
        self.events = []
        self.robot_b64 = None
        self.scene_b64 = None
        self.chain = None

    def stop(self) -> bool:
        if self.wanted and self.wanted <= set(self.bundles) and not self._short():
            return True
        if self.stop_on is None:
            return False
        if self.stop_on not in self.bundles:
            return False
        return not self._short()

    def _short(self):
        return [cat for cat, item in self.provisional.items() if len(item["future"]) < _minimum_future(cat)]

    def _key(self, task, step):
        return (self.chain["chain_id"], task, int(step))

    def _make(self, category, task, step_index, obs, contacts_before, contacts_after):
        item = {
            "category": category,
            "chain_id": self.chain["chain_id"],
            "manifest_index": self.chain.get("manifest_index"),
            "task": task,
            "step": int(step_index),
            "prefix_script": copy.deepcopy(self.events),
            "future": [],
            "counters": [],
            "snap": store_obs(obs),
            "policy": capture_policy(self.model),
            "parent_rng": capture_parent_rng(self.model),
            "lang_text": self.annotations[task][0],
            "contacts_before": contacts_before,
            "contacts_after": contacts_after,
            "carry": copy.deepcopy(self.motion.carry_evidence) if category == "grasp_carry" else None,
            "post_event_probe": category in ("button_post", "switch_post"),
            "robot_b64": self.robot_b64,
            "scene_b64": self.scene_b64,
            "place_red": False,
            "rollout_step_counter": None if self.model is None else int(self.model.rollout_step_counter),
        }
        if self.clock is not None:
            item["lock_chunk_rng"] = True
            item["policy_seed"] = int(self.clock.seed)
            item["subtask_idx"] = int(self.clock.subtask_idx)
            item["chunk_idx"] = int(self.clock.chunk_idx)
        return item

    def _accept(self, category, task, step_index, item) -> bool:
        if category in self.skip or category in self.bundles or category in self.provisional:
            return False
        if category == "grasp_carry" and not _lift_block_task(task):
            return False
        key = self._key(task, step_index)
        if key in self.used_keys:
            return False
        anchor = (self.chain["chain_id"], task, int(step_index) // 10)
        if category == "free_translate" and anchor in self.chunk_anchors:
            return False
        if category == "chunk_mid":
            translate = self.provisional.get("free_translate") or self.bundles.get("free_translate")
            if translate and (translate["chain_id"], translate["task"], int(translate["step"]) // 10) == anchor:
                if "free_translate" in self.provisional:
                    self._discard("free_translate")
                else:
                    return False
        self.provisional[category] = item
        self.used_keys.add(key)
        if category == "chunk_mid":
            self.chunk_anchors.add(anchor)
        print(f"snapshot_marked {category} task={task} step={step_index}", flush=True)
        return True

    def _discard(self, category):
        item = self.provisional.pop(category, None)
        if item is None:
            return
        self.used_keys.discard(self._key(item["task"], item["step"]))
        if category == "chunk_mid":
            self.chunk_anchors.discard((item["chain_id"], item["task"], int(item["step"]) // 10))
        print(f"snapshot_discarded {category} future={len(item['future'])}", flush=True)

    def _harvest(self):
        for category, item in list(self.provisional.items()):
            if len(item["future"]) < _minimum_future(category):
                continue
            self.bundles[category] = item
            del self.provisional[category]
            print(f"snapshot_frozen {category} future={len(item['future'])}", flush=True)

    def _discard_rest(self):
        for category in list(self.provisional):
            self._discard(category)

    def task(self, task, step_base_events):
        del step_base_events
        self.session.begin_task(task)
        self.events.append({"op": "begin_task", "task": task})
        if self.model is not None:
            self.model.reset()
            if int(self.model.rollout_step_counter) != 0 or int(self.model.multistep) != 10:
                raise RuntimeError(f"policy chunk state {self.model.rollout_step_counter} / {self.model.multistep}")
        if self.clock is not None:
            self.clock.start_subtask(self._subtask_idx)
            self._subtask_idx += 1
        obs = self.session.observe(True)
        self.motion = Motion(task)
        self.motion.note_speed(obs)
        self.motion._latest_contacts = obs["contacts"]
        self.motion.update(obs, initial=True)
        contacts_prev = _contact_view(obs["contacts"])
        oracle_hit = bool(obs["oracle"])
        want_button = False
        want_switch = False
        step_index = 0
        while step_index < EP_LEN:
            contacts_now = _contact_view(obs["contacts"])
            boundary = {
                "task": task,
                "step_index": step_index,
                "obs": obs,
                "contacts_before": contacts_prev,
                "contacts_after": contacts_now,
            }
            if want_button:
                self._accept("button_post", task, step_index, self._make("button_post", **_make_args(boundary)))
                want_button = False
            if want_switch:
                item = self._make("switch_post", **_make_args(boundary))
                if self._bulb_rgb is None and self.require_camera_bulb:
                    raise RuntimeError("switch_post has no camera yellow-pixel measurement")
                if self._bulb_rgb is not None:
                    item["bulb_yellow"] = self._bulb_rgb
                    item["require_camera_bulb"] = bool(self.require_camera_bulb)
                self._accept("switch_post", task, step_index, item)
                want_switch = False
            taken = self.skip | set(self.bundles) | set(self.provisional)
            for category in self.motion.categories(self.model, taken):
                self._accept(category, task, step_index, self._make(category, **_make_args(boundary)))
            rolling_button = None
            rolling_switch = None
            if "button_pre" not in taken and "led" in task and "lightbulb" not in task:
                rolling_button = self._make("button_pre", **_make_args(boundary))
            if "switch_pre" not in taken and "lightbulb" in task:
                rolling_switch = self._make("switch_pre", **_make_args(boundary))
            if oracle_hit and not self._short():
                break
            counter_before = 0 if self.model is None else int(self.model.rollout_step_counter)
            if self.clock is not None and self.model is not None:
                self.clock.before_step(self.model)
            action = _policy_action(self.model, self.preprocess, obs, self.annotations[task][0])
            stepped = self.session.step(action, include_images=False)
            obs = self.session.observe(True)
            obs["command"] = stepped["command"]
            self.events.append({"op": "step", "bits": obs["command"]["bits"]})
            oracle_hit = oracle_hit or bool(obs["oracle"])
            self.motion.note_speed(obs)
            self.motion._latest_contacts = obs["contacts"]
            self.motion.update(obs)
            if rolling_button is not None and _flipped(boundary["obs"], obs, "button"):
                if self._accept("button_pre", task, step_index, rolling_button):
                    want_button = "button_post" not in (self.skip | set(self.bundles) | set(self.provisional))
            if rolling_switch is not None and _flipped(boundary["obs"], obs, "switch"):
                self._bulb_rgb = _bulb_pixels(boundary["obs"], obs)
                if self._accept("switch_pre", task, step_index, rolling_switch):
                    want_switch = "switch_post" not in (self.skip | set(self.bundles) | set(self.provisional))
            stored = store_obs(obs)
            for item in self.provisional.values():
                item["future"].append(copy.deepcopy(stored))
                item["counters"].append(counter_before)
            self._harvest()
            contacts_prev = contacts_now
            step_index += 1
            if self.stop():
                self._discard_rest()
                return True
        self._discard_rest()
        return oracle_hit


def _make_args(boundary):
    return {
        "task": boundary["task"],
        "step_index": boundary["step_index"],
        "obs": boundary["obs"],
        "contacts_before": boundary["contacts_before"],
        "contacts_after": boundary["contacts_after"],
    }


def _assert_requested_mesa(boot, extra_env) -> None:
    requested = extra_env or {}
    path = boot.get("image_path") or {}
    if requested.get("SKILL3D_RENDERER_MODE") == "passthrough":
        if path.get("mode") != "passthrough" or path.get("injected") or path.get("argument") != "not_intercepted":
            raise RuntimeError(f"getCameraImage was not left untouched: {path}")
    if requested.get("LP_NUM_THREADS") not in (None, ""):
        if str(boot.get("lp_num_threads") or "") != str(requested["LP_NUM_THREADS"]):
            raise RuntimeError(f"LP_NUM_THREADS is {boot.get('lp_num_threads')!r}")
    plugins = [item.get("return") for item in boot.get("plugins") or []]
    if 4 not in plugins:
        raise RuntimeError(f"EGL plugin return is {plugins}")
    renderer = str((boot.get("gl") or {}).get("GL_RENDERER") or "")
    if "llvmpipe" not in renderer.lower():
        raise RuntimeError(f"GL_RENDERER is {renderer}")
    for name in SCENE_BLOCKS:
        block = (boot.get("physics") or {}).get("blocks", {}).get(name)
        if not block or len(block.get("pos") or []) != 3:
            raise RuntimeError(f"missing block pose {name}")


class ChunkClock:
    """Deterministic Torch noise for each new action chunk.

    The material is ``seed|chain_id|subtask_idx|chunk_idx``. Replay restores
    the snapshot's chunk index and applies the same function before ``model.step``.
    """

    def __init__(self, chain_id: str, seed: int = 0):
        self.chain_id = str(chain_id)
        self.seed = int(seed)
        self.subtask_idx = 0
        self.chunk_idx = 0
        self.noises = []

    def start_subtask(self, subtask_idx: int) -> None:
        self.subtask_idx = int(subtask_idx)
        self.chunk_idx = 0

    def before_step(self, model):
        if model is None or int(model.rollout_step_counter) % int(model.multistep) != 0:
            return None
        from smoke_flower_calvin import seed_chunk

        noise = seed_chunk(self.seed, self.chain_id, self.subtask_idx, self.chunk_idx)
        self.chunk_idx += 1
        self.noises.append(noise)
        return noise


def _bulb_pixels(before, after) -> dict:
    """Bulb evidence from camera RGB. Visual-shape RGBA metadata is not read."""
    if not before.get("rgb") or not after.get("rgb"):
        raise RuntimeError("switch camera frames are missing")
    logical_before = int(before["logic"]["lights"]["lightbulb"]["logical"])
    logical_after = int(after["logic"]["lights"]["lightbulb"]["logical"])
    return {
        "camera": "rgb_static",
        "before": _color_count(before["rgb"]["rgb_static"], "yellow"),
        "after": _color_count(after["rgb"]["rgb_static"], "yellow"),
        "turned_on": logical_after > logical_before,
        "logical_before": logical_before,
        "logical_after": logical_after,
        "source": "camera_rgb",
    }


def discover(
    model,
    preprocess,
    annotations,
    chains,
    robot_scene,
    skip,
    used_keys,
    chunk_anchors,
    stop_on,
    wanted,
    *,
    backend="pybullet_direct",
    extra_env=None,
    clock_factory=None,
    require_camera_bulb=False,
):
    """One fresh OS process per chain.

    The locked switch is velocity-controlled. A later reset in the same process
    keeps the contact solver's warm start, so a second chain's switch joint
    disagrees with a replay that is the first episode in its own process.
    """
    if "pybullet" in sys.modules:
        raise RuntimeError("parent imported pybullet")
    scan = None
    boot = None
    scanned = 0
    for index, chain in enumerate(chains):
        if scan is not None and (scan.stop() or set(SLOTS) - set(skip) <= set(scan.bundles)):
            break
        session = WorkerSession(backend, extra_env=extra_env)
        try:
            boot = session.boot
            if backend == "pybullet_direct":
                if boot["effective"]["render_backend"] != "pybullet_direct_cpu_software" or boot["effective"]["use_egl"]:
                    raise RuntimeError(f"discovery worker is not PyBullet DIRECT: {boot['effective']}")
            elif boot["effective"]["render_backend"] != "mesa_surfaceless_egl" or not boot["effective"]["use_egl"]:
                raise RuntimeError(f"discovery worker is not Mesa EGL: {boot['effective']}")
            else:
                _assert_requested_mesa(boot, extra_env)
            if scan is None:
                scan = Scan(
                    session,
                    model,
                    preprocess,
                    annotations,
                    skip,
                    used_keys,
                    chunk_anchors,
                    stop_on,
                    wanted,
                    clock_factory=clock_factory,
                    require_camera_bulb=require_camera_bulb,
                )
            else:
                scan.session = session
            scan._subtask_idx = 0
            scan._bulb_rgb = None
            if scan.clock_factory is not None:
                scan.clock = scan.clock_factory(chain["chain_id"])
            scanned = index + 1
            robot_b64, scene_b64 = robot_scene(chain)
            scan.robot_b64 = robot_b64
            scan.scene_b64 = scene_b64
            scan.chain = chain
            scan.events = []
            session.reset(robot_b64, scene_b64)
            print(f"chain_start {index} {chain['chain_id'][:12]} {chain['sequence']}", flush=True)
            for task in chain["sequence"]:
                if scan.stop() or set(SLOTS) - set(skip) <= set(scan.bundles):
                    break
                print(f"subtask_start {task} frozen={sorted(scan.bundles)}", flush=True)
                success = scan.task(task, None)
                print(f"subtask_end {task} success={success}", flush=True)
                if not success:
                    break
        finally:
            session.close()
    if scan is None or boot is None:
        raise RuntimeError("discovery did not open a chain")
    return scan.bundles, boot, scanned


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


def _flush(records, extra):
    summary = _summary(records, extra)
    write_json(SUMMARY_PATH, summary)
    return summary


def run_gpu():
    import torch
    from flower.evaluation.utils import get_env_state_for_initial_condition
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from skill_handoff_3d.initial_condition import OFFICIAL_KEY_ORDER, rebuild_initial_condition
    from smoke_flower_calvin import load_annotations, nvml_snapshot, official_preprocess, val_transforms
    from transformers import AutoModelForCausalLM, AutoProcessor

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("branch replay must see only physical GPU 2")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG is not :4096:8")
    if "pybullet" in sys.modules:
        raise RuntimeError("parent imported pybullet before the policy load")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("cuda:0 is not the single visible device")
    _enable_deterministic()
    identity = nvml_snapshot()
    if identity["uuid"] != "GPU-3da2d8bd-25d0-349b-f88c-da4e93c7b230":
        raise RuntimeError(f"unexpected GPU uuid {identity['uuid']}")
    if identity["pci_bus_id"] != "00000000:38:00.0":
        raise RuntimeError(f"unexpected GPU pci {identity['pci_bus_id']}")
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
    banned = _forbidden_chain_ids()
    chains = _train_chains(banned)

    def robot_scene(chain):
        condition = rebuild_initial_condition(chain["initial_condition"])
        if list(condition) != OFFICIAL_KEY_ORDER:
            raise RuntimeError(f"initial condition order {list(condition)}")
        robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
        return pack_f64(np.array(robot_obs, dtype=np.float64, copy=True)), pack_f64(
            np.array(scene_obs, dtype=np.float64, copy=True)
        )

    JSONL_PATH.write_text("", encoding="utf-8")
    records = []
    filled = {}
    used_keys = set()
    chunk_anchors = set()
    extra = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "physical_gpu_uuid": identity["uuid"],
        "physical_gpu_pci": identity["pci_bus_id"],
    }
    started = time.perf_counter()
    peak_used = identity.get("memory_used_mib")

    def remember(bundle):
        if "pybullet" in sys.modules:
            raise RuntimeError("parent imported pybullet")
        try:
            fixed, closed = _replay_bundle(bundle, model, preprocess, None, closed=True)
            row = make_record(bundle, fixed, closed)
        except Exception as exc:
            import traceback

            row = {
                "category": bundle["category"],
                "chain_id": bundle["chain_id"],
                "task": bundle["task"],
                "step": bundle["step"],
                "passed": False,
                "failure_phase": "replay_exception",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        finally:
            release_images(bundle)
        append_jsonl(JSONL_PATH, row)
        records.append(row)
        filled[bundle["category"]] = row
        _flush(records, extra)
        print(
            f"snapshot_flushed {bundle['category']} passed={row.get('passed')} phase={row.get('failure_phase')}",
            flush=True,
        )
        return row

    bundles, boot, scanned = discover(
        model, preprocess, annotations, chains, robot_scene, set(), used_keys, chunk_anchors, "grasp_carry", None
    )
    extra["render_backend"] = boot["effective"]["render_backend"]
    extra["worker_cuda_visible_devices"] = boot.get("cuda_visible_devices")
    extra["worker_plugins"] = boot.get("plugins")
    if "grasp_carry" not in bundles:
        extra["elapsed_seconds"] = time.perf_counter() - started
        extra["chains_scanned"] = scanned
        summary = _flush(records, extra)
        print(json.dumps({"summary": str(SUMMARY_PATH), "passed": False, "missing": "grasp_carry"}, indent=2), flush=True)
        raise SystemExit(1)
    row = remember(bundles.pop("grasp_carry"))
    if not row.get("passed"):
        extra["elapsed_seconds"] = time.perf_counter() - started
        extra["chains_scanned"] = scanned
        extra["grasp_carry_failed_fast"] = True
        summary = _flush(records, extra)
        print(json.dumps({"summary": str(SUMMARY_PATH), "passed": False, "stopped": "grasp_carry"}, indent=2), flush=True)
        raise SystemExit(1)
    for slot in SLOTS:
        if slot in bundles:
            remember(bundles.pop(slot))
    if len(filled) < len(SLOTS):
        more, _boot2, scanned_more = discover(
            model,
            preprocess,
            annotations,
            chains,
            robot_scene,
            set(filled),
            used_keys,
            chunk_anchors,
            None,
            [slot for slot in SLOTS if slot not in filled],
        )
        scanned += scanned_more
        for slot in SLOTS:
            if slot in more and slot not in filled:
                remember(more[slot])
    torch.cuda.synchronize()
    sample = nvml_snapshot()
    if sample.get("memory_used_mib") is not None:
        peak_used = max(peak_used or 0, sample["memory_used_mib"])
    revision, dirty = git_status()
    extra.update(
        {
            "elapsed_seconds": time.perf_counter() - started,
            "chains_scanned": scanned,
            "peak_nvml_used_mib": peak_used,
            "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "torch_max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
            "nvml_end": sample,
            "git_revision": revision,
            "git_dirty": bool(dirty),
            "deterministic_warnings": list(DETERMINISTIC_WARNINGS),
        }
    )
    summary = _flush(records, extra)
    print(json.dumps({"summary": str(SUMMARY_PATH), "passed": summary["passed"], "n": summary["n_snapshots"]}, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


def _color_count(rgb, kind: str) -> int:
    """Count pixels of the LED green or the bulb yellow, not the wooden table."""
    image = np.asarray(rgb)
    red = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    blue = image[:, :, 2].astype(np.int16)
    if kind == "green":
        mask = (green > 150) & (red < 80) & (blue < 80)
    else:
        mask = (red > 180) & (green > 180) & (blue < 120)
    return int(np.sum(mask))


def _visible(before, after, turned_on: bool) -> bool:
    if turned_on:
        return after > before and after - before >= 1
    return before > after and before - after >= 1


def run_mesa():
    before_holders = holders()
    reasons = []
    report = {
        "passed": False,
        "protocol": "mesa_surfaceless_egl_cpu",
        "parent_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "holders_before": before_holders,
        "gpu_before": gpu_memory(),
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        reasons.append(f"parent CUDA_VISIBLE_DEVICES is {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    session = None
    try:
        if "pybullet" in sys.modules:
            raise RuntimeError("parent imported pybullet")
        session = WorkerSession("mesa_surfaceless_egl", mesa=True)
        boot = session.boot
        report["boot"] = {
            "cid": boot.get("cid"),
            "other_clients": boot.get("other_clients"),
            "pid": boot.get("pid"),
            "cuda_visible_devices": boot.get("cuda_visible_devices"),
            "plugins": boot.get("plugins"),
            "gl": boot.get("gl"),
            "effective": boot.get("effective"),
            "rgb_stats": boot.get("rgb_stats"),
            "warm_starting_factor": boot.get("warm_starting_factor"),
            "fixed_links": boot.get("fixed_links"),
        }
        plugins = [item.get("return") for item in boot.get("plugins") or []]
        report["plugin_returns"] = plugins
        if not plugins or not any(isinstance(value, int) and value >= 0 for value in plugins):
            reasons.append(f"EGL plugin was not loaded: {plugins}")
        gl = boot.get("gl") or {}
        renderer = str(gl.get("GL_RENDERER") or "")
        vendor = str(gl.get("GL_VENDOR") or "")
        version = str(gl.get("GL_VERSION") or "")
        if "llvmpipe" not in renderer.lower():
            reasons.append(f"GL_RENDERER is not llvmpipe: {renderer}")
        if "mesa" not in vendor.lower():
            reasons.append(f"GL_VENDOR is not Mesa: {vendor}")
        if "mesa" not in version.lower():
            reasons.append(f"GL_VERSION is not Mesa: {version}")
        if boot.get("effective", {}).get("render_backend") != "mesa_surfaceless_egl" or not boot.get("effective", {}).get("use_egl"):
            reasons.append(f"render path {boot.get('effective')}")
        stats = boot.get("rgb_stats") or {}
        if stats.get("rgb_static", {}).get("shape") != [200, 200, 3]:
            reasons.append(f"static shape {stats.get('rgb_static')}")
        if stats.get("rgb_gripper", {}).get("shape") != [84, 84, 3]:
            reasons.append(f"gripper shape {stats.get('rgb_gripper')}")
        if float(stats.get("rgb_static", {}).get("std") or 0) <= 0 or float(stats.get("rgb_gripper", {}).get("std") or 0) <= 0:
            reasons.append(f"empty frame {stats}")
        MESA_DIR.mkdir(parents=True, exist_ok=True)
        write_png(MESA_DIR / "boot_static.png", boot["rgb"]["rgb_static"])
        write_png(MESA_DIR / "boot_gripper.png", boot["rgb"]["rgb_gripper"])
        gripper_before = hashlib.sha256(boot["rgb"]["rgb_gripper"].tobytes()).hexdigest()
        for _ in range(8):
            _move(session, np.array([0.04, 0.0, 0.0]), 1, False)
        moved = session.observe(True)
        write_png(MESA_DIR / "moved_gripper.png", moved["rgb"]["rgb_gripper"])
        gripper_after = hashlib.sha256(moved["rgb"]["rgb_gripper"].tobytes()).hexdigest()
        report["gripper_hash_before"] = gripper_before
        report["gripper_hash_after"] = gripper_after
        if gripper_before == gripper_after:
            reasons.append("wrist camera did not change when the arm moved")
        led_before = session.observe(True)
        led_on = int(led_before["logic"]["lights"]["led"]["logical"]) == 1
        button = led_before["logic"]["buttons"]["base__button"]["pos"]
        approach = np.asarray(button, dtype=np.float64) + np.array([0.0, 0.06, 0.06])
        approach[2] = max(float(approach[2]), float(button[2]) + 0.04)
        _seek(session, approach, -1, 50, 0.03, False)
        changed = False
        pressed = session.observe(False)
        for _ in range(60):
            pressed = _move(session, np.asarray(pressed["logic"]["buttons"]["base__button"]["pos"], dtype=np.float64) - np.asarray(pressed["physics"]["targets"]["target_pos"], dtype=np.float64), -1, False)
            if int(pressed["logic"]["lights"]["led"]["logical"]) != int(led_before["logic"]["lights"]["led"]["logical"]):
                changed = True
                break
        led_after = session.observe(True)
        write_png(MESA_DIR / "led_before.png", led_before["rgb"]["rgb_static"])
        write_png(MESA_DIR / "led_after.png", led_after["rgb"]["rgb_static"])
        if not changed:
            reasons.append("LED logical state did not change")
        green_before = _color_count(led_before["rgb"]["rgb_static"], "green")
        green_after = _color_count(led_after["rgb"]["rgb_static"], "green")
        report["led_green_pixels"] = {"before": green_before, "after": green_after, "turned_on": not led_on}
        if changed and not _visible(green_before, green_after, not led_on):
            reasons.append(f"LED color was not visible in RGB: {green_before} -> {green_after}")
        bulb_before = led_after
        bulb_on = int(bulb_before["logic"]["lights"]["lightbulb"]["logical"]) == 1
        switch = bulb_before["logic"]["switches"]["base__switch"]["pos"]
        approach = np.asarray(switch, dtype=np.float64) + np.array([0.0, -0.06, 0.06])
        approach[2] = max(float(approach[2]), float(switch[2]) + 0.04)
        _seek(session, approach, -1, 50, 0.03, False)
        pressed = bulb_before
        changed = False
        for _ in range(60):
            live = session.observe(False)
            pressed = _move(session, np.asarray(live["logic"]["switches"]["base__switch"]["pos"], dtype=np.float64) - np.asarray(live["physics"]["targets"]["target_pos"], dtype=np.float64), -1, False)
            if int(pressed["logic"]["lights"]["lightbulb"]["logical"]) != int(bulb_before["logic"]["lights"]["lightbulb"]["logical"]):
                changed = True
                break
        bulb_after = session.observe(True)
        write_png(MESA_DIR / "bulb_before.png", bulb_before["rgb"]["rgb_static"])
        write_png(MESA_DIR / "bulb_after.png", bulb_after["rgb"]["rgb_static"])
        if not changed:
            reasons.append("lightbulb logical state did not change")
        yellow_before = _color_count(bulb_before["rgb"]["rgb_static"], "yellow")
        yellow_after = _color_count(bulb_after["rgb"]["rgb_static"], "yellow")
        report["bulb_yellow_pixels"] = {"before": yellow_before, "after": yellow_after, "turned_on": not bulb_on}
        if changed and not _visible(yellow_before, yellow_after, not bulb_on):
            reasons.append(f"bulb color was not visible in RGB: {yellow_before} -> {yellow_after}")
    except Exception as exc:
        import traceback

        reasons.append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
    finally:
        if session is not None:
            session.close()
            report["worker_exit"] = None if session.proc is None else session.proc.returncode
            report["stderr_tail"] = session.stderr_tail()
            if session.proc is not None and session.proc.returncode not in (0, None):
                reasons.append(f"worker exit {session.proc.returncode}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        reasons.append("parent CUDA_VISIBLE_DEVICES changed")
    if "pybullet" in sys.modules:
        reasons.append("parent imported pybullet")
    after_holders = holders()
    report["holders_after"] = after_holders
    report["gpu_after"] = gpu_memory()
    if {item["pid"] for item in before_holders} != {item["pid"] for item in after_holders}:
        reasons.append("hold_gpu2 pid set changed")
    if not before_holders:
        reasons.append("hold_gpu2 was not running")
    report["reasons"] = reasons
    report["passed"] = not reasons
    report["samples"] = str(MESA_DIR)
    write_json(MESA_PATH, report)
    print(json.dumps({"mesa": str(MESA_PATH), "passed": report["passed"], "reasons": reasons}, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


def _assert_float32_entry():
    sample = np.array([0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 0.4], dtype=np.float64)
    once = env_command(sample)
    twice = env_command(once)
    if once.dtype != np.float32 or once.tobytes() != twice.tobytes():
        raise RuntimeError("env_command is not an idempotent float32 entry")
    from smoke_flower_calvin import discretize_gripper

    other = discretize_gripper(sample)
    if other.tobytes() != once.tobytes():
        raise RuntimeError("discretize_gripper is not env_command")
    if "pybullet" in sys.modules:
        raise RuntimeError("importing the float32 entry imported pybullet")


def _script_bundle(session, kind: str):
    prefix = []
    future = []
    marked = {"value": False}

    def begin(task):
        session.begin_task(task)
        prefix.append({"op": "begin_task", "task": task})

    def act(delta, gripper):
        obs = _move(session, delta, gripper, False)
        if marked["value"]:
            shot = session.observe(True)
            shot["command"] = obs["command"]
            future.append(store_obs(shot))
            return shot
        prefix.append({"op": "step", "bits": obs["command"]["bits"]})
        return obs

    def seek(target, gripper, limit, tolerance):
        target = np.asarray(target, dtype=np.float64)
        obs = session.observe(False)
        for _ in range(limit):
            tcp = np.asarray(obs["physics"]["ee_pos"], dtype=np.float64)
            if float(np.linalg.norm(tcp - target)) <= tolerance:
                return obs
            origin = np.asarray(obs["physics"]["targets"]["target_pos"], dtype=np.float64)
            delta = target - origin
            if float(np.linalg.norm(delta)) < 0.004:
                delta = np.zeros(3)
            obs = act(delta, gripper)
        tcp = np.asarray(obs["physics"]["ee_pos"], dtype=np.float64)
        if float(np.linalg.norm(tcp - target)) > tolerance:
            raise RuntimeError(f"{kind} seek failed tcp={tcp.tolist()}")
        return obs

    if kind == "contact":
        session.place_red()
        begin("push_red_block_right")
        seek(np.array([0.12, -0.10, 0.58]), 1, 80, 0.025)
        touched = False
        before = _contact_view(session.observe(False)["contacts"])
        for lower in range(20):
            obs = session.observe(False)
            names = [item["body_name"] for item in obs["contacts"]]
            if "block_red" in names:
                touched = True
                break
            goal = np.array([0.12, -0.10, 0.58 - 0.01 * (lower + 1)])
            for _ in range(8):
                obs = session.observe(False)
                if "block_red" in [item["body_name"] for item in obs["contacts"]]:
                    touched = True
                    break
                before = _contact_view(obs["contacts"])
                origin = np.asarray(obs["physics"]["targets"]["target_pos"], dtype=np.float64)
                act(goal - origin, 1)
                obs = session.observe(False)
                if "block_red" in [item["body_name"] for item in obs["contacts"]]:
                    touched = True
                    break
                if float(np.linalg.norm(np.asarray(obs["physics"]["ee_pos"]) - goal)) < 0.02:
                    break
            if touched:
                break
        if not touched:
            raise RuntimeError("scripted motion never touched block_red")
        after = _contact_view(session.observe(False)["contacts"])
        if "block_red" not in [item["body_name"] for item in after["pairs"]]:
            raise RuntimeError(f"contact set does not name block_red: {after}")
        snap = store_obs(session.observe(True))
        marked["value"] = True
        for _ in range(MIN_FUTURE):
            act(np.array([0.01, 0.0, 0.0]), 1)
        task = "push_red_block_right"
    else:
        obs = session.observe(False)
        if kind == "button":
            light = "led"
            part = "buttons"
            name = "base__button"
            offset = np.array([0.0, 0.06, 0.06])
        else:
            light = "lightbulb"
            part = "switches"
            name = "base__switch"
            offset = np.array([0.0, -0.06, 0.06])
        logical = int(obs["logic"]["lights"][light]["logical"])
        task = f"turn_off_{light}" if logical == 1 else f"turn_on_{light}"
        begin(task)
        position = np.asarray(obs["logic"][part][name]["pos"], dtype=np.float64)
        approach = position + offset
        approach[2] = max(float(approach[2]), float(position[2]) + 0.04)
        seek(approach, -1, 50, 0.03)
        snap = store_obs(session.observe(True))
        marked["value"] = True
        changed = False
        for _ in range(60):
            live = session.observe(False)
            origin = np.asarray(live["physics"]["targets"]["target_pos"], dtype=np.float64)
            point = np.asarray(live["logic"][part][name]["pos"], dtype=np.float64)
            after = act(point - origin, -1)
            if int(after["logic"]["lights"][light]["logical"]) != logical:
                changed = True
                break
        if not changed:
            raise RuntimeError(f"{name} did not flip")
        before = None
        after_contacts = _contact_view(session.observe(False)["contacts"])
        for _ in range(MIN_PROBE):
            act(np.array([0.004, 0.0, 0.0]), -1)
        after = after_contacts
    parent_rng = capture_parent_rng(None)
    bundle = {
        "category": kind,
        "chain_id": "cpu-precheck",
        "task": task,
        "step": len([item for item in prefix if item["op"] == "step"]),
        "prefix_script": prefix,
        "future": future,
        "counters": list(range(len(future))),
        "snap": snap,
        "policy": None,
        "parent_rng": parent_rng,
        "lang_text": task,
        "contacts_before": before if kind == "contact" else _contact_view(snap["contacts"]),
        "contacts_after": after,
        "carry": None,
        "post_event_probe": kind in ("button", "switch"),
        "place_red": kind == "contact",
        "robot_b64": None,
        "scene_b64": None,
    }
    if kind != "contact":
        bundle["probe_steps"] = MIN_PROBE
        if bundle["snap"]["oracle"]:
            raise RuntimeError(f"{task} was already true before the flip")
        if not any(step["oracle"] for step in future):
            raise RuntimeError(f"{task} never became true on the discovery future")
    return bundle


def _cpu_case(kind, robot_b64, scene_b64):
    session = WorkerSession("pybullet_direct")
    try:
        session.reset(robot_b64, scene_b64)
        bundle = _script_bundle(session, kind)
        bundle["robot_b64"] = robot_b64
        bundle["scene_b64"] = scene_b64
        catalog = session.boot["fixed_links"]
    finally:
        session.close()
    def source_factory():
        queue = [command_from_bits(step["command"]["bits"]) for step in bundle["future"]]

        def source(_obs):
            return queue.pop(0)

        return source

    fixed, closed = _replay_bundle(
        bundle,
        None,
        None,
        source_factory if kind == "button" else None,
        closed=kind == "button",
    )
    report = {
        "kind": kind,
        "task": bundle["task"],
        "prefix_steps": len([item for item in bundle["prefix_script"] if item["op"] == "step"]),
        "future_steps": len(bundle["future"]),
        "post_event_probe_steps": MIN_PROBE if kind in ("button", "switch") else 0,
        "fixed": _public_layer(fixed),
        "closed": None if closed is None else _public_layer(closed),
        "fixed_first_success_step": _firsts(fixed),
        "closed_first_success_step": None if closed is None else _firsts(closed),
        "snap_contacts": bundle["snap"].get("contacts"),
        "support_contacts": bundle["snap"].get("support_contacts"),
        "command_dtype": "float32",
        "passed": bool(fixed and fixed.get("passed") and (closed is None or closed.get("passed"))),
    }
    if kind in ("button", "switch") and (report["fixed_first_success_step"] or {}).get("discovery") is None:
        report["passed"] = False
        report["error"] = f"{kind} discovery first_success_step is null"
    if kind == "contact":
        multi = [row for row in catalog if len({item["link_name"] for item in row["links"]}) >= 2]
        report["fixed_links"] = catalog
        report["named_links_distinct"] = bool(multi)
        if not multi:
            report["passed"] = False
            report["error"] = "no fixed body exposes two distinct link names"
        table = next((row for row in catalog if row["body_name"] == "table"), None)
        support = bundle["snap"].get("support_contacts") or []
        table_links = set()
        if table:
            table_links = {item["link_name"] for item in table["links"]}
        touched = [item for item in support if item.get("other_body") == "table"]
        report["table_support"] = touched
        if table_links and touched:
            if any(item.get("other_link") not in table_links for item in touched):
                report["passed"] = False
                report["error"] = "table support contact is not a catalog link name"
            if len(table_links) < 2:
                report["passed"] = False
    release_images(bundle)
    return report


def run_cpu():
    before = holders()
    report = {
        "passed": False,
        "protocol": "subprocess_client0_float32",
        "parent_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "holders_before": before,
        "gpu_before": gpu_memory(),
    }
    reasons = []
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        reasons.append("CPU precheck saw a GPU")
    try:
        _assert_float32_entry()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "99"
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "test_cuda_visible_unchanged.py")], env=env)
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
            raise RuntimeError("import test changed the parent CUDA_VISIBLE_DEVICES")
        from flower.evaluation.utils import get_env_state_for_initial_condition
        from skill_handoff_3d.initial_condition import OFFICIAL_KEY_ORDER, rebuild_initial_condition

        if "pybullet" in sys.modules:
            raise RuntimeError("parent imported pybullet")
        chain = _train_chains(_forbidden_chain_ids())[0]
        condition = rebuild_initial_condition(chain["initial_condition"])
        if list(condition) != OFFICIAL_KEY_ORDER:
            raise RuntimeError(f"initial condition order {list(condition)}")
        robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
        robot_b64 = pack_f64(np.array(robot_obs, dtype=np.float64, copy=True))
        scene_b64 = pack_f64(np.array(scene_obs, dtype=np.float64, copy=True))
        # The Train start sets the switch joint above its trigger (0.088 > 0.055) and the
        # velocity motor holds it there, so a press cannot release it. The switch case uses
        # the environment default, where the joint rests at 0 and the press flips the bulb.
        resting = WorkerSession("pybullet_direct")
        try:
            switch_robot = resting.boot["robot_b64"]
            switch_scene = resting.boot["scene_b64"]
            resting_joint = float(resting.boot["logic"]["switches"]["base__switch"]["joint"])
            resting_bulb = int(resting.boot["logic"]["lights"]["lightbulb"]["logical"])
        finally:
            resting.close()
        if resting_joint > 0.02 or resting_bulb != 0:
            raise RuntimeError(f"default switch is not at rest: joint={resting_joint} bulb={resting_bulb}")
        report["switch_fixture"] = "default_reset_joint_at_rest"
        report["cases"] = {}
        for kind in ("contact", "button", "switch"):
            try:
                start_robot = switch_robot if kind == "switch" else robot_b64
                start_scene = switch_scene if kind == "switch" else scene_b64
                report["cases"][kind] = _cpu_case(kind, start_robot, start_scene)
            except Exception as exc:
                import traceback

                report["cases"][kind] = {
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            if not report["cases"][kind].get("passed"):
                reasons.append(f"{kind} failed")
    except Exception as exc:
        import traceback

        reasons.append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
    after = holders()
    report["holders_after"] = after
    report["gpu_after"] = gpu_memory()
    if {item["pid"] for item in before} != {item["pid"] for item in after}:
        reasons.append("hold_gpu2 pid set changed")
    if not before:
        reasons.append("hold_gpu2 was not running")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        reasons.append("parent CUDA_VISIBLE_DEVICES changed")
    if "pybullet" in sys.modules:
        reasons.append("parent imported pybullet")
    report["reasons"] = reasons
    report["passed"] = not reasons
    write_json(CPU_PATH, report)
    print(json.dumps({"cpu_precheck": str(CPU_PATH), "passed": report["passed"], "reasons": reasons}, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-precheck", action="store_true")
    parser.add_argument("--mesa-precheck", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    flower = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
    sys.path.insert(0, str(flower))
    sys.path.insert(0, str(flower / "calvin_env"))
    if args.mesa_precheck:
        run_mesa()
        return
    if args.cpu_precheck:
        run_cpu()
        return
    run_gpu()


if __name__ == "__main__":
    main()
