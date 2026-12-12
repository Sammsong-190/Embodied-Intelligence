#!/usr/bin/env python3
"""Two-chain Mesa concurrency pilot: sequential LP=8 versus two LP=4 workers.

The GPU process keeps one frozen FLOWER policy. Each inference request holds
a lock, restores that chain's chunk state, and runs batch size 1. Each chain
owns a fresh Mesa process. This script does not collect the 100 Train-Calib
rollouts and does not start Gate 1.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
TRAIN_MANIFEST = ROOT / "outputs" / "manifests" / "train.json"
OUT_DIR = ROOT / "outputs" / "audits" / "concurrency_pilot_2"
ORDER_PATH = OUT_DIR / "train_calib_order.json"
THREAD_PATH = OUT_DIR / "thread_equivalence_cpu.json"
SUMMARY_PATH = OUT_DIR / "summary.json"

NATURAL_PREFIX = "gate1-natural-v1/"
CALIB_PREFIX = "gate1-calib-v1/"
EXPECTED_FIRST = "64650e773c03d45a9e8d92cfc1d4f49d60d20517f8a16aece3c006bcff1d9f86"
EXPECTED_SECOND = "681ea6dd99e905b4d2893811082eed7786512b5346a089fab85a38406d23350b"
A_PREV = ("move_slider_left", "move_slider_right")
A_NEXT = ("lift_red_block_slider", "lift_blue_block_slider", "lift_pink_block_slider")
B_PREV = ("lift_red_block_table", "lift_blue_block_table", "lift_pink_block_table")
FIXED_ACTIONS = (
    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    [0.0, 0.2, 0.0, 0.0, 0.0, 0.0, -1.0],
    [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, -1.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _classify_pair(prev_task: str, next_task: str):
    if prev_task in A_PREV and next_task in A_NEXT:
        return "A_slider_to_lift_slider"
    if prev_task in B_PREV and next_task == "place_in_drawer":
        return "B_lift_table_to_place_in_drawer"
    if prev_task in B_PREV and next_task == "stack_block":
        return "B_lift_table_to_stack_block"
    return None


def _directed(chain: dict) -> bool:
    sequence = chain["sequence"]
    for prev_task, next_task in zip(sequence, sequence[1:]):
        if _classify_pair(prev_task, next_task) is not None:
            return True
    return False


def train_calib_selection(train: dict | None = None) -> dict:
    if train is None:
        train = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
    chains = list(train["chains"])
    if len(chains) != 700:
        raise RuntimeError(f"train.json has {len(chains)} chains")
    natural = sorted(chains, key=lambda chain: _sha256_text(NATURAL_PREFIX + chain["chain_id"]))[:100]
    natural_ids = {chain["chain_id"] for chain in natural}
    directed_ids = {chain["chain_id"] for chain in chains if _directed(chain)}
    union = natural_ids | directed_ids
    remaining = [chain for chain in chains if chain["chain_id"] not in union]
    ordered = sorted(remaining, key=lambda chain: _sha256_text(CALIB_PREFIX + chain["chain_id"]))
    if len(natural_ids) != 100 or len(directed_ids) != 213 or len(union) != 287 or len(ordered) != 413:
        raise RuntimeError(
            f"Train-Calib split is {len(natural_ids)}/{len(directed_ids)}/{len(union)}/{len(ordered)}"
        )
    ids = [chain["chain_id"] for chain in ordered]
    if ids[0] != EXPECTED_FIRST or ids[1] != EXPECTED_SECOND:
        raise RuntimeError(f"pilot chain ids are {ids[0]} {ids[1]}")
    if not ids[0].startswith("64650e773c03") or not ids[1].startswith("681ea6dd99e9"):
        raise RuntimeError("pilot chain prefixes drifted")
    return {
        "train_chains": 700,
        "train_manifest_sha256": hashlib.sha256(TRAIN_MANIFEST.read_bytes()).hexdigest(),
        "natural_key": 'SHA256("gate1-natural-v1/" + chain_id)',
        "natural_count": 100,
        "directed_definition": (
            "move_slider_left/right -> lift_*_block_slider, "
            "lift_*_block_table -> place_in_drawer, "
            "lift_*_block_table -> stack_block"
        ),
        "directed_ab_count": 213,
        "union_count": 287,
        "overlap_count": len(natural_ids & directed_ids),
        "train_calib_count": 413,
        "calib_key": 'SHA256("gate1-calib-v1/" + chain_id)',
        "calib_order": "ascending",
        "ordered_ids_sha256": _sha256_text("\n".join(ids)),
        "chain_ids": ids,
        "pilot_chain_ids": ids[:2],
        "pilot_chains": [
            {
                "chain_id": chain["chain_id"],
                "sequence": list(chain["sequence"]),
                "initial_condition": chain["initial_condition"],
            }
            for chain in ordered[:2]
        ],
        "collected_calib_chains": 0,
    }


def _slim_boot(boot) -> dict:
    return {
        "pid": boot.get("pid"),
        "cid": boot.get("cid"),
        "other_clients": boot.get("other_clients"),
        "cuda_visible_devices": boot.get("cuda_visible_devices"),
        "lp_num_threads": boot.get("lp_num_threads"),
        "plugins": boot.get("plugins"),
        "gl": boot.get("gl"),
        "image_path": boot.get("image_path"),
        "use_egl": (boot.get("effective") or {}).get("use_egl"),
        "cameras": (boot.get("effective") or {}).get("cameras"),
    }


def _assert_boot(boot, lp: str) -> None:
    path = boot.get("image_path") or {}
    if path.get("mode") != "passthrough" or path.get("injected") or path.get("argument") != "not_intercepted":
        raise RuntimeError(f"getCameraImage was not left untouched: {path}")
    if str(boot.get("lp_num_threads") or "") != str(lp):
        raise RuntimeError(f"LP_NUM_THREADS is {boot.get('lp_num_threads')!r}, expected {lp}")
    plugins = [item.get("return") for item in boot.get("plugins") or []]
    if 4 not in plugins:
        raise RuntimeError(f"EGL plugin return is {plugins}")
    renderer = str((boot.get("gl") or {}).get("GL_RENDERER") or "")
    if "llvmpipe" not in renderer.lower():
        raise RuntimeError(f"GL_RENDERER is {renderer}")
    cameras = (boot.get("effective") or {}).get("cameras") or {}
    if cameras.get("static") != {"width": 200, "height": 200} or cameras.get("gripper") != {"width": 84, "height": 84}:
        raise RuntimeError(f"camera config {cameras}")
    if int(boot.get("cid", -1)) != 0 or boot.get("other_clients"):
        raise RuntimeError(f"worker is not sole cid 0: {boot.get('cid')} {boot.get('other_clients')}")


def _frame_arrays(obs):
    import numpy as np

    static = np.ascontiguousarray(obs["rgb"]["rgb_static"], dtype=np.uint8)
    gripper = np.ascontiguousarray(obs["rgb"]["rgb_gripper"], dtype=np.uint8)
    if tuple(static.shape) != (200, 200, 3) or tuple(gripper.shape) != (84, 84, 3):
        raise RuntimeError(f"camera shapes {static.shape} {gripper.shape}")
    return static, gripper


def _sha256_array(array) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _shutdown(session) -> int:
    proc = session.proc
    session.close()
    code = None if proc is None else proc.returncode
    if code != 0:
        raise RuntimeError(f"worker exit {code}: {session.stderr_tail()}")
    return int(code)


def _render_fixed(lp: str, robot_b64: str, scene_b64: str):
    from skill_handoff_3d.env_action import env_command
    from skill_handoff_3d.worker_session import WorkerSession

    session = WorkerSession(
        "mesa_surfaceless_egl",
        extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": lp},
        exclusive=True,
    )
    frames = []
    try:
        _assert_boot(session.boot, lp)
        session.reset(robot_b64, scene_b64)
        observed = session.observe(True)
        static, gripper = _frame_arrays(observed)
        frames.append(("reset", static, gripper))
        for index, values in enumerate(FIXED_ACTIONS):
            stepped = session.step(env_command(values), include_images=True, timeout=180)
            static, gripper = _frame_arrays(stepped)
            frames.append((index, static, gripper))
        code = _shutdown(session)
    except Exception:
        session.close()
        raise
    return {"boot": _slim_boot(session.boot), "frames": frames, "exit": code}


def _compare_renders(left, right) -> dict:
    import numpy as np

    rows = []
    equal = len(left["frames"]) == len(right["frames"]) and len(left["frames"]) == 6
    for first, second in zip(left["frames"], right["frames"]):
        label = first[0]
        for camera, a_image, b_image in (
            ("rgb_static", first[1], second[1]),
            ("rgb_gripper", first[2], second[2]),
        ):
            same = bool(a_image.shape == b_image.shape and np.array_equal(a_image, b_image))
            mae = None
            if a_image.shape == b_image.shape:
                mae = float(np.abs(a_image.astype(np.int16) - b_image.astype(np.int16)).mean())
            equal = equal and same and mae == 0.0
            rows.append(
                {
                    "frame": label,
                    "camera": camera,
                    "shape": list(a_image.shape),
                    "lp8_sha256": _sha256_array(a_image),
                    "lp4_sha256": _sha256_array(b_image),
                    "byte_equal": same,
                    "mae": mae,
                }
            )
    return {"byte_equal": equal, "frames": rows}


def run_cpu_precheck() -> int:
    import subprocess

    import numpy as np
    from smoke_flower_calvin import _holder_pids, _official_state

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    before = _holder_pids()
    reasons = []
    report = {
        "passed": False,
        "protocol": "lp8_vs_lp4_passthrough_5steps",
        "parent_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "holders_before": list(before),
        "fixed_actions": [list(env_row) for env_row in FIXED_ACTIONS],
    }
    try:
        if "pybullet" in sys.modules:
            raise RuntimeError("parent imported pybullet")
        child = os.environ.copy()
        child["CUDA_VISIBLE_DEVICES"] = "99"
        subprocess.check_call(
            [sys.executable, str(ROOT / "scripts" / "test_cuda_visible_unchanged.py")],
            env=child,
        )
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
            raise RuntimeError("import test changed the parent CUDA_VISIBLE_DEVICES")
        selection = train_calib_selection()
        _write_json(ORDER_PATH, selection)
        report["train_calib"] = {
            "train_chains": selection["train_chains"],
            "natural_count": selection["natural_count"],
            "directed_ab_count": selection["directed_ab_count"],
            "union_count": selection["union_count"],
            "train_calib_count": selection["train_calib_count"],
            "ordered_ids_sha256": selection["ordered_ids_sha256"],
            "pilot_chain_ids": selection["pilot_chain_ids"],
            "order_path": str(ORDER_PATH),
        }
        train = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
        chain = next(item for item in train["chains"] if item["chain_id"] == EXPECTED_FIRST)
        robot_b64, scene_b64, _order = _official_state(chain)
        left = _render_fixed("8", robot_b64, scene_b64)
        right = _render_fixed("4", robot_b64, scene_b64)
        compared = _compare_renders(left, right)
        report["lp8"] = {"boot": left["boot"], "exit": left["exit"]}
        report["lp4"] = {"boot": right["boot"], "exit": right["exit"]}
        report["comparison"] = compared
        report["passed"] = bool(
            compared["byte_equal"]
            and left["exit"] == 0
            and right["exit"] == 0
            and str(left["boot"]["lp_num_threads"]) == "8"
            and str(right["boot"]["lp_num_threads"]) == "4"
        )
        if not report["passed"]:
            reasons.append("lp8_and_lp4_pixels_differ")
    except Exception as exc:
        reasons.append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    after = _holder_pids()
    report["holders_after"] = list(after)
    report["holder_unchanged"] = list(before) == list(after)
    report["reasons"] = reasons
    if not report["holder_unchanged"]:
        report["passed"] = False
        report["reasons"].append("hold_gpu2_pid_changed")
    if "pybullet" in sys.modules:
        report["passed"] = False
        report["reasons"].append("parent_imported_pybullet")
    _write_json(THREAD_PATH, report)
    print(json.dumps({"passed": report["passed"], "reasons": report["reasons"], "path": str(THREAD_PATH)}), flush=True)
    return 0 if report["passed"] else 1


class ChainSlot:
    def __init__(self, chain_id: str):
        self.chain_id = chain_id
        self.rollout_step_counter = 0
        self.pred_action_seq = None
        self.subtask_idx = 0
        self.chunk_idx = 0
        self.queue_waits = []
        self.forward_times = []


class PolicyService:
    """One GPU policy. The lock admits a single batch-1 request."""

    def __init__(self, model):
        import torch

        self.model = model
        self.lock = threading.Lock()
        self.preprocess_lock = threading.Lock()
        self.torch = torch
        self.real_randn = torch.randn
        if int(model.multistep) != 10:
            raise RuntimeError(f"action chunk is {model.multistep}, expected 10")

    def begin_subtask(self, slot: ChainSlot, subtask_idx: int) -> None:
        slot.subtask_idx = int(subtask_idx)
        slot.chunk_idx = 0
        slot.rollout_step_counter = 0
        slot.pred_action_seq = None

    def step(self, slot: ChainSlot, obs, goal):
        import numpy as np

        torch = self.torch
        queued = time.perf_counter()
        with self.lock:
            slot.queue_waits.append(time.perf_counter() - queued)
            self.model.rollout_step_counter = int(slot.rollout_step_counter)
            self.model.pred_action_seq = slot.pred_action_seq
            chunk_record = None
            new_chunk = int(self.model.rollout_step_counter) % int(self.model.multistep) == 0
            if new_chunk:
                from smoke_flower_calvin import seed_chunk

                seeded = seed_chunk(0, slot.chain_id, slot.subtask_idx, slot.chunk_idx)
                captured = []

                def hooked(*args, **kwargs):
                    tensor = self.real_randn(*args, **kwargs)
                    captured.append(np.array(tensor.detach().contiguous().cpu().numpy(), copy=True))
                    return tensor

                torch.randn = hooked
                try:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    with torch.inference_mode():
                        action = self.model.step(obs, goal)
                    torch.cuda.synchronize()
                    slot.forward_times.append(time.perf_counter() - started)
                finally:
                    torch.randn = self.real_randn
                if not captured:
                    raise RuntimeError("chunk forward did not sample torch.randn")
                blob = b""
                calls = []
                for array in captured:
                    raw = np.ascontiguousarray(array).tobytes()
                    blob += len(raw).to_bytes(8, "little") + raw
                    calls.append(
                        {
                            "shape": list(array.shape),
                            "dtype": str(array.dtype),
                            "sha256": hashlib.sha256(raw).hexdigest(),
                        }
                    )
                sequence = self.model.pred_action_seq.detach().float().cpu().numpy()
                chunk = np.ascontiguousarray(sequence, dtype=np.float32).reshape(10, 7)
                chunk_record = {
                    "subtask_idx": slot.subtask_idx,
                    "chunk_idx": slot.chunk_idx,
                    "seed": seeded,
                    "noise_sha256": hashlib.sha256(blob).hexdigest(),
                    "noise_calls": calls,
                    "action_chunk_sha256": hashlib.sha256(chunk.tobytes()).hexdigest(),
                    "action_chunk_shape": [10, 7],
                    "action_chunk_dtype": "float32",
                }
                slot.chunk_idx += 1
            else:
                torch.cuda.synchronize()
                with torch.inference_mode():
                    action = self.model.step(obs, goal)
                torch.cuda.synchronize()
            slot.rollout_step_counter = int(self.model.rollout_step_counter)
            slot.pred_action_seq = self.model.pred_action_seq
            return action, chunk_record


def _time_stats(values) -> dict:
    if not values:
        return {"n": 0, "sum": 0.0, "mean": 0.0, "min": None, "max": None}
    return {
        "n": len(values),
        "sum": float(sum(values)),
        "mean": float(sum(values) / len(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _event_sha(events: dict) -> str:
    raw = json.dumps(events, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def rollout_chain(
    session,
    service: PolicyService,
    chain,
    annotations,
    official,
    chain_index: int,
    *,
    record_reset: bool = False,
    log_prefix: str = "",
) -> dict:
    import numpy as np
    from skill_handoff_3d.env_action import command_sha256, env_command
    from smoke_flower_calvin import EP_LEN, official_preprocess

    _assert_boot(session.boot, str(session.extra_env["LP_NUM_THREADS"]))
    from smoke_flower_calvin import _official_state

    robot_b64, scene_b64, key_order = _official_state(chain)
    session.reset(robot_b64, scene_b64)
    reset_rgb = None
    if record_reset:
        reset_obs = session.observe(True)
        reset_static, reset_gripper = _frame_arrays(reset_obs)
        reset_rgb = {
            "rgb_static_sha256": _sha256_array(reset_static),
            "rgb_gripper_sha256": _sha256_array(reset_gripper),
            "rgb_static_shape": [200, 200, 3],
            "rgb_gripper_shape": [84, 84, 3],
        }
    slot = ChainSlot(chain["chain_id"])
    preprocess_lock = service.preprocess_lock
    subtasks = []
    chunks = []
    env_times = []
    completed = 0
    first_failure = None
    chain_first_success = None
    global_step = 0
    started = time.perf_counter()
    for subtask_idx, name in enumerate(chain["sequence"]):
        session.begin_task(name)
        raw = session.observe(True)
        service.begin_subtask(slot, subtask_idx)
        lang = annotations[name][0]
        goal = {"lang_text": lang}
        success = False
        reason = None
        steps = []
        first_success_step = None
        print(f"{log_prefix}mode_chain {chain_index} subtask_start {name}", flush=True)
        for _ in range(EP_LEN):
            with preprocess_lock:
                obs = official_preprocess(
                    {"rgb_static": raw["rgb"]["rgb_static"], "rgb_gripper": raw["rgb"]["rgb_gripper"]},
                    official,
                )
            action, chunk_record = service.step(slot, obs, goal)
            if chunk_record is not None:
                chunk_record["global_step"] = global_step
                chunk_record["subtask_step"] = len(steps)
                chunks.append(chunk_record)
            command = env_command(action)
            sent = command_sha256(command)
            env_started = time.perf_counter()
            raw = session.step(command, include_images=True, timeout=300)
            env_times.append(time.perf_counter() - env_started)
            if raw["command"]["sha256"] != sent:
                raise RuntimeError("environment command bytes differ from the float32 vector")
            values = np.asarray(command, dtype=np.float32).reshape(7)
            if not np.isfinite(values).all():
                reason = "nan_action"
                break
            static, gripper = _frame_arrays(raw)
            oracle = bool(raw["oracle"])
            events = raw["events"]
            steps.append(
                {
                    "action_sha256": sent,
                    "action_bits": [int(item) for item in raw["command"]["bits"]],
                    "rgb_static_sha256": _sha256_array(static),
                    "rgb_gripper_sha256": _sha256_array(gripper),
                    "rgb_static_shape": [200, 200, 3],
                    "rgb_gripper_shape": [84, 84, 3],
                    "event_sha256": _event_sha(events),
                    "events": events,
                    "oracle": oracle,
                }
            )
            if oracle and first_success_step is None:
                first_success_step = len(steps) - 1
            if oracle and chain_first_success is None:
                chain_first_success = global_step
            global_step += 1
            if len(steps) % 60 == 0:
                print(f"{log_prefix}mode_chain {chain_index} subtask_progress {name} steps={len(steps)}", flush=True)
            if oracle:
                success = True
                break
        if reason is None and not success:
            reason = "timeout_360"
        print(
            f"{log_prefix}mode_chain {chain_index} subtask_end {name} steps={len(steps)} success={success} failure={reason}",
            flush=True,
        )
        subtasks.append(
            {
                "name": name,
                "steps": len(steps),
                "success": success,
                "failure": None if success else reason,
                "first_success_step": first_success_step,
                "oracle": [bool(item["oracle"]) for item in steps],
                "records": steps,
            }
        )
        if success:
            completed += 1
        else:
            first_failure = {"name": name, "steps": len(steps), "reason": reason}
            break
    return {
        "chain_index": chain_index,
        "chain_id": chain["chain_id"],
        "sequence": list(chain["sequence"]),
        "initial_condition_key_order": key_order,
        "policy_seed": 0,
        "lp_num_threads": str(session.extra_env["LP_NUM_THREADS"]),
        "worker_pid": session.boot.get("pid"),
        "worker_cid": session.boot.get("cid"),
        "boot": _slim_boot(session.boot),
        "completed_prefix": completed,
        "first_failure": first_failure,
        "first_success_step": chain_first_success,
        "subtasks": subtasks,
        "chunks": chunks,
        "forward_seconds": _time_stats(slot.forward_times),
        "queue_wait_seconds": _time_stats(slot.queue_waits),
        "env_step_seconds": _time_stats(env_times),
        "env_steps": global_step,
        "rollout_seconds": time.perf_counter() - started,
        "reset_rgb": reset_rgb,
        "queue_waits": [float(value) for value in slot.queue_waits],
        "terminal": {
            "completed_prefix": completed,
            "subtask_success": [bool(item["success"]) for item in subtasks],
            "first_failure": first_failure,
            "first_success_step": chain_first_success,
        },
    }


class NvmlSampler:
    def __init__(self):
        from smoke_flower_calvin import nvml_snapshot

        self.snapshot = nvml_snapshot
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="nvml-sampler", daemon=True)

    def _run(self):
        while not self.stop.wait(2.0):
            try:
                self.samples.append(self.snapshot())
            except Exception as exc:
                self.samples.append({"error": str(exc)})

    def __enter__(self):
        self.samples.append(self.snapshot())
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.stop.set()
        self.thread.join(timeout=5)
        try:
            self.samples.append(self.snapshot())
        except Exception as exc:
            self.samples.append({"error": str(exc)})

    def peak_used(self):
        used = [int(item["memory_used_mib"]) for item in self.samples if "memory_used_mib" in item]
        return max(used) if used else None


def _open_worker(lp: str, exclusive: bool):
    from skill_handoff_3d.worker_session import WorkerSession

    started = time.perf_counter()
    session = WorkerSession(
        "mesa_surfaceless_egl",
        extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": str(lp)},
        exclusive=exclusive,
    )
    _assert_boot(session.boot, str(lp))
    return session, time.perf_counter() - started


def _run_one(session, service, chain, annotations, official, index, sink: dict):
    try:
        sink["record"] = rollout_chain(session, service, chain, annotations, official, index)
        sink["rollout_finished"] = time.perf_counter()
        sink["exit"] = _shutdown(session)
        sink["record"]["worker_exit"] = sink["exit"]
        sink["record"]["terminal"]["worker_exit"] = sink["exit"]
    except Exception:
        sink["error"] = traceback.format_exc()
        print(sink["error"], flush=True)
        try:
            session.close()
        except Exception:
            pass


def run_mode(name: str, lp: str, parallel: bool, chains, service, annotations, official) -> dict:
    import torch
    from smoke_flower_calvin import nvml_snapshot

    path = OUT_DIR / f"mode_{name}.jsonl"
    path.write_text("", encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    e2e_started = time.perf_counter()
    boots = []
    records = []
    errors = []
    with NvmlSampler() as sampler:
        if not parallel:
            rollout_sum = 0.0
            for index, chain in enumerate(chains):
                session, boot_seconds = _open_worker(lp, exclusive=True)
                boots.append(boot_seconds)
                sink = {}
                _run_one(session, service, chain, annotations, official, index, sink)
                if "record" in sink:
                    rollout_sum += float(sink["record"]["rollout_seconds"])
                    records.append(sink["record"])
                    _append_jsonl(path, sink["record"])
                else:
                    errors.append({"chain_id": chain["chain_id"], "traceback": sink.get("error")})
            rollout_wall = rollout_sum
        else:
            barrier = threading.Barrier(len(chains))
            sinks = [{} for _chain in chains]

            def runner(index, chain, sink):
                session = None
                try:
                    session, boot_seconds = _open_worker(lp, exclusive=False)
                    sink["boot_seconds"] = boot_seconds
                    barrier.wait(timeout=600)
                    sink["t0"] = time.perf_counter()
                    _run_one(session, service, chain, annotations, official, index, sink)
                    sink["t1"] = sink.get("rollout_finished", time.perf_counter())
                    session = None
                except Exception:
                    barrier.abort()
                    sink["error"] = traceback.format_exc()
                    print(sink["error"], flush=True)
                    if session is not None:
                        try:
                            session.close()
                        except Exception:
                            pass

            threads = [
                threading.Thread(target=runner, args=(index, chain, sink), name=f"chain-{index}")
                for index, (chain, sink) in enumerate(zip(chains, sinks))
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            boots = [float(sink.get("boot_seconds") or 0.0) for sink in sinks]
            starts = [sink["t0"] for sink in sinks if "t0" in sink]
            ends = [sink["t1"] for sink in sinks if "t1" in sink]
            rollout_wall = max(ends) - min(starts) if starts and ends else 0.0
            for chain, sink in zip(chains, sinks):
                if "record" in sink:
                    records.append(sink["record"])
                    _append_jsonl(path, sink["record"])
                else:
                    errors.append({"chain_id": chain["chain_id"], "traceback": sink.get("error")})
        nvml_end = nvml_snapshot()
        peak_nvml = sampler.peak_used()
    e2e_seconds = time.perf_counter() - e2e_started
    steps = sum(int(record["env_steps"]) for record in records)
    return {
        "mode": name,
        "lp_num_threads": str(lp),
        "parallel_workers": 2 if parallel else 1,
        "e2e_seconds": e2e_seconds,
        "rollout_wall_seconds": rollout_wall,
        "worker_boot_seconds": boots,
        "worker_boot_seconds_sum": float(sum(boots)),
        "env_steps": steps,
        "steps_per_second": steps / rollout_wall if rollout_wall else 0.0,
        "forward_seconds_sum": float(sum(record["forward_seconds"]["sum"] for record in records)),
        "forward_calls": int(sum(record["forward_seconds"]["n"] for record in records)),
        "env_step_seconds_sum": float(sum(record["env_step_seconds"]["sum"] for record in records)),
        "queue_wait_seconds_sum": float(sum(record["queue_wait_seconds"]["sum"] for record in records)),
        "queue_wait_seconds_mean": (
            float(sum(record["queue_wait_seconds"]["sum"] for record in records) / max(steps, 1))
        ),
        "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "torch_max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "nvml_end": nvml_end,
        "nvml_peak_used_mib": peak_nvml,
        "chains": [
            {
                "chain_id": record["chain_id"],
                "completed_prefix": record["completed_prefix"],
                "env_steps": record["env_steps"],
                "rollout_seconds": record["rollout_seconds"],
                "first_success_step": record["first_success_step"],
                "worker_exit": record["worker_exit"],
                "n_chunks": len(record["chunks"]),
                "forward_seconds": record["forward_seconds"],
                "env_step_seconds": record["env_step_seconds"],
                "queue_wait_seconds": record["queue_wait_seconds"],
            }
            for record in records
        ],
        "errors": errors,
        "jsonl": str(path),
        "_records": records,
    }


def _same_steps(left, right) -> dict:
    mismatches = []
    if len(left) != len(right):
        return {"equal": False, "n": [len(left), len(right)], "mismatches": [{"reason": "step_count"}]}
    for index, (a_step, b_step) in enumerate(zip(left, right)):
        fields = (
            "action_sha256",
            "action_bits",
            "rgb_static_sha256",
            "rgb_gripper_sha256",
            "event_sha256",
            "oracle",
        )
        for field in fields:
            if a_step[field] != b_step[field]:
                mismatches.append({"step": index, "field": field})
                if len(mismatches) >= 8:
                    return {"equal": False, "n": len(left), "mismatches": mismatches}
    return {"equal": not mismatches, "n": len(left), "mismatches": mismatches}


def _compare_chain(sequential, concurrent) -> dict:
    chunk_mismatches = []
    if len(sequential["chunks"]) != len(concurrent["chunks"]):
        chunk_mismatches.append({"reason": "chunk_count", "n": [len(sequential["chunks"]), len(concurrent["chunks"])]})
    for index, (left, right) in enumerate(zip(sequential["chunks"], concurrent["chunks"])):
        for field in ("noise_sha256", "action_chunk_sha256"):
            if left[field] != right[field]:
                chunk_mismatches.append({"chunk": index, "field": field})
        if [call["sha256"] for call in left["noise_calls"]] != [call["sha256"] for call in right["noise_calls"]]:
            chunk_mismatches.append({"chunk": index, "field": "noise_calls"})
        if len(chunk_mismatches) >= 8:
            break
    subtasks = []
    subtask_equal = len(sequential["subtasks"]) == len(concurrent["subtasks"])
    for left, right in zip(sequential["subtasks"], concurrent["subtasks"]):
        steps = _same_steps(left["records"], right["records"])
        item_equal = (
            left["name"] == right["name"]
            and left["success"] == right["success"]
            and left["failure"] == right["failure"]
            and left["first_success_step"] == right["first_success_step"]
            and left["oracle"] == right["oracle"]
            and steps["equal"]
        )
        subtask_equal = subtask_equal and item_equal
        subtasks.append(
            {
                "name": left["name"],
                "equal": item_equal,
                "steps": steps,
                "first_success_step": [left["first_success_step"], right["first_success_step"]],
                "success": [left["success"], right["success"]],
                "failure": [left["failure"], right["failure"]],
            }
        )
    terminal_equal = sequential["terminal"] == concurrent["terminal"] and sequential["worker_exit"] == concurrent["worker_exit"] == 0
    return {
        "chain_id": sequential["chain_id"],
        "chunks_equal": not chunk_mismatches and len(sequential["chunks"]) == len(concurrent["chunks"]),
        "chunk_mismatches": chunk_mismatches,
        "n_chunks": [len(sequential["chunks"]), len(concurrent["chunks"])],
        "subtasks": subtasks,
        "subtasks_equal": subtask_equal,
        "terminal_equal": terminal_equal,
        "terminal": [sequential["terminal"], concurrent["terminal"]],
        "worker_exit": [sequential.get("worker_exit"), concurrent.get("worker_exit")],
        "equal": (not chunk_mismatches) and subtask_equal and terminal_equal,
    }


def run_gpu() -> int:
    import numpy as np
    import torch
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import (
        _enable_deterministic,
        code_dirty,
        compare_preprocess_and_actions,
        git_revision,
        load_annotations,
        nvml_snapshot,
        val_transforms,
    )
    from transformers import AutoModelForCausalLM, AutoProcessor

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("concurrency pilot must see only physical GPU 2")
    if "pybullet" in sys.modules:
        raise RuntimeError("parent imported pybullet")
    revision, dirty = code_dirty()
    if dirty:
        raise RuntimeError(f"working tree is dirty: {dirty[:12]}")
    thread_report = json.loads(THREAD_PATH.read_text(encoding="utf-8"))
    if not thread_report.get("passed"):
        raise RuntimeError("CPU thread equivalence did not pass")
    frozen = json.loads(ORDER_PATH.read_text(encoding="utf-8"))
    selection = train_calib_selection()
    if selection["ordered_ids_sha256"] != frozen["ordered_ids_sha256"]:
        raise RuntimeError("frozen Train-Calib order does not match train.json")
    if selection["pilot_chain_ids"] != [EXPECTED_FIRST, EXPECTED_SECOND]:
        raise RuntimeError("pilot chains drifted")
    _enable_deterministic()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("cuda:0 is not the single visible device")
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
    load_memory = {
        "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "device_name": torch.cuda.get_device_name(0),
    }
    model.eval()
    generator = np.random.default_rng(0)
    synthetic = {
        "rgb_static": generator.integers(0, 256, size=(200, 200, 3), dtype=np.uint8),
        "rgb_gripper": generator.integers(0, 256, size=(84, 84, 3), dtype=np.uint8),
    }
    alignment = compare_preprocess_and_actions(model, synthetic)
    model.reset()
    official, _slim = val_transforms()
    annotations = load_annotations()
    train = json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))
    by_id = {chain["chain_id"]: chain for chain in train["chains"]}
    chains = [by_id[EXPECTED_FIRST], by_id[EXPECTED_SECOND]]
    service = PolicyService(model)
    modes = {}
    for name, lp, parallel in (("1x8", "8", False), ("2x4", "4", True)):
        print(f"mode_start {name}", flush=True)
        try:
            modes[name] = run_mode(name, lp, parallel, chains, service, annotations, official)
            print(
                f"mode_done {name} e2e={modes[name]['e2e_seconds']:.3f} rollout={modes[name]['rollout_wall_seconds']:.3f}",
                flush=True,
            )
        except Exception:
            modes[name] = {"mode": name, "errors": [{"traceback": traceback.format_exc()}], "_records": []}
            print(modes[name]["errors"][0]["traceback"], flush=True)
    by_mode = {
        name: {record["chain_id"]: record for record in modes[name].pop("_records", [])}
        for name in ("1x8", "2x4")
    }
    comparisons = []
    for chain in chains:
        left = by_mode["1x8"].get(chain["chain_id"])
        right = by_mode["2x4"].get(chain["chain_id"])
        if left is None or right is None:
            comparisons.append({"chain_id": chain["chain_id"], "equal": False, "missing": True})
        else:
            comparisons.append(_compare_chain(left, right))
    sequential = modes["1x8"].get("rollout_wall_seconds") or 0.0
    concurrent = modes["2x4"].get("rollout_wall_seconds") or 0.0
    summary = {
        "passed": bool(comparisons)
        and all(item.get("equal") for item in comparisons)
        and not modes["1x8"].get("errors")
        and not modes["2x4"].get("errors")
        and "rollout_wall_seconds" in modes["1x8"]
        and "rollout_wall_seconds" in modes["2x4"],
        "protocol": "mesa_passthrough_1x8_vs_2x4",
        "git_revision": revision,
        "git_dirty": False,
        "policy_seed": 0,
        "action_chunk": 10,
        "ep_len": 360,
        "pilot_chain_ids": [EXPECTED_FIRST, EXPECTED_SECOND],
        "ordered_ids_sha256": selection["ordered_ids_sha256"],
        "train_calib_count": 413,
        "cuda_visible_devices": "2",
        "physical_gpu_uuid": identity["uuid"],
        "physical_gpu_pci": identity["pci_bus_id"],
        "load_memory": load_memory,
        "alignment_action_equal": alignment["action_equal"],
        "modes": modes,
        "comparisons": comparisons,
        "speedup": {
            "rollout_wall_1x8_seconds": sequential,
            "rollout_wall_2x4_seconds": concurrent,
            "rollout_speedup": sequential / concurrent if concurrent else None,
            "e2e_1x8_seconds": modes["1x8"].get("e2e_seconds"),
            "e2e_2x4_seconds": modes["2x4"].get("e2e_seconds"),
            "e2e_speedup": (
                modes["1x8"]["e2e_seconds"] / modes["2x4"]["e2e_seconds"]
                if modes["1x8"].get("e2e_seconds") and modes["2x4"].get("e2e_seconds")
                else None
            ),
            "steps_per_second_1x8": modes["1x8"].get("steps_per_second"),
            "steps_per_second_2x4": modes["2x4"].get("steps_per_second"),
        },
    }
    _write_json(SUMMARY_PATH, summary)
    print(json.dumps({"passed": summary["passed"], "speedup": summary["speedup"], "summary": str(SUMMARY_PATH)}, indent=2), flush=True)
    return 0 if summary["passed"] else 1


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(FLOWER_ROOT))
    if len(sys.argv) != 2 or sys.argv[1] not in ("--cpu-precheck", "--gpu"):
        raise SystemExit("pass --cpu-precheck or --gpu")
    if sys.argv[1] == "--cpu-precheck":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        raise SystemExit(run_cpu_precheck())
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    raise SystemExit(run_gpu())


if __name__ == "__main__":
    main()
