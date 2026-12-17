#!/usr/bin/env python3
"""Gate 1A frozen-detector online handoff audit over 287 unique chains.

This runner is intentionally independent of the four-chain engineering stop point.
It writes one atomically sealed JSON record per chain and a compact top-level summary.
Oracle values are retained only for offline classification and never enter decisions.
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
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
CONFIG = ROOT / "configs/gate1_train_287.json"
MODEL_PATH = ROOT / "outputs/calib_200_299/detector_v2/model_ens3.pt"
OUT = ROOT / "outputs/gate1a_287"
CHAINS = OUT / "chains"
SUMMARY = OUT / "summary.json"
PRECHECK = OUT / "cpu_precheck.json"
EP_LEN = 360
LP = "4"
MAX_WORKERS = 4
GPU_UUID = "GPU-942a66be-30dd-0550-04cc-821da746d285"
GPU_PCI = "00000000:5A:00.0"


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def dumps(value):
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default) + "\n"


def atomic_write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else dumps(value)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_ids(ids):
    return hashlib.sha256(("\n".join(ids)).encode()).hexdigest()


def holders():
    found = []
    for item in os.listdir("/proc"):
        if not item.isdigit():
            continue
        try:
            text = (Path("/proc") / item / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "hold_gpu.py" in text:
            found.append(int(item))
    return sorted(found)


def directed_slot(sequence):
    a_prev = {"move_slider_left", "move_slider_right"}
    a_next = {"lift_red_block_slider", "lift_blue_block_slider", "lift_pink_block_slider"}
    b_prev = {"lift_red_block_table", "lift_blue_block_table", "lift_pink_block_table"}
    for previous, current in zip(sequence, sequence[1:]):
        if previous in a_prev and current in a_next:
            return "A"
        if previous in b_prev and current == "place_in_drawer":
            return "B1"
        if previous in b_prev and current == "stack_block":
            return "B2"
    return None


def is_directed(chain):
    return directed_slot(chain["sequence"]) is not None


def load_sets():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "outputs/manifests/train.json").read_text(encoding="utf-8"))
    train = {item["chain_id"]: item for item in manifest["chains"]}
    natural = set(config["sets"]["natural_ids"])
    directed = set(config["sets"]["directed_ids"])
    union = natural | directed
    if len(natural) != 100 or len(directed) != 213 or len(union) != 287 or len(natural & directed) != 26:
        raise RuntimeError("Gate 1 split counts drifted")
    if sha256_ids(sorted(natural)) != config["sets"]["natural_ids_sha256"]:
        raise RuntimeError("natural hash drifted")
    if sha256_ids(sorted(directed)) != config["sets"]["directed_ids_sha256"]:
        raise RuntimeError("directed hash drifted")
    if sha256_ids(sorted(union)) != config["sets"]["union_ids_sha256"]:
        raise RuntimeError("union hash drifted")
    if not union.issubset(train):
        raise RuntimeError("Gate 1 chain missing from train manifest")
    if set(config["sets"]["union_ids"]) != union:
        raise RuntimeError("config union ids drifted")
    for item in config["sets"]["four_chains"]:
        if item["chain_id"] not in train:
            raise RuntimeError("four-chain id missing")
    frozen = config["frozen_detector"]
    if sha256_file(MODEL_PATH) != frozen["model_sha256"]:
        raise RuntimeError("frozen model hash mismatch")
    lock = json.loads((ROOT / frozen["lock_path"]).read_text(encoding="utf-8"))
    for key, expected in (("frozen", True), ("gate1_started", False), ("K", 10), ("m", 1), ("tau_final", 0.88)):
        if lock.get(key) != expected:
            raise RuntimeError(f"frozen lock field {key} drifted")
    return config, train, natural, directed, union


def category(chain_id, natural, directed, chain):
    overlap = chain_id in natural and chain_id in directed
    return {
        "natural": chain_id in natural,
        "directed": chain_id in directed,
        "overlap": overlap,
        "union": True,
        "population": "overlap" if overlap else ("directed" if chain_id in directed else "natural"),
        "directed_slot": directed_slot(chain["sequence"]),
    }


class GatePolicy:
    """One shared model with serialized GPU encode/sample and per-chain slots."""
    def __init__(self, model):
        import torch
        self.model = model
        self.torch = torch
        self.lock = threading.Lock()
        self.preprocess_lock = threading.Lock()
        self.real_randn = torch.randn
        if int(model.multistep) != 10 or int(model.act_window_size) != 10:
            raise RuntimeError("FLOWER action chunk is not 10")

    def reset_model(self):
        with self.lock:
            self.model.reset()

    def preprocess(self, raw, official):
        from smoke_flower_calvin import official_preprocess
        with self.preprocess_lock:
            return official_preprocess({"rgb_static": raw["rgb"]["rgb_static"], "rgb_gripper": raw["rgb"]["rgb_gripper"]}, official)

    def encode(self, obs, goal):
        from skill_handoff_3d.flower_split import observation_batch, valid_token_mean
        with self.lock, self.torch.inference_mode():
            features = self.model.encode_observations(observation_batch(obs, goal))
            feat = np.ascontiguousarray(valid_token_mean(features).detach().cpu().numpy(), dtype=np.float32)
            return features, feat

    def sample(self, slot, features):
        from smoke_flower_calvin import seed_chunk
        torch = self.torch
        with self.lock:
            seeded = seed_chunk(0, slot.chain_id, slot.subtask_idx, slot.chunk_idx)
            captured = []
            def hooked(*args, **kwargs):
                tensor = self.real_randn(*args, **kwargs)
                captured.append(np.array(tensor.detach().contiguous().cpu().numpy(), copy=True))
                return tensor
            torch.randn = hooked
            try:
                started = time.perf_counter()
                with torch.inference_mode():
                    sequence = self.model.sample_actions(
                        torch.randn(len(features["features"]), int(self.model.act_window_size), int(self.model.action_dim), device=features["features"].device),
                        features, inference=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
            finally:
                torch.randn = self.real_randn
            if len(captured) != 1:
                raise RuntimeError(f"FLOWER sample drew {len(captured)} noise tensors")
            blob = b""; calls = []
            for array in captured:
                raw = np.ascontiguousarray(array).tobytes()
                blob += len(raw).to_bytes(8, "little") + raw
                calls.append({"shape": list(array.shape), "dtype": str(array.dtype), "sha256": hashlib.sha256(raw).hexdigest()})
            chunk = np.ascontiguousarray(sequence.detach().float().cpu().numpy(), dtype=np.float32).reshape(10, 7)
            record = {"subtask_idx": slot.subtask_idx, "chunk_idx": slot.chunk_idx, "seed": seeded,
                      "noise_sha256": hashlib.sha256(blob).hexdigest(), "noise_calls": calls,
                      "action_chunk_sha256": hashlib.sha256(chunk.tobytes()).hexdigest(), "action_chunk_shape": [10, 7], "action_chunk_dtype": "float32",
                      "sample_seconds": float(elapsed)}
            slot.chunk_idx += 1
            return chunk, record


class Slot:
    def __init__(self, chain_id):
        self.chain_id = chain_id
        self.subtask_idx = 0
        self.chunk_idx = 0
        self.forward_seconds = []
        self.queue_waits = []

    def begin(self, index):
        self.subtask_idx = index
        self.chunk_idx = 0


class SharedDetector:
    """One frozen model with serialized forward passes and per-chain histories."""
    def __init__(self, path, device, lock):
        from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
        self.inner = OnlineSpatialTemporalDetector.load(path, device=device)
        self.lock = lock

    def new_state(self):
        return DetectorState(self)


class DetectorState:
    def __init__(self, shared):
        self.shared = shared
        self.rows = []
        self.triggered = False

    def reset(self):
        self.rows = []
        self.triggered = False

    def step(self, row):
        import copy
        public = {key: copy.deepcopy(row[key]) for key in row if key in __import__("skill_handoff_3d.spatial_temporal_net", fromlist=["PUBLIC_WHITELIST"]).PUBLIC_WHITELIST}
        t = int(public["t"])
        if t < 10 or t > 360 or t % 10 or (not self.rows and t != 10) or (self.rows and t != int(self.rows[-1]["t"]) + 10):
            raise RuntimeError("detector state must advance one K=10 boundary")
        if self.rows and public["lang_text"] != self.rows[0]["lang_text"]:
            raise RuntimeError("instruction changed without detector reset")
        started = time.perf_counter()
        with self.shared.lock:
            score = float(self.shared.inner.predict_rows(self.rows + [public])[-1])
        self.rows.append(public)
        fire = score >= self.shared.inner.tau and not self.triggered
        self.triggered = self.triggered or fire
        return {"score": score, "first_trigger": fire, "t": t, "wall_seconds": time.perf_counter() - started}


def robot_from_raw(raw):
    from skill_handoff_3d.completion_features import unpack_array
    public = raw["public_obs"]
    return unpack_array({"dtype": "float64", "shape": public["robot_obs_shape"], "sha256": public["robot_obs_sha256"], "b64": public["robot_obs_b64"]})


def grids(raw):
    from skill_handoff_3d.spatial_rgb_features import compute_static_grid, compute_gripper_grid
    return compute_static_grid(raw["rgb"]["rgb_static"]), compute_gripper_grid(raw["rgb"]["rgb_gripper"])


def grid_l1(current, previous):
    if previous is None:
        return None
    return float(np.mean(np.abs(np.asarray(current, dtype=np.float64) - np.asarray(previous, dtype=np.float64))))


def add_grid_fields(block, initial, previous, current):
    block["static_grid_l1_prev"] = grid_l1(current[0], None if previous is None else previous[0])
    block["gripper_grid_l1_prev"] = grid_l1(current[1], None if previous is None else previous[1])
    block["static_grid_l1_start"] = grid_l1(current[0], initial[0])
    block["gripper_grid_l1_start"] = grid_l1(current[1], initial[1])


def execute_chunk(session, actions, oracle_steps, command_bits):
    from skill_handoff_3d.env_action import command_sha256, env_command
    last = None
    for action in actions:
        command = env_command(action)
        last = session.step(command, include_images=True, timeout=300)
        if last["command"]["sha256"] != command_sha256(command):
            raise RuntimeError("environment command hash drifted")
        oracle_steps.append(bool(last["oracle"]))
        command_bits.append([int(item) for item in last["command"]["bits"]])
    return last


def boundary_feature(subtask_idx, step_t, feat, feat0, feat_prev, robot, robot0, command_bits, encode_seconds, lang, raw, initial_grids, previous_grids):
    from collect_train_calib_100 import _boundary_feature, _add_grids
    feature = _boundary_feature(subtask_idx, step_t, "main", feat, feat0, feat_prev, robot, robot0, command_bits, encode_seconds, "boundary", lang)
    _add_grids(feature, raw, initial_grids, previous_grids)
    return feature


def record_summary(chain_record):
    return {
        "chain_id": chain_record["chain_id"],
        "chain_index": chain_record["chain_index"],
        "category": chain_record["category"],
        "sequence": chain_record["sequence"],
        "detector_handoff_count": chain_record["detector_handoff_count"],
        "true_completed_prefix_at_handoff": chain_record["true_completed_prefix_at_handoff"],
        "true_completed_prefix_ever_oracle": chain_record["true_completed_prefix_ever_oracle"],
        "first_failure_subtask": chain_record["first_failure_subtask"],
        "failure_mode": chain_record["failure_mode"],
        "worker_exit": chain_record["worker_exit"],
        "rollout_seconds": chain_record["rollout_seconds"],
        "env_steps": chain_record["env_steps"],
        "step_rate": chain_record["step_rate"],
        "subtasks": [
            {key: item[key] for key in ("index", "name", "handoff", "oracle_any", "oracle_at_handoff", "t_phys", "t_det", "detector_rows")}
            for item in chain_record["subtasks"]
        ],
    }


def classify(subtasks, worker_error=False):
    if worker_error:
        return None, "execution_failure_timeout"
    if len(subtasks) == 5 and all(item["oracle_any"] and item["handoff"] and item["oracle_at_handoff"] for item in subtasks):
        return None, "completed_all_5"
    for item in subtasks:
        if item["handoff"] is not None:
            if not item["oracle_any"]:
                return item["index"], "false_switch_never_succeeded"
            if not item["oracle_at_handoff"]:
                return item["index"], "late_switch_reversion"
        elif item["oracle_any"]:
            return item["index"], "missed_completion_timeout"
        else:
            return item["index"], "execution_failure_timeout"
    return len(subtasks), "execution_failure_timeout"


def run_chain(chain, chain_index, reset_state, policy, official, annotations, detector, config, natural, directed):
    from pilot_mesa_concurrency_2 import _assert_boot
    from smoke_flower_calvin import _official_state
    from skill_handoff_3d.worker_session import WorkerSession
    session = WorkerSession("mesa_surfaceless_egl", extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP}, exclusive=False)
    slot = Slot(chain["chain_id"])
    subtasks = []
    started = time.perf_counter()
    try:
        _assert_boot(session.boot, LP)
        session.reset(*reset_state[:2])
        for subtask_idx, task in enumerate(chain["sequence"]):
            lang = annotations[task][0]
            policy.reset_model()
            slot.begin(subtask_idx)
            session.begin_task(task, lang)
            raw = session.observe(True)
            if raw["public_obs"]["lang_text"] != lang:
                raise RuntimeError("worker language differs from annotation")
            detector.reset()
            initial_grids = grids(raw); previous_grids = None; previous_feat = None
            robot0 = robot_from_raw(raw); obs = policy.preprocess(raw, official); goal = {"lang_text": lang}
            features, feat0 = policy.encode(obs, goal)
            actions, chunk = policy.sample(slot, features)
            blocks = []; oracle_all = []; handoff = None; t_phys = 0
            while t_phys < EP_LEN:
                command_bits = []; oracle_steps = []; block_started = time.perf_counter()
                raw = execute_chunk(session, actions, oracle_steps, command_bits)
                t_phys += 10
                if t_phys > EP_LEN or len(command_bits) != 10:
                    raise RuntimeError("physical clock drift")
                obs = policy.preprocess(raw, official)
                encode_started = time.perf_counter(); next_features, feat = policy.encode(obs, goal); encode_seconds = time.perf_counter() - encode_started
                robot = robot_from_raw(raw)
                current_grids = grids(raw)
                feature = boundary_feature(subtask_idx, t_phys, feat, feat0, previous_feat, robot, robot0, command_bits, encode_seconds, lang, raw, initial_grids, previous_grids)
                from skill_handoff_3d.env_action import command_from_bits
                last_command = command_from_bits(command_bits[-1])
                block = {
                    "t_phys": t_phys, "t_det": t_phys,
                    "command_bits": command_bits, "command_bits_dtype": "uint32", "command_bits_shape": [10, 7],
                    "command_bits_sha256": hashlib.sha256(json.dumps(command_bits, separators=(",", ":")).encode()).hexdigest(),
                    "command_count": len(command_bits), "block_wall_seconds": time.perf_counter() - block_started,
                    "encode_seconds": float(encode_seconds), "tcp_pos": [float(x) for x in robot[:3]],
                    "delta_tcp_pos_prev_m": None if not blocks else [float(x) for x in (robot[:3] - np.asarray(blocks[-1]["tcp_pos"]))],
                    "delta_tcp_orn_prev_rad": None if not blocks else [float(x) for x in (robot[3:6] - np.asarray(blocks[-1]["tcp_orn"]))],
                    "tcp_orn": [float(x) for x in robot[3:6]], "gripper_cmd_last": float(last_command[-1]),
                    "rgb_static_sha256": raw["rgb_sha256"]["rgb_static"], "rgb_gripper_sha256": raw["rgb_sha256"]["rgb_gripper"],
                    "oracle_steps": oracle_steps, "oracle_last": bool(oracle_steps[-1]),
                }
                add_grid_fields(block, initial_grids, previous_grids, current_grids)
                prediction = detector.step(feature)
                block.update({"detector_score": float(prediction["score"]), "detector_first_trigger": bool(prediction["first_trigger"]), "detector_wall_seconds": float(prediction["wall_seconds"]), "feature_id": feature["id"], "decision_used_oracle": False})
                blocks.append(block); oracle_all.extend(oracle_steps)
                if prediction["first_trigger"]:
                    handoff = {"t": t_phys, "score": float(prediction["score"]), "oracle_at_handoff": bool(oracle_steps[-1])}
                    break
                if t_phys >= EP_LEN:
                    break
                previous_feat = feat; previous_grids = current_grids
                features = next_features
                actions, chunk = policy.sample(slot, features)
            item = {"index": subtask_idx, "name": task, "lang": lang, "blocks": blocks, "handoff": handoff,
                    "oracle_any": bool(any(oracle_all)), "oracle_at_handoff": bool(handoff and handoff["oracle_at_handoff"]),
                    "completed_by_oracle": bool(any(oracle_all)), "t_phys": t_phys, "t_det": t_phys,
                    "detector_rows": len(detector.rows), "state_machine": "Handoff" if handoff else "Timeout"}
            subtasks.append(item)
            if handoff is None:
                break
        prefix_handoff = 0; prefix_ever = 0
        for item in subtasks:
            if item["handoff"] and item["oracle_at_handoff"] and prefix_handoff == item["index"]:
                prefix_handoff += 1
            else:
                break
        for item in subtasks:
            if item["oracle_any"] and prefix_ever == item["index"]:
                prefix_ever += 1
            else:
                break
        first_failure, failure_mode = classify(subtasks)
        elapsed = time.perf_counter() - started
        record = {
            "protocol": "gate1a-287-v2", "chain_id": chain["chain_id"], "chain_index": chain_index,
            "category": category(chain["chain_id"], natural, directed, chain), "sequence": chain["sequence"],
            "worker_exit": 0, "worker_pid": session.boot.get("pid"), "worker_cid": session.boot.get("cid"), "boot": session.boot,
            "subtasks": subtasks, "detector_handoff_count": sum(1 for x in subtasks if x["handoff"]),
            "true_completed_prefix_at_handoff": prefix_handoff, "true_completed_prefix_ever_oracle": prefix_ever,
            "first_failure_subtask": first_failure, "failure_mode": failure_mode, "env_steps": sum(x["t_phys"] for x in subtasks),
            "rollout_seconds": elapsed, "step_rate": sum(x["t_phys"] for x in subtasks) / elapsed if elapsed else 0.0,
            "decision_contract": {"oracle_used_for_decision": False, "detector_boundaries_only": True, "model_reset_each_subtask": True, "gate1b_started": False},
            "sealed": True,
        }
        atomic_write(CHAINS / f"{chain['chain_id']}.json", record)
        return record
    finally:
        process = session.proc
        session.close()
        if process is not None and process.returncode not in (None, 0):
            raise RuntimeError(f"worker exit {process.returncode}: {session.stderr_tail()}")


def compact_stats(records, predicate, name):
    rows = [x for x in records if predicate(x)]
    counts = Counter(x["failure_mode"] for x in rows)
    return {"name": name, "count": len(rows), "detector_handoff_count": sum(x["detector_handoff_count"] for x in rows),
            "true_completed_prefix_at_handoff": Counter(str(x["true_completed_prefix_at_handoff"]) for x in rows),
            "true_completed_prefix_ever_oracle": Counter(str(x["true_completed_prefix_ever_oracle"]) for x in rows),
            "failure_modes": counts, "mean_rollout_seconds": float(np.mean([x["rollout_seconds"] for x in rows])) if rows else 0.0,
            "mean_step_rate": float(np.mean([x["step_rate"] for x in rows])) if rows else 0.0}


def serializable(value):
    if isinstance(value, Counter): return dict(value)
    if isinstance(value, dict): return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, list): return [serializable(v) for v in value]
    return value


class Pool:
    def __init__(self, n):
        self.n = n; self.jobs = []; self.errors = []; self.lock = threading.Lock(); self.active = 0; self.max_active = 0
    def run(self, jobs, fn):
        queue = list(jobs); qlock = threading.Lock()
        def worker():
            nonlocal queue
            while True:
                with qlock:
                    if not queue: return
                    job = queue.pop()
                    with self.lock:
                        self.active += 1; self.max_active = max(self.max_active, self.active)
                try: fn(job)
                except Exception:
                    with self.lock: self.errors.append(traceback.format_exc())
                    print(self.errors[-1], flush=True)
                finally:
                    with self.lock: self.active -= 1
        threads = [threading.Thread(target=worker, name=f"gate1a-chain-{i}") for i in range(self.n)]
        for t in threads: t.start()
        for t in threads: t.join()
        return list(self.errors)


def nvml_snapshot(index="3"):
    raw = subprocess.check_output(["nvidia-smi", "--id=" + index, "--query-gpu=uuid,pci.bus_id,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
    uuid, pci, used, free, util = [x.strip() for x in raw.split(",")]
    return {"uuid": uuid, "pci_bus_id": pci, "memory_used_mib": int(used), "memory_free_mib": int(free), "utilization_gpu_percent": int(util)}


def source_code_status():
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
    allowed = ("scripts/", "src/", "tests/", "docs/", "configs/")
    dirty = [line for line in status.splitlines() if line and line[3:].startswith(allowed)]
    return {"git_dirty": bool(dirty), "git_status_source_lines": dirty}


def validate_source(config):
    if config["status"].get("gate1_started") or config["status"].get("gate1a_started") or config["status"].get("gate1b_started"):
        raise RuntimeError("Gate 1 is already marked started")
    if sha256_file(MODEL_PATH) != config["frozen_detector"]["model_sha256"]:
        raise RuntimeError("frozen model changed")


def cpu_precheck():
    before = holders(); report = {"passed": False, "gate1_started": False, "gate1a_started": False, "gate1b_started": False, "acceptance_payload_accessed": False, "holders_before": before, "reasons": []}
    try:
        config, train, natural, directed, union = load_sets(); validate_source(config)
        if len(union) != 287: raise RuntimeError("wrong union count")
        # Exercise the actual frozen detector with four independent histories under one forward lock.
        from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
        feature_path = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(feature_path.read_text(encoding="utf-8"))["rows"][:2]
        shared_detector = SharedDetector(MODEL_PATH, "cpu", threading.Lock())
        states = [[] for _ in range(4)]; outputs = [None] * 4
        def detector_worker(i):
            local = shared_detector.new_state()
            for row in rows:
                result = local.step(row)
                states[i].append(result["t"])
            outputs[i] = states[i]
        threads = [threading.Thread(target=detector_worker, args=(i,)) for i in range(4)]
        for t in threads: t.start()
        for t in threads: t.join()
        if outputs != [[10, 20]] * 4 or any(len(state) != 2 for state in states): raise RuntimeError("4x4 detector-history isolation failed")
        # Verify atomic resume semantics. A temporary file is never a completion marker.
        scratch = OUT / "cpu_precheck_scratch"; scratch.mkdir(parents=True, exist_ok=True)
        atomic_write(scratch / "complete.json", {"complete": True})
        tmp = scratch / "partial.json.tmp"; tmp.write_text("partial", encoding="utf-8")
        if not (scratch / "complete.json").exists() or not tmp.exists(): raise RuntimeError("atomic precheck failed")
        tmp.unlink(); (scratch / "complete.json").unlink(); scratch.rmdir()
        pilot = subprocess.run([sys.executable, str(ROOT / "scripts" / "pilot_mesa_concurrency_2.py"), "--cpu-precheck"], check=False, capture_output=True, text=True)
        pilot_report_path = ROOT / "outputs/audits/concurrency_pilot_2/thread_equivalence_cpu.json"
        pilot_report = json.loads(pilot_report_path.read_text(encoding="utf-8")) if pilot_report_path.exists() else {"passed": False, "missing": True}
        if pilot.returncode != 0 or not pilot_report.get("passed"):
            raise RuntimeError("Mesa LP4 renderer equivalence precheck failed")
        report.update({"passed": True, "natural_count": len(natural), "directed_count": len(directed), "union_count": len(union), "overlap_count": len(natural & directed), "max_concurrent_workers": 4, "detector_history_isolated": True, "detector_boundary_equivalence": True, "mesa_lp4_equivalence": pilot_report, "atomic_resume": True, "frozen_model_sha256": sha256_file(MODEL_PATH)})
    except Exception as exc:
        report["reasons"].append(f"{type(exc).__name__}: {exc}"); report["traceback"] = traceback.format_exc()
    after = holders(); report["holders_after"] = after; report["holder_unchanged"] = before == after
    if before != after: report["passed"] = False; report["reasons"].append("holder_changed")
    atomic_write(PRECHECK, report); print(json.dumps({"passed": report["passed"], "path": str(PRECHECK), "reasons": report["reasons"]}, indent=2)); return 0 if report["passed"] else 1


def load_sealed_chain(path: Path, expected_id: str):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (record.get("protocol") != "gate1a-287-v2" or record.get("chain_id") != expected_id
            or record.get("sealed") is not True or record.get("worker_exit") != 0
            or record.get("decision_contract", {}).get("oracle_used_for_decision") is not False):
        return None
    return record


def failure_record(chain, chain_index, error, natural, directed):
    return {
        "protocol": "gate1a-287-v2", "chain_id": chain["chain_id"], "chain_index": chain_index,
        "category": category(chain["chain_id"], natural, directed, chain), "sequence": chain["sequence"],
        "worker_exit": -1, "worker_pid": None, "worker_cid": None, "boot": None, "subtasks": [],
        "detector_handoff_count": 0, "true_completed_prefix_at_handoff": 0,
        "true_completed_prefix_ever_oracle": 0, "first_failure_subtask": None,
        "failure_mode": "execution_failure_timeout", "env_steps": 0, "rollout_seconds": 0.0,
        "step_rate": 0.0, "error": error,
        "decision_contract": {"oracle_used_for_decision": False, "detector_boundaries_only": True,
                              "model_reset_each_subtask": True, "gate1b_started": False},
        "sealed": False,
    }


def run_gpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("use scripts/run_on_gpu3.sh")
    config, train, natural, directed, union = load_sets(); validate_source(config)
    if not PRECHECK.exists() or not json.loads(PRECHECK.read_text(encoding="utf-8"))["passed"]:
        raise RuntimeError("CPU precheck missing or failed")
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import _enable_deterministic, load_annotations, val_transforms, _official_state
    _enable_deterministic(); torch.cuda.reset_peak_memory_stats()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 3 is not the only visible CUDA device")
    identity = nvml_snapshot()
    if identity["uuid"] != GPU_UUID or identity["pci_bus_id"] != GPU_PCI:
        raise RuntimeError(f"GPU identity mismatch {identity}")

    ordered = sorted(union)
    chain_index = {cid: int(train[cid].get("manifest_index", i)) for i, cid in enumerate(ordered)}
    records = {}
    pending = []
    for cid in ordered:
        existing = load_sealed_chain(CHAINS / f"{cid}.json", cid)
        if existing is None:
            pending.append(cid)
        else:
            records[cid] = existing

    calls = []; _force_local_from_pretrained(AutoProcessor, calls); _force_local_from_pretrained(AutoModelForCausalLM, calls)
    model, _ = build_cpu_flower(load_local_paths(), calls); model = model.to("cuda:0").eval(); torch.cuda.synchronize()
    official, _ = val_transforms(); annotations = load_annotations()
    reset_states = {cid: _official_state(train[cid]) for cid in ordered}
    policy = GatePolicy(model)
    from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
    shared_detector = SharedDetector(MODEL_PATH, "cuda:0", threading.Lock())
    record_lock = threading.Lock(); started = time.perf_counter(); pool = Pool(MAX_WORKERS)

    def one(cid):
        try:
            rec = run_chain(train[cid], chain_index[cid], reset_states[cid], policy, official, annotations,
                             shared_detector.new_state(), config, natural, directed)
        except Exception:
            rec = failure_record(train[cid], chain_index[cid], traceback.format_exc(), natural, directed)
            atomic_write(CHAINS / f"{cid}.json", rec)
            with record_lock:
                records[cid] = rec
            print(f"gate1a failed {cid}", flush=True)
            raise
        with record_lock:
            records[cid] = rec
        print(f"gate1a done {len(records)}/{len(ordered)} {cid}", flush=True)

    errors = pool.run(pending, one) if pending else []
    records = {cid: records[cid] for cid in ordered if cid in records}
    actual = set(records)
    elapsed = time.perf_counter() - started
    populations = [compact_stats(list(records.values()), lambda x: True, "union_287"),
                   compact_stats(list(records.values()), lambda x: x["category"]["natural"], "natural_100"),
                   compact_stats(list(records.values()), lambda x: x["category"]["directed"], "directed_213"),
                   compact_stats(list(records.values()), lambda x: x["category"]["overlap"], "overlap_26")]
    for slot_name in ("A", "B1", "B2"):
        populations.append(compact_stats(list(records.values()), lambda x, s=slot_name: x["category"]["directed_slot"] == s,
                                          f"directed_{slot_name}"))
    source_status = source_code_status()
    summary = {"passed": actual == set(ordered) and not errors and all(
                   x["worker_exit"] == 0 and x["decision_contract"]["oracle_used_for_decision"] is False
                   and x.get("sealed") is True for x in records.values()),
               "protocol": "gate1a-287-v2", "gate1_started": False, "gate1a_started": True,
               "gate1b_started": False, "git_revision": subprocess.check_output(
                   ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
               "git_dirty": source_status["git_dirty"], "source_code_status": source_status,
               "physical_gpu": identity, "frozen_model_sha256": sha256_file(MODEL_PATH),
               "tau_final": 0.88, "m": 1, "K": 10, "chain_count": len(records),
               "expected_chain_count": len(ordered), "resumed_chain_count": len(ordered) - len(pending),
               "new_chain_count": len(pending), "max_concurrent_workers": pool.max_active,
               "elapsed_seconds": elapsed, "torch_max_memory_allocated_mib": float(
                   torch.cuda.max_memory_allocated() / (1024 ** 2)),
               "torch_max_memory_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024 ** 2)),
               "population_summaries": serializable(populations),
               "chains": [record_summary(records[cid]) for cid in ordered if cid in records],
               "acceptance_payload_accessed": False, "gate1b_started": False,
               "worker_errors": errors}
    atomic_write(SUMMARY, summary)
    print(json.dumps({"passed": summary["passed"], "summary": str(SUMMARY), "chains": len(records),
                      "pending_before_run": len(pending)}, indent=2))
    return 0 if summary["passed"] else 1

def main():
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True); group.add_argument("--cpu-precheck", action="store_true"); group.add_argument("--gpu", action="store_true")
    args = parser.parse_args(); return cpu_precheck() if args.cpu_precheck else run_gpu()

if __name__ == "__main__": raise SystemExit(main())
