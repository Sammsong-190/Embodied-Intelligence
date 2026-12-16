#!/usr/bin/env python3
"""Gate 1 first stop point: a four-chain online handoff engineering batch.

This batch exercises the frozen detector and the real FLOWER/Mesa online loop.
Oracle values are copied into the audit record after each block and never enter
branch decisions. Peek, Repair, and counterfactual branches are intentionally
outside this first stop point.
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
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
CONFIG = ROOT / "configs/gate1_train_287.json"
FROZEN_MODEL = ROOT / "outputs/calib_200_299/detector_v2/model_ens3.pt"
FROZEN_LOCK = ROOT / "outputs/calib_200_299/detector_v2/lock.json"
OUT = ROOT / "outputs/gate1_4chain"
CPU_PRECHECK = OUT / "cpu_precheck.json"
SUMMARY = OUT / "summary.json"
EP_LEN = 360
LP = "4"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256(("\n".join(ids)).encode()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _directed(chain: dict) -> bool:
    sequence = chain["sequence"]
    a_prev = {"move_slider_left", "move_slider_right"}
    a_next = {"lift_red_block_slider", "lift_blue_block_slider", "lift_pink_block_slider"}
    b_prev = {"lift_red_block_table", "lift_blue_block_table", "lift_pink_block_table"}
    for previous, current in zip(sequence, sequence[1:]):
        if previous in a_prev and current in a_next:
            return True
        if previous in b_prev and current in {"place_in_drawer", "stack_block"}:
            return True
    return False


def recompute_sets() -> dict:
    train = json.loads((ROOT / "outputs/manifests/train.json").read_text(encoding="utf-8"))["chains"]
    natural = sorted(train, key=lambda c: hashlib.sha256(("gate1-natural-v1/" + c["chain_id"]).encode()).hexdigest())[:100]
    natural_ids = {c["chain_id"] for c in natural}
    directed = [c for c in train if _directed(c)]
    directed_ids = {c["chain_id"] for c in directed}
    natural_nonoverlap = [c for c in natural if c["chain_id"] not in directed_ids]
    directed_nonoverlap = sorted(
        [c for c in directed if c["chain_id"] not in natural_ids],
        key=lambda c: hashlib.sha256(("gate1-directed-v1/" + c["chain_id"]).encode()).hexdigest(),
    )
    four = natural_nonoverlap[:2] + directed_nonoverlap[:2]
    return {
        "natural_ids": natural_ids,
        "directed_ids": directed_ids,
        "union_ids": natural_ids | directed_ids,
        "four": four,
        "train": {c["chain_id"]: c for c in train},
    }


def validate_config(config: dict, sets: dict) -> None:
    selected = config["sets"]
    if selected["natural_count"] != 100 or selected["directed_count"] != 213 or selected["union_count"] != 287:
        raise RuntimeError("Gate 1 split counts drifted")
    if selected["overlap_count"] != 26:
        raise RuntimeError("Gate 1 overlap count drifted")
    if selected["natural_ids_sha256"] != sha256_ids(sorted(sets["natural_ids"])):
        raise RuntimeError("natural set hash drifted")
    if selected["directed_ids_sha256"] != sha256_ids(sorted(sets["directed_ids"])):
        raise RuntimeError("directed set hash drifted")
    if selected["union_ids_sha256"] != sha256_ids(sorted(sets["union_ids"])):
        raise RuntimeError("union set hash drifted")
    expected = [c["chain_id"] for c in sets["four"]]
    actual = [c["chain_id"] for c in selected["four_chains"]]
    if actual != expected or selected["four_chain_ids_sha256"] != sha256_ids(expected):
        raise RuntimeError("four-chain selection drifted")
    frozen = config["frozen_detector"]
    if frozen["model_sha256"] != sha256_file(FROZEN_MODEL):
        raise RuntimeError("frozen model hash mismatch")
    lock = json.loads(FROZEN_LOCK.read_text(encoding="utf-8"))
    for key, expected_value in (("frozen", True), ("gate1_started", False), ("K", 10), ("m", 1), ("tau_final", 0.88)):
        if lock.get(key) != expected_value:
            raise RuntimeError(f"frozen lock field {key} drifted")


def gate_nvml_snapshot() -> dict:
    # nvidia-smi uses host GPU indices. The run wrapper pins the same physical
    # index in SKILL3D_GPU_INDEX while CUDA remaps it to local device 0.
    gpu_index = os.environ.get("SKILL3D_GPU_INDEX", "")
    if gpu_index == "":
        raise RuntimeError("SKILL3D_GPU_INDEX is required for Gate 1 GPU identity")
    gpu = subprocess.check_output(
        [
            "nvidia-smi", "--id=" + gpu_index,
            "--query-gpu=uuid,pci.bus_id,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, pci, used, free, util = [part.strip() for part in gpu.split(",")]
    apps_raw = subprocess.check_output(
        [
            "nvidia-smi", "--id=" + gpu_index,
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    apps = []
    if apps_raw:
        for line in apps_raw.splitlines():
            pid_text, memory_text = [part.strip() for part in line.split(",")]
            apps.append({"pid": int(pid_text), "used_memory_mib": int(memory_text)})
    self_pid = os.getpid()
    visible = [item["pid"] for item in apps]
    return {
        "uuid": uuid, "pci_bus_id": pci, "memory_used_mib": int(used),
        "memory_free_mib": int(free), "utilization_gpu_percent": int(util),
        "apps": apps, "container_pid": self_pid,
        "nvml_self_pid": self_pid if self_pid in visible else None,
        "shared_gpu_measurement": True, "experiment_nvml_memory_mib": None,
    }


def holders() -> list[int]:
    result = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            text = (Path("/proc") / entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "hold_gpu.py" in text:
            result.append(int(entry))
    return sorted(result)


def source_status() -> dict:
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
    return {
        "git_revision": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "git_status_lines": status.splitlines(),
        "tracked_source_paths_clean": not any(
            line[3:].startswith(("scripts/", "src/", "tests/", "docs/", "configs/")) and not line[3:].startswith(("scripts/gate1_engineering_batch.py", "docs/gate1_execution_spec_v1.md", "configs/gate1_train_287.json", "tests/test_gate1_engineering_spec.py"))
            for line in status.splitlines()
        ),
    }


class Gate1Clock:
    def __init__(self, limit: int = EP_LEN):
        self.t_phys = 0
        self.t_det = 0
        self.limit = int(limit)

    def add_normal_block(self, steps: int = 10) -> None:
        if int(steps) != 10:
            raise RuntimeError("Gate 1 normal block must contain exactly 10 physical steps")
        if self.t_phys + steps > self.limit:
            raise RuntimeError("physical step limit exceeded")
        self.t_phys += steps
        self.t_det += steps
        if self.t_det != self.t_phys or self.t_det % 10:
            raise RuntimeError("Gate 1 clocks diverged")


def _slim_boot(boot: dict) -> dict:
    return {
        "pid": boot.get("pid"), "cid": boot.get("cid"), "other_clients": boot.get("other_clients"),
        "cuda_visible_devices": boot.get("cuda_visible_devices"), "lp_num_threads": boot.get("lp_num_threads"),
        "plugins": boot.get("plugins"), "gl": boot.get("gl"), "image_path": boot.get("image_path"),
        "cameras": (boot.get("effective") or {}).get("cameras") or boot.get("cameras"),
    }


def _array_sha(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run_chain(model, detector, official, annotations, chain: dict, chain_index: int) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from collect_train_calib_100 import (
        CalibPolicy, ChainSlot, _add_grids, _boundary_feature, _camera_grids, _execute_chunk,
    )
    from pilot_mesa_concurrency_2 import _assert_boot
    from smoke_flower_calvin import _official_state, official_preprocess
    from skill_handoff_3d.worker_session import WorkerSession

    session = WorkerSession(
        "mesa_surfaceless_egl",
        extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP},
        exclusive=True,
    )
    _assert_boot(session.boot, LP)
    robot_b64, scene_b64, key_order = _official_state(chain)
    session.reset(robot_b64, scene_b64)
    policy = CalibPolicy(model)
    slot = ChainSlot(chain["chain_id"])
    subtasks = []
    total_started = time.perf_counter()
    try:
        for subtask_idx, name in enumerate(chain["sequence"]):
            lang = annotations[name][0]
            # FLOWER keeps temporal/action-chunk state across calls. The official
            # handoff loop resets it at every subtask boundary.
            model.reset()
            session.begin_task(name, lang)
            raw = session.observe(True)
            if raw["public_obs"]["lang_text"] != lang:
                raise RuntimeError("worker language differs from annotation")
            slot.begin_subtask(subtask_idx)
            detector.reset()
            clock = Gate1Clock()
            obs = policy.preprocess(raw, official)
            goal = {"lang_text": lang}
            feat0, actions, chunk, encode_seconds = policy.encode_then_sample(slot, obs, goal, sample=True)
            if chunk is None:
                raise RuntimeError("missing initial FLOWER action chunk")
            initial_grids = _camera_grids(raw)
            previous_grids = None
            previous_feat = None
            robot0 = _robot_from_raw(raw)
            blocks = []
            handoff = None
            while clock.t_phys < EP_LEN:
                oracle_steps, command_bits = [], []
                block_started = time.perf_counter()
                raw = _execute_chunk(session, actions, oracle_steps, command_bits)
                block_seconds = time.perf_counter() - block_started
                clock.add_normal_block(10)
                obs = policy.preprocess(raw, official)
                feat, next_actions, next_chunk, encode_seconds = policy.encode_then_sample(
                    slot, obs, goal, sample=(clock.t_phys < EP_LEN)
                )
                feature = _boundary_feature(
                    subtask_idx, clock.t_det, "main", feat, feat0, previous_feat,
                    _robot_from_raw(raw), robot0, command_bits, encode_seconds, "boundary", lang,
                )
                _add_grids(feature, raw, initial_grids, previous_grids)
                prediction = detector.step(feature)
                if int(feature["t"]) != clock.t_det:
                    raise RuntimeError("feature detector time drifted from Gate 1 clock")
                if int(prediction["t"]) != clock.t_det:
                    raise RuntimeError("detector returned a non-boundary timestamp")
                if len(detector.rows) != clock.t_det // 10:
                    raise RuntimeError("detector row count drifted from boundary count")
                blocks.append({
                    "t_phys": clock.t_phys, "t_det": clock.t_det,
                    "action_chunk_sha256": chunk["action_chunk_sha256"],
                    "noise_sha256": chunk["noise_sha256"],
                    "command_bits_sha256": hashlib.sha256(json.dumps(command_bits, separators=(",", ":")).encode()).hexdigest(),
                    "command_count": len(command_bits), "block_wall_seconds": block_seconds,
                    "encode_seconds": float(encode_seconds), "detector_score": prediction["score"],
                    "detector_first_trigger": prediction["first_trigger"],
                    "oracle_steps": [bool(v) for v in oracle_steps],
                    "oracle_last": bool(oracle_steps[-1]),
                    "rgb_static_sha256": raw["rgb_sha256"]["rgb_static"],
                    "rgb_gripper_sha256": raw["rgb_sha256"]["rgb_gripper"],
                    "decision_used_oracle": False,
                })
                if prediction["first_trigger"]:
                    handoff = {"t": clock.t_det, "score": prediction["score"], "oracle_at_handoff": bool(oracle_steps[-1])}
                    break
                if clock.t_phys >= EP_LEN:
                    break
                previous_feat = feat
                previous_grids = _camera_grids(raw)
                if next_actions is None or next_chunk is None:
                    raise RuntimeError("missing continuation FLOWER action chunk")
                actions, chunk = next_actions, next_chunk
            subtasks.append({
                "index": subtask_idx, "name": name, "lang": lang,
                "detector_reset_rows": len(detector.rows),
                "detector_reset_verified": bool(blocks and blocks[0]["t_det"] == 10),
                "blocks": blocks,
                "handoff": handoff, "completed_by_oracle": bool(blocks and blocks[-1]["oracle_last"]),
                "t_phys": clock.t_phys, "t_det": clock.t_det,
                "state_machine": "Handoff" if handoff else "Timeout",
            })
            if handoff is None:
                break
        return {
            "chain_id": chain["chain_id"], "chain_index": chain_index, "sequence": chain["sequence"],
            "initial_condition_key_order": key_order, "boot": _slim_boot(session.boot),
            "worker_cid": session.boot.get("cid"), "worker_exit": 0,
            "subtasks": subtasks, "rollout_seconds": time.perf_counter() - total_started,
            "completed_prefix": sum(1 for item in subtasks if item["handoff"] is not None),
            "decision_contract": {
                "oracle_used_for_decision": False,
                "detector_boundaries_only": True,
                "model_reset_each_subtask": True,
                "t_phys_equals_t_det": True,
            },
        }
    finally:
        process = session.proc
        session.close()
        if process is not None and process.returncode != 0:
            raise RuntimeError(f"worker exit {process.returncode}: {session.stderr_tail()}")


def _robot_from_raw(raw: dict):
    from skill_handoff_3d.completion_features import unpack_array
    public = raw["public_obs"]
    return unpack_array({"dtype": "float64", "shape": public["robot_obs_shape"], "sha256": public["robot_obs_sha256"], "b64": public["robot_obs_b64"]})



def run_cpu_precheck() -> int:
    before = holders()
    config = load_config()
    sets = recompute_sets()
    report = {"passed": False, "gate1_started": False, "gate1a_started": False, "gate1b_started": False, "acceptance_payload_accessed": False, "holders_before": before, "reasons": []}
    try:
        validate_config(config, sets)
        sys.path.insert(0, str(ROOT / "scripts"))
        from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
        sample_path = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(sample_path.read_text(encoding="utf-8"))["rows"][:2]
        detector = OnlineSpatialTemporalDetector.load(FROZEN_MODEL, device="cpu")
        detector.reset()
        first = detector.step(rows[0])
        second = detector.step(rows[1])
        if first["t"] != 10 or second["t"] != 20 or len(detector.rows) != 2:
            raise RuntimeError("detector boundary contract failed")
        clock = Gate1Clock(); clock.add_normal_block(); clock.add_normal_block()
        if (clock.t_phys, clock.t_det) != (20, 20):
            raise RuntimeError("clock contract failed")
        report.update({"passed": True, "detector_rows_tested": 2, "detector_scores": [first["score"], second["score"]], "clock": {"t_phys": clock.t_phys, "t_det": clock.t_det}, "frozen_model_sha256": sha256_file(FROZEN_MODEL)})
    except Exception as exc:
        report["reasons"].append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
    after = holders()
    report["holders_after"] = after
    report["holder_unchanged"] = before == after
    if not report["holder_unchanged"]:
        report["passed"] = False
        report["reasons"].append("holder_changed")
    write_json(CPU_PRECHECK, report)
    print(json.dumps({"passed": report["passed"], "path": str(CPU_PRECHECK), "reasons": report["reasons"]}, indent=2))
    return 0 if report["passed"] else 1


def run_gpu() -> int:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("Gate 1 batch must run through run_on_gpu3.sh")
    config = load_config(); sets = recompute_sets(); validate_config(config, sets)
    if not CPU_PRECHECK.exists() or not json.loads(CPU_PRECHECK.read_text())["passed"]:
        raise RuntimeError("CPU precheck is missing or failed")
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    sys.path.insert(0, str(ROOT / "scripts"))
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import _enable_deterministic, load_annotations, val_transforms
    from skill_handoff_3d.spatial_temporal_detector import OnlineSpatialTemporalDetector
    _enable_deterministic()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 3 is not the only visible CUDA device")
    identity = gate_nvml_snapshot()
    if identity.get("uuid") != config["execution"]["physical_gpu_uuid"] or identity.get("pci_bus_id") != config["execution"]["physical_gpu_pci"]:
        raise RuntimeError(f"GPU identity mismatch {identity}")
    calls=[]; _force_local_from_pretrained(AutoProcessor,calls); _force_local_from_pretrained(AutoModelForCausalLM,calls)
    model,_ = build_cpu_flower(load_local_paths(), calls); model = model.to("cuda:0").eval(); torch.cuda.synchronize()
    official,_ = val_transforms(); annotations = load_annotations()
    detector = OnlineSpatialTemporalDetector.load(FROZEN_MODEL, device="cuda:0")
    records=[]; started=time.perf_counter()
    for index, selected in enumerate(config["sets"]["four_chains"]):
        chain = sets["train"][selected["chain_id"]]
        print(f"gate1_4chain start {index} {chain['chain_id']}", flush=True)
        records.append(run_chain(model, detector, official, annotations, chain, index))
        print(f"gate1_4chain done {index} {chain['chain_id']}", flush=True)
    passed = len(records)==4 and all(r["worker_exit"]==0 and r["decision_contract"]["oracle_used_for_decision"] is False for r in records)
    result={
        "passed": passed, "protocol":"gate1-engineering-batch-v1", "gate1_started":False, "gate1a_started":False, "gate1b_started":False,
        "git_revision": subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
        "working_tree": source_status(), "physical_gpu": identity, "frozen_model_sha256":sha256_file(FROZEN_MODEL),
        "tau_final":0.88,"m":1,"K":10,"chain_count":len(records),"chains":records,
        "elapsed_seconds":time.perf_counter()-started,"peek_repair_executed":False,
        "acceptance_payload_accessed":False,"reserve_payload_accessed":False,
        "stop_point":"four_chain_engineering_batch_complete" if passed else "four_chain_engineering_batch_failed",
    }
    write_json(SUMMARY,result)
    print(json.dumps({"passed":passed,"summary":str(SUMMARY)},indent=2),flush=True)
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--cpu-precheck", action="store_true")
    modes.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.cpu_precheck:
        return run_cpu_precheck()
    return run_gpu()

if __name__ == "__main__":
    raise SystemExit(main())
