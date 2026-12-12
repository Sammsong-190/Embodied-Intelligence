#!/usr/bin/env python3
"""Four-chain Mesa concurrency eval: 1x8, 2x4, and 4x4 on one dynamic pool.

A slot that finishes a chain claims the next one. Nothing waits for the other
slots to reach the same chain, so max_workers=2 can run four chains without a
join barrier. This script does not collect Train-Calib and does not start Gate 1.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
OUT_DIR = ROOT / "outputs" / "audits" / "concurrency_pilot_4"
PRECHECK_PATH = OUT_DIR / "cpu_precheck.json"
SUMMARY_PATH = OUT_DIR / "summary.json"
ORDER_HASH = "09baa9643028b06687c396cde3f65d9dc70ee5ecffd7e80aa9d0a12039b2cab5"
EXPECTED_IDS = (
    "64650e773c03d45a9e8d92cfc1d4f49d60d20517f8a16aece3c006bcff1d9f86",
    "681ea6dd99e905b4d2893811082eed7786512b5346a089fab85a38406d23350b",
    "93326b67cae931f8641d2f03ab7be65eba584a470eb7b7d553a1bd0cd7e8b03c",
    "ab474278e4c8313289711f802f58369383645e798a5d969f50a18419d261d7f7",
)
EXPECTED_PREFIXES = ("64650e773c03", "681ea6dd99e9", "93326b67cae9", "ab474278e4c8")
MODES = (("1x8", 1, "8"), ("2x4", 2, "4"), ("4x4", 4, "4"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _flush_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def pilot_chains():
    from pilot_mesa_concurrency_2 import ORDER_PATH, train_calib_selection

    selection = train_calib_selection()
    frozen = json.loads(ORDER_PATH.read_text(encoding="utf-8"))
    if selection["ordered_ids_sha256"] != ORDER_HASH or frozen["ordered_ids_sha256"] != ORDER_HASH:
        raise RuntimeError(f"Train-Calib order hash is {selection['ordered_ids_sha256']}")
    ids = tuple(selection["chain_ids"][:4])
    if ids != EXPECTED_IDS:
        raise RuntimeError(f"first four Train-Calib ids are {ids}")
    for chain_id, prefix in zip(ids, EXPECTED_PREFIXES):
        if not chain_id.startswith(prefix):
            raise RuntimeError(f"{chain_id} does not start with {prefix}")
    return selection, ids


def run_dynamic_pool(items, max_workers: int, run_item, timeout=None):
    """Claim the next item when a slot is free. Slots never wait for each other."""
    if int(max_workers) < 1:
        raise RuntimeError(f"max_workers must be positive, got {max_workers}")
    pending = deque(range(len(items)))
    guard = threading.Lock()
    results = [None] * len(items)
    errors = []

    def claim():
        with guard:
            if not pending:
                return None
            return pending.popleft()

    def slot(slot_id: int) -> None:
        while True:
            index = claim()
            if index is None:
                return
            try:
                results[index] = run_item(slot_id, index, items[index])
            except Exception:
                errors.append({"index": index, "traceback": traceback.format_exc()})
                print(errors[-1]["traceback"], flush=True)

    threads = [
        threading.Thread(target=slot, args=(slot_id,), name=f"pool-{slot_id}")
        for slot_id in range(int(max_workers))
    ]
    for thread in threads:
        thread.start()
    deadline = None if timeout is None else time.perf_counter() + float(timeout)
    for thread in threads:
        if deadline is None:
            thread.join()
            continue
        thread.join(max(0.0, deadline - time.perf_counter()))
        if thread.is_alive():
            raise RuntimeError("dynamic pool timed out before every slot exited")
    return results, errors


def _percentile(values, fraction: float):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    rank = max(0, math.ceil(fraction * len(ordered)) - 1)
    return float(ordered[min(rank, len(ordered) - 1)])


def _union_seconds(intervals) -> float:
    spans = sorted((float(start), float(end)) for start, end in intervals if end >= start)
    if not spans:
        return 0.0
    total = 0.0
    cursor_start, cursor_end = spans[0]
    for start, end in spans[1:]:
        if start <= cursor_end:
            cursor_end = max(cursor_end, end)
        else:
            total += cursor_end - cursor_start
            cursor_start, cursor_end = start, end
    return total + (cursor_end - cursor_start)


def _mock_schedule(max_workers: int) -> dict:
    delays = (0.05, 0.20, 0.05, 0.05)
    origin = time.perf_counter()

    def run_item(slot_id, index, delay):
        started = time.perf_counter() - origin
        time.sleep(delay)
        finished = time.perf_counter() - origin
        return {"slot": slot_id, "index": index, "started": started, "finished": finished, "exit": 0}

    results, errors = run_dynamic_pool(delays, max_workers, run_item, timeout=3.0)
    if errors or any(item is None or item["exit"] != 0 for item in results):
        raise RuntimeError(f"mock pool max_workers={max_workers} did not finish: {errors}")
    slots = [item["slot"] for item in results]
    if any(slot < 0 or slot >= max_workers for slot in slots):
        raise RuntimeError(f"slot id escaped the pool: {slots}")
    if max_workers == 1:
        if slots != [0, 0, 0, 0]:
            raise RuntimeError(f"single worker did not own every task: {slots}")
        for earlier, later in zip(results, results[1:]):
            if later["started"] < earlier["finished"]:
                raise RuntimeError("single worker overlapped two tasks")
    if max_workers == 2:
        used = {slot: slots.count(slot) for slot in set(slots)}
        if max(used.values()) < 2:
            raise RuntimeError(f"a free slot did not claim the next chain: {slots}")
        first = results[0]
        third = results[2]
        second = results[1]
        if third["slot"] != first["slot"] or third["started"] < first["finished"]:
            raise RuntimeError("the third task did not reuse the finished slot")
        if third["started"] > second["finished"]:
            raise RuntimeError("the third task waited for every running task")
    if max_workers == 4 and len(set(slots)) != 4:
        raise RuntimeError(f"four workers did not each take one task: {slots}")
    return {
        "max_workers": max_workers,
        "n_tasks": 4,
        "slots": slots,
        "exits": [item["exit"] for item in results],
        "passed": True,
    }


def run_cpu_precheck() -> int:
    import subprocess

    from smoke_flower_calvin import _holder_pids

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    before = _holder_pids()
    reasons = []
    report = {
        "passed": False,
        "protocol": "dynamic_pool_mock_1_2_4",
        "parent_cuda_visible_devices": "",
        "holders_before": list(before),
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
        selection, ids = pilot_chains()
        schedules = [_mock_schedule(workers) for workers in (1, 2, 4)]
        report["train_calib"] = {
            "ordered_ids_sha256": selection["ordered_ids_sha256"],
            "train_calib_count": selection["train_calib_count"],
            "pilot_chain_ids": list(ids),
            "prefixes": list(EXPECTED_PREFIXES),
        }
        report["schedules"] = schedules
        report["passed"] = all(item["passed"] for item in schedules)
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
    _write_json(PRECHECK_PATH, report)
    print(json.dumps({"passed": report["passed"], "reasons": report["reasons"], "path": str(PRECHECK_PATH)}), flush=True)
    return 0 if report["passed"] else 1


def _noise_shape_ok(record) -> bool:
    for chunk in record.get("chunks") or []:
        calls = chunk.get("noise_calls") or []
        if chunk.get("action_chunk_shape") != [10, 7] or chunk.get("action_chunk_dtype") != "float32":
            return False
        if not calls:
            return False
        for call in calls:
            if list(call.get("shape") or []) != [1, 10, 7] or "float32" not in str(call.get("dtype")):
                return False
    return bool(record.get("chunks"))


def _compare_pair(reference, candidate) -> dict:
    from pilot_mesa_concurrency_2 import _compare_chain

    report = _compare_chain(reference, candidate)
    reset_equal = reference.get("reset_rgb") == candidate.get("reset_rgb") and reference.get("reset_rgb") is not None
    shape_ok = _noise_shape_ok(reference) and _noise_shape_ok(candidate)
    report["reset_rgb_equal"] = reset_equal
    report["reset_rgb"] = [reference.get("reset_rgb"), candidate.get("reset_rgb")]
    report["noise_shape_ok"] = shape_ok
    report["equal"] = bool(report["equal"] and reset_equal and shape_ok)
    return report


def _execute_chain(name, lp, max_workers, service, annotations, official, slot_id, index, chain):
    from pilot_mesa_concurrency_2 import _open_worker, _shutdown, rollout_chain

    session = None
    try:
        session, boot_seconds = _open_worker(lp, exclusive=(max_workers == 1))
        rollout_started = time.perf_counter()
        record = rollout_chain(
            session,
            service,
            chain,
            annotations,
            official,
            index,
            record_reset=True,
            log_prefix=f"mode {name} ",
        )
        rollout_finished = time.perf_counter()
        code = _shutdown(session)
        session = None
        record["worker_exit"] = code
        record["terminal"]["worker_exit"] = code
        record["worker_boot_seconds"] = boot_seconds
        record["pool_slot"] = slot_id
        record["rollout_started"] = rollout_started
        record["rollout_finished"] = rollout_finished
        record["mode"] = name
        record["max_workers"] = max_workers
        return record
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass


def run_mode(name: str, max_workers: int, lp: str, chains, service, annotations, official) -> dict:
    import torch
    from smoke_flower_calvin import nvml_snapshot

    from pilot_mesa_concurrency_2 import NvmlSampler

    path = OUT_DIR / f"mode_{name}.jsonl"
    torch.cuda.reset_peak_memory_stats()
    print(f"mode_start {name} max_workers={max_workers} lp={lp}", flush=True)

    def run_item(slot_id, index, chain):
        return _execute_chain(name, lp, max_workers, service, annotations, official, slot_id, index, chain)

    with NvmlSampler() as sampler:
        submitted = time.perf_counter()
        results, errors = run_dynamic_pool(chains, max_workers, run_item)
        records = [record for record in results if record is not None]
        records.sort(key=lambda record: int(record["chain_index"]))
        _flush_jsonl(path, records)
        e2e_seconds = time.perf_counter() - submitted
        nvml_end = nvml_snapshot()
        peak_nvml = sampler.peak_used()
    intervals = [(record["rollout_started"], record["rollout_finished"]) for record in records]
    waits = [value for record in records for value in record.get("queue_waits") or []]
    steps = sum(int(record["env_steps"]) for record in records)
    rollout_wall = _union_seconds(intervals)
    print(f"mode_done {name} e2e={e2e_seconds:.3f} rollout={rollout_wall:.3f} steps={steps}", flush=True)
    return {
        "mode": name,
        "max_workers": max_workers,
        "lp_num_threads": str(lp),
        "e2e_seconds": e2e_seconds,
        "e2e_definition": "batch submit until every chain is finished, every worker has exited, and the jsonl is flushed",
        "rollout_wall_seconds": rollout_wall,
        "rollout_span_seconds": (max(end for _start, end in intervals) - min(start for start, _end in intervals)) if intervals else 0.0,
        "worker_boot_seconds": [record.get("worker_boot_seconds") for record in records],
        "worker_boot_seconds_sum": float(sum(record.get("worker_boot_seconds") or 0.0 for record in records)),
        "env_steps": steps,
        "steps_per_second": steps / e2e_seconds if e2e_seconds else 0.0,
        "rollout_steps_per_second": steps / rollout_wall if rollout_wall else 0.0,
        "forward_seconds_sum": float(sum(record["forward_seconds"]["sum"] for record in records)),
        "forward_calls": int(sum(record["forward_seconds"]["n"] for record in records)),
        "env_step_seconds_sum": float(sum(record["env_step_seconds"]["sum"] for record in records)),
        "env_step_seconds_mean": (
            float(sum(record["env_step_seconds"]["sum"] for record in records) / steps) if steps else None
        ),
        "queue_wait_seconds_sum": float(sum(waits)),
        "queue_wait_seconds_mean": float(sum(waits) / len(waits)) if waits else None,
        "queue_wait_seconds_p95": _percentile(waits, 0.95),
        "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "torch_max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "nvml_end": nvml_end,
        "nvml_peak_used_mib": peak_nvml,
        "chains": [
            {
                "chain_id": record["chain_id"],
                "chain_index": record["chain_index"],
                "pool_slot": record.get("pool_slot"),
                "completed_prefix": record["completed_prefix"],
                "env_steps": record["env_steps"],
                "rollout_seconds": record["rollout_seconds"],
                "first_success_step": record["first_success_step"],
                "worker_exit": record["worker_exit"],
                "worker_boot_seconds": record.get("worker_boot_seconds"),
                "n_chunks": len(record["chunks"]),
                "reset_rgb": record.get("reset_rgb"),
                "forward_seconds": record["forward_seconds"],
                "env_step_seconds": record["env_step_seconds"],
                "queue_wait_seconds": record["queue_wait_seconds"],
                "queue_wait_seconds_p95": _percentile(record.get("queue_waits") or [], 0.95),
            }
            for record in records
        ],
        "errors": errors,
        "jsonl": str(path),
        "_records": records,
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

    from pilot_mesa_concurrency_2 import TRAIN_MANIFEST, PolicyService

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("four-chain concurrency eval must see only physical GPU 2")
    if "pybullet" in sys.modules:
        raise RuntimeError("parent imported pybullet")
    revision, dirty = code_dirty()
    if dirty:
        raise RuntimeError(f"working tree is dirty: {dirty[:12]}")
    precheck = json.loads(PRECHECK_PATH.read_text(encoding="utf-8"))
    if not precheck.get("passed"):
        raise RuntimeError("dynamic-pool CPU precheck did not pass")
    selection, ids = pilot_chains()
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
    chains = [by_id[chain_id] for chain_id in ids]
    service = PolicyService(model)
    modes = {}
    for name, workers, lp in MODES:
        try:
            modes[name] = run_mode(name, workers, lp, chains, service, annotations, official)
        except Exception:
            modes[name] = {"mode": name, "errors": [{"traceback": traceback.format_exc()}], "_records": []}
            print(modes[name]["errors"][0]["traceback"], flush=True)
    by_mode = {name: {record["chain_id"]: record for record in modes[name].pop("_records", [])} for name in modes}
    comparisons = {}
    for candidate_name in ("2x4", "4x4"):
        rows = []
        for chain_id in ids:
            left = by_mode.get("1x8", {}).get(chain_id)
            right = by_mode.get(candidate_name, {}).get(chain_id)
            if left is None or right is None:
                rows.append({"chain_id": chain_id, "equal": False, "missing": True})
            else:
                rows.append(_compare_pair(left, right))
        comparisons[candidate_name] = rows
    baseline = modes["1x8"].get("e2e_seconds") or 0.0
    speedup = {}
    for name, _workers, _lp in MODES:
        seconds = modes[name].get("e2e_seconds")
        speedup[name] = {
            "e2e_seconds": seconds,
            "speedup_vs_1x8": (baseline / seconds) if seconds else None,
            "steps_per_second": modes[name].get("steps_per_second"),
            "rollout_wall_seconds": modes[name].get("rollout_wall_seconds"),
            "rollout_steps_per_second": modes[name].get("rollout_steps_per_second"),
        }
    passed = (
        all(row.get("equal") for rows in comparisons.values() for row in rows)
        and all(not modes[name].get("errors") for name, _workers, _lp in MODES)
        and all(modes[name].get("env_steps", 0) > 0 for name, _workers, _lp in MODES)
    )
    summary = {
        "passed": passed,
        "protocol": "mesa_passthrough_dynamic_pool_1x8_2x4_4x4",
        "git_revision": revision,
        "git_dirty": False,
        "policy_seed": 0,
        "action_chunk": 10,
        "ep_len": 360,
        "pilot_chain_ids": list(ids),
        "ordered_ids_sha256": selection["ordered_ids_sha256"],
        "train_calib_count": 413,
        "cuda_visible_devices": "2",
        "physical_gpu_uuid": identity["uuid"],
        "physical_gpu_pci": identity["pci_bus_id"],
        "load_memory": load_memory,
        "alignment_action_equal": alignment["action_equal"],
        "modes": modes,
        "comparisons": comparisons,
        "speedup": speedup,
    }
    _write_json(SUMMARY_PATH, summary)
    print(json.dumps({"passed": passed, "speedup": speedup, "summary": str(SUMMARY_PATH)}, indent=2), flush=True)
    return 0 if passed else 1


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
