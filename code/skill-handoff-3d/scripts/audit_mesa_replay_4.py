#!/usr/bin/env python3
"""Four Train snapshots on unmodified Mesa llvmpipe OpenGL.

Discovery and every replay each get a fresh OS process. The camera call is the
upstream getCameraImage path: SKILL3D_RENDERER_MODE=passthrough and LP_NUM_THREADS=8.
The bulb check uses yellow pixels in the static camera, not visual-shape RGBA.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import audit_branch_replay as replay
from smoke_flower_calvin import MESA_EXTRA, code_dirty

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
JSONL_PATH = ROOT / "outputs" / "audits" / "branch_replay_mesa_4.jsonl"
SUMMARY_PATH = ROOT / "outputs" / "audits" / "branch_replay_mesa_4_summary.json"
SLOTS = ("grasp_carry", "contact_block", "chunk_mid", "switch_post")


def _clock(chain_id):
    return replay.ChunkClock(chain_id, 0)


def _layer_rows(layer):
    if not layer or layer.get("skipped") or "discovery_vs" not in layer:
        return []
    rows = [{"name": name, "passed": bool(item.get("passed")), **{key: item.get(key) for key in (
        "joint_pos", "ee_pos", "ee_orn", "block_pos", "block_orn", "action_max_abs", "action_mean_abs",
        "rgb_mae", "rgb_p99", "rgb_frac_gt2", "gripper_equal", "oracle_equal", "first_success_step_reference",
        "first_success_step_candidate",
    )}} for name, item in layer["discovery_vs"].items()]
    pair = layer["restore_vs"]
    rows.append({"name": "restore_1_vs_restore_2", "passed": bool(pair.get("passed")), **{key: pair.get(key) for key in (
        "joint_pos", "ee_pos", "ee_orn", "block_pos", "block_orn", "action_max_abs", "action_mean_abs",
        "rgb_mae", "rgb_p99", "rgb_frac_gt2", "gripper_equal", "oracle_equal", "first_success_step_candidate",
    )}})
    return rows


def _summary(records, extra) -> dict:
    by_slot = {row["category"]: row for row in records}
    fixed_rows = []
    closed_rows = []
    brief = []
    for slot in SLOTS:
        record = by_slot.get(slot)
        if record is None:
            continue
        fixed = _layer_rows(record.get("fixed_action"))
        closed = _layer_rows(record.get("closed_loop"))
        fixed_rows.extend(fixed)
        closed_rows.extend(closed)
        brief.append(
            {
                "category": slot,
                "chain_id": record.get("chain_id"),
                "task": record.get("task"),
                "step": record.get("step"),
                "rollout_step_counter": record.get("rollout_step_counter"),
                "future_steps": record.get("future_steps"),
                "post_event_probe_steps": record.get("post_event_probe_steps"),
                "bulb_yellow": record.get("bulb_yellow"),
                "grasp_carry": record.get("grasp_carry"),
                "contacts_before": record.get("contacts_before"),
                "contacts_after": record.get("contacts_after"),
                "policy_seed": record.get("policy_seed"),
                "subtask_idx": record.get("subtask_idx"),
                "chunk_idx": record.get("chunk_idx"),
                "fixed": fixed,
                "closed": closed,
                "fixed_joint_pos": record.get("fixed_joint_pos"),
                "fixed_ee_pos": record.get("fixed_ee_pos"),
                "fixed_ee_orn": record.get("fixed_ee_orn"),
                "fixed_block_pos": record.get("fixed_block_pos"),
                "fixed_block_orn": record.get("fixed_block_orn"),
                "closed_action_max_abs": record.get("closed_action_max_abs"),
                "closed_action_mean_abs": record.get("closed_action_mean_abs"),
                "rgb_mae": record.get("rgb_mae"),
                "rgb_p99": record.get("rgb_p99"),
                "rgb_frac_gt2": record.get("rgb_frac_gt2"),
                "passed": bool(record.get("passed")),
                "failure_phase": record.get("failure_phase"),
            }
        )
    switch = by_slot.get("switch_post") or {}
    yellow = switch.get("bulb_yellow") or {}
    passed = bool(
        len(by_slot) == len(SLOTS)
        and all(bool(by_slot[slot].get("passed")) for slot in SLOTS)
        and len(fixed_rows) == 16
        and len(closed_rows) == 16
        and all(item["passed"] for item in fixed_rows)
        and all(item["passed"] for item in closed_rows)
        and int(switch.get("post_event_probe_steps") or 0) >= 12
        and yellow.get("source") == "camera_rgb"
        and replay._visible(int(yellow.get("before") or 0), int(yellow.get("after") or 0), bool(yellow.get("turned_on")))
        and by_slot["chunk_mid"].get("rollout_step_counter") == 5
    )
    payload = {
        "passed": passed,
        "n_snapshots": len(records),
        "slots": list(SLOTS),
        "missing_slots": [slot for slot in SLOTS if slot not in by_slot],
        "fixed_comparisons": f"{sum(item['passed'] for item in fixed_rows)}/{len(fixed_rows)}",
        "closed_comparisons": f"{sum(item['passed'] for item in closed_rows)}/{len(closed_rows)}",
        "switch_post_yellow": yellow,
        "rows": brief,
        "protocol": "mesa_passthrough_llvmpipe_lp8",
    }
    payload.update(extra)
    return payload


def _flush(records, extra):
    summary = _summary(records, extra)
    replay.write_json(SUMMARY_PATH, summary)
    return summary


def run_gpu():
    import torch
    from flower.evaluation.utils import get_env_state_for_initial_condition
    from skill_handoff_3d.env_action import pack_f64
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from skill_handoff_3d.initial_condition import OFFICIAL_KEY_ORDER, rebuild_initial_condition
    from smoke_flower_calvin import load_annotations, nvml_snapshot, official_preprocess, val_transforms
    from transformers import AutoModelForCausalLM, AutoProcessor
    import numpy as np

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("Mesa replay must see only physical GPU 2")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG is not :4096:8")
    if "pybullet" in sys.modules:
        raise RuntimeError("parent imported pybullet")
    revision, dirty = code_dirty()
    if dirty:
        raise RuntimeError(f"working tree is dirty: {dirty[:12]}")
    replay._enable_deterministic()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("cuda:0 is not the single visible device")
    identity = nvml_snapshot()
    if identity["uuid"] != "GPU-3da2d8bd-25d0-349b-f88c-da4e93c7b230" or identity["pci_bus_id"] != "00000000:38:00.0":
        raise RuntimeError(f"unexpected GPU {identity}")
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
    banned = replay._forbidden_chain_ids()
    chains = replay._train_chains(banned)

    def robot_scene(chain):
        condition = rebuild_initial_condition(chain["initial_condition"])
        if list(condition) != OFFICIAL_KEY_ORDER:
            raise RuntimeError(f"initial condition order {list(condition)}")
        robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
        return pack_f64(np.array(robot_obs, dtype=np.float64, copy=True)), pack_f64(
            np.array(scene_obs, dtype=np.float64, copy=True)
        )

    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSONL_PATH.write_text("", encoding="utf-8")
    records = []
    extra = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu_uuid": identity["uuid"],
        "physical_gpu_pci": identity["pci_bus_id"],
        "env_gpu_uuid": os.environ.get("SKILL3D_GPU_UUID"),
        "env_gpu_pci": os.environ.get("SKILL3D_GPU_PCI"),
        "lp_num_threads": "8",
        "renderer_mode": "passthrough",
        "git_revision": revision,
        "git_dirty": False,
        "policy_seed": 0,
    }
    started = time.perf_counter()
    peak = identity.get("memory_used_mib") or 0
    bundles, boot, scanned = replay.discover(
        model,
        preprocess,
        annotations,
        chains,
        robot_scene,
        set(),
        set(),
        set(),
        None,
        set(SLOTS),
        backend="mesa_surfaceless_egl",
        extra_env=dict(MESA_EXTRA),
        clock_factory=_clock,
        require_camera_bulb=True,
    )
    extra["chains_scanned"] = scanned
    extra["render_backend"] = (boot.get("effective") or {}).get("render_backend")
    extra["worker_gl"] = boot.get("gl")
    extra["worker_plugins"] = boot.get("plugins")
    extra["worker_lp_num_threads"] = boot.get("lp_num_threads")
    extra["worker_image_path"] = boot.get("image_path")
    for slot in SLOTS:
        bundle = bundles.get(slot)
        if bundle is None:
            row = {"category": slot, "passed": False, "failure_phase": "not_found"}
        else:
            try:
                fixed, closed = replay._replay_bundle(
                    bundle,
                    model,
                    preprocess,
                    None,
                    closed=True,
                    backend="mesa_surfaceless_egl",
                    extra_env=dict(MESA_EXTRA),
                )
                row = replay.make_record(bundle, fixed, closed)
            except Exception as exc:
                import traceback

                row = {
                    "category": slot,
                    "chain_id": bundle.get("chain_id"),
                    "task": bundle.get("task"),
                    "passed": False,
                    "failure_phase": "replay_exception",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            finally:
                replay.release_images(bundle)
        replay.append_jsonl(JSONL_PATH, row)
        records.append(row)
        sample = nvml_snapshot()
        if sample.get("memory_used_mib"):
            peak = max(peak, sample["memory_used_mib"])
        extra["elapsed_seconds"] = time.perf_counter() - started
        extra["peak_nvml_used_mib"] = peak
        summary = _flush(records, extra)
        print(f"snapshot_flushed {slot} passed={row.get('passed')}", flush=True)
    torch.cuda.synchronize()
    extra["elapsed_seconds"] = time.perf_counter() - started
    extra["peak_nvml_used_mib"] = peak
    extra["torch_max_memory_allocated_mib"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
    extra["torch_max_memory_reserved_mib"] = torch.cuda.max_memory_reserved() / (1024 ** 2)
    extra["nvml_end"] = nvml_snapshot()
    summary = _flush(records, extra)
    print(json.dumps({"summary": str(SUMMARY_PATH), "passed": summary["passed"], "fixed": summary["fixed_comparisons"], "closed": summary["closed_comparisons"]}, indent=2), flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


def main():
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, "/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
    run_gpu()


if __name__ == "__main__":
    main()
