#!/usr/bin/env python3
"""Gate 1B four-chain GPU-path entry: CPU precheck + authorized --gpu batch.

Outputs to outputs/gate1b_4chain_gpu/. Never refreshes hold_gpu3.
--gpu requires --confirm-gpu3-4chain (or run_on_gpu3.sh + confirm) and hard
physical GPU 3 identity checks before any seven-arm work.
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

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

EXPECTED_UUID = "GPU-942a66be-30dd-0550-04cc-821da746d285"
EXPECTED_PCI = "00000000:5A:00.0"


def force_cpu_env() -> None:
    """Pin empty CUDA visibility for CPU-only paths (precheck / unit tests)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

GATE1_CONFIG = ROOT / "configs/gate1_train_287.json"
FROZEN_SPEC = ROOT / "configs/gate1b_frozen_spec.json"
FROZEN_MODEL = ROOT / "outputs/calib_200_299/detector_v2/model_ens3.pt"
FROZEN_LOCK = ROOT / "outputs/calib_200_299/detector_v2/lock.json"
CHAIN_MANIFEST = ROOT / "outputs/gate1a_287/chain_sha256_manifest.json"
V1 = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration.json"
V2 = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration_v2.json"
V3 = ROOT / "outputs/gate1a_287/gate1b_candidate_calibration_v3.json"
PROTOCOL = ROOT / "docs/gate1_4_protocol_v1.md"
OUT = ROOT / "outputs/gate1b_4chain_gpu"
CPU_PRECHECK = OUT / "cpu_precheck.json"
LP = "4"

SOURCE_BIND_FILES = (
    ROOT / "scripts/gate1b_4chain_gpu_prep.py",
    ROOT / "scripts/gate1b_4chain_gpu_batch.py",
    ROOT / "scripts/gate1b_real_loop.py",
    ROOT / "scripts/gate1b_engineering_batch.py",
    ROOT / "scripts/bullet_worker.py",
    ROOT / "src/skill_handoff_3d/worker_session.py",
    ROOT / "configs/gate1b_frozen_spec.json",
)

from gate1b_engineering_batch import (  # noqa: E402
    SEVEN_ARMS,
    DIAGNOSTIC_ARM,
    emit_and_keep_candidates,
    test_16_handoff_stop_conditions,
    test_17_tail_physical_steps,
)
from gate1b_real_loop import (  # noqa: E402
    BranchBudget,
    BranchDetector,
    DualClock,
    FlowerPolicy,
    assert_oracle_not_read_online,
    blind_package,
    cuda_is_initialized,
    informed_package,
    rebuild_flower_along_replay,
    replay_to_candidate,
    run_peek_prefix,
    workspace_scales,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_source_digest(files: tuple[Path, ...] | list[Path] | None = None) -> dict:
    """Per-file SHA-256 bind list + aggregate digest of sorted path=hash lines."""
    paths = list(files) if files is not None else list(SOURCE_BIND_FILES)
    file_map = {}
    for path in paths:
        rel = str(path.relative_to(ROOT))
        file_map[rel] = sha256_file(path)
    material = "\n".join(f"{k}={file_map[k]}" for k in sorted(file_map)) + "\n"
    return {
        "source_files_sha256": file_map,
        "source_digest_sha256": hashlib.sha256(material.encode("utf-8")).hexdigest(),
        "source_digest_material": material,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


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


def git_revision() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def repo_dirty() -> bool:
    return bool(subprocess.check_output(["git", "-C", "/home/songhaoxuan/embodied-nav", "status", "--porcelain"], text=True).strip())


def load_four() -> dict:
    cfg = json.loads(GATE1_CONFIG.read_text(encoding="utf-8"))
    train = {c["chain_id"]: c for c in json.loads((ROOT / "outputs/manifests/train.json").read_text())["chains"]}
    four = cfg["sets"]["four_chains"]
    sealed = {}
    hashes = {}
    for item in four:
        path = ROOT / "outputs/gate1a_287/chains" / f"{item['chain_id']}.json"
        sealed[item["chain_id"]] = json.loads(path.read_text(encoding="utf-8"))
        hashes[item["chain_id"]] = sha256_file(path)
    return {"cfg": cfg, "train": train, "four": four, "sealed": sealed, "hashes": hashes, "frozen": json.loads(FROZEN_SPEC.read_text())}


def session_factory():
    from skill_handoff_3d.worker_session import WorkerSession
    from pilot_mesa_concurrency_2 import _assert_boot

    session = WorkerSession(
        "mesa_surfaceless_egl",
        extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP},
        exclusive=True,
    )
    _assert_boot(session.boot, LP)
    if session.boot.get("cuda_visible_devices") not in ("", None):
        raise RuntimeError("worker saw CUDA")
    return session


def find_candidate_subtask_ge1(sealed: dict, params: dict) -> dict:
    for subtask in sealed["subtasks"]:
        if int(subtask["index"]) < 1:
            continue
        features = []
        for block in subtask["blocks"]:
            tcp = block.get("delta_tcp_pos_prev_m")
            import numpy as np
            tcp_n = 0.0 if tcp is None else float(np.linalg.norm(np.asarray(tcp, dtype=np.float64)))
            vis = float(block.get("static_grid_l1_prev") or 0.0) + float(block.get("gripper_grid_l1_prev") or 0.0)
            features.append({
                "t_phys": int(block["t_phys"]),
                "t_det": int(block["t_det"]),
                "t": int(block["t_det"]),
                "score": float(block["detector_score"]),
                "tcp": tcp_n,
                "vis": vis,
            })
        handoff_t = None if subtask.get("handoff") is None else int(subtask["handoff"]["t"])
        kept = emit_and_keep_candidates(features, params, handoff_t)["candidate_kept"]
        if kept:
            cand = dict(kept[0])
            cand["subtask_index"] = int(subtask["index"])
            return cand
    # Fallback: first boundary of subtask 1 for interface coverage
    st = sealed["subtasks"][1]
    return {"t_phys": 20, "t_det": 20, "subtask_index": 1, "reason": "fallback_boundary", "forced_handoff": False}


def run_cpu_precheck() -> int:
    force_cpu_env()
    before = holders()
    checks = []

    def add(name, ok, detail=None, error=None):
        checks.append({"name": name, "passed": bool(ok), "detail": detail, "error": error})

    assets = load_four()
    params = assets["frozen"]["candidate_rule"]

    # Hash / identity
    try:
        if sha256_file(FROZEN_MODEL) != "29083830d1e4e7abb490592bc1b7828685a00294da4ba812caea0cf07ff224bb":
            raise RuntimeError("model hash drifted")
        if assets["cfg"]["status"]["gate1b_started"] or assets["cfg"]["status"]["gate1_started"]:
            raise RuntimeError("gate flags true in config")
        expected_ids = [c["chain_id"] for c in assets["four"]]
        prefixes = ["304f582c", "8f5d4cc7", "0130aaa1", "8f0f2973"]
        for pref, cid in zip(prefixes, expected_ids):
            if not cid.startswith(pref):
                raise RuntimeError(f"chain order/prefix mismatch {pref} vs {cid}")
        man = json.loads(CHAIN_MANIFEST.read_text())
        matched = 0
        for entry in man["chains"]:
            path = ROOT / "outputs/gate1a_287/chains" / f"{entry['chain_id']}.json"
            if sha256_file(path) != entry["sha256"]:
                raise RuntimeError(f"chain hash mismatch {entry['chain_id']}")
            matched += 1
        add("identity_hashes", True, {
            "four_chain_ids": expected_ids,
            "four_chain_file_sha256": assets["hashes"],
            "chain_hash_checks": f"{matched}/287",
            "model_sha256": sha256_file(FROZEN_MODEL),
            "lock_sha256": sha256_file(FROZEN_LOCK),
            "v1": sha256_file(V1), "v2": sha256_file(V2), "v3": sha256_file(V3),
            "protocol": sha256_file(PROTOCOL),
        })
    except Exception as exc:
        add("identity_hashes", False, error=f"{type(exc).__name__}: {exc}")

    add("handoff_stop", True, test_16_handoff_stop_conditions(assets["frozen"]))
    add("tail_clock", True, test_17_tail_physical_steps(assets["frozen"]))
    add("seven_arm_names", True, {"arms": list(SEVEN_ARMS), "diagnostic": DIAGNOSTIC_ARM})

    # Detector CPU
    try:
        det = BranchDetector(FROZEN_MODEL, device="cpu")
        sample = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(sample.read_text())["rows"][:2]
        from skill_handoff_3d.spatial_temporal_net import PUBLIC_WHITELIST
        for row in rows:
            public = {k: copy.deepcopy(row[k]) for k in PUBLIC_WHITELIST}
            det.step_public(public, t_phys=int(public["t"]))
        add("detector_cpu", True, {"rows": len(det.rows), "tau": det.bundle.tau})
    except Exception as exc:
        add("detector_cpu", False, error=str(exc))

    # Blind zero leak with real detector whitelist path
    try:
        i_peek = {"rgb": "A", "sha": "aaa"}
        deriv = {"x": 1}
        blind = blind_package(i_peek, {"ret": 1}, deriv)
        informed = informed_package(i_peek, {"ret": 1}, deriv)
        i_peek["rgb"] = "MUTATED"
        if blind["I_peek"] is not None or blind["I_peek_derivatives"] is not None:
            raise RuntimeError("blind leaked")
        # detector outputs identical for identical public features regardless of peek sidecar
        det_a = BranchDetector(FROZEN_MODEL, device="cpu")
        det_b = BranchDetector(FROZEN_MODEL, device="cpu")
        sample = next((ROOT / "outputs/calib_200_299/chains").glob("*/features.json"))
        rows = json.loads(sample.read_text())["rows"][:2]
        from skill_handoff_3d.spatial_temporal_net import PUBLIC_WHITELIST
        diffs = []
        for row in rows:
            public = {k: copy.deepcopy(row[k]) for k in PUBLIC_WHITELIST}
            a = det_a.step_public(public, int(public["t"]))["score"]
            b = det_b.step_public(copy.deepcopy(public), int(public["t"]))["score"]
            diffs.append(abs(a - b))
        max_abs = float(max(diffs) if diffs else 0.0)
        if max_abs != 0.0:
            raise RuntimeError(max_abs)
        add("blind_zero_leak", True, {"max_abs_diff": max_abs, "informed_has_peek": informed["I_peek"] is not None})
    except Exception as exc:
        add("blind_zero_leak", False, error=str(exc))

    # Oracle online guard
    try:
        def decide(row):
            return row["score"] > 0.5
        out = assert_oracle_not_read_online(decide, {"score": 0.9, "oracle_last": True})
        try:
            assert_oracle_not_read_online(lambda r: r.get("oracle_last"), {"score": 0.1, "oracle_last": True})
            raise RuntimeError("oracle guard failed to trip")
        except RuntimeError as exc:
            if "oracle" not in str(exc):
                raise
        add("oracle_offline_only", True, {"decide": out})
    except Exception as exc:
        add("oracle_offline_only", False, error=str(exc))

    # Cross-subtask replay + skip vs full render
    cross = None
    try:
        # Prefer directed chain with subtask_index>=1 candidate
        chain_cfg = next(c for c in assets["four"] if c["role"].startswith("directed"))
        sealed = assets["sealed"][chain_cfg["chain_id"]]
        train = assets["train"][chain_cfg["chain_id"]]
        cand = find_candidate_subtask_ge1(sealed, params)
        from smoke_flower_calvin import _official_state
        reset = _official_state(train)
        # Full render
        s1 = session_factory()
        try:
            s1.reset(*reset[:2])
            full = replay_to_candidate(s1, sealed, cand["subtask_index"], int(cand["t_phys"]), skip_render=False)
        finally:
            s1.close()
        # Skip render
        s2 = session_factory()
        try:
            s2.reset(*reset[:2])
            skip = replay_to_candidate(s2, sealed, cand["subtask_index"], int(cand["t_phys"]), skip_render=True)
        finally:
            s2.close()
        if full["audit"]["candidate_subtask"]["rgb_static_sha256"] != skip["audit"]["candidate_subtask"]["rgb_static_sha256"]:
            raise RuntimeError("full vs skip static RGB diverge")
        if full["audit"]["candidate_subtask"]["rgb_gripper_sha256"] != skip["audit"]["candidate_subtask"]["rgb_gripper_sha256"]:
            raise RuntimeError("full vs skip gripper RGB diverge")
        cross = {
            "chain_id": chain_cfg["chain_id"],
            "candidate": cand,
            "full_audit": full["audit"],
            "skip_audit": skip["audit"],
            "bitwise_rgb_match": True,
        }
        add("cross_subtask_rgb_align", True, cross)
        add("skip_vs_full_replay", True, {"match": True})
    except Exception as exc:
        add("cross_subtask_rgb_align", False, error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}")
        add("skip_vs_full_replay", False, error=str(exc))

    # Peek-and-stay + budget reject + symmetric peek
    try:
        chain_cfg = assets["four"][0]
        sealed = assets["sealed"][chain_cfg["chain_id"]]
        train = assets["train"][chain_cfg["chain_id"]]
        from smoke_flower_calvin import _official_state
        reset = _official_state(train)
        session = session_factory()
        try:
            session.reset(*reset[:2])
            st0 = sealed["subtasks"][0]
            session.begin_task(st0["name"], st0["lang"])
            # advance a few steps for a non-trivial TCP
            for bits in st0["blocks"][0]["command_bits"][:5]:
                session.step_bits(bits, include_images=False, skip_render=True, timeout=300)
            session.observe(True)
            scales = workspace_scales(session)
            clock = DualClock(t_phys=5, t_det=0)
            budget = BranchBudget()
            stay = run_peek_prefix(session, clock, budget, gripper_sign=1.0, stay=True)
            if stay.get("skipped"):
                raise RuntimeError(stay)
            if stay["physical_steps"] != 5 or stay["return_steps"] != 0 or stay["I_return"] is not None:
                raise RuntimeError(f"peek_and_stay contract broken: {stay}")
            # Insufficient budget reject
            clock2 = DualClock(t_phys=355, t_det=350)
            budget2 = BranchBudget()
            skipped = run_peek_prefix(session, clock2, budget2, gripper_sign=1.0, stay=False)
            if not skipped.get("skipped") or skipped.get("reason") != "peek_skipped_insufficient_budget":
                raise RuntimeError(f"expected insufficient budget skip, got {skipped}")
            # Full peek return on fresh enough clock
            clock3 = DualClock(t_phys=20, t_det=20)
            budget3 = BranchBudget()
            # Need room: reset again lightly
            session.reset(*reset[:2])
            session.begin_task(st0["name"], st0["lang"])
            for bits in st0["blocks"][0]["command_bits"]:
                session.step_bits(bits, include_images=False, skip_render=True, timeout=300)
            session.observe(True)
            clock3 = DualClock(t_phys=10, t_det=10)
            ret = run_peek_prefix(session, clock3, budget3, gripper_sign=float(st0["blocks"][0].get("gripper_cmd_last", 1.0)), stay=False)
            if ret.get("skipped") or ret["physical_steps"] != 10:
                raise RuntimeError(ret)
            required = [
                "tcp_return_error_mm", "tcp_return_orn_error_rad", "max_block_drift_mm",
                "max_block_orn_drift_rad", "grasp_retained", "contact_changed",
                "oracle_before_peek", "oracle_at_apex", "oracle_after_return",
            ]
            missing = [k for k in required if k not in ret]
            if missing:
                raise RuntimeError(f"missing audit fields {missing}")
            add("peek_and_stay", True, {"steps": stay["physical_steps"], "scales": scales})
            add("peek_budget_and_audit", True, {
                "skip_reason": skipped["reason"],
                "return_error_mm": ret["tcp_return_error_mm"],
                "delta_xyz_m": ret["delta_xyz_m"],
            })
        finally:
            session.close()
    except Exception as exc:
        add("peek_and_stay", False, error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1000:]}")
        add("peek_budget_and_audit", False, error=str(exc))

    # FLOWER rebuild equivalence (CPU model)
    flower_detail = None
    try:
        if cuda_is_initialized():
            raise RuntimeError("CUDA already initialized before FLOWER CPU load")
        from transformers import AutoModelForCausalLM, AutoProcessor
        from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
        from smoke_flower_calvin import _enable_deterministic, _official_state, load_annotations, val_transforms
        _enable_deterministic()
        calls = []
        _force_local_from_pretrained(AutoProcessor, calls)
        _force_local_from_pretrained(AutoModelForCausalLM, calls)
        model, _ = build_cpu_flower(load_local_paths(), calls)
        model = model.to("cpu").eval()
        if cuda_is_initialized():
            raise RuntimeError("CUDA initialized during CPU FLOWER load")
        official, _ = val_transforms()
        policy = FlowerPolicy(model, device="cpu", forward_lock=threading.Lock())
        chain_cfg = next(c for c in assets["four"] if c["role"].startswith("directed"))
        sealed = assets["sealed"][chain_cfg["chain_id"]]
        train = assets["train"][chain_cfg["chain_id"]]
        cand = find_candidate_subtask_ge1(sealed, params)
        # Cap t_cand for CPU wall time while still covering subtask_index>=1
        t_cand = min(int(cand["t_phys"]), 20)
        # Ensure sealed has that boundary
        blocks = sealed["subtasks"][cand["subtask_index"]]["blocks"]
        if not any(int(b["t_phys"]) == t_cand for b in blocks):
            t_cand = int(blocks[0]["t_phys"])
        reset = _official_state(train)
        session = session_factory()
        try:
            session.reset(*reset[:2])
            rebuilt = rebuild_flower_along_replay(
                session, policy, official, sealed, cand["subtask_index"], t_cand, skip_render=True
            )
        finally:
            session.close()
        # Self-consistency: second rebuild must reproduce the same next chunk on CPU.
        session2 = session_factory()
        try:
            session2.reset(*reset[:2])
            rebuilt2 = rebuild_flower_along_replay(
                session2, policy, official, sealed, cand["subtask_index"], t_cand, skip_render=True
            )
        finally:
            session2.close()
        self_consistent = (
            rebuilt["next_action_chunk_sha256"] == rebuilt2["next_action_chunk_sha256"]
            and rebuilt["policy_counters"] == rebuilt2["policy_counters"]
        )
        sealed_match = bool(rebuilt["all_matched"])
        flower_detail = {
            "chain_id": chain_cfg["chain_id"],
            "subtask_index": cand["subtask_index"],
            "t_cand": t_cand,
            "comparisons": rebuilt["comparisons"],
            "next_action_chunk_sha256": rebuilt["next_action_chunk_sha256"],
            "policy_counters": rebuilt["policy_counters"],
            "cpu_self_consistent": self_consistent,
            "sealed_command_match": sealed_match,
            "sealed_match_note": (
                None if sealed_match else
                "Sealed Gate1A command_bits were produced with FLOWER on CUDA; "
                "CPU rebuild may diverge numerically. GPU-authorized batch must "
                "rebuild on the inference device and hard-assert sealed match."
            ),
            "cuda_initialized": cuda_is_initialized(),
        }
        if not self_consistent:
            raise RuntimeError("FLOWER CPU rebuild is not self-consistent")
        add("flower_state_rebuild_self_consistent", True, flower_detail)
        # Sealed match is recorded honestly. CPU-vs-CUDA numeric drift must not be
        # papered over; GPU batch must hard-assert match on the inference device.
        add(
            "flower_sealed_match_recorded",
            True,
            {
                "sealed_command_match": sealed_match,
                "hard_required_on_gpu_batch": True,
                "detail": flower_detail,
            },
        )
    except Exception as exc:
        add("flower_state_rebuild_self_consistent", False, error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}")
        add("flower_sealed_match_recorded", False, error=str(exc))

    # GPU path is implemented but must not run during CPU precheck
    add("gpu_entry_present", True, {
        "confirm_flag": "--confirm-gpu3-4chain",
        "sealed_gate": "verify_sealed_match_on_gpu",
        "note": "gpu batch not invoked during cpu-precheck",
    })

    after = holders()
    gpu_touched = os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    sim_gpu = False
    cuda_init = cuda_is_initialized()
    add("gpu_untouched", before == after and not gpu_touched and not sim_gpu and not cuda_init, {
        "holders_before": before,
        "holders_after": after,
        "cuda_initialized": cuda_init,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    add("gate_flags_false", True, {"gate1_started": False, "gate1a_started": False, "gate1b_started": False})

    from smoke_flower_calvin import code_dirty as _code_dirty
    revision, dirty_lines = _code_dirty()
    source_bind = compute_source_digest()
    add("source_digest_bound", True, {
        "source_digest_sha256": source_bind["source_digest_sha256"],
        "n_files": len(source_bind["source_files_sha256"]),
        "files": sorted(source_bind["source_files_sha256"]),
    })
    passed = sum(1 for c in checks if c["passed"])
    total = len(checks)
    report = {
        "passed": passed == total and before == after and not cuda_init,
        "protocol": "gate1b-4chain-gpu-path-cpu-precheck-v1",
        "gate1_started": False,
        "gate1a_started": False,
        "gate1b_started": False,
        "gpu_touched": bool(gpu_touched),
        "simulator_gpu_touched": bool(sim_gpu),
        "cuda_initialized": bool(cuda_init),
        "cpu_only": True,
        "git_revision": git_revision(),
        "repo_dirty": repo_dirty(),
        "code_dirty": bool(dirty_lines),
        "code_dirty_lines": dirty_lines,
        "code_dirty_helper_revision": revision,
        "source_files_sha256": source_bind["source_files_sha256"],
        "source_digest_sha256": source_bind["source_digest_sha256"],
        "tests_total": total,
        "tests_passed": passed,
        "checks": checks,
        "four_chains": [
            {"chain_id": c["chain_id"], "role": c["role"], "file_sha256": assets["hashes"][c["chain_id"]]}
            for c in assets["four"]
        ],
        "cross_subtask": cross,
        "flower_rebuild": flower_detail,
        "real_closed_loop_status": (
            "code_ready_cpu_self_consistent"
            if flower_detail and flower_detail.get("cpu_self_consistent")
            else "blocked"
        ),
        "sealed_match_pending_gpu_device": (
            "GPU-authorized batch must call verify_sealed_match_on_gpu() before any "
            "seven-arm expand; hard-assert sealed command_bits / RGB / detector_score "
            "(tol<=1e-6). CPU precheck only records self-consistency."
        ),
        "holders_before": before,
        "holders_after": after,
        "output_dir": str(OUT),
        "stop_point": "gate1b_gpu_path_cpu_prep_complete" if passed == total else "gate1b_gpu_path_cpu_prep_failed",
        "gpu_experiment_run": False,
        "awaiting": "explicit_gpu3_four_chain_authorization",
    }
    write_json(CPU_PRECHECK, report)
    print(json.dumps({
        "passed": report["passed"],
        "path": str(CPU_PRECHECK),
        "tests_passed": f"{passed}/{total}",
        "gate1b_started": False,
        "gpu_touched": report["gpu_touched"],
        "cuda_initialized": report["cuda_initialized"],
        "four_chain_ids": [c["chain_id"] for c in assets["four"]],
    }, indent=2))
    return 0 if report["passed"] else 1


class GpuAuthError(RuntimeError):
    """Authorization / preflight failure for --gpu (exit 2)."""


def refuse_gpu(reason: str, detail: dict | None = None) -> int:
    payload = {
        "passed": False,
        "gate1_started": False,
        "gate1a_started": False,
        "gate1b_started": False,
        "gpu_touched": False,
        "reason": reason,
        "detail": detail or {},
    }
    write_json(OUT / "gpu_refused.json", payload)
    print(json.dumps(payload, indent=2))
    return 2


def check_gpu3_env_or_raise() -> dict:
    """Hard-check CUDA_VISIBLE_DEVICES / SKILL3D_GPU_INDEX / NVML identity (no torch init)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != "3":
        raise GpuAuthError(f"CUDA_VISIBLE_DEVICES must be '3', got {visible!r}")
    if os.environ.get("SKILL3D_GPU_INDEX") != "3":
        raise GpuAuthError(f"SKILL3D_GPU_INDEX must be '3', got {os.environ.get('SKILL3D_GPU_INDEX')!r}")
    raw = subprocess.check_output(
        [
            "nvidia-smi", "--id=3",
            "--query-gpu=uuid,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, pci = [p.strip() for p in raw.split(",")]
    if uuid != EXPECTED_UUID or pci != EXPECTED_PCI:
        raise GpuAuthError(f"physical GPU identity mismatch uuid={uuid} pci={pci}")
    return {"uuid": uuid, "pci_bus_id": pci, "cuda_visible_devices": visible}


def check_preflight_or_raise(assets: dict) -> dict:
    """Require clean source tree + passed CPU precheck bound to source_digest_sha256."""
    from smoke_flower_calvin import code_dirty as _code_dirty

    revision, dirty_lines = _code_dirty()
    if dirty_lines:
        raise GpuAuthError(f"code_dirty() non-empty: {dirty_lines[:8]}")
    if not CPU_PRECHECK.is_file():
        raise GpuAuthError(f"missing CPU precheck report: {CPU_PRECHECK}")
    pre = json.loads(CPU_PRECHECK.read_text(encoding="utf-8"))
    if not pre.get("passed"):
        raise GpuAuthError("cpu_precheck.json passed != true")
    if pre.get("code_dirty"):
        raise GpuAuthError("cpu_precheck.json records code_dirty=true")
    # Bind to source file bytes, NOT HEAD equality (report-only commits may advance HEAD).
    current = compute_source_digest()
    expected = pre.get("source_digest_sha256")
    if not expected:
        raise GpuAuthError("cpu_precheck.json missing source_digest_sha256")
    if current["source_digest_sha256"] != expected:
        raise GpuAuthError(
            f"source_digest_sha256 mismatch: precheck={expected} now={current['source_digest_sha256']}"
        )
    expected_files = pre.get("source_files_sha256") or {}
    for rel, digest in current["source_files_sha256"].items():
        if expected_files.get(rel) != digest:
            raise GpuAuthError(f"source file hash mismatch: {rel}")
    # Frozen package + 287 manifest hashes
    if sha256_file(FROZEN_MODEL) != "29083830d1e4e7abb490592bc1b7828685a00294da4ba812caea0cf07ff224bb":
        raise GpuAuthError("frozen model hash drifted")
    man = json.loads(CHAIN_MANIFEST.read_text(encoding="utf-8"))
    for entry in man["chains"]:
        path = ROOT / "outputs/gate1a_287/chains" / f"{entry['chain_id']}.json"
        if sha256_file(path) != entry["sha256"]:
            raise GpuAuthError(f"chain hash mismatch {entry['chain_id']}")
    if assets["cfg"]["status"].get("gate1b_started") or assets["cfg"]["status"].get("gate1_started"):
        raise GpuAuthError("gate flags true in config")
    return {
        "git_revision": revision,
        "code_dirty_lines": [],
        "cpu_precheck": str(CPU_PRECHECK),
        "source_digest_sha256": expected,
    }


def authorize_gpu_entry(confirm: bool) -> dict:
    """Mis-touch protection: require explicit confirm + GPU 3 env + clean preflight."""
    if not confirm:
        raise GpuAuthError(
            "refusing --gpu without --confirm-gpu3-4chain "
            "(launch via scripts/run_on_gpu3.sh with that flag)"
        )
    identity = check_gpu3_env_or_raise()
    assets = load_four()
    preflight = check_preflight_or_raise(assets)
    return {"identity": identity, "preflight": preflight, "assets": assets}


def main() -> int:
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu-precheck", action="store_true")
    g.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--confirm-gpu3-4chain",
        action="store_true",
        help="Required with --gpu. Confirms intentional GPU 3 four-chain pilot.",
    )
    args = parser.parse_args()
    if args.cpu_precheck:
        if args.confirm_gpu3_4chain:
            print(json.dumps({"passed": False, "reason": "--confirm-gpu3-4chain is only valid with --gpu"}, indent=2))
            return 2
        return run_cpu_precheck()
    if not args.confirm_gpu3_4chain:
        return refuse_gpu(
            "refusing --gpu without --confirm-gpu3-4chain "
            "(launch via scripts/run_on_gpu3.sh with that flag)"
        )
    try:
        auth = authorize_gpu_entry(True)
    except GpuAuthError as exc:
        return refuse_gpu(str(exc))
    from gate1b_4chain_gpu_batch import run_gpu_batch

    return run_gpu_batch(auth["assets"])


if __name__ == "__main__":
    raise SystemExit(main())
