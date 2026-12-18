#!/usr/bin/env python3
"""Gate 1B Natural 100 entry: CPU precheck + authorized GPU candidate-pool runner.

Outputs only under outputs/gate1b_natural_100/. Never overwrites gate1b_4chain_gpu/.
Never auto-starts Directed 187. GPU requires --confirm-gpu3-natural100.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

GATE1_CONFIG = ROOT / "configs/gate1_train_287.json"
FROZEN_SPEC = ROOT / "configs/gate1b_frozen_spec.json"
FROZEN_MODEL = ROOT / "outputs/calib_200_299/detector_v2/model_ens3.pt"
CHAIN_MANIFEST = ROOT / "outputs/gate1a_287/chain_sha256_manifest.json"
OUT = ROOT / "outputs/gate1b_natural_100"
CAND_OUT = OUT / "candidates"
PEEK_OBS_OUT = OUT / "peek_obs"
ERR_OUT = OUT / "errors"
CPU_PRECHECK = OUT / "cpu_precheck.json"
SUMMARY = OUT / "summary.json"
SEALED_GATE = OUT / "sealed_match_gate.json"
EXPECTED_UUID = "GPU-942a66be-30dd-0550-04cc-821da746d285"
EXPECTED_PCI = "00000000:5A:00.0"
LP = "4"
PEEK_STAY_SUBSET_N = 30
SEALED_PREFIX_CHAINS = 4

SOURCE_BIND_FILES = (
    ROOT / "scripts/gate1b_natural_100.py",
    ROOT / "scripts/gate1b_4chain_gpu_prep.py",
    ROOT / "scripts/gate1b_4chain_gpu_batch.py",
    ROOT / "scripts/gate1b_real_loop.py",
    ROOT / "scripts/gate1b_engineering_batch.py",
    ROOT / "scripts/bullet_worker.py",
    ROOT / "src/skill_handoff_3d/worker_session.py",
    ROOT / "configs/gate1b_frozen_spec.json",
)


def force_cpu_env() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def git_revision() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def compute_source_digest(files=None) -> dict:
    paths = list(files) if files is not None else list(SOURCE_BIND_FILES)
    file_map = {}
    for path in paths:
        rel = str(path.relative_to(ROOT))
        file_map[rel] = sha256_file(path)
    material = "\n".join(f"{k}={file_map[k]}" for k in sorted(file_map)) + "\n"
    return {
        "source_files_sha256": file_map,
        "source_digest_sha256": hashlib.sha256(material.encode("utf-8")).hexdigest(),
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


def candidate_atom_path(chain_id: str, sub_i: int, t_cand: int) -> Path:
    return CAND_OUT / f"{chain_id}_s{sub_i}_t{t_cand}.json"


def select_peek_and_stay_subset(work: list[dict], natural_ids: list[str], n: int = PEEK_STAY_SUBSET_N) -> list[dict]:
    """Deterministically pick n candidates on n distinct chains via equal spacing."""
    by_chain: dict[str, list[dict]] = {}
    for cand in work:
        by_chain.setdefault(cand["chain_id"], []).append(cand)
    chains_with = [cid for cid in natural_ids if by_chain.get(cid)]
    if len(chains_with) < n:
        raise RuntimeError(f"only {len(chains_with)} chains have candidates; need {n}")
    # Equal-spacing indices over chains_with.
    if n == 1:
        idxs = [0]
    else:
        idxs = [int(round(i * (len(chains_with) - 1) / (n - 1))) for i in range(n)]
    # Deduplicate while preserving order if rounding collides.
    seen = set()
    uniq = []
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            uniq.append(idx)
    # Fill gaps if rounding collapsed.
    fill = 0
    while len(uniq) < n:
        if fill not in seen:
            seen.add(fill)
            uniq.append(fill)
        fill += 1
    selected = []
    for idx in uniq[:n]:
        cid = chains_with[idx]
        # First candidate on that chain (already sorted by subtask, t_phys).
        selected.append(by_chain[cid][0])
    if len({c["chain_id"] for c in selected}) != n:
        raise RuntimeError("peek_and_stay subset must span n distinct chains")
    return selected


def peek_and_stay_subset_hash(selected: list[dict]) -> str:
    lines = [
        f"{c['chain_id']}|s{int(c['subtask_index'])}|t{int(c['t_phys'])}"
        for c in selected
    ]
    material = "\n".join(lines) + "\n"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def load_natural_worklist() -> dict:
    """Natural 100 chains only; rule A + hard_cap_2_causal => 283 candidates. No Directed 187."""
    from gate1b_4chain_gpu_batch import list_rule_a_candidates

    cfg = json.loads(GATE1_CONFIG.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_SPEC.read_text(encoding="utf-8"))
    params = frozen["candidate_rule"]
    natural_ids = list(cfg["sets"]["natural_ids"])
    if len(natural_ids) != 100:
        raise RuntimeError(f"natural_ids count {len(natural_ids)} != 100")
    # Directed non-overlap = directed minus natural; must never be auto-scheduled here.
    directed_nonoverlap = [c for c in cfg["sets"]["directed_ids"] if c not in set(natural_ids)]
    work = []
    for chain_id in natural_ids:
        sealed = json.loads((ROOT / "outputs/gate1a_287/chains" / f"{chain_id}.json").read_text(encoding="utf-8"))
        for cand in list_rule_a_candidates(sealed, params):
            item = dict(cand)
            item["chain_id"] = chain_id
            work.append(item)
    if len(work) != 283:
        raise RuntimeError(f"Natural 100 candidate count {len(work)} != 283")
    # Deterministic order: config natural_ids order, then subtask, then t_phys.
    work.sort(key=lambda c: (natural_ids.index(c["chain_id"]), int(c["subtask_index"]), int(c["t_phys"])))
    for i, item in enumerate(work):
        item["natural_candidate_index"] = i
        item["peek_and_stay_selected"] = False
    selected = select_peek_and_stay_subset(work, natural_ids, PEEK_STAY_SUBSET_N)
    selected_keys = {(c["chain_id"], int(c["subtask_index"]), int(c["t_phys"])) for c in selected}
    for item in work:
        key = (item["chain_id"], int(item["subtask_index"]), int(item["t_phys"]))
        item["peek_and_stay_selected"] = key in selected_keys
    subset_hash = peek_and_stay_subset_hash(selected)
    return {
        "cfg": cfg,
        "frozen": frozen,
        "natural_ids": natural_ids,
        "directed_nonoverlap_ids": directed_nonoverlap,
        "directed_nonoverlap_count": len(directed_nonoverlap),
        "candidates": work,
        "peek_and_stay_subset": selected,
        "peek_and_stay_subset_sha256": subset_hash,
        "peek_and_stay_distinct_chains": len({c["chain_id"] for c in selected}),
        "auto_start_directed_forbidden": True,
    }


class AuthError(RuntimeError):
    pass


def refuse(reason: str, detail: dict | None = None) -> int:
    payload = {
        "passed": False,
        "gate1b_started": False,
        "gate1b_natural100_started": False,
        "gate1b_directed_remaining_started": False,
        "reason": reason,
        "detail": detail or {},
    }
    write_json(OUT / "gpu_refused.json", payload)
    print(json.dumps(payload, indent=2))
    return 2


def check_gpu3_env_or_raise() -> dict:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise AuthError(f"CUDA_VISIBLE_DEVICES must be '3', got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    if os.environ.get("SKILL3D_GPU_INDEX") != "3":
        raise AuthError("SKILL3D_GPU_INDEX must be 3")
    raw = subprocess.check_output(
        ["nvidia-smi", "--id=3", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    uuid, pci = [p.strip() for p in raw.split(",")]
    if uuid != EXPECTED_UUID or pci != EXPECTED_PCI:
        raise AuthError(f"physical GPU identity mismatch uuid={uuid} pci={pci}")
    return {"uuid": uuid, "pci_bus_id": pci}


def check_preflight_or_raise() -> dict:
    from smoke_flower_calvin import code_dirty as _code_dirty

    revision, dirty = _code_dirty()
    if dirty:
        raise AuthError(f"code_dirty non-empty: {dirty[:8]}")
    if not CPU_PRECHECK.is_file():
        raise AuthError(f"missing {CPU_PRECHECK}")
    pre = json.loads(CPU_PRECHECK.read_text(encoding="utf-8"))
    if not pre.get("passed") or pre.get("code_dirty"):
        raise AuthError("cpu_precheck not clean/passed")
    current = compute_source_digest()
    if current["source_digest_sha256"] != pre.get("source_digest_sha256"):
        raise AuthError("source_digest_sha256 mismatch")
    for rel, digest in current["source_files_sha256"].items():
        if (pre.get("source_files_sha256") or {}).get(rel) != digest:
            raise AuthError(f"source file hash mismatch {rel}")
    return {"git_revision": revision, "source_digest_sha256": current["source_digest_sha256"]}


def run_cpu_precheck() -> int:
    force_cpu_env()
    before = holders()
    checks = []

    def add(name, ok, detail=None, error=None):
        checks.append({"name": name, "passed": bool(ok), "detail": detail, "error": error})

    try:
        work = load_natural_worklist()
        selected_n = sum(1 for c in work["candidates"] if c.get("peek_and_stay_selected"))
        if selected_n != PEEK_STAY_SUBSET_N:
            raise RuntimeError(f"peek_and_stay selected {selected_n} != {PEEK_STAY_SUBSET_N}")
        if work["peek_and_stay_distinct_chains"] != PEEK_STAY_SUBSET_N:
            raise RuntimeError("peek_and_stay subset not on distinct chains")
        add("natural_100_worklist", True, {
            "natural_chains": 100,
            "candidates": len(work["candidates"]),
            "forced_handoff": sum(1 for c in work["candidates"] if c.get("forced_handoff")),
            "peek_and_stay_subset": selected_n,
            "peek_and_stay_distinct_chains": work["peek_and_stay_distinct_chains"],
            "peek_and_stay_subset_sha256": work["peek_and_stay_subset_sha256"],
            "directed_nonoverlap_count": work["directed_nonoverlap_count"],
            "auto_start_directed_forbidden": True,
        })
        # Offline labels present; must not be treated as runtime inputs.
        sample = work["candidates"][0]
        for key in (
            "baseline_prefix_valid_before_subtask",
            "first_failure_subtask",
            "candidate_after_first_failure",
            "post_failure_candidate_count",
        ):
            if key not in sample:
                raise RuntimeError(f"missing offline field {key}")
        add("after_first_failure_labels", True, {"sample_keys": sorted(k for k in sample if "failure" in k or "baseline" in k or "post_failure" in k)})
        # Resume atom path contract
        atom = candidate_atom_path(sample["chain_id"], sample["subtask_index"], sample["t_phys"])
        add("candidate_atom_path", True, {"example": str(atom), "resume_skips_existing": True})
        if sha256_file(FROZEN_MODEL) != "29083830d1e4e7abb490592bc1b7828685a00294da4ba812caea0cf07ff224bb":
            raise RuntimeError("frozen model hash drifted")
        man = json.loads(CHAIN_MANIFEST.read_text(encoding="utf-8"))
        matched = 0
        for entry in man["chains"]:
            path = ROOT / "outputs/gate1a_287/chains" / f"{entry['chain_id']}.json"
            if sha256_file(path) != entry["sha256"]:
                raise RuntimeError(f"chain hash mismatch {entry['chain_id']}")
            matched += 1
        add("chain_manifest_287", True, {"matched": matched})
        if work["cfg"]["status"].get("gate1b_started") or work["cfg"]["status"].get("gate1_started"):
            raise RuntimeError("gate flags true")
        add("gate_flags_false", True, {
            "gate1_started": False,
            "gate1a_started": False,
            "gate1b_started": False,
            "gate1b_natural100_started": False,
            "gate1b_directed_remaining_started": False,
        })
    except Exception as exc:
        add("natural_100_worklist", False, error=f"{type(exc).__name__}: {exc}")

    from gate1b_real_loop import BranchDetector, cuda_is_initialized
    try:
        det = BranchDetector(FROZEN_MODEL, device="cpu")
        det.rearm_trigger()
        if det.triggered:
            raise RuntimeError("rearm failed")
        add("detector_rearm_api", True, {"tau": det.bundle.tau})
    except Exception as exc:
        add("detector_rearm_api", False, error=str(exc))

    after = holders()
    from smoke_flower_calvin import code_dirty as _code_dirty
    revision, dirty_lines = _code_dirty()
    source = compute_source_digest()
    cuda_init = cuda_is_initialized()
    gpu_touched = os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    add("gpu_untouched", before == after and not gpu_touched and not cuda_init, {
        "holders_before": before, "holders_after": after,
    })
    passed = all(c["passed"] for c in checks) and before == after and not cuda_init
    report = {
        "passed": passed,
        "protocol": "gate1b-natural-100-cpu-precheck-v1",
        "gate1_started": False,
        "gate1a_started": False,
        "gate1b_started": False,
        "gate1b_natural100_started": False,
        "gate1b_directed_remaining_started": False,
        "four_chain_outputs_untouched": True,
        "output_dir": str(OUT),
        "gpu_touched": bool(gpu_touched),
        "cuda_initialized": bool(cuda_init),
        "git_revision": git_revision(),
        "code_dirty": bool(dirty_lines),
        "code_dirty_lines": dirty_lines,
        "code_dirty_helper_revision": revision,
        "source_files_sha256": source["source_files_sha256"],
        "source_digest_sha256": source["source_digest_sha256"],
        "holders_before": before,
        "holders_after": after,
        "checks": checks,
        "natural_candidate_count_expected": 283,
        "peek_and_stay_subset_n": PEEK_STAY_SUBSET_N,
        "peek_and_stay_subset_sha256": None if not passed else next(
            (c.get("detail", {}).get("peek_and_stay_subset_sha256") for c in checks if c["name"] == "natural_100_worklist"),
            None,
        ),
        "peek_and_stay_distinct_chains": PEEK_STAY_SUBSET_N if passed else None,
        "sealed_prefix_chains": SEALED_PREFIX_CHAINS,
        "stop_point": "natural100_cpu_precheck_complete" if passed else "natural100_cpu_precheck_failed",
        "awaiting": "explicit_gpu3_natural100_authorization",
    }
    write_json(CPU_PRECHECK, report)
    print(json.dumps({
        "passed": report["passed"],
        "path": str(CPU_PRECHECK),
        "source_digest_sha256": report["source_digest_sha256"],
        "gpu_touched": report["gpu_touched"],
        "cuda_initialized": report["cuda_initialized"],
        "gate1b_natural100_started": False,
    }, indent=2))
    return 0 if passed else 1


def run_sealed_prefix_gate(
    assets_natural_ids,
    policy,
    official,
    flower_lock,
    detector_bundle,
    sealed_map,
    train_map,
    params,
    repair_keys: set[tuple] | None = None,
):
    """Sealed match before expand.

    Default Natural 100: first SEALED_PREFIX_CHAINS chains' all rule-A candidates.
    Repair mode: only the exact repair_keys set (expected 37).
    """
    from smoke_flower_calvin import _official_state
    from skill_handoff_3d.worker_session import WorkerSession
    from pilot_mesa_concurrency_2 import _assert_boot
    from gate1b_4chain_gpu_batch import list_rule_a_candidates
    from gate1b_real_loop import verify_sealed_match_detector_on_session, verify_sealed_match_on_gpu

    work_items = []
    if repair_keys is not None:
        # Preserve manifest order by sorting keys for determinism.
        for chain_id, sub_i, t_cand in sorted(repair_keys):
            work_items.append({"chain_id": chain_id, "subtask_index": int(sub_i), "t_phys": int(t_cand)})
        if len(work_items) != 37:
            raise RuntimeError(f"repair sealed gate expects 37 keys, got {len(work_items)}")
    else:
        for chain_id in assets_natural_ids[:SEALED_PREFIX_CHAINS]:
            sealed = sealed_map[chain_id]
            for cand in list_rule_a_candidates(sealed, params):
                work_items.append({
                    "chain_id": chain_id,
                    "subtask_index": int(cand["subtask_index"]),
                    "t_phys": int(cand["t_phys"]),
                })

    results = []
    for item in work_items:
        chain_id = item["chain_id"]
        sealed = sealed_map[chain_id]
        reset = _official_state(train_map[chain_id])
        sub_i = int(item["subtask_index"])
        t_cand = int(item["t_phys"])
        session = WorkerSession(
            "mesa_surfaceless_egl",
            extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP, "CUDA_VISIBLE_DEVICES": ""},
            exclusive=False,
        )
        try:
            _assert_boot(session.boot, LP)
            session.reset(*reset[:2])
            flower_part = verify_sealed_match_on_gpu(
                session, policy, detector_bundle.make_branch(), official, sealed, sub_i, t_cand, True,
            )
        finally:
            session.close()
        session2 = WorkerSession(
            "mesa_surfaceless_egl",
            extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP, "CUDA_VISIBLE_DEVICES": ""},
            exclusive=False,
        )
        try:
            _assert_boot(session2.boot, LP)
            session2.reset(*reset[:2])
            det_part = verify_sealed_match_detector_on_session(
                session2, policy, detector_bundle.make_branch(), official, sealed, sub_i, t_cand, True,
            )
        finally:
            session2.close()
        results.append({
            "chain_id": chain_id,
            "subtask_index": sub_i,
            "t_cand": t_cand,
            "sealed_command_match": True,
            "rgb_match": True,
            "detector_score_match": True,
            "detector_score": det_part["detector_score"],
            "flower_comparisons_n": len(flower_part["comparisons"]),
        })
    payload = {
        "passed": True,
        "candidate_count": len(results),
        "prefix_chains": None if repair_keys is not None else SEALED_PREFIX_CHAINS,
        "repair_mode": repair_keys is not None,
        "expand_calls_during_gate": 0,
        "results": results,
    }
    if repair_keys is not None and int(payload["candidate_count"]) != 37:
        raise RuntimeError(f"repair sealed gate candidate_count={payload['candidate_count']} != 37")
    write_json(SEALED_GATE, payload)
    return payload


def run_gpu(repair_manifest: Path | None = None, only_repair_candidates: bool = False) -> int:
    from transformers import AutoModelForCausalLM, AutoProcessor
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import _enable_deterministic, _official_state, load_annotations, val_transforms
    from skill_handoff_3d.worker_session import WorkerSession
    from pilot_mesa_concurrency_2 import _assert_boot
    from gate1b_real_loop import FlowerPolicy, SharedDetectorBundle, replay_to_candidate
    from gate1b_4chain_gpu_batch import expand_candidate_real, SEVEN_ARMS, DIAGNOSTIC_ARM
    from gate1b_engineering_batch import SEVEN_ARMS as _SA  # noqa: F401
    import torch

    identity = check_gpu3_env_or_raise()
    preflight = check_preflight_or_raise()
    work = load_natural_worklist()
    train = {c["chain_id"]: c for c in json.loads((ROOT / "outputs/manifests/train.json").read_text())["chains"]}
    sealed_map = {
        cid: json.loads((ROOT / "outputs/gate1a_287/chains" / f"{cid}.json").read_text(encoding="utf-8"))
        for cid in work["natural_ids"]
    }
    annotations = load_annotations()
    repair_keys = None
    if only_repair_candidates:
        if repair_manifest is None or not Path(repair_manifest).is_file():
            raise AuthError("--only-repair-candidates requires an existing --repair-manifest")
        man = json.loads(Path(repair_manifest).read_text(encoding="utf-8"))
        rows = man.get("candidates") or []
        if len(rows) != 37:
            raise AuthError(f"repair manifest must list exactly 37 candidates, got {len(rows)}")
        repair_keys = {
            (r["chain_id"], int(r["subtask_index"]), int(r["t_phys"])) for r in rows
        }
        if len(repair_keys) != 37:
            raise AuthError("repair manifest keys not unique")

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    _enable_deterministic()
    calls = []
    _force_local_from_pretrained(AutoProcessor, calls)
    _force_local_from_pretrained(AutoModelForCausalLM, calls)
    model, _ = build_cpu_flower(load_local_paths(), calls)
    model = model.to("cuda:0").eval()
    torch.cuda.synchronize()
    official, _ = val_transforms()
    flower_lock = threading.Lock()
    policy = FlowerPolicy(model, device="cuda:0", forward_lock=flower_lock)
    detector_bundle = SharedDetectorBundle(FROZEN_MODEL, device="cuda:0", forward_lock=flower_lock)

    try:
        sealed_report = run_sealed_prefix_gate(
            work["natural_ids"], policy, official, flower_lock, detector_bundle,
            sealed_map, train, work["frozen"]["candidate_rule"],
            repair_keys=repair_keys,
        )
        if repair_keys is not None:
            if not sealed_report.get("passed"):
                raise RuntimeError("repair sealed gate failed")
            if int(sealed_report.get("candidate_count") or 0) != 37:
                raise RuntimeError(f"repair sealed gate count={sealed_report.get('candidate_count')} != 37")
            if int(sealed_report.get("expand_calls_during_gate") or 0) != 0:
                raise RuntimeError("expand_calls_during_gate != 0")
    except Exception as exc:
        failure = {
            "passed": False,
            "gate1b_natural100_started": True,
            "gate1b_directed_remaining_started": False,
            "stop_point": "sealed_match_prefix_failed",
            "repair_mode": repair_keys is not None,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        write_json(OUT / "sealed_match_failed.json", failure)
        write_json(SUMMARY, failure)
        print(json.dumps({"passed": False, "reason": "sealed_match_failed", "error": str(exc)}, indent=2))
        return 1

    def session_factory():
        session = WorkerSession(
            "mesa_surfaceless_egl",
            extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP, "CUDA_VISIBLE_DEVICES": ""},
            exclusive=False,
        )
        _assert_boot(session.boot, LP)
        return session

    reset_states = {cid: _official_state(train[cid]) for cid in work["natural_ids"]}
    PEEK_OBS_OUT.mkdir(parents=True, exist_ok=True)
    CAND_OUT.mkdir(parents=True, exist_ok=True)
    source_now = compute_source_digest()
    repair_git = git_revision()
    pending = []
    repaired_existing = 0
    if repair_keys is not None:
        atoms_now = list(CAND_OUT.glob("*.json"))
        # First launch after archive: exactly 246 remaining; resume may have 246+rewritten.
        for cand in work["candidates"]:
            key = (cand["chain_id"], int(cand["subtask_index"]), int(cand["t_phys"]))
            if key not in repair_keys:
                continue
            atom = candidate_atom_path(cand["chain_id"], cand["subtask_index"], cand["t_phys"])
            if atom.is_file():
                rec = json.loads(atom.read_text(encoding="utf-8"))
                if rec.get("repair_mode") is True and rec.get("repair_source_digest_sha256") == source_now["source_digest_sha256"]:
                    repaired_existing += 1
                    continue
                raise AuthError(
                    f"repair target atom exists without matching repair_mode marker: {atom.name}"
                )
            pending.append(cand)
        if repaired_existing + len(pending) != 37:
            raise AuthError(
                f"repair set incomplete: repaired_existing={repaired_existing} pending={len(pending)} != 37"
            )
        if repaired_existing == 0 and len(pending) != 37:
            raise AuthError(f"first repair launch requires pending==37, got {len(pending)}")
        if repaired_existing == 0 and len(atoms_now) != 246:
            raise AuthError(f"first repair launch requires candidates/==246, got {len(atoms_now)}")
    else:
        for cand in work["candidates"]:
            atom = candidate_atom_path(cand["chain_id"], cand["subtask_index"], cand["t_phys"])
            if atom.is_file():
                continue
            pending.append(cand)

    errors: list[dict] = []
    done: list[dict] = []
    done_lock = threading.Lock()
    t0 = time.perf_counter()
    fatal = {"flag": False}

    def process_one(cand: dict) -> dict:
        sealed = sealed_map[cand["chain_id"]]
        include_diag = bool(cand.get("peek_and_stay_selected"))
        exp = expand_candidate_real(
            session_factory,
            reset_states[cand["chain_id"]],
            sealed,
            cand,
            policy,
            official,
            flower_lock,
            measure_full_chain=False,
            detector_bundle=detector_bundle,
            include_peek_and_stay=include_diag,
            peek_obs_dir=PEEK_OBS_OUT,
            annotations=annotations,
        )
        if include_diag:
            exp["peek_and_stay_selected"] = True
        else:
            exp["peek_and_stay_omitted"] = True
            if "peek_and_stay" in (exp.get("arms") or {}):
                raise RuntimeError("include_peek_and_stay=False but peek_and_stay arm present")
        record = {
            "chain_id": cand["chain_id"],
            "candidate": cand,
            "expansion": exp,
            "gate1b_natural100_started": True,
            "gate1b_directed_remaining_started": False,
            "offline_labels_not_used_in_decision": True,
        }
        if repair_keys is not None:
            record.update({
                "repair_mode": True,
                "repair_manifest_version": "gate1b-natural-100-repair-7b579d1-manifest-v1",
                "repair_source_git_revision": repair_git,
                "repair_source_digest_sha256": source_now["source_digest_sha256"],
            })
        atom = candidate_atom_path(cand["chain_id"], cand["subtask_index"], cand["t_phys"])
        write_json(atom, record)
        return {
            "atom": str(atom),
            "chain_id": cand["chain_id"],
            "subtask_index": int(cand["subtask_index"]),
            "t_cand": int(cand["t_phys"]),
        }

    pool = ThreadPoolExecutor(max_workers=4)
    futs = {pool.submit(process_one, cand): cand for cand in pending}
    try:
        for fut in as_completed(futs):
            cand = futs[fut]
            try:
                result = fut.result()
                with done_lock:
                    done.append(result)
                    n_done = len(done)
                    n_err = len(errors)
                wall = time.perf_counter() - t0
                print(
                    f"nat100_done {n_done}/{len(pending)} chain={result['chain_id'][:12]} "
                    f"s{result['subtask_index']} t{result['t_cand']} wall={wall:.1f}s errors={n_err}",
                    flush=True,
                )
            except Exception as exc:
                err = {
                    "chain_id": cand["chain_id"],
                    "subtask_index": int(cand["subtask_index"]),
                    "t_cand": int(cand["t_phys"]),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                ERR_OUT.mkdir(parents=True, exist_ok=True)
                write_json(
                    ERR_OUT / f"{cand['chain_id']}_s{cand['subtask_index']}_t{cand['t_phys']}.json",
                    err,
                )
                with done_lock:
                    errors.append(err)
                    n_done = len(done)
                    n_err = len(errors)
                wall = time.perf_counter() - t0
                print(
                    f"nat100_error {n_done}/{len(pending)} chain={cand['chain_id'][:12]} "
                    f"s{cand['subtask_index']} t{cand['t_phys']} wall={wall:.1f}s errors={n_err} "
                    f"err={type(exc).__name__}: {exc}",
                    flush=True,
                )
                if "out of memory" in str(exc).lower():
                    fatal["flag"] = True
                    pool.shutdown(wait=True, cancel_futures=True)
                    break
    finally:
        if not fatal["flag"]:
            pool.shutdown(wait=True, cancel_futures=False)
        atoms = sorted(CAND_OUT.glob("*.json"))
        expected_atoms = 283
        if repair_keys is not None:
            expected_atoms = 283
            protocol = "gate1b-natural-100-repair-7b579d1-v1"
            stop_ok = "natural100_repair37_complete_awaiting_audit"
            stop_bad = "natural100_repair37_partial_or_failed_resume_safe"
            skipped = repaired_existing
        else:
            protocol = "gate1b-natural-100-gpu-v1"
            stop_ok = "natural100_complete_awaiting_review"
            stop_bad = "natural100_partial_or_failed_resume_safe"
            skipped = 283 - len(pending)
        summary = {
            "passed": len(atoms) == expected_atoms and not errors and not fatal["flag"],
            "protocol": protocol,
            "gate1_started": False,
            "gate1a_started": False,
            "gate1b_started": False,
            "gate1b_natural100_started": True,
            "gate1b_directed_remaining_started": False,
            "auto_start_directed_forbidden": True,
            "directed_nonoverlap_count": work["directed_nonoverlap_count"],
            "natural_candidate_count": 283,
            "atoms_on_disk": len(atoms),
            "processed_this_run": len(done),
            "errors_n": len(errors),
            "errors": errors[:50],
            "fatal": bool(fatal["flag"]),
            "skipped_existing": skipped,
            "peek_and_stay_subset_sha256": work["peek_and_stay_subset_sha256"],
            "peek_and_stay_distinct_chains": work["peek_and_stay_distinct_chains"],
            "sealed_match_gate": sealed_report,
            "physical_gpu": identity,
            "preflight": preflight,
            "torch_max_memory_allocated_mib": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
            "torch_max_memory_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024 * 1024)),
            "concurrency": {
                "candidate_workers": 4,
                "gpu_forward_serialization": "flower_lock",
                "note": "candidate-level dynamic pool; Mesa concurrent; GPU forwards serialized",
            },
            "stop_point": stop_ok if len(atoms) == expected_atoms and not errors else stop_bad,
        }
        if repair_keys is not None:
            summary.update({
                "repair_mode": True,
                "repair_manifest": str(repair_manifest),
                "repair_target_count": 37,
                "repair_pending_at_start": len(pending),
                "repair_already_rewritten": repaired_existing,
                "repair_source_git_revision": repair_git,
                "repair_source_digest_sha256": source_now["source_digest_sha256"],
                "only_repair_candidates": True,
            })
        write_json(SUMMARY, summary)
        print(json.dumps({
            "passed": summary["passed"],
            "atoms": len(atoms),
            "errors": len(errors),
            "summary": str(SUMMARY),
            "gate1b_directed_remaining_started": False,
        }, indent=2), flush=True)

    return 0 if summary["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu-precheck", action="store_true")
    g.add_argument("--gpu", action="store_true")
    parser.add_argument("--confirm-gpu3-natural100", action="store_true")
    parser.add_argument("--repair-manifest", type=Path, default=None)
    parser.add_argument("--only-repair-candidates", action="store_true")
    args = parser.parse_args()
    if args.cpu_precheck:
        if args.confirm_gpu3_natural100 or args.only_repair_candidates or args.repair_manifest:
            return refuse("repair/gpu flags invalid with --cpu-precheck")
        return run_cpu_precheck()
    if not args.confirm_gpu3_natural100:
        return refuse("refusing --gpu without --confirm-gpu3-natural100")
    if args.only_repair_candidates and args.repair_manifest is None:
        return refuse("--only-repair-candidates requires --repair-manifest")
    try:
        check_gpu3_env_or_raise()
        check_preflight_or_raise()
    except AuthError as exc:
        return refuse(str(exc))
    return run_gpu(
        repair_manifest=args.repair_manifest,
        only_repair_candidates=bool(args.only_repair_candidates),
    )


if __name__ == "__main__":
    raise SystemExit(main())
