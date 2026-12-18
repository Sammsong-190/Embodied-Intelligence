#!/usr/bin/env python3
"""Gate 1B Directed non-overlap 187 entry: CPU precheck + authorized GPU 3 candidate run.

Outputs only under outputs/gate1b_directed_187/. Reads Natural 100, four-chain, Gate 1A,
detector and calibration assets read-only. Never starts Gate 2. GPU requires
--confirm-gpu3-directed187 and is refused before any CUDA initialization otherwise.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
REPO = Path("/home/songhaoxuan/embodied-nav")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

GATE1_CONFIG = ROOT / "configs/gate1_train_287.json"
FROZEN_SPEC = ROOT / "configs/gate1b_frozen_spec.json"
DETECTOR_DIR = ROOT / "outputs/calib_200_299/detector_v2"
FROZEN_MODEL = DETECTOR_DIR / "model_ens3.pt"
FROZEN_MODEL_SHA256 = "29083830d1e4e7abb490592bc1b7828685a00294da4ba812caea0cf07ff224bb"
CHAIN_MANIFEST = ROOT / "outputs/gate1a_287/chain_sha256_manifest.json"
CHAINS_DIR = ROOT / "outputs/gate1a_287/chains"
TRAIN_MANIFEST = ROOT / "outputs/manifests/train.json"
LOCAL_PATHS = ROOT / "conf/local_paths.yaml"
PHASE0_PINS = ROOT / "outputs/phase0_pins.json"
FLOWER_ROOT = REPO / "third_party/flower_vla_calvin"
DEFAULT_OUT = ROOT / "outputs/gate1b_directed_187"

EXPECTED_UUID = "GPU-942a66be-30dd-0550-04cc-821da746d285"
EXPECTED_PCI = "00000000:5A:00.0"
LP = "4"
EP_LEN = 360
PEEK_RETURN_STEPS_TOTAL = 10
PEEK_STAY_STEPS = 5
PEEK_STAY_SUBSET_N = 30
SEALED_GATE_CHAINS = 4
SEALED_GATE_TRUNCATED = 4
CANDIDATE_WORKERS = 4
PROTOCOL = "gate1b-directed-187-gpu-v1"
ATOM_PROTOCOL = "gate1b-directed-187-atom-v1"
PEEK_ARMS = ("peek_continue", "peek_handoff", "peek_repair")
STOP_COMPLETE = "directed187_complete_awaiting_audit"
STOP_PARTIAL = "directed187_partial_or_failed_resume_safe"

EXPECTED_CANDIDATE_RULE = {
    "name": "A",
    "tau_low": 0.35,
    "tau_high": 0.98,
    "W": 2,
    "eps_tcp_m": 0.02,
    "eps_vis_l1_sum": 0.04,
    "min_t_stall": 30,
    "cooldown_boundaries": 6,
    "max_candidates_per_subtask": 2,
}
EXPECTED_COUNTS = {
    "natural_chains": 100,
    "directed_chains": 213,
    "overlap_chains": 26,
    "directed_nonoverlap_chains": 187,
    "chains_with_candidates": 185,
    "zero_candidate_chains": 2,
    "candidates": 591,
    "truncated_sequence_candidates": 86,
    "natural_candidates": 283,
    "natural_plus_directed_candidates": 874,
    "shared_peek_slots": 591,
    "shared_peek_executable": 589,
    "shared_peek_insufficient_budget": 2,
    "peek_reference_slots": 1773,
    "peek_reference_valid": 1767,
    "peek_reference_insufficient_budget": 6,
    "sealed_gate_unique_candidates": 8,
}
EXPECTED_TERMINAL = (
    (180, "48b1738a5c56179e5439761d3fcd898b47ef0d0b542e942597477f324361c1f7", 3, 360),
    (243, "5a997fa8ca72f962a8e40428dd1a21b58d53cf3a0b444662385886a5cc925204", 3, 360),
)

CORE_ACCEPTED_REVISION = "3f895a41494353142277c89f458297ec0fa0efed"
CORE_FILES = (
    "scripts/gate1b_4chain_gpu_batch.py",
    "scripts/gate1b_real_loop.py",
    "scripts/gate1b_4chain_gpu_prep.py",
    "scripts/gate1b_engineering_batch.py",
    "scripts/bullet_worker.py",
    "src/skill_handoff_3d/worker_session.py",
)
SOURCE_BIND_FILES = (
    "scripts/gate1b_directed_187.py",
    *CORE_FILES,
    "scripts/gate1a_287.py",
    "scripts/smoke_flower_calvin.py",
    "scripts/pilot_mesa_concurrency_2.py",
    "scripts/run_on_gpu3.sh",
    "scripts/hold_gpu.py",
    "env_local_gpu2.sh",
    "src/skill_handoff_3d/__init__.py",
    "src/skill_handoff_3d/env_action.py",
    "src/skill_handoff_3d/flower_loader.py",
    "src/skill_handoff_3d/flower_split.py",
    "src/skill_handoff_3d/spatial_temporal_net.py",
    "src/skill_handoff_3d/spatial_rgb_features.py",
    "src/skill_handoff_3d/completion_features.py",
    "src/skill_handoff_3d/scene_objects.py",
    "src/skill_handoff_3d/initial_condition.py",
    "src/skill_handoff_3d/rng_codec.py",
    "src/skill_handoff_3d/offline.py",
    "configs/gate1b_frozen_spec.json",
)
PROTECTED_CONTENT = (
    "outputs/gate1b_natural_100",
    "outputs/gate1b_4chain_gpu",
    "outputs/gate1a_287",
    "docs",
    "configs",
    "outputs/calib_200_299/detector_v2",
    "outputs/calib_300_359",
)
# Protected splits: stat metadata only, file payloads are never opened.
PROTECTED_METADATA_ONLY = (
    "outputs/manifests/gate_dev.json",
    "outputs/manifests/locked_test.json",
    "outputs/calib_100_199",
)


class Paths:
    def __init__(self, out: Path = DEFAULT_OUT):
        self.out = Path(out)
        self.candidates = self.out / "candidates"
        self.peek_obs = self.out / "peek_obs"
        self.errors = self.out / "errors"
        self.incomplete = self.out / "incomplete"
        self.runs = self.out / "runs"
        self.cpu_precheck = self.out / "cpu_precheck.json"
        self.workset = self.out / "workset.json"
        self.diag_subset = self.out / "diagnostic_subset.json"
        self.sealed_gate_set = self.out / "sealed_gate_set.json"
        self.source_digest = self.out / "source_digest.json"
        self.input_digest = self.out / "input_digest.json"
        self.protected_baseline = self.out / "protected_baseline.json"
        self.sealed_gate = self.out / "sealed_match_gate.json"
        self.summary = self.out / "summary.json"
        self.run_state = self.out / "run_state.json"
        self.gpu_refused = self.out / "gpu_refused.json"


class AuthError(RuntimeError):
    pass


class WorksetError(RuntimeError):
    pass


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def force_cpu_env() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_json(path: Path, payload: dict) -> None:
    """Atomic publish: fsync a sibling temp file, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def git_revision() -> str:
    return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()


def source_code_revision() -> str:
    """Latest commit touching any run-bound source file (the real code commit)."""
    rels = [f"code/skill-handoff-3d/{rel}" for rel in SOURCE_BIND_FILES]
    return subprocess.check_output(
        ["git", "-C", str(REPO), "log", "-1", "--format=%H", "--", *rels], text=True,
    ).strip()


def compute_source_digest() -> dict:
    file_map = {rel: sha256_file(ROOT / rel) for rel in SOURCE_BIND_FILES}
    material = "\n".join(f"{k}={file_map[k]}" for k in sorted(file_map)) + "\n"
    return {
        "source_files_sha256": file_map,
        "source_digest_sha256": sha256_bytes(material.encode("utf-8")),
    }


def check_core_files_unchanged() -> dict:
    result = {}
    for rel in CORE_FILES:
        accepted = subprocess.check_output(
            ["git", "-C", str(REPO), "show", f"{CORE_ACCEPTED_REVISION}:code/skill-handoff-3d/{rel}"],
        )
        current = sha256_file(ROOT / rel)
        result[rel] = {"accepted_sha256": sha256_bytes(accepted), "current_sha256": current}
        if sha256_bytes(accepted) != current:
            raise AuthError(f"core file drifted from {CORE_ACCEPTED_REVISION}: {rel}")
    return result


def holders() -> list[int]:
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            text = (Path("/proc") / entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "hold_gpu.py" in text:
            found.append(int(entry))
    return sorted(found)


def atom_id(chain_id: str, sub_i: int, t_phys: int) -> str:
    return f"{chain_id}_s{int(sub_i)}_t{int(t_phys)}"


def atom_filename(entry: dict) -> str:
    return atom_id(entry["chain_id"], entry["subtask_index"], entry["t_phys"]) + ".json"


def candidate_key(entry: dict) -> tuple:
    return (entry["chain_id"], int(entry["subtask_index"]), int(entry["t_phys"]))


def _expect(name: str, actual, expected) -> None:
    if actual != expected:
        raise WorksetError(f"{name}: got {actual!r}, expected {expected!r}")


def load_sealed(chain_id: str) -> dict:
    return json.loads((CHAINS_DIR / f"{chain_id}.json").read_text(encoding="utf-8"))


def select_peek_and_stay_subset(work: list[dict], chain_order: list[str], n: int = PEEK_STAY_SUBSET_N) -> list[dict]:
    """Natural 100 equal-spacing rule: n distinct chains, first candidate on each."""
    by_chain: dict[str, list[dict]] = {}
    for cand in work:
        by_chain.setdefault(cand["chain_id"], []).append(cand)
    chains_with = [cid for cid in chain_order if by_chain.get(cid)]
    if len(chains_with) < n:
        raise RuntimeError(f"only {len(chains_with)} chains have candidates; need {n}")
    if n == 1:
        idxs = [0]
    else:
        idxs = [int(round(i * (len(chains_with) - 1) / (n - 1))) for i in range(n)]
    seen = set()
    uniq = []
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            uniq.append(idx)
    fill = 0
    while len(uniq) < n:
        if fill not in seen:
            seen.add(fill)
            uniq.append(fill)
        fill += 1
    selected = [by_chain[chains_with[idx]][0] for idx in uniq[:n]]
    if len({c["chain_id"] for c in selected}) != n:
        raise RuntimeError("peek_and_stay subset must span n distinct chains")
    return selected


def key_lines_sha256(entries: list[dict]) -> str:
    lines = [
        f"{int(e['directed_candidate_index'])}|{e['chain_id']}|s{int(e['subtask_index'])}|t{int(e['t_phys'])}"
        for e in entries
    ]
    return sha256_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def build_workset() -> dict:
    """Directed non-overlap 187 chains; rule A + hard_cap_2_causal => 591 candidates."""
    from gate1b_4chain_gpu_batch import is_truncated_sequence_last_executed, list_rule_a_candidates

    cfg = json.loads(GATE1_CONFIG.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_SPEC.read_text(encoding="utf-8"))
    params = frozen["candidate_rule"]
    for key, value in EXPECTED_CANDIDATE_RULE.items():
        _expect(f"candidate_rule.{key}", params.get(key), value)
    natural_ids = list(cfg["sets"]["natural_ids"])
    directed_ids = list(cfg["sets"]["directed_ids"])
    natural_set = set(natural_ids)
    directed_nonoverlap = [chain_id for chain_id in directed_ids if chain_id not in natural_set]
    _expect("natural_chains", len(natural_ids), EXPECTED_COUNTS["natural_chains"])
    _expect("directed_chains", len(directed_ids), EXPECTED_COUNTS["directed_chains"])
    _expect("overlap_chains", len(set(directed_ids) & natural_set), EXPECTED_COUNTS["overlap_chains"])
    _expect("directed_nonoverlap_chains", len(directed_nonoverlap), EXPECTED_COUNTS["directed_nonoverlap_chains"])
    _expect("directed_ids_unique", len(set(directed_ids)), len(directed_ids))

    work = []
    zero_chains = []
    natural_n = 0
    for chain_id in natural_ids:
        natural_n += len(list_rule_a_candidates(load_sealed(chain_id), params))
    for chain_id in directed_nonoverlap:
        sealed = load_sealed(chain_id)
        cands = list_rule_a_candidates(sealed, params)
        if not cands:
            zero_chains.append(chain_id)
        for cand in cands:
            item = dict(cand)
            item["chain_id"] = chain_id
            item["n_sealed_subtasks"] = len(sealed["subtasks"])
            item["n_sequence"] = len(sealed["sequence"])
            item["truncated_sequence_last_executed"] = bool(
                is_truncated_sequence_last_executed(sealed, int(cand["subtask_index"]))
            )
            item["remaining_budget_at_candidate"] = EP_LEN - int(cand["t_phys"])
            item["shared_peek_executable_by_budget"] = item["remaining_budget_at_candidate"] >= PEEK_RETURN_STEPS_TOTAL
            work.append(item)
    order = {cid: i for i, cid in enumerate(directed_nonoverlap)}
    work.sort(key=lambda c: (order[c["chain_id"]], int(c["subtask_index"]), int(c["t_phys"])))
    for i, item in enumerate(work):
        item["directed_candidate_index"] = i
        item["peek_and_stay_selected"] = False
    keys = [candidate_key(c) for c in work]
    _expect("unique_candidate_keys", len(set(keys)), len(keys))
    chains_with = [cid for cid in directed_nonoverlap if any(c["chain_id"] == cid for c in work)]
    _expect("candidates", len(work), EXPECTED_COUNTS["candidates"])
    _expect("chains_with_candidates", len(chains_with), EXPECTED_COUNTS["chains_with_candidates"])
    _expect("zero_candidate_chains", len(zero_chains), EXPECTED_COUNTS["zero_candidate_chains"])
    _expect("natural_candidates", natural_n, EXPECTED_COUNTS["natural_candidates"])
    _expect("natural_plus_directed_candidates", natural_n + len(work), EXPECTED_COUNTS["natural_plus_directed_candidates"])
    _expect("natural_chain_leak", sum(1 for c in work if c["chain_id"] in natural_set), 0)
    truncated = [c for c in work if c["truncated_sequence_last_executed"]]
    _expect("truncated_sequence_candidates", len(truncated), EXPECTED_COUNTS["truncated_sequence_candidates"])
    for c in work:
        if int(c["t_phys"]) % 10 or not 10 <= int(c["t_phys"]) <= EP_LEN:
            raise WorksetError(f"illegal candidate t_phys {c['t_phys']}")

    terminal = [c for c in work if int(c["t_phys"]) >= EP_LEN]
    _expect(
        "terminal_candidates",
        [(c["directed_candidate_index"], c["chain_id"], int(c["subtask_index"]), int(c["t_phys"])) for c in terminal],
        [tuple(x) for x in EXPECTED_TERMINAL],
    )
    executable = [c for c in work if c["shared_peek_executable_by_budget"]]
    _expect("shared_peek_executable", len(executable), EXPECTED_COUNTS["shared_peek_executable"])
    _expect("shared_peek_insufficient_budget", len(work) - len(executable), EXPECTED_COUNTS["shared_peek_insufficient_budget"])
    _expect("peek_reference_valid", 3 * len(executable), EXPECTED_COUNTS["peek_reference_valid"])
    _expect("peek_reference_slots", 3 * len(work), EXPECTED_COUNTS["peek_reference_slots"])

    selected = select_peek_and_stay_subset(work, directed_nonoverlap, PEEK_STAY_SUBSET_N)
    selected_again = select_peek_and_stay_subset(work, directed_nonoverlap, PEEK_STAY_SUBSET_N)
    if [candidate_key(c) for c in selected] != [candidate_key(c) for c in selected_again]:
        raise WorksetError("peek_and_stay subset not deterministic")
    selected_keys = {candidate_key(c) for c in selected}
    _expect("peek_and_stay_subset_n", len(selected_keys), PEEK_STAY_SUBSET_N)
    for item in work:
        item["peek_and_stay_selected"] = candidate_key(item) in selected_keys
    for c in selected:
        if c["remaining_budget_at_candidate"] < PEEK_STAY_STEPS:
            raise WorksetError(f"peek_and_stay candidate lacks 5-step budget: {candidate_key(c)}")
    diag = [c for c in work if c["peek_and_stay_selected"]]

    gate_items: dict[tuple, dict] = {}
    for cid in directed_nonoverlap[:SEALED_GATE_CHAINS]:
        for c in work:
            if c["chain_id"] == cid:
                gate_items.setdefault(candidate_key(c), {"reasons": [], "entry": c})["reasons"].append(
                    "first_four_directed_nonoverlap_chains_all_candidates"
                )
    for c in truncated[:SEALED_GATE_TRUNCATED]:
        gate_items.setdefault(candidate_key(c), {"reasons": [], "entry": c})["reasons"].append(
            "first_four_truncated_sequence_candidates"
        )
    gate_set = sorted(gate_items.values(), key=lambda g: g["entry"]["directed_candidate_index"])
    _expect("sealed_gate_unique_candidates", len(gate_set), EXPECTED_COUNTS["sealed_gate_unique_candidates"])
    gate_rows = [
        {
            "directed_candidate_index": g["entry"]["directed_candidate_index"],
            "chain_id": g["entry"]["chain_id"],
            "subtask_index": int(g["entry"]["subtask_index"]),
            "t_phys": int(g["entry"]["t_phys"]),
            "truncated_sequence_last_executed": g["entry"]["truncated_sequence_last_executed"],
            "reasons": g["reasons"],
        }
        for g in gate_set
    ]
    budget_scan = [
        {
            "directed_candidate_index": c["directed_candidate_index"],
            "chain_id": c["chain_id"],
            "subtask_index": int(c["subtask_index"]),
            "t_phys": int(c["t_phys"]),
            "remaining_budget_at_candidate": c["remaining_budget_at_candidate"],
            "shared_peek_executable_by_budget": c["shared_peek_executable_by_budget"],
            "post_peek_current_subtask_budget": max(0, c["remaining_budget_at_candidate"] - PEEK_RETURN_STEPS_TOTAL),
        }
        for c in work
        if c["remaining_budget_at_candidate"] <= 20
    ]
    return {
        "cfg": cfg,
        "frozen": frozen,
        "natural_ids": natural_ids,
        "directed_ids": directed_ids,
        "directed_nonoverlap": directed_nonoverlap,
        "chains_with_candidates": chains_with,
        "zero_candidate_chains": zero_chains,
        "natural_candidate_count": natural_n,
        "candidates": work,
        "truncated": truncated,
        "diagnostic_subset": diag,
        "sealed_gate_set": gate_rows,
        "budget_scan_le_20": budget_scan,
        "workset_sha256": key_lines_sha256(work),
        "workset_full_sha256": sha256_bytes(canonical(work)),
        "diagnostic_subset_sha256": key_lines_sha256(diag),
        "sealed_gate_set_sha256": sha256_bytes(canonical(gate_rows)),
    }


def language_map(ws: dict, annotations: dict) -> dict:
    """Task -> language actually used for next-sequence tasks (annotations[task][0])."""
    tasks = set()
    current_langs = {}
    for cid in ws["chains_with_candidates"]:
        sealed = load_sealed(cid)
        tasks.update(sealed["sequence"])
        for sub in sealed["subtasks"]:
            current_langs[sub["name"]] = current_langs.get(sub["name"], set()) | {sub["lang"]}
    mapping = {}
    for task in sorted(tasks):
        langs = annotations.get(task)
        if not langs:
            raise WorksetError(f"annotation missing for task {task!r}")
        mapping[task] = langs[0]
    return {
        "next_task_language": mapping,
        "sealed_current_subtask_languages": {k: sorted(v) for k, v in sorted(current_langs.items())},
    }


def _ensure_flower_paths() -> None:
    """Same import roots env_local_gpu2.sh exports, so CPU precheck and GPU run import identical code."""
    for p in (FLOWER_ROOT, FLOWER_ROOT / "calvin_env", FLOWER_ROOT / "calvin"):
        if str(p) not in sys.path:
            sys.path.append(str(p))


def reset_state_digests(ws: dict) -> tuple[dict, dict]:
    """Main-thread generation of initial states for chains with candidates."""
    _ensure_flower_paths()
    from smoke_flower_calvin import _official_state

    train = {c["chain_id"]: c for c in json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))["chains"]}
    states = {}
    digests = {}
    for cid in ws["chains_with_candidates"]:
        state = _official_state(train[cid])
        states[cid] = state
        digests[cid] = sha256_bytes(canonical([state[0], state[1]]))
    return states, digests


def _git_head(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def compute_input_digest(ws: dict, annotations: dict, reset_digests: dict) -> dict:
    from omegaconf import OmegaConf
    from smoke_flower_calvin import ANNOTATIONS, TRANSFORMS

    manifest = json.loads(CHAIN_MANIFEST.read_text(encoding="utf-8"))
    by_id = {e["chain_id"]: e["sha256"] for e in manifest["chains"]}
    chain_files = {}
    for cid in ws["directed_nonoverlap"]:
        digest = sha256_file(CHAINS_DIR / f"{cid}.json")
        if by_id.get(cid) != digest:
            raise WorksetError(f"chain hash mismatch vs Gate 1A manifest: {cid}")
        chain_files[cid] = digest
    paths = OmegaConf.to_container(OmegaConf.load(LOCAL_PATHS), resolve=True)
    florence = Path(paths["vlm_path"])
    lang = language_map(ws, annotations)
    components = {
        "workset_sha256": ws["workset_sha256"],
        "workset_full_sha256": ws["workset_full_sha256"],
        "diagnostic_subset_sha256": ws["diagnostic_subset_sha256"],
        "sealed_gate_set_sha256": ws["sealed_gate_set_sha256"],
        "gate1_config_sha256": sha256_file(GATE1_CONFIG),
        "frozen_spec_sha256": sha256_file(FROZEN_SPEC),
        "chain_manifest_sha256": sha256_file(CHAIN_MANIFEST),
        "directed_chain_files_sha256": chain_files,
        "train_manifest_sha256": sha256_file(TRAIN_MANIFEST),
        "reset_state_sha256": reset_digests,
        "frozen_detector_sha256": sha256_file(FROZEN_MODEL),
        "detector_lock_sha256": sha256_file(DETECTOR_DIR / "lock.json"),
        "detector_sha256sums_sha256": sha256_file(DETECTOR_DIR / "SHA256SUMS"),
        "annotations_file": str(ANNOTATIONS),
        "annotations_file_sha256": sha256_file(Path(ANNOTATIONS)),
        "language_map": lang,
        "language_map_sha256": sha256_bytes(canonical(lang)),
        "transforms_file_sha256": sha256_file(Path(TRANSFORMS)),
        "phase0_pins_sha256": sha256_file(PHASE0_PINS),
        "local_paths_sha256": sha256_file(LOCAL_PATHS),
        "flower_code_git_head": _git_head(FLOWER_ROOT),
        "calvin_env_git_head": _git_head(FLOWER_ROOT / "calvin_env"),
        "flower_config_sha256": sha256_file(Path(paths["flower_config"])),
        "flower_weights_path": str(paths["pretrained_model_path"]),
        "flower_weights_sha256": sha256_file(Path(paths["pretrained_model_path"])),
        "florence_dir": str(florence),
        "florence_files_sha256": {
            p.name: sha256_file(p) for p in sorted(florence.iterdir()) if p.is_file()
        },
    }
    if components["frozen_detector_sha256"] != FROZEN_MODEL_SHA256:
        raise WorksetError("frozen detector hash drifted")
    return {"components": components, "input_digest_sha256": sha256_bytes(canonical(components))}


def _walk_files(rel: str):
    base = ROOT / rel
    if base.is_file():
        yield base
        return
    if not base.exists():
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames.sort()
        for name in sorted(filenames):
            yield Path(dirpath) / name


def snapshot_protected() -> dict:
    content = {}
    for rel in PROTECTED_CONTENT:
        for path in _walk_files(rel):
            content[str(path.relative_to(ROOT))] = sha256_file(path)
    metadata = {}
    for rel in PROTECTED_METADATA_ONLY:
        for path in _walk_files(rel):
            st = path.stat()
            metadata[str(path.relative_to(ROOT))] = [int(st.st_size), int(st.st_mtime_ns)]
    split_360_412 = sorted(
        str(p.relative_to(ROOT)) for p in (ROOT / "outputs").glob("*")
        if any(tag in p.name for tag in ("360_412", "calib_360", "360_"))
    )
    return {
        "content_sha256": content,
        "metadata_size_mtime_ns": metadata,
        "content_roots": list(PROTECTED_CONTENT),
        "metadata_only_roots": list(PROTECTED_METADATA_ONLY),
        "split_360_412_paths_present": split_360_412,
        "content_digest_sha256": sha256_bytes(canonical(content)),
        "metadata_digest_sha256": sha256_bytes(canonical(metadata)),
    }


def compare_protected(baseline: dict, current: dict) -> dict:
    diff = {}
    for section in ("content_sha256", "metadata_size_mtime_ns"):
        a, b = baseline[section], current[section]
        diff[section] = {
            "added": sorted(set(b) - set(a)),
            "removed": sorted(set(a) - set(b)),
            "changed": sorted(k for k in set(a) & set(b) if a[k] != b[k]),
        }
    diff["unchanged"] = all(not v for sec in ("content_sha256", "metadata_size_mtime_ns") for v in diff[sec].values())
    return diff


def protected_check(paths: Paths, stage: str) -> dict:
    current = snapshot_protected()
    if not paths.protected_baseline.is_file():
        write_json(paths.protected_baseline, {
            "protocol": "gate1b-directed-187-protected-baseline-v1",
            "created_utc": utc_now(),
            "created_stage": stage,
            **current,
        })
        baseline = json.loads(paths.protected_baseline.read_text(encoding="utf-8"))
    else:
        baseline = json.loads(paths.protected_baseline.read_text(encoding="utf-8"))
    diff = compare_protected(baseline, current)
    return {
        "stage": stage,
        "checked_utc": utc_now(),
        "content_files": len(current["content_sha256"]),
        "metadata_files": len(current["metadata_size_mtime_ns"]),
        "content_digest_sha256": current["content_digest_sha256"],
        "metadata_digest_sha256": current["metadata_digest_sha256"],
        "diff": diff,
        "unchanged": diff["unchanged"],
    }


def write_workset_files(paths: Paths, ws: dict) -> None:
    write_json(paths.workset, {
        "protocol": "gate1b-directed-187-workset-v1",
        "chain_order": "configs/gate1_train_287.json sets.directed_ids minus natural_ids, original order",
        "candidate_order": "chain order, subtask_index, t_phys",
        "candidate_rule": ws["frozen"]["candidate_rule"],
        "directed_nonoverlap_ids": ws["directed_nonoverlap"],
        "chains_with_candidates": ws["chains_with_candidates"],
        "zero_candidate_chains": ws["zero_candidate_chains"],
        "counts": {
            "directed_nonoverlap_chains": len(ws["directed_nonoverlap"]),
            "chains_with_candidates": len(ws["chains_with_candidates"]),
            "zero_candidate_chains": len(ws["zero_candidate_chains"]),
            "candidates": len(ws["candidates"]),
            "truncated_sequence_candidates": len(ws["truncated"]),
            "natural_candidates": ws["natural_candidate_count"],
            "natural_plus_directed_candidates": ws["natural_candidate_count"] + len(ws["candidates"]),
        },
        "terminal_t360_candidates": [list(x) for x in EXPECTED_TERMINAL],
        "budget_scan_remaining_le_20": ws["budget_scan_le_20"],
        "workset_sha256": ws["workset_sha256"],
        "workset_full_sha256": ws["workset_full_sha256"],
        "candidates": ws["candidates"],
    })
    write_json(paths.diag_subset, {
        "protocol": "gate1b-directed-187-peek-and-stay-subset-v1",
        "rule": "Natural 100 equal-spacing over chains with candidates (config order); first candidate per chain",
        "n": len(ws["diagnostic_subset"]),
        "distinct_chains": len({c["chain_id"] for c in ws["diagnostic_subset"]}),
        "min_remaining_budget": min(c["remaining_budget_at_candidate"] for c in ws["diagnostic_subset"]),
        "required_steps": PEEK_STAY_STEPS,
        "diagnostic_subset_sha256": ws["diagnostic_subset_sha256"],
        "candidates": [
            {k: c[k] for k in ("directed_candidate_index", "chain_id", "subtask_index", "t_phys", "remaining_budget_at_candidate")}
            for c in ws["diagnostic_subset"]
        ],
    })
    write_json(paths.sealed_gate_set, {
        "protocol": "gate1b-directed-187-sealed-gate-set-v1",
        "rule": "union of all candidates on first 4 directed non-overlap chains and first 4 truncated-sequence candidates; dedup by key",
        "unique_candidates": len(ws["sealed_gate_set"]),
        "sealed_gate_set_sha256": ws["sealed_gate_set_sha256"],
        "candidates": ws["sealed_gate_set"],
    })


def run_cpu_precheck(paths: Paths = None) -> int:
    from gate1b_real_loop import BranchDetector, cuda_is_initialized
    from smoke_flower_calvin import code_dirty as _code_dirty, load_annotations

    paths = paths or Paths()
    force_cpu_env()
    before = holders()
    checks = []

    def add(name, ok, detail=None, error=None):
        checks.append({"name": name, "passed": bool(ok), "detail": detail, "error": error})

    ws = None
    source = compute_source_digest()
    input_digest = None
    try:
        ws = build_workset()
        write_workset_files(paths, ws)
        add("workset_counts_order_unique", True, {
            "directed_nonoverlap_chains": len(ws["directed_nonoverlap"]),
            "chains_with_candidates": len(ws["chains_with_candidates"]),
            "zero_candidate_chains": ws["zero_candidate_chains"],
            "candidates": len(ws["candidates"]),
            "truncated_sequence_candidates": len(ws["truncated"]),
            "natural_plus_directed": ws["natural_candidate_count"] + len(ws["candidates"]),
            "workset_sha256": ws["workset_sha256"],
        })
        add("terminal_candidates_and_peek_denominators", True, {
            "terminal": [list(x) for x in EXPECTED_TERMINAL],
            "shared_peek_slots": len(ws["candidates"]),
            "shared_peek_executable": EXPECTED_COUNTS["shared_peek_executable"],
            "peek_reference_valid": EXPECTED_COUNTS["peek_reference_valid"],
            "peek_reference_insufficient_budget": EXPECTED_COUNTS["peek_reference_insufficient_budget"],
            "budget_scan_remaining_le_20": ws["budget_scan_le_20"],
        })
        add("diagnostic_subset", True, {
            "n": len(ws["diagnostic_subset"]),
            "distinct_chains": len({c["chain_id"] for c in ws["diagnostic_subset"]}),
            "min_remaining_budget": min(c["remaining_budget_at_candidate"] for c in ws["diagnostic_subset"]),
            "diagnostic_subset_sha256": ws["diagnostic_subset_sha256"],
        })
        add("sealed_gate_set", True, {"unique": len(ws["sealed_gate_set"]), "rows": ws["sealed_gate_set"]})
    except Exception as exc:
        add("workset_counts_order_unique", False, error=f"{type(exc).__name__}: {exc}")

    try:
        man = json.loads(CHAIN_MANIFEST.read_text(encoding="utf-8"))
        matched = 0
        for entry in man["chains"]:
            if sha256_file(CHAINS_DIR / f"{entry['chain_id']}.json") != entry["sha256"]:
                raise RuntimeError(f"chain hash mismatch {entry['chain_id']}")
            matched += 1
        if matched != 287:
            raise RuntimeError(f"chain manifest matched {matched} != 287")
        add("chain_manifest_287", True, {"matched": matched})
    except Exception as exc:
        add("chain_manifest_287", False, error=str(exc))

    try:
        core = check_core_files_unchanged()
        if sha256_file(FROZEN_MODEL) != FROZEN_MODEL_SHA256:
            raise RuntimeError("frozen model hash drifted")
        add("frozen_assets_and_core_unchanged", True, {
            "core_accepted_revision": CORE_ACCEPTED_REVISION,
            "core_files": core,
            "frozen_model_sha256": FROZEN_MODEL_SHA256,
        })
    except Exception as exc:
        add("frozen_assets_and_core_unchanged", False, error=str(exc))

    try:
        if ws is None:
            raise RuntimeError("workset unavailable")
        annotations = load_annotations()
        _states, reset_digests = reset_state_digests(ws)
        input_digest = compute_input_digest(ws, annotations, reset_digests)
        write_json(paths.input_digest, {
            "protocol": "gate1b-directed-187-input-digest-v1",
            **input_digest,
        })
        add("input_digest", True, {
            "input_digest_sha256": input_digest["input_digest_sha256"],
            "reset_states": len(reset_digests),
        })
    except Exception as exc:
        add("input_digest", False, error=f"{type(exc).__name__}: {exc}")

    write_json(paths.source_digest, {
        "protocol": "gate1b-directed-187-source-digest-v1",
        "note": "run-bound source only; generated reports, audit script and tests are excluded",
        **source,
    })
    add("source_digest", True, {"source_digest_sha256": source["source_digest_sha256"], "files": len(source["source_files_sha256"])})

    try:
        det = BranchDetector(FROZEN_MODEL, device="cpu")
        det.rearm_trigger()
        if det.triggered:
            raise RuntimeError("rearm failed")
        add("detector_rearm_api_cpu", True, {"tau": det.bundle.tau})
    except Exception as exc:
        add("detector_rearm_api_cpu", False, error=str(exc))

    revision, dirty_lines = _code_dirty()
    add("code_dirty_empty", not dirty_lines, {"dirty_lines": dirty_lines})
    try:
        prot = protected_check(paths, "cpu_precheck")
        add("protected_unchanged", prot["unchanged"], prot)
    except Exception as exc:
        add("protected_unchanged", False, error=str(exc))
    after = holders()
    cuda_init = cuda_is_initialized()
    gpu_touched = os.environ.get("CUDA_VISIBLE_DEVICES") != ""
    add("gpu_untouched", not gpu_touched and not cuda_init, {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "cuda_initialized": cuda_init,
    })
    add("holder_unchanged", bool(before) and before == after, {
        "holders_before": before, "holders_after": after,
        "method": "/proc cmdline scan for hold_gpu.py; holder never signalled or refreshed by precheck",
    })
    passed = all(c["passed"] for c in checks)
    report = {
        "passed": passed,
        "protocol": "gate1b-directed-187-cpu-precheck-v1",
        "gate1b_started": False,
        "gate1b_directed_remaining_started": False,
        "gate2_started": False,
        "output_dir": str(paths.out),
        "gpu_touched": bool(gpu_touched),
        "cuda_initialized": bool(cuda_init),
        "git_revision_at_precheck": git_revision(),
        "source_code_revision": source_code_revision(),
        "code_dirty": bool(dirty_lines),
        "code_dirty_lines": dirty_lines,
        "code_dirty_helper_revision": revision,
        "source_files_sha256": source["source_files_sha256"],
        "source_digest_sha256": source["source_digest_sha256"],
        "input_digest_sha256": None if input_digest is None else input_digest["input_digest_sha256"],
        "workset_sha256": None if ws is None else ws["workset_sha256"],
        "diagnostic_subset_sha256": None if ws is None else ws["diagnostic_subset_sha256"],
        "sealed_gate_set_sha256": None if ws is None else ws["sealed_gate_set_sha256"],
        "holders_before": before,
        "holders_after": after,
        "checks": checks,
        "validity_rule": "GPU run requires matching source_digest_sha256 and input_digest_sha256, not git HEAD equality",
        "stop_point": "directed187_cpu_precheck_complete" if passed else "directed187_cpu_precheck_failed",
    }
    write_json(paths.cpu_precheck, report)
    print(json.dumps({
        "passed": passed,
        "path": str(paths.cpu_precheck),
        "source_digest_sha256": report["source_digest_sha256"],
        "input_digest_sha256": report["input_digest_sha256"],
        "failed_checks": [c["name"] for c in checks if not c["passed"]],
        "gpu_touched": report["gpu_touched"],
        "cuda_initialized": report["cuda_initialized"],
    }, indent=2))
    return 0 if passed else 1


def refuse(paths: Paths, reason: str, detail: dict | None = None) -> int:
    payload = {
        "passed": False,
        "refused_utc": utc_now(),
        "gate1b_started": False,
        "gate2_started": False,
        "reason": reason,
        "detail": detail or {},
        "cuda_touched_before_refusal": False,
    }
    write_json(paths.gpu_refused, payload)
    print(json.dumps(payload, indent=2))
    return 2


def check_gpu3_env_or_raise() -> dict:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise AuthError(f"CUDA_VISIBLE_DEVICES must be '3', got {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    if os.environ.get("SKILL3D_GPU_INDEX") != "3":
        raise AuthError("SKILL3D_GPU_INDEX must be 3")
    raw = subprocess.check_output(
        ["nvidia-smi", "--id=3", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader,nounits"], text=True,
    ).strip()
    uuid, pci = [p.strip() for p in raw.split(",")]
    if uuid != EXPECTED_UUID or pci != EXPECTED_PCI:
        raise AuthError(f"physical GPU identity mismatch uuid={uuid} pci={pci}")
    return {"uuid": uuid, "pci_bus_id": pci}


def check_preflight_or_raise(paths: Paths) -> dict:
    """Digest-bound launch gate. HEAD may advance by report-only commits."""
    from smoke_flower_calvin import code_dirty as _code_dirty, load_annotations

    _revision, dirty = _code_dirty()
    if dirty:
        raise AuthError(f"code_dirty non-empty: {dirty[:8]}")
    if not paths.cpu_precheck.is_file():
        raise AuthError(f"missing {paths.cpu_precheck}")
    pre = json.loads(paths.cpu_precheck.read_text(encoding="utf-8"))
    if not pre.get("passed") or pre.get("code_dirty"):
        raise AuthError("cpu_precheck not clean/passed")
    source = compute_source_digest()
    if source["source_digest_sha256"] != pre.get("source_digest_sha256"):
        raise AuthError("source_digest_sha256 mismatch vs cpu_precheck")
    for rel, digest in source["source_files_sha256"].items():
        if (pre.get("source_files_sha256") or {}).get(rel) != digest:
            raise AuthError(f"source file hash mismatch {rel}")
    check_core_files_unchanged()
    ws = build_workset()
    annotations = load_annotations()
    states, reset_digests = reset_state_digests(ws)
    input_digest = compute_input_digest(ws, annotations, reset_digests)
    if input_digest["input_digest_sha256"] != pre.get("input_digest_sha256"):
        raise AuthError("input_digest_sha256 mismatch vs cpu_precheck")
    prot = protected_check(paths, "gpu_preflight")
    if not prot["unchanged"]:
        raise AuthError(f"protected content changed: {prot['diff']}")
    return {
        "source_digest_sha256": source["source_digest_sha256"],
        "input_digest_sha256": input_digest["input_digest_sha256"],
        "run_head_revision": git_revision(),
        "source_code_revision": source_code_revision(),
        "workset": ws,
        "annotations": annotations,
        "reset_states": states,
        "reset_state_sha256": reset_digests,
        "protected_check": prot,
    }


class RecordingSession:
    """Transparent WorkerSession proxy: forwards every call, logs task switches and step counts."""

    def __init__(self, inner, log: dict):
        self._inner = inner
        self._log = log

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def reset(self, *args, **kwargs):
        self._log["reset_calls"] += 1
        return self._inner.reset(*args, **kwargs)

    def begin_task(self, name, lang):
        self._log["begin_task"].append({
            "name": name,
            "lang": lang,
            "env_steps_before": self._log["env_steps"],
            "replay_steps_before": self._log["replay_steps"],
        })
        return self._inner.begin_task(name, lang)

    def step(self, *args, **kwargs):
        self._log["env_steps"] += 1
        return self._inner.step(*args, **kwargs)

    def step_bits(self, *args, **kwargs):
        self._log["replay_steps"] += 1
        return self._inner.step_bits(*args, **kwargs)

    def observe(self, *args, **kwargs):
        self._log["observe_calls"] += 1
        return self._inner.observe(*args, **kwargs)

    def close(self):
        self._log["closed"] = True
        return self._inner.close()


def new_session_log(index: int) -> dict:
    return {
        "session_index": index,
        "reset_calls": 0,
        "begin_task": [],
        "env_steps": 0,
        "replay_steps": 0,
        "observe_calls": 0,
        "closed": False,
    }


def _peek_executed(peek, need: int) -> bool:
    return isinstance(peek, dict) and int(peek.get("physical_steps") or 0) == need and peek.get("I_peek") is not None


def classify_execution(exp: dict, entry: dict) -> tuple[dict, dict]:
    """Outer availability/eligibility record; core return stays untouched."""
    arms = exp["arms"]
    rem = EP_LEN - int(entry["t_phys"])
    shared = arms["shared_peek_prefix"]
    shared_exec = _peek_executed(shared, PEEK_RETURN_STEPS_TOTAL)
    if shared_exec != (rem >= PEEK_RETURN_STEPS_TOTAL):
        raise RuntimeError(f"shared peek execution {shared_exec} inconsistent with remaining budget {rem}")
    if not shared_exec and shared.get("skipped") is not True:
        raise RuntimeError("shared peek not executed but not marked skipped")
    arm_exec = {}
    unexecuted = []
    if not shared_exec:
        unexecuted.append({"arm": "shared_peek_prefix", "operation": "peek", "reason": (shared.get("termination") or {}).get("termination_reason")})
    for arm in PEEK_ARMS:
        executed = _peek_executed(arms[arm].get("peek"), PEEK_RETURN_STEPS_TOTAL)
        if executed != shared_exec:
            raise RuntimeError(f"{arm} peek execution {executed} != shared {shared_exec}")
        arm_exec[arm] = executed
        if not executed:
            unexecuted.append({"arm": arm, "operation": "peek", "reason": "peek_skipped_insufficient_budget"})
    for arm in ("direct_continue", "peek_continue"):
        cont = arms[arm].get("continuation") or {}
        if int(cont.get("env_steps") or 0) == 0 and int(cont.get("t_phys") or 0) >= EP_LEN:
            unexecuted.append({"arm": arm, "operation": "current_subtask_continuation", "reason": "no_physical_budget_at_360"})
    for arm in ("direct_repair", "peek_repair"):
        if arms[arm].get("repair_skipped_at_limit"):
            unexecuted.append({"arm": arm, "operation": "repair_retreat_and_recovery", "reason": "repair_skipped_at_limit"})
    stay = None
    if entry["peek_and_stay_selected"]:
        stay_rec = arms.get("peek_and_stay")
        stay_exec = _peek_executed(stay_rec, PEEK_STAY_STEPS)
        if stay_exec != (rem >= PEEK_STAY_STEPS):
            raise RuntimeError("peek_and_stay execution inconsistent with budget")
        stay = {"executable_by_budget": rem >= PEEK_STAY_STEPS, "executed": stay_exec}
    elif "peek_and_stay" in arms:
        raise RuntimeError("peek_and_stay present on a non-selected candidate")
    availability = {
        "remaining_budget_at_candidate": rem,
        "shared_peek_required_steps": PEEK_RETURN_STEPS_TOTAL,
        "shared_peek_executable_by_budget": rem >= PEEK_RETURN_STEPS_TOTAL,
        "shared_peek_executed": shared_exec,
        "peek_arm_peek_executed": arm_exec,
        "post_peek_current_subtask_budget": (rem - PEEK_RETURN_STEPS_TOTAL) if shared_exec else None,
        "peek_handoff_next_subtask_without_executed_peek": (not arm_exec["peek_handoff"]) and ("next_subtask" in arms["peek_handoff"]),
        "peek_and_stay": stay,
        "unexecuted_operations": unexecuted,
    }
    excluded = None if shared_exec else "peek_skipped_insufficient_budget"
    eligibility = {
        "valid_peek_treatment": shared_exec,
        "peek_perturbation_denominator": shared_exec,
        "peek_causal_contrast_denominator": shared_exec,
        "excluded_reason": excluded,
    }
    return availability, eligibility


def _referenced_peek_files(exp: dict) -> list[str]:
    refs = set()
    for arm, rec in exp["arms"].items():
        for holder in (rec, rec.get("peek") if isinstance(rec, dict) else None):
            files = holder.get("peek_obs_files") if isinstance(holder, dict) else None
            if isinstance(files, dict):
                refs.update(str(v) for v in files.values() if v)
    return sorted(refs)


def describe_peek_file(path: Path) -> dict:
    import numpy as np

    info = {"size": path.stat().st_size, "file_sha256": sha256_file(path)}
    if path.suffix == ".png":
        from PIL import Image

        with Image.open(path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        info["pixel_sha256"] = sha256_bytes(np.ascontiguousarray(arr).tobytes())
        info["shape"] = list(arr.shape)
    elif path.suffix == ".npz":
        with np.load(path) as data:
            info["npz_keys"] = sorted(data.files)
            for key in data.files:
                _ = data[key].shape
    else:
        raise RuntimeError(f"unexpected peek_obs file type {path.name}")
    return info


def collect_peek_obs(paths: Paths, aid: str, exp: dict) -> dict:
    refs = _referenced_peek_files(exp)
    peek_root = paths.peek_obs.resolve()
    manifest = {}
    for ref in refs:
        p = Path(ref).resolve()
        if p.parent != peek_root:
            raise RuntimeError(f"peek_obs reference outside run directory: {ref}")
        if not p.name.startswith(aid + "_"):
            raise RuntimeError(f"peek_obs reference for another atom: {ref}")
        if not p.is_file():
            raise RuntimeError(f"peek_obs reference missing: {ref}")
        manifest[p.name] = describe_peek_file(p)
    on_disk = sorted(p.name for p in paths.peek_obs.glob(aid + "_*")) if paths.peek_obs.is_dir() else []
    if on_disk != sorted(manifest):
        raise RuntimeError(f"peek_obs set mismatch for {aid}: disk={on_disk} referenced={sorted(manifest)}")
    return manifest


def validate_atom(path: Path, entry: dict, expect: dict, paths: Paths) -> list[str]:
    """Resume gate: only fully valid, provenance-matching atoms may be skipped."""
    problems = []
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"json_parse_error: {type(exc).__name__}"]
    if path.name != atom_filename(entry):
        problems.append("filename_mismatch")
    if rec.get("protocol") != ATOM_PROTOCOL:
        problems.append("protocol_mismatch")
    cand = rec.get("candidate") or {}
    try:
        if candidate_key(cand) != candidate_key(entry):
            problems.append("candidate_key_mismatch")
    except (KeyError, TypeError, ValueError):
        problems.append("candidate_key_missing")
    if cand.get("directed_candidate_index") != entry["directed_candidate_index"]:
        problems.append("directed_candidate_index_mismatch")
    prov = rec.get("run_provenance") or {}
    for key in ("source_digest_sha256", "input_digest_sha256", "workset_sha256", "diagnostic_subset_sha256"):
        if prov.get(key) != expect[key]:
            problems.append(f"provenance_{key}_mismatch")
    for key in ("run_head_revision", "source_code_revision", "run_id"):
        if not prov.get(key):
            problems.append(f"provenance_{key}_missing")
    exp = rec.get("expansion") or {}
    arms = exp.get("arms") or {}
    from gate1b_engineering_batch import SEVEN_ARMS

    for arm in SEVEN_ARMS:
        if arm not in arms:
            problems.append(f"missing_arm_{arm}")
    if ("peek_and_stay" in arms) != bool(entry["peek_and_stay_selected"]):
        problems.append("diagnostic_arm_presence_mismatch")
    extra = set(arms) - set(SEVEN_ARMS) - {"peek_and_stay"}
    if extra:
        problems.append(f"extra_arms_{sorted(extra)}")
    avail = rec.get("execution_availability")
    elig = rec.get("statistical_eligibility")
    if not isinstance(avail, dict) or not isinstance(elig, dict):
        problems.append("availability_record_missing")
    elif not problems:
        try:
            a2, e2 = classify_execution(exp, entry)
            if a2 != avail or e2 != elig:
                problems.append("availability_record_inconsistent")
        except Exception as exc:
            problems.append(f"availability_invalid: {exc}")
    sessions = rec.get("session_evidence")
    if not isinstance(sessions, dict) or "prefix_ctx" not in sessions:
        problems.append("session_evidence_missing")
    manifest = rec.get("peek_obs_manifest")
    if not isinstance(manifest, dict):
        problems.append("peek_obs_manifest_missing")
    else:
        aid = path.stem
        for name, info in manifest.items():
            p = paths.peek_obs / name
            if not p.is_file():
                problems.append(f"peek_obs_missing_{name}")
            elif sha256_file(p) != info.get("file_sha256"):
                problems.append(f"peek_obs_sha_mismatch_{name}")
        on_disk = sorted(p.name for p in paths.peek_obs.glob(aid + "_*")) if paths.peek_obs.is_dir() else []
        if on_disk != sorted(manifest):
            problems.append("peek_obs_set_mismatch")
    return problems


def publish_atom(path: Path, record: dict) -> None:
    if path.exists():
        raise RuntimeError(f"refusing to overwrite existing atom {path.name}")
    write_json(path, record)


def archive_incomplete(paths: Paths, run_id: str, entries: list[dict]) -> dict:
    """Move leftovers of candidates without a completed atom into incomplete/<run_id>/."""
    dest = paths.incomplete / run_id
    moved = []
    for tmp in sorted(paths.candidates.glob(".*.tmp")) if paths.candidates.is_dir() else []:
        dest.mkdir(parents=True, exist_ok=True)
        info = {"from": str(tmp.relative_to(paths.out)), "sha256": sha256_file(tmp)}
        os.replace(tmp, dest / tmp.name)
        moved.append(info)
    for entry in entries:
        aid = atom_id(entry["chain_id"], entry["subtask_index"], entry["t_phys"])
        for p in sorted(paths.peek_obs.glob(aid + "_*")) if paths.peek_obs.is_dir() else []:
            (dest / "peek_obs").mkdir(parents=True, exist_ok=True)
            info = {"from": str(p.relative_to(paths.out)), "sha256": sha256_file(p)}
            os.replace(p, dest / "peek_obs" / p.name)
            if sha256_file(dest / "peek_obs" / p.name) != info["sha256"]:
                raise RuntimeError(f"archive sha mismatch {p.name}")
            moved.append(info)
    record = {"run_id": run_id, "archived_utc": utc_now(), "moved": moved, "n": len(moved)}
    if moved:
        write_json(dest / "archive_record.json", record)
    return record


def scan_existing_atoms(paths: Paths, ws: dict, expect: dict, run_id: str) -> tuple[list[dict], list[dict]]:
    by_name = {atom_filename(e): e for e in ws["candidates"]}
    valid = []
    invalid = []
    for p in sorted(paths.candidates.glob("*.json")) if paths.candidates.is_dir() else []:
        entry = by_name.get(p.name)
        if entry is None:
            invalid.append({"atom": p.name, "problems": ["not_in_workset"], "sha256": sha256_file(p)})
            continue
        problems = validate_atom(p, entry, expect, paths)
        if problems:
            invalid.append({"atom": p.name, "problems": problems, "sha256": sha256_file(p)})
        else:
            valid.append(entry)
    if invalid:
        write_json(paths.errors / f"resume_invalid_atoms__{run_id}.json", {
            "run_id": run_id, "detected_utc": utc_now(), "invalid": invalid,
            "action": "run aborted before model load; no atom overwritten",
        })
    return valid, invalid


def run_sealed_gate(paths: Paths, ws: dict, policy, official, detector_bundle, sealed_map, reset_states, run_id: str) -> dict:
    import gate1b_4chain_gpu_batch as batch
    from gate1b_real_loop import DETECTOR_SCORE_TOL, verify_sealed_match_detector_on_session, verify_sealed_match_on_gpu
    from pilot_mesa_concurrency_2 import _assert_boot
    from skill_handoff_3d.worker_session import WorkerSession

    expand_before = int(batch._EXPAND_CALLS)
    started = utc_now()
    results = []
    for row in ws["sealed_gate_set"]:
        cid = row["chain_id"]
        sealed = sealed_map[cid]
        sub_i = int(row["subtask_index"])
        t_cand = int(row["t_phys"])
        session = WorkerSession(
            "mesa_surfaceless_egl",
            extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP, "CUDA_VISIBLE_DEVICES": ""},
            exclusive=False,
        )
        try:
            _assert_boot(session.boot, LP)
            session.reset(*reset_states[cid][:2])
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
            session2.reset(*reset_states[cid][:2])
            det_part = verify_sealed_match_detector_on_session(
                session2, policy, detector_bundle.make_branch(), official, sealed, sub_i, t_cand, True,
            )
        finally:
            session2.close()
        comps = flower_part["comparisons"]
        final_row = det_part["rows"][-1]
        diff = abs(float(det_part["detector_score"]) - float(det_part["sealed_detector_score"]))
        results.append({
            **row,
            "reset_from_chain_initial_state": True,
            "prior_subtasks_replayed": sub_i,
            "command_blocks_compared": len(comps),
            "command_blocks_bit_exact": sum(1 for c in comps if c["match"]),
            "command_bits_bit_exact_all": all(c["match"] for c in comps),
            "rgb_static_sha256": flower_part["rgb_static_sha256"],
            "rgb_gripper_sha256": flower_part["rgb_gripper_sha256"],
            "sealed_rgb_static_sha256": final_row["sealed_rgb_static_sha256"],
            "sealed_rgb_gripper_sha256": final_row["sealed_rgb_gripper_sha256"],
            "rgb_hash_match_flower_session": True,
            "rgb_hash_match_detector_session": bool(final_row["rgb_match"]),
            "detector_score": float(det_part["detector_score"]),
            "sealed_detector_score": float(det_part["sealed_detector_score"]),
            "detector_score_abs_diff": diff,
            "detector_score_tolerance": DETECTOR_SCORE_TOL,
            "detector_score_within_tolerance": diff <= DETECTOR_SCORE_TOL,
            "detector_rows_compared": len(det_part["rows"]),
        })
    expand_after = int(batch._EXPAND_CALLS)
    payload = {
        "passed": True,
        "run_id": run_id,
        "started_utc": started,
        "finished_utc": utc_now(),
        "candidate_count": len(results),
        "expected_candidate_count": EXPECTED_COUNTS["sealed_gate_unique_candidates"],
        "expand_calls_before_gate": expand_before,
        "expand_calls_after_gate": expand_after,
        "expand_calls_during_gate": expand_after - expand_before,
        "expansion_pool_created_before_gate_end": False,
        "matching_semantics": {
            "command_bits": "bit-exact equality of rebuilt vs sealed command bits per 10-step block",
            "rgb": "sha256 of both camera frames at t_cand equals sealed block hashes",
            "detector_score": f"|rebuilt - sealed| <= {DETECTOR_SCORE_TOL} (float tolerance, not bit-exact)",
        },
        "scope_note": "8-candidate launch spot check; the remaining candidates rely on per-branch prefix RGB alignment asserts in the core",
        "results": results,
    }
    if payload["expand_calls_during_gate"] != 0:
        payload["passed"] = False
        raise RuntimeError(f"expand_calls_during_gate={payload['expand_calls_during_gate']}")
    if len(results) != EXPECTED_COUNTS["sealed_gate_unique_candidates"]:
        raise RuntimeError(f"sealed gate covered {len(results)} != 8")
    for r in results:
        if not (r["command_bits_bit_exact_all"] and r["rgb_hash_match_detector_session"] and r["detector_score_within_tolerance"]):
            raise RuntimeError(f"sealed gate row failed: {r}")
    write_json(paths.sealed_gate, payload)
    write_json(paths.runs / f"{run_id}_sealed_match_gate.json", payload)
    return payload


def run_gpu(paths: Paths, run_id: str) -> int:
    identity = check_gpu3_env_or_raise()
    pre = check_preflight_or_raise(paths)
    ws = pre["workset"]
    expect = {
        "source_digest_sha256": pre["source_digest_sha256"],
        "input_digest_sha256": pre["input_digest_sha256"],
        "workset_sha256": ws["workset_sha256"],
        "diagnostic_subset_sha256": ws["diagnostic_subset_sha256"],
    }
    for d in (paths.candidates, paths.peek_obs, paths.errors, paths.runs):
        d.mkdir(parents=True, exist_ok=True)
    run_started = utc_now()
    state = json.loads(paths.run_state.read_text(encoding="utf-8")) if paths.run_state.is_file() else {}
    state.setdefault("first_started_utc", run_started)
    state.setdefault("runs", []).append({"run_id": run_id, "started_utc": run_started})
    state.update({
        "gate1b_directed_remaining_started": True,
        "gate1b_started": False,
        "gate2_started": False,
    })
    write_json(paths.run_state, state)
    run_record = {
        "run_id": run_id,
        "started_utc": run_started,
        "pid": os.getpid(),
        "physical_gpu": identity,
        "run_head_revision": pre["run_head_revision"],
        "source_code_revision": pre["source_code_revision"],
        **expect,
        "protected_check_at_start": pre["protected_check"],
        "status": "started",
    }
    write_json(paths.runs / f"{run_id}.json", run_record)

    valid, invalid = scan_existing_atoms(paths, ws, expect, run_id)
    if invalid:
        run_record.update({"status": "aborted_invalid_existing_atoms", "invalid": invalid, "finished_utc": utc_now()})
        write_json(paths.runs / f"{run_id}.json", run_record)
        print(json.dumps({"passed": False, "reason": "invalid_existing_atoms", "n": len(invalid)}, indent=2))
        return 1
    valid_keys = {candidate_key(e) for e in valid}
    pending = [e for e in ws["candidates"] if candidate_key(e) not in valid_keys]
    archive = archive_incomplete(paths, run_id, pending)
    run_record.update({"reused_valid_atoms": len(valid), "pending_at_start": len(pending), "archived_incomplete": archive["n"]})
    write_json(paths.runs / f"{run_id}.json", run_record)

    from transformers import AutoModelForCausalLM, AutoProcessor
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from smoke_flower_calvin import _enable_deterministic, val_transforms
    from skill_handoff_3d.worker_session import WorkerSession
    from pilot_mesa_concurrency_2 import _assert_boot
    from gate1b_real_loop import FlowerPolicy, SharedDetectorBundle
    import gate1b_4chain_gpu_batch as batch
    from gate1b_engineering_batch import SEVEN_ARMS, DIAGNOSTIC_ARM
    import torch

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
    sealed_map = {cid: load_sealed(cid) for cid in ws["chains_with_candidates"]}
    reset_states = pre["reset_states"]
    annotations = pre["annotations"]

    try:
        sealed_report = run_sealed_gate(paths, ws, policy, official, detector_bundle, sealed_map, reset_states, run_id)
    except Exception as exc:
        failure = {
            "passed": False,
            "run_id": run_id,
            "stop_point": "directed187_sealed_gate_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "expand_calls_total": int(batch._EXPAND_CALLS),
            "gate1b_directed_remaining_started": True,
            "gate1b_started": False,
            "gate2_started": False,
        }
        write_json(paths.runs / f"{run_id}_sealed_gate_failed.json", failure)
        run_record.update({"status": "sealed_gate_failed", "finished_utc": utc_now(), "error": failure["error"]})
        write_json(paths.runs / f"{run_id}.json", run_record)
        print(json.dumps({"passed": False, "reason": "sealed_gate_failed", "error": str(exc)}, indent=2))
        return 1

    def make_factory(logs: list):
        def factory():
            inner = WorkerSession(
                "mesa_surfaceless_egl",
                extra_env={"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": LP, "CUDA_VISIBLE_DEVICES": ""},
                exclusive=False,
            )
            try:
                _assert_boot(inner.boot, LP)
            except Exception:
                inner.close()
                raise
            log = new_session_log(len(logs))
            logs.append(log)
            return RecordingSession(inner, log)
        return factory

    def process_one(entry: dict) -> dict:
        aid = atom_id(entry["chain_id"], entry["subtask_index"], entry["t_phys"])
        path = paths.candidates / atom_filename(entry)
        if path.exists():
            raise RuntimeError(f"atom appeared before processing: {path.name}")
        logs: list = []
        started = utc_now()
        t0 = time.perf_counter()
        include_diag = bool(entry["peek_and_stay_selected"])
        exp = batch.expand_candidate_real(
            make_factory(logs),
            reset_states[entry["chain_id"]],
            sealed_map[entry["chain_id"]],
            dict(entry),
            policy,
            official,
            flower_lock,
            measure_full_chain=False,
            detector_bundle=detector_bundle,
            include_peek_and_stay=include_diag,
            peek_obs_dir=paths.peek_obs,
            annotations=annotations,
        )
        arm_order = list(SEVEN_ARMS) + ([DIAGNOSTIC_ARM] if include_diag else [])
        if len(logs) != 1 + len(arm_order):
            raise RuntimeError(f"session count {len(logs)} != {1 + len(arm_order)}")
        if not all(log["closed"] for log in logs):
            raise RuntimeError("a branch session was not closed")
        sessions = {"prefix_ctx": logs[0], **{arm: logs[i + 1] for i, arm in enumerate(arm_order)}}
        availability, eligibility = classify_execution(exp, entry)
        peek_manifest = collect_peek_obs(paths, aid, exp)
        record = {
            "protocol": ATOM_PROTOCOL,
            "chain_id": entry["chain_id"],
            "directed_candidate_index": entry["directed_candidate_index"],
            "candidate": exp["candidate"],
            "expansion": exp,
            "execution_availability": availability,
            "statistical_eligibility": eligibility,
            "session_evidence": sessions,
            "peek_obs_manifest": peek_manifest,
            "run_provenance": {
                "run_id": run_id,
                "run_head_revision": pre["run_head_revision"],
                "source_code_revision": pre["source_code_revision"],
                **expect,
                "started_utc": started,
                "completed_utc": utc_now(),
                "wall_seconds": time.perf_counter() - t0,
            },
            "gate1b_directed_remaining_started": True,
            "gate1b_started": False,
            "gate2_started": False,
            "offline_labels_not_used_in_decision": True,
        }
        publish_atom(path, record)
        return {"atom": path.name, "wall_seconds": record["run_provenance"]["wall_seconds"]}

    errors: list[dict] = []
    done: list[dict] = []
    fatal = {"flag": False, "reason": None}
    t0 = time.perf_counter()
    expand_before_pool = int(batch._EXPAND_CALLS)
    queue = iter(pending)
    inflight = {}
    pool = ThreadPoolExecutor(max_workers=CANDIDATE_WORKERS)

    def submit_next() -> bool:
        if fatal["flag"]:
            return False
        entry = next(queue, None)
        if entry is None:
            return False
        inflight[pool.submit(process_one, entry)] = entry
        return True

    try:
        for _ in range(CANDIDATE_WORKERS):
            if not submit_next():
                break
        while inflight:
            finished, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for fut in finished:
                entry = inflight.pop(fut)
                try:
                    result = fut.result()
                    done.append(result)
                    wall = time.perf_counter() - t0
                    print(
                        f"dir187_done {len(done)}/{len(pending)} idx={entry['directed_candidate_index']} "
                        f"chain={entry['chain_id'][:12]} s{entry['subtask_index']} t{entry['t_phys']} "
                        f"cand_wall={result['wall_seconds']:.1f}s wall={wall:.1f}s errors={len(errors)}",
                        flush=True,
                    )
                except Exception as exc:
                    err = {
                        "run_id": run_id,
                        "directed_candidate_index": entry["directed_candidate_index"],
                        "chain_id": entry["chain_id"],
                        "subtask_index": int(entry["subtask_index"]),
                        "t_phys": int(entry["t_phys"]),
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                        "utc": utc_now(),
                    }
                    write_json(paths.errors / f"{atom_id(entry['chain_id'], entry['subtask_index'], entry['t_phys'])}__{run_id}.json", err)
                    errors.append(err)
                    fatal["flag"] = True
                    fatal["reason"] = err["error"]
                    print(
                        f"dir187_error idx={entry['directed_candidate_index']} err={err['error']} "
                        f"stop_submitting_new_tasks=True",
                        flush=True,
                    )
                submit_next()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    final_valid, final_invalid = scan_existing_atoms(paths, ws, expect, run_id + "_final")
    historical_errors = sorted(
        p.name for p in paths.errors.glob("*.json") if not p.name.endswith(f"__{run_id}.json") and "resume_invalid" not in p.name
    )
    unresolved = [
        {"atom": atom_filename(e)} for e in ws["candidates"]
        if candidate_key(e) not in {candidate_key(v) for v in final_valid}
    ]
    complete = len(final_valid) == len(ws["candidates"]) and not final_invalid and not errors
    wall = time.perf_counter() - t0
    run_record.update({
        "status": "complete" if complete else "partial_or_failed",
        "finished_utc": utc_now(),
        "new_atoms_this_run": len(done),
        "errors_this_run": len(errors),
        "fatal_stop_reason": fatal["reason"],
        "expand_calls_this_run": int(batch._EXPAND_CALLS) - expand_before_pool,
        "expansion_wall_seconds": wall,
        "throughput_candidates_per_hour": (len(done) / wall * 3600.0) if wall > 0 and done else None,
        "torch_max_memory_allocated_mib": float(torch.cuda.max_memory_allocated() / (1024 * 1024)),
        "torch_max_memory_reserved_mib": float(torch.cuda.max_memory_reserved() / (1024 * 1024)),
    })
    write_json(paths.runs / f"{run_id}.json", run_record)
    prot_end = protected_check(paths, f"gpu_run_end_{run_id}")
    state = json.loads(paths.run_state.read_text(encoding="utf-8"))
    for r in state["runs"]:
        if r["run_id"] == run_id:
            r.update({"finished_utc": run_record["finished_utc"], "status": run_record["status"]})
    write_json(paths.run_state, state)
    summary = {
        "passed": complete,
        "protocol": PROTOCOL,
        "gate1b_directed_remaining_started": True,
        "gate1b_started": False,
        "gate1b_started_note": (
            "project status flag for the overall Gate 1B stage stays false (configs status purpose "
            "engineering_stop_point_only); this run's start is recorded by gate1b_directed_remaining_started"
        ),
        "gate2_started": False,
        "auto_start_next_stage_forbidden": True,
        "run_id": run_id,
        "runs": state["runs"],
        "candidate_count_expected": len(ws["candidates"]),
        "atoms_valid_on_disk": len(final_valid),
        "atoms_invalid_on_disk": len(final_invalid),
        "reused_valid_atoms_this_run": len(valid),
        "new_atoms_this_run": len(done),
        "errors_this_run": errors[:50],
        "errors_this_run_n": len(errors),
        "historical_error_files": historical_errors,
        "unresolved_candidates_n": len(unresolved),
        "unresolved_candidates_sample": unresolved[:20],
        "fatal_stop_reason": fatal["reason"],
        "sealed_match_gate": {
            k: sealed_report[k] for k in (
                "passed", "candidate_count", "expand_calls_before_gate", "expand_calls_after_gate",
                "expand_calls_during_gate", "expansion_pool_created_before_gate_end",
            )
        },
        "physical_gpu": identity,
        "run_head_revision": pre["run_head_revision"],
        "source_code_revision": pre["source_code_revision"],
        **expect,
        "protected_check_end": {"unchanged": prot_end["unchanged"], "diff": prot_end["diff"]},
        "concurrency": {
            "candidate_workers": CANDIDATE_WORKERS,
            "gpu_forward_serialization": "flower_lock shared by FLOWER and detector",
            "reset_states": "generated in the main thread before the pool",
            "stop_mode": "local_two_stage",
            "measure_full_chain": False,
        },
        "expansion_wall_seconds": wall,
        "stop_point": STOP_COMPLETE if complete else STOP_PARTIAL,
    }
    write_json(paths.summary, summary)
    print(json.dumps({
        "passed": complete,
        "atoms_valid": len(final_valid),
        "new": len(done),
        "errors": len(errors),
        "summary": str(paths.summary),
        "stop_point": summary["stop_point"],
    }, indent=2), flush=True)
    return 0 if complete else 1


def record_wrapper_evidence(paths: Paths, run_id: str, log_offset: int, exit_file: Path) -> int:
    """CPU-only: slice this run's wrapper log lines and record exit + holder evidence."""
    log = ROOT / "logs/run_on_gpu3.log"
    with log.open("rb") as handle:
        handle.seek(int(log_offset))
        lines = handle.read().decode("utf-8", "replace").splitlines()
    exit_code = int(Path(exit_file).read_text().strip())
    gpu = subprocess.check_output(
        ["nvidia-smi", "--id=3", "--query-gpu=uuid,pci.bus_id,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True,
    ).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "--id=3", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True,
    ).strip().splitlines()
    holder_info = []
    for pid in holders():
        try:
            cmd = (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode().strip()
            env = (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
            cvd = next((e.decode() for e in env if e.startswith(b"CUDA_VISIBLE_DEVICES=")), None)
        except OSError:
            continue
        holder_info.append({"pid": pid, "cmdline": cmd, "cuda_visible_devices": cvd})
    leftover = subprocess.run(
        ["pgrep", "-af", "gate1b_directed_187.py --gpu|bullet_worker.py"], capture_output=True, text=True,
    ).stdout.strip().splitlines()
    payload = {
        "run_id": run_id,
        "recorded_utc": utc_now(),
        "experiment_exit_code_file": int(exit_code),
        "wrapper_log": str(log),
        "wrapper_log_offset_bytes": int(log_offset),
        "wrapper_log_lines_this_run": lines,
        "experiment_exit_line": next((l for l in lines if "experiment_exit=" in l), None),
        "restore_lines": [l for l in lines if "restore" in l or "skip_restore" in l],
        "gpu3_after": gpu,
        "gpu3_compute_apps_after": apps,
        "own_holders_after": holder_info,
        "experiment_or_worker_processes_remaining": leftover,
    }
    write_json(paths.runs / f"{run_id}_wrapper_evidence.json", payload)
    print(json.dumps({k: payload[k] for k in ("experiment_exit_code_file", "experiment_exit_line", "restore_lines", "gpu3_after", "own_holders_after", "experiment_or_worker_processes_remaining")}, indent=2))
    return 0


def main(argv=None, paths: Paths | None = None) -> int:
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu-precheck", action="store_true")
    g.add_argument("--gpu", action="store_true")
    g.add_argument("--record-wrapper-evidence", action="store_true")
    parser.add_argument("--confirm-gpu3-directed187", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--log-offset", type=int, default=None)
    parser.add_argument("--exit-file", type=Path, default=None)
    args = parser.parse_args(argv)
    paths = paths or Paths()
    if args.cpu_precheck:
        if args.confirm_gpu3_directed187:
            return refuse(paths, "gpu confirmation flag invalid with --cpu-precheck")
        return run_cpu_precheck(paths)
    if args.record_wrapper_evidence:
        if not args.run_id or args.log_offset is None or args.exit_file is None:
            parser.error("--record-wrapper-evidence needs --run-id --log-offset --exit-file")
        return record_wrapper_evidence(paths, args.run_id, args.log_offset, args.exit_file)
    if not args.confirm_gpu3_directed187:
        return refuse(paths, "refusing --gpu without --confirm-gpu3-directed187")
    try:
        check_gpu3_env_or_raise()
    except AuthError as exc:
        return refuse(paths, str(exc))
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        return refuse(paths, f"gpu identity check failed: {exc}")
    run_id = args.run_id or _dt.datetime.now(_dt.timezone.utc).strftime("run%Y%m%dT%H%M%SZ")
    try:
        return run_gpu(paths, run_id)
    except AuthError as exc:
        return refuse(paths, str(exc), {"run_id": run_id})


if __name__ == "__main__":
    raise SystemExit(main())
