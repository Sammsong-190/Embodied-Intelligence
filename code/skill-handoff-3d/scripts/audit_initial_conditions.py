#!/usr/bin/env python3
"""Check 24 Gate-Dev chains against the official generator after key reordering.

Does not rewrite outputs/manifests. The generator runs in a child process so
its process pool does not fork a torch-initialized parent.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

from skill_handoff_3d.initial_condition import (
    OFFICIAL_KEY_ORDER,
    rebuild_initial_condition,
)

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TMPDIR", "/home/songhaoxuan/.tmp")

PROJECT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
MANIFEST = PROJECT / "outputs" / "manifests" / "gate_dev.json"
PICKLE_PATH = PROJECT / "outputs" / "audits" / "generator_sequences_1000.pkl"
OUT = PROJECT / "outputs" / "audits" / "initial_condition_order.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_id(initial_condition, sequence) -> str:
    payload = {"initial_condition": initial_condition, "sequence": list(sequence)}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def generate_official_sequences(destination: Path) -> None:
    sys.path.insert(0, str(PROJECT / "scripts"))
    from make_calvin_manifest import import_official_generator

    get_sequences, _tasks, _valid_task, _meta = import_official_generator()
    if "torch" in sys.modules:
        raise RuntimeError("generator child imported torch")
    sequences = get_sequences(1000)
    if len(sequences) != 1000:
        raise RuntimeError(f"expected 1000 sequences, got {len(sequences)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(sequences, handle, protocol=4)


def compare() -> None:
    before = sha256_file(MANIFEST)
    if not PICKLE_PATH.is_file():
        subprocess.check_call(
            [sys.executable, str(Path(__file__).resolve()), "--generate", str(PICKLE_PATH)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    after_generate = sha256_file(MANIFEST)
    with PICKLE_PATH.open("rb") as handle:
        sequences = pickle.load(handle)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_id = {}
    for condition, sequence in sequences:
        if list(condition.keys()) != OFFICIAL_KEY_ORDER:
            raise RuntimeError(f"generator key order is {list(condition.keys())}")
        by_id[content_id(condition, sequence)] = (condition, sequence)

    sys.path.insert(0, "/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
    from flower.evaluation.utils import get_env_state_for_initial_condition
    import numpy as np

    reference_ids = manifest["script2_reference_chain_ids"]
    if len(reference_ids) != 24:
        raise RuntimeError(f"expected 24 reference chains, found {len(reference_ids)}")
    manifest_by_id = {record["chain_id"]: record for record in manifest["chains"]}
    rows = []
    for chain_id in reference_ids:
        record = manifest_by_id[chain_id]
        live_condition, live_sequence = by_id[chain_id]
        rebuilt = rebuild_initial_condition(record["initial_condition"])
        if list(live_sequence) != list(record["sequence"]):
            raise RuntimeError(f"sequence mismatch for {chain_id}")
        robot_live, scene_live = get_env_state_for_initial_condition(live_condition)
        robot_rebuilt, scene_rebuilt = get_env_state_for_initial_condition(rebuilt)
        robot_equal = bool(np.array_equal(robot_rebuilt, robot_live))
        scene_equal = bool(np.array_equal(scene_rebuilt, scene_live))
        rows.append(
            {
                "chain_id": chain_id,
                "generator_key_order": list(live_condition.keys()),
                "rebuilt_key_order": list(rebuilt.keys()),
                "robot_obs_equal": robot_equal,
                "scene_obs_equal": scene_equal,
                "robot_obs_len": int(len(robot_live)),
                "scene_obs_len": int(len(scene_live)),
            }
        )
    after = sha256_file(MANIFEST)
    report = {
        "manifest": str(MANIFEST),
        "manifest_sha256_before": before,
        "manifest_sha256_after_generate": after_generate,
        "manifest_sha256_after": after,
        "manifest_unchanged": before == after_generate == after,
        "n_reference": len(rows),
        "robot_obs_equal_count": sum(row["robot_obs_equal"] for row in rows),
        "scene_obs_equal_count": sum(row["scene_obs_equal"] for row in rows),
        "all_equal": all(row["robot_obs_equal"] and row["scene_obs_equal"] for row in rows),
        "chains": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "chains"}, indent=2))
    if not report["manifest_unchanged"] or not report["all_equal"]:
        raise SystemExit(1)


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--generate":
        generate_official_sequences(Path(sys.argv[2]))
        return
    compare()


if __name__ == "__main__":
    main()
