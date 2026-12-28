"""Read-only probe of archived t0 visual state. Does not launch the simulator."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHAIN_DIR = ROOT / "outputs/gate1a_287/chains"
NAT_CAND = ROOT / "outputs/gate1b_natural_100/candidates"
DIR_CAND = ROOT / "outputs/gate1b_directed_187/candidates"
NAT_PEEK = ROOT / "outputs/gate1b_natural_100/peek_obs"
DIR_PEEK = ROOT / "outputs/gate1b_directed_187/peek_obs"


def _has_key(obj, name) -> bool:
    if isinstance(obj, dict):
        if name in obj:
            return True
        return any(_has_key(v, name) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_key(v, name) for v in obj)
    return False


def probe() -> dict:
    chains = sorted(CHAIN_DIR.glob("*.json"))
    block_scene = 0
    boot_scene_meta = 0
    boot_scene_b64 = 0
    n_blocks = 0
    command_bits_blocks = 0
    for path in chains:
        rec = json.loads(path.read_text(encoding="utf-8"))
        boot = rec.get("boot") or {}
        privileged = boot.get("privileged") or {}
        if "scene_obs_sha256" in privileged:
            boot_scene_meta += 1
        if boot.get("scene_b64"):
            boot_scene_b64 += 1
        for sub in rec.get("subtasks") or []:
            for block in sub.get("blocks") or []:
                n_blocks += 1
                if "scene_obs" in block or "reset_state" in block:
                    block_scene += 1
                if block.get("command_bits"):
                    command_bits_blocks += 1
    cand_scene = {"natural": 0, "directed": 0}
    cand_n = {"natural": 0, "directed": 0}
    for label, folder in (("natural", NAT_CAND), ("directed", DIR_CAND)):
        for path in folder.glob("*.json"):
            cand_n[label] += 1
            rec = json.loads(path.read_text(encoding="utf-8"))
            if _has_key(rec, "scene_obs") or _has_key(rec, "reset_state"):
                cand_scene[label] += 1
    return {
        "gate1a_chains": len(chains),
        "gate1a_blocks": n_blocks,
        "gate1a_blocks_with_scene_obs_or_reset_state": block_scene,
        "gate1a_blocks_with_command_bits": command_bits_blocks,
        "gate1a_boot_scene_obs_sha256": boot_scene_meta,
        "gate1a_boot_scene_b64": boot_scene_b64,
        "scene_obs_storage": "chain-start boot metadata and scene_b64 only; not stored on each t0 block",
        "candidate_json": cand_n,
        "candidate_json_with_scene_obs_or_reset_state": cand_scene,
        "peek_return_npz": {
            "natural": len(list(NAT_PEEK.glob("*_return.npz"))),
            "directed": len(list(DIR_PEEK.glob("*_return.npz"))),
            "contents": "I_peek/I_return grids and valid_token_mean after the peek maneuver, not the no-peek t0 frame",
        },
        "per_candidate_reset_state_available": False,
        "shortest_lossless_path": (
            "Restore each Train-287 chain from the official manifest initial condition, "
            "replay sealed Gate 1A command_bits once per chain, and at each of the 871 main-support "
            "t0 boundaries save dual-view RGB plus one FLOWER encode of flower_valid_token_mean. "
            "Peek npz files cannot replace this t0 dump."
        ),
        "estimated_replay": {
            "chains": 287,
            "candidates": 871,
            "basis": "Gate 1A archived mean env_steps 465 and 4-worker elapsed 10254 s; command-bit replay avoids resampling but still renders and encodes",
            "wall_clock_order": "about 1.5 to 3 hours on GPU 3 with 4 Mesa workers, not under 10 minutes",
            "storage_order": "tokens about 1.8 MB fp16; dual JPEG-95 views on the order of tens of MB",
        },
        "simulator_started": False,
    }


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, sort_keys=True))
