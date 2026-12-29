"""CPU-only t0 inventory. No simulator, resampling, or feature extraction."""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from gate3_closedloop.isolation import load_fold_plan
from gate3_closedloop.models import CHAIN_DIR, load_universe

CAND = {"natural": ROOT / "outputs/gate1b_natural_100/candidates",
        "directed": ROOT / "outputs/gate1b_directed_187/candidates"}


def _has_state(data):
    if isinstance(data, dict):
        return bool({"scene_obs", "reset_state", "scene_b64"} & data.keys()) or any(
            _has_state(v) for v in data.values())
    return isinstance(data, list) and any(_has_state(v) for v in data)


def _read(path, digest=None):
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"missing or unsafe inventory path {path}")
    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError(f"chain hash changed: {path}")
    return json.loads(raw)


def _index(file, plan):
    records = _read(CHAIN_DIR.parent / file)["chains"]
    by_id = {r["chain_id"]: r for r in records}
    if sorted(by_id) != plan["union_ids"] or len(records) != len(by_id):
        raise RuntimeError(f"Train-287 membership mismatch: {file}")
    return by_id


def probe():
    plan = load_fold_plan()
    universe = load_universe(plan)
    summary = _index("summary.json", plan)
    digests = _index("chain_sha256_manifest.json", plan)
    goals = collections.defaultdict(set)
    for key in universe["keys_871"]:
        r = universe["candidates"][key]
        goals[r["chain_id"]].add((r["subtask_index"], r["t_phys"]))
    block_count = commands = states = boot_hash = boot_b64 = steps = 0
    last = {}
    hits = set()
    for cid in plan["union_ids"]:
        chain = _read(CHAIN_DIR / (cid + ".json"), digests[cid]["sha256"])
        if chain["chain_id"] != cid or chain["sealed"] is not True or chain["worker_exit"] != 0:
            raise RuntimeError("invalid historical chain")
        boot = chain["boot"]
        boot_hash += int(bool(boot.get("privileged", {}).get("scene_obs_sha256")))
        boot_b64 += int(bool(boot.get("scene_b64")))
        elapsed = 0
        for i, sub in enumerate(chain["subtasks"]):
            if (i != sub["index"] or sub["t_phys"] != summary[cid]["subtasks"][i]["t_phys"]
                    or sub["t_phys"] != 10 * len(sub["blocks"])):
                raise RuntimeError("invalid subtask clock")
            for j, block in enumerate(sub["blocks"], 1):
                if block["t_phys"] != j * 10:
                    raise RuntimeError("missing boundary")
                block_count += 1
                states += int(_has_state(block))
                bits = block["command_bits"]
                checksum = hashlib.sha256(json.dumps(bits, separators=(",", ":")).encode()).hexdigest()
                if (checksum != block["command_bits_sha256"] or len(bits) != 10
                        or not all(len(cmd) == 7 for cmd in bits)):
                    raise RuntimeError("command bits invalid")
                commands += 1
                if (i, j * 10) in goals.get(cid, ()):
                    if not all(len(block["rgb_" + view + "_sha256"]) == 64 for view in ("static", "gripper")):
                        raise RuntimeError("missing camera hash")
                    hits.add(f"{cid}_s{i}_t{j * 10}")
                    last[cid] = elapsed + j * 10
            elapsed += sub["t_phys"]
        if elapsed != chain["env_steps"] or elapsed != summary[cid]["env_steps"]:
            raise RuntimeError("unverified chain length")
        steps += elapsed
    if hits != set(universe["keys_871"]) or set(last) != set(goals):
        raise RuntimeError("missing t0 coverage")
    found = dict.fromkeys(CAND, 0)
    total = dict.fromkeys(CAND, 0)
    for key in universe["ordered_keys"]:
        row = universe["candidates"][key]
        if key != "{chain_id}_s{subtask_index}_t{t_phys}".format(**row):
            raise RuntimeError("invalid candidate key")
        side = "natural" if row["in_natural"] else "directed"
        candidate = _read(CAND[side] / (key + ".json"))
        if candidate["chain_id"] != row["chain_id"]:
            raise RuntimeError("candidate mismatch")
        total[side] += 1
        found[side] += int(_has_state(candidate))
    n = len(hits)
    need = sum(last.values())
    if states or any(found.values()):
        raise RuntimeError("state availability changed, review replay assumptions")
    return {
        "gate1a_chains": len(summary), "gate1a_blocks": block_count, "gate1a_steps": steps,
        "gate1a_blocks_with_scene_obs_or_reset_state": states,
        "gate1a_blocks_with_command_bits": commands, "gate1a_boot_scene_obs_sha256": boot_hash,
        "gate1a_boot_scene_b64": boot_b64, "candidate_json": total,
        "candidate_json_with_scene_obs_or_reset_state": found,
        "per_candidate_reset_state_available": False, "simulator_started": False,
        "shortest_lossless_path": (
            "boot precedes reset. Use the train manifest and _official_state, then sealed float32 "
            "command_bits in order, once per target chain through its last t0. Render at the targets, "
            "verify both raw RGB SHA-256 values before saving lossless PNG. Encode the current language "
            "once per t0, retaining fp32 means and a derived fp16 cache. Do not sample actions or use "
            "post-peek images. Additional verification frames and setup are excluded from step counts."),
        "estimated_replay": dict(chains=len(last), candidates=n, steps=need, physics_only=need-n,
                                 target_renders=n, encodes=n, skipped_steps=steps-need,
                                 raw_rgb_bytes=n*(200**2+84**2)*3, fp16_bytes=n*1024*2,
                                 fp32_bytes=n*1024*4),
    }


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, sort_keys=True))
