"""Lightweight on-policy snapshot writer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SNAP_ROOT = ROOT / "outputs/gate3_fold0_closedloop/on_policy_snapshots"


def _jpeg(path: Path, image) -> None:
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, format="JPEG", quality=95)


def dump_query_snapshot(arm_name: str, chain_id: str, subtask_idx: int, t_phys: int, obs, decision) -> dict:
    folder = SNAP_ROOT / arm_name
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{chain_id}_s{subtask_idx}_t{t_phys}"
    token_path = None
    if obs.flower_valid_token_mean is not None:
        token = np.asarray(obs.flower_valid_token_mean, dtype=np.float16).reshape(-1)
        if token.shape != (1024,):
            raise RuntimeError(f"token dim {token.shape}")
        token_path = folder / f"{stem}_token_fp16.npy"
        np.save(token_path, token)
    static_path = gripper_path = None
    if obs.rgb_static is not None:
        static_path = folder / f"{stem}_static.jpg"
        _jpeg(static_path, obs.rgb_static)
    if obs.rgb_gripper is not None:
        gripper_path = folder / f"{stem}_gripper.jpg"
        _jpeg(gripper_path, obs.rgb_gripper)
    meta = {
        "chain_id": chain_id,
        "subtask_idx": subtask_idx,
        "t_phys": t_phys,
        "detector_score": obs.detector_score,
        "arm": decision.arm,
        "kind": decision.kind,
        "priority": decision.priority,
        "scores": decision.scores,
        "legal_arms": list(decision.legal_arms),
        "interventions_used": decision.interventions_used,
        "repairs_used": decision.repairs_used,
        "token_fp16": None if token_path is None else token_path.name,
        "rgb_static_jpeg": None if static_path is None else static_path.name,
        "rgb_gripper_jpeg": None if gripper_path is None else gripper_path.name,
        "lang_cur": obs.lang_cur,
        "lang_next": obs.lang_next,
    }
    meta_path = folder / f"{stem}.json"
    meta_path.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
    return meta
