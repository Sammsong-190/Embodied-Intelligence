"""Lossless public frames and fp16 token already returned by the FLOWER forward."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SNAP_ROOT = ROOT / "outputs/gate3_fold0_closedloop/on_policy_snapshots"


def dump_query_snapshot(arm_name, chain_id, subtask_idx, t_phys, obs, decision):
    folder = SNAP_ROOT / arm_name
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{chain_id}_s{subtask_idx}_t{t_phys}"
    token = np.asarray(obs.flower_valid_token_mean)
    if token.shape != (1024,) or token.dtype != np.float16 or not np.isfinite(token).all():
        raise RuntimeError("invalid fp16 token")
    token_path = folder / f"{stem}_token_fp16.npy"
    np.save(token_path, token, allow_pickle=False)
    meta = dict(chain_id=chain_id, subtask_idx=subtask_idx, t_phys=t_phys,
                detector_score=obs.detector_score, token_fp16=token_path.name,
                task=obs.task_name, lang_cur=obs.lang_cur, lang_next=obs.lang_next,
                remaining_steps=obs.remaining_steps, stalled=obs.is_stalled,
                interventions_before=obs.interventions_used, repairs_before=obs.repairs_used,
                **vars(decision))
    for camera, shape in (("static", (200, 200, 3)), ("gripper", (84, 84, 3))):
        arr = np.asarray(getattr(obs, "rgb_" + camera))
        if arr.dtype != np.uint8 or arr.shape != shape:
            raise RuntimeError(f"invalid {camera} image")
        path = folder / f"{stem}_{camera}.png"
        Image.fromarray(arr).save(path, compress_level=1)
        meta["rgb_" + camera + "_png"] = path.name
        meta["rgb_" + camera + "_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
    path = folder / f"{stem}.json"
    path.write_text(json.dumps(meta, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return path


def verify_snapshot(path, block):
    meta = json.loads(path.read_text())
    token = np.load(path.parent / meta["token_fp16"], allow_pickle=False)
    if token.dtype != np.float16 or token.shape != (1024,) or not np.isfinite(token).all():
        raise RuntimeError("snapshot token round trip")
    for cam in ("static", "gripper"):
        key = "rgb_" + cam
        with Image.open(path.parent / meta[key + "_png"]) as img:
            if hashlib.sha256(np.asarray(img).tobytes()).hexdigest() != block[key + "_sha256"]:
                raise RuntimeError("snapshot camera round trip")
