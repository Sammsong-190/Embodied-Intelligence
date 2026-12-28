"""Online no-peek records isomorphic to Gate 2 FeaturePipeline('nopeek')."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import gate2_offline_selector as g2  # noqa: E402

W = 2
EPS_TCP = 0.020
EPS_VIS = 0.040
MIN_T_STALL = 30


def public_block(block: dict, feature_t: int, first: bool) -> dict:
    out = {key: block[key] for key in g2.BLOCK_FIELDS}
    out["t_phys"] = int(feature_t)
    out["t_det"] = int(feature_t)
    if first:
        for key in g2.NULLABLE_BLOCK_FIELDS:
            out[key] = None
    return out


def build_feature_record(task_name, subtask_idx, is_last, blocks_public) -> dict:
    if not blocks_public:
        raise RuntimeError("empty online prefix")
    t0 = int(blocks_public[-1]["t_phys"])
    rec = {
        "task_name": task_name,
        "subtask_index": int(subtask_idx),
        "is_last_subtask": bool(is_last),
        "t_phys": t0,
        "prefix_blocks": blocks_public,
    }
    g2.validate_record(rec, "nopeek")
    return rec


def stall_flag(blocks_public: list) -> bool:
    if not blocks_public:
        return False
    t_phys = int(blocks_public[-1]["t_phys"])
    if t_phys < MIN_T_STALL or len(blocks_public) < W:
        return False
    window = blocks_public[-W:]
    for block in window:
        tcp = block.get("delta_tcp_pos_prev_m")
        tcp_n = 0.0 if tcp is None else float(np.linalg.norm(np.asarray(tcp, dtype=np.float64)))
        vis = float(block.get("static_grid_l1_prev") or 0.0) + float(block.get("gripper_grid_l1_prev") or 0.0)
        if not (tcp_n <= EPS_TCP and vis <= EPS_VIS):
            return False
    return True
