"""Public spatial RGB grid features (8x8x3 static, 4x4x3 gripper) and directional/color scalars.

Reads strictly from public camera frames and public whitelist fields.
Normalization: uint8 RGB -> float32 / 255.0, exact integer-block mean:
  - rgb_static (200x200x3) -> 8x8 blocks of 25x25 -> float32[192]
  - rgb_gripper (84x84x3) -> 4x4 blocks of 21x21 -> float32[48]
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

from skill_handoff_3d.completion_features import PRIVILEGED_KEYS, pack_array, unpack_array
from skill_handoff_3d.completion_features_v2 import (
    LANG_ATTR_NAMES,
    ZERO_NORM_EPS,
    extract_v2_blocks,
)

SPATIAL_FEATURE_VERSION = "public-v2-spatial-v1"
STATIC_GRID_SHAPE = (8, 8, 3)
GRIPPER_GRID_SHAPE = (4, 4, 3)
STATIC_DIM = 192
GRIPPER_DIM = 48
SPATIAL_GRID_TOTAL_DIM = (STATIC_DIM + GRIPPER_DIM) * 3  # abs + delta0 + deltaprev = 720

# Indices in LANG_ATTR_NAMES for action family (0..10) and direction (14..15) -> 13 dims
FAM_DIR_INDICES = tuple(list(range(11)) + [14, 15])

SPATIAL_SCALAR_NAMES = (
    "static_lr_diff_r_d0",
    "static_lr_diff_g_d0",
    "static_lr_diff_b_d0",
    "static_lr_abs_energy_d0",
    "static_xcom_abs_d0",
    "static_ycom_abs_d0",
    "static_max_cell_l2_d0",
    "static_mean_cell_l2_d0",
    "static_max_cell_l2_dp",
    "static_mean_cell_l2_dp",
    "gripper_max_cell_l2_d0",
    "gripper_mean_cell_l2_d0",
    "gripper_mean_cell_l2_dp",
    "red_xcom_d0",
    "red_ycom_d0",
    "red_mass_d0",
    "red_max_d0",
    "blue_xcom_d0",
    "blue_ycom_d0",
    "blue_mass_d0",
    "blue_max_d0",
    "pink_xcom_d0",
    "pink_ycom_d0",
    "pink_mass_d0",
    "pink_max_d0",
    "green_max_t",
    "green_max_d0",
    "green_sum_t",
    "green_sum_d0",
    "yellow_max_t",
    "yellow_max_d0",
    "yellow_sum_t",
    "yellow_sum_d0",
    "green_max_dp",
    "yellow_max_dp",
)

_XS = np.linspace(-1.0, 1.0, 8, dtype=np.float64)[None, :]
_YS = np.linspace(-1.0, 1.0, 8, dtype=np.float64)[:, None]


def compute_static_grid(rgb_static: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_static)
    if arr.shape != (200, 200, 3) or arr.dtype != np.uint8:
        raise RuntimeError(f"unexpected rgb_static shape/dtype: {arr.shape} {arr.dtype}")
    norm = arr.astype(np.float32) / np.float32(255.0)
    grid = norm.reshape(8, 25, 8, 25, 3).mean(axis=(1, 3), dtype=np.float32)
    out = np.ascontiguousarray(grid.reshape(-1), dtype=np.float32)
    if out.shape != (STATIC_DIM,) or not np.isfinite(out).all():
        raise RuntimeError("static spatial grid invalid")
    return out


def compute_gripper_grid(rgb_gripper: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_gripper)
    if arr.shape != (84, 84, 3) or arr.dtype != np.uint8:
        raise RuntimeError(f"unexpected rgb_gripper shape/dtype: {arr.shape} {arr.dtype}")
    norm = arr.astype(np.float32) / np.float32(255.0)
    grid = norm.reshape(4, 21, 4, 21, 3).mean(axis=(1, 3), dtype=np.float32)
    out = np.ascontiguousarray(grid.reshape(-1), dtype=np.float32)
    if out.shape != (GRIPPER_DIM,) or not np.isfinite(out).all():
        raise RuntimeError("gripper spatial grid invalid")
    return out


def grid_sha256(grid: np.ndarray) -> str:
    arr = np.ascontiguousarray(grid, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _as_grid(value, expected_dim: int) -> np.ndarray:
    arr = unpack_array(value) if isinstance(value, dict) else np.asarray(value)
    arr = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if arr.shape != (expected_dim,) or not np.isfinite(arr).all():
        raise RuntimeError(f"spatial grid invalid: shape={arr.shape}, expected={expected_dim}")
    return arr


def _color_maps(grid_8x8x3: np.ndarray) -> dict:
    r = grid_8x8x3[:, :, 0]
    g = grid_8x8x3[:, :, 1]
    b = grid_8x8x3[:, :, 2]
    return {
        "red": np.maximum(0.0, r - 0.5 * (g + b)),
        "blue": np.maximum(0.0, b - 0.5 * (r + g)),
        "pink": np.maximum(0.0, 0.5 * (r + b) - g),
        "green": np.maximum(0.0, g - 0.5 * (r + b)),
        "yellow": np.maximum(0.0, 0.5 * (r + g) - b),
    }


def _com(weight_8x8: np.ndarray):
    total = float(weight_8x8.sum())
    if total <= ZERO_NORM_EPS:
        return 0.0, 0.0, 0.0
    x = float((weight_8x8 * _XS).sum() / total)
    y = float((weight_8x8 * _YS).sum() / total)
    return x, y, total


def compute_spatial_scalars(
    s_t: np.ndarray,
    s_0: np.ndarray,
    s_dp: np.ndarray,
    g_t: np.ndarray,
    g_0: np.ndarray,
    g_dp: np.ndarray,
    has_prev: bool,
) -> np.ndarray:
    st = s_t.astype(np.float64).reshape(STATIC_GRID_SHAPE)
    s0 = s_0.astype(np.float64).reshape(STATIC_GRID_SHAPE)
    sd0 = st - s0
    sdp = s_dp.astype(np.float64).reshape(STATIC_GRID_SHAPE) if has_prev else np.zeros(STATIC_GRID_SHAPE, dtype=np.float64)

    gt = g_t.astype(np.float64).reshape(GRIPPER_GRID_SHAPE)
    g0 = g_0.astype(np.float64).reshape(GRIPPER_GRID_SHAPE)
    gd0 = gt - g0
    gdp = g_dp.astype(np.float64).reshape(GRIPPER_GRID_SHAPE) if has_prev else np.zeros(GRIPPER_GRID_SHAPE, dtype=np.float64)

    lr_rgb = sd0[:, :4, :].mean(axis=(0, 1)) - sd0[:, 4:, :].mean(axis=(0, 1))
    cell_l2_d0 = np.linalg.norm(sd0, axis=-1)
    lr_abs = float(cell_l2_d0[:, :4].mean() - cell_l2_d0[:, 4:].mean())
    xcom_d0, ycom_d0, _ = _com(cell_l2_d0)

    cell_l2_dp = np.linalg.norm(sdp, axis=-1)
    g_l2_d0 = np.linalg.norm(gd0, axis=-1)
    g_l2_dp = np.linalg.norm(gdp, axis=-1)

    cm_t = _color_maps(st)
    cm_0 = _color_maps(s0)
    cm_prev = _color_maps(st - sdp) if has_prev else cm_t

    vals = [
        float(lr_rgb[0]),
        float(lr_rgb[1]),
        float(lr_rgb[2]),
        lr_abs,
        xcom_d0,
        ycom_d0,
        float(cell_l2_d0.max()),
        float(cell_l2_d0.mean()),
        float(cell_l2_dp.max()) if has_prev else 0.0,
        float(cell_l2_dp.mean()) if has_prev else 0.0,
        float(g_l2_d0.max()),
        float(g_l2_d0.mean()),
        float(g_l2_dp.mean()) if has_prev else 0.0,
    ]
    for cname in ("red", "blue", "pink"):
        xt, yt, mt = _com(cm_t[cname])
        x0, y0, m0 = _com(cm_0[cname])
        vals.extend([xt - x0, yt - y0, mt - m0, float((cm_t[cname] - cm_0[cname]).max())])

    for cname in ("green", "yellow"):
        mt = cm_t[cname]
        m0 = cm_0[cname]
        vals.extend(
            [
                float(mt.max()),
                float((mt - m0).max()),
                float(mt.sum()),
                float(mt.sum() - m0.sum()),
            ]
        )
    vals.append(float((cm_t["green"] - cm_prev["green"]).max()) if has_prev else 0.0)
    vals.append(float((cm_t["yellow"] - cm_prev["yellow"]).max()) if has_prev else 0.0)

    out = np.ascontiguousarray(vals, dtype=np.float64)
    if out.shape != (len(SPATIAL_SCALAR_NAMES),) or not np.isfinite(out).all():
        raise RuntimeError(f"spatial scalar vector invalid: {out.shape}")
    return out


def extract_spatial_blocks(record: dict) -> dict:
    base = extract_v2_blocks(record)
    has_prev = bool(record.get("has_prev_boundary_delta"))
    st = _as_grid(record["static_grid_t"], STATIC_DIM)
    s0 = _as_grid(record["static_grid_0"], STATIC_DIM)
    gt = _as_grid(record["gripper_grid_t"], GRIPPER_DIM)
    g0 = _as_grid(record["gripper_grid_0"], GRIPPER_DIM)
    if has_prev:
        sp = _as_grid(record["static_grid_prev"], STATIC_DIM)
        gp = _as_grid(record["gripper_grid_prev"], GRIPPER_DIM)
        s_dp = st - sp
        g_dp = gt - gp
    else:
        s_dp = np.zeros_like(st)
        g_dp = np.zeros_like(gt)

    s_d0 = st - s0
    g_d0 = gt - g0
    spatial_grid = np.ascontiguousarray(
        np.concatenate([st, s_d0, s_dp, gt, g_d0, g_dp]).astype(np.float64, copy=False),
        dtype=np.float64,
    )
    spatial_scalars = compute_spatial_scalars(st, s0, s_dp, gt, g0, g_dp, has_prev)
    low_dim_ext = np.ascontiguousarray(np.concatenate([base["low_dim"], spatial_scalars]), dtype=np.float64)
    lang_vec = base["lang_vec"]
    fam_dir_vec = np.ascontiguousarray(lang_vec[list(FAM_DIR_INDICES)], dtype=np.float64)
    return {
        "visual": base["visual"],
        "spatial_grid": spatial_grid,
        "low_dim": low_dim_ext,
        "lang_vec": lang_vec,
        "fam_dir_vec": fam_dir_vec,
    }


def spatial_shared_vector(record: dict) -> np.ndarray:
    b = extract_spatial_blocks(record)
    inter = np.outer(b["lang_vec"], b["low_dim"]).reshape(-1)
    return np.ascontiguousarray(
        np.concatenate([b["visual"], b["spatial_grid"], b["low_dim"], b["lang_vec"], inter]),
        dtype=np.float64,
    )


TARGET_COLOR_INDEX = {"red": 11, "blue": 12, "pink": 13}
V3_FAMILY_INDICES = tuple(range(11))
V3_DIRECTION_INDICES = (14, 15)


def _target_color_map(lang_vec: np.ndarray, grid: np.ndarray) -> np.ndarray:
    maps = _color_maps(grid)
    active = [name for name, idx in TARGET_COLOR_INDEX.items() if float(lang_vec[idx]) > 0.5]
    if len(active) > 1:
        raise RuntimeError(f"multiple target colors in lang vector: {active}")
    if not active:
        return np.zeros((8, 8), dtype=np.float64)
    return maps[active[0]]


def _target_color_summary(weight: np.ndarray) -> np.ndarray:
    x, y, mass = _com(weight)
    return np.asarray([x, y, mass], dtype=np.float64)


def compute_v3_target_scalars(
    static_t: np.ndarray,
    static_0: np.ndarray,
    static_prev: np.ndarray,
    lang_vec: np.ndarray,
    has_prev: bool,
) -> np.ndarray:
    st = np.asarray(static_t, dtype=np.float64).reshape(STATIC_GRID_SHAPE)
    s0 = np.asarray(static_0, dtype=np.float64).reshape(STATIC_GRID_SHAPE)
    sp = np.asarray(static_prev, dtype=np.float64).reshape(STATIC_GRID_SHAPE) if has_prev else st
    target_t = _target_color_map(lang_vec, st)
    target_0 = _target_color_map(lang_vec, s0)
    target_prev = _target_color_map(lang_vec, sp)

    cur = _target_color_summary(target_t)
    base = _target_color_summary(target_0)
    prev = _target_color_summary(target_prev)
    d0 = cur - base
    dp = cur - prev
    delta0 = target_t - target_0
    deltap = target_t - target_prev

    direction = float(lang_vec[V3_DIRECTION_INDICES[1]] - lang_vec[V3_DIRECTION_INDICES[0]])
    family = np.asarray(lang_vec[list(V3_FAMILY_INDICES)], dtype=np.float64)
    lr_cur = float(target_t[:, :4].sum() - target_t[:, 4:].sum())
    lr_d0 = float(delta0[:, :4].sum() - delta0[:, 4:].sum())
    lr_dp = float(deltap[:, :4].sum() - deltap[:, 4:].sum())
    pos_delta = np.maximum(delta0, 0.0)
    abs_delta = np.abs(delta0)
    vals = np.asarray(
        [
            *cur,
            *base,
            *d0,
            *dp,
            float(target_t.max()),
            float(target_t.mean()),
            float(delta0.max()),
            float(delta0.min()),
            float(abs_delta.mean()),
            float(pos_delta.sum()),
            lr_cur,
            lr_d0,
            lr_dp,
            direction * cur[0],
            direction * d0[0],
            direction * dp[0],
            direction * lr_cur,
            direction * lr_d0,
            direction * lr_dp,
            float(family[6] * direction * d0[0]),
            float(family[3] * direction * d0[0]),
            float(family[2] * direction * d0[0]),
        ],
        dtype=np.float64,
    )
    if not np.isfinite(vals).all():
        raise RuntimeError("V3 target spatial scalars are not finite")
    return vals


def spatial_v3_target_vector(record: dict) -> np.ndarray:
    b = extract_spatial_blocks(record)
    st = b["spatial_grid"][:STATIC_DIM]
    s0 = st - b["spatial_grid"][STATIC_DIM:2 * STATIC_DIM]
    sdp = b["spatial_grid"][2 * STATIC_DIM:3 * STATIC_DIM]
    sp = st - sdp
    has_prev = bool(record.get("has_prev_boundary_delta"))
    target = compute_v3_target_scalars(st, s0, sp, b["lang_vec"], has_prev)
    fam_dir = np.concatenate([b["lang_vec"][list(V3_FAMILY_INDICES)], b["lang_vec"][list(V3_DIRECTION_INDICES)]])
    target_inter = np.outer(fam_dir, target).reshape(-1)
    return np.ascontiguousarray(
        np.concatenate([
            b["visual"],
            b["spatial_grid"],
            b["low_dim"],
            b["lang_vec"],
            np.outer(b["lang_vec"], b["low_dim"]).reshape(-1),
            target,
            target_inter,
        ]),
        dtype=np.float64,
    )


def spatial_privileged_invariance(records: Iterable[dict], vector_fn, score_fn) -> dict:
    base_vecs, del_vecs, shuf_vecs = [], [], []
    rng = np.random.default_rng(0)
    for record in records:
        orig = dict(record)
        for key in PRIVILEGED_KEYS:
            if key not in orig:
                orig[key] = 0 if key == "y" else (False if key == "oracle" else {"marker": key})
        base_vecs.append(vector_fn(orig))
        deleted = dict(orig)
        for key in PRIVILEGED_KEYS:
            deleted.pop(key, None)
        del_vecs.append(vector_fn(deleted))
        shuffled = dict(orig)
        shuffled["oracle"] = 1 - int(bool(orig.get("oracle")))
        shuffled["scene_obs"] = rng.normal(size=24).tolist()
        shuffled["events"] = {"achieved_tasks": ["fake"], "gripper": 99}
        shuffled["physics"] = {"warmStartingFactor": 0.0}
        shuffled["contacts"] = [{"body_name": "shuffled"}]
        shuffled["privileged"] = {"scene_obs_sha256": "0" * 64}
        shuffled["y"] = 1 - int(orig.get("y", 0))
        shuf_vecs.append(vector_fn(shuffled))
    base = np.stack(base_vecs)
    d_arr = np.stack(del_vecs)
    s_arr = np.stack(shuf_vecs)
    vec_diff = float(max(np.max(np.abs(base - d_arr)), np.max(np.abs(base - s_arr))))
    sb = score_fn(base)
    sd = score_fn(d_arr)
    ss = score_fn(s_arr)
    score_diff = float(max(np.max(np.abs(sb - sd)), np.max(np.abs(sb - ss))))
    return {
        "n": int(len(base_vecs)),
        "vector_max_abs_diff": vec_diff,
        "score_max_abs_diff": score_diff,
        "max_abs_diff": float(max(vec_diff, score_diff)),
        "passed": bool(vec_diff == 0.0 and score_diff == 0.0),
    }
