"""V2 public completion features: shared visual terms + parsed lang_text + low-dim interactions.

Reads strictly from the public whitelist (feat, feat0, feat_prev, has_prev_boundary_delta,
robot_obs, robot_obs_0, actions, t, lang_text). Ignores all privileged columns.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from skill_handoff_3d.completion_features import (
    ACTION_DIM,
    CHUNK,
    EP_LEN,
    PRIVILEGED_KEYS,
    _as_actions,
    _as_feat,
    _as_robot,
    linear_scores,
)

FEATURE_VERSION_V2 = "public-v2"
ZERO_NORM_EPS = 1e-12

LANG_ATTR_NAMES = (
    "fam_close_drawer",
    "fam_open_drawer",
    "fam_move_slider",
    "fam_push_into_drawer",
    "fam_place",
    "fam_rotate",
    "fam_push",
    "fam_lift",
    "fam_stack",
    "fam_unstack",
    "fam_toggle_light",
    "color_red",
    "color_blue",
    "color_pink",
    "dir_left",
    "dir_right",
    "loc_drawer",
    "loc_slider",
    "loc_table_default",
    "dev_led",
    "dev_lightbulb",
    "state_turn_on",
    "state_turn_off",
)

DERIVED_SCALAR_NAMES = (
    "norm_feat_t",
    "norm_feat_delta0",
    "cos_feat_t_feat0",
    "norm_feat_deltaprev",
    "cos_feat_t_featprev",
    "norm_robot_delta0",
    "norm_ee_pos_delta0",
    "norm_action_mean_trans",
    "norm_action_last_trans",
    "norm_action_std",
)


def parse_public_lang(lang_text: str) -> np.ndarray:
    """Deterministic attribute parser operating strictly on public lang_text."""
    text = str(lang_text or "").strip().lower()
    if not text:
        raise RuntimeError("public lang_text is empty")
    fam_close_drawer = ("close" in text) and ("drawer" in text)
    fam_open_drawer = ("open" in text) and ("drawer" in text)
    fam_move_slider = "sliding door" in text
    fam_push_into_drawer = ("slide" in text) and ("drawer" in text)
    fam_place = ("store" in text) and ("grasped block" in text)
    fam_rotate = "rotate" in text
    fam_push = ("push" in text) and ("block" in text) and (not fam_move_slider) and ("handle" not in text)
    fam_lift = (("lift" in text) or ("take" in text)) and ("block" in text) and (not fam_rotate)
    fam_unstack = ("remove" in text) and ("stacked" in text)
    fam_stack = ("stack" in text) and (not fam_unstack)
    fam_toggle_light = ("led" in text) or ("light bulb" in text)
    fams = [
        fam_close_drawer,
        fam_open_drawer,
        fam_move_slider,
        fam_push_into_drawer,
        fam_place,
        fam_rotate,
        fam_push,
        fam_lift,
        fam_stack,
        fam_unstack,
        fam_toggle_light,
    ]
    if sum(int(x) for x in fams) != 1:
        raise RuntimeError(f"lang_text did not map to exactly one action family: {lang_text!r} -> {fams}")

    color_red = "red" in text
    color_blue = "blue" in text
    color_pink = "pink" in text
    dir_left = "left" in text
    dir_right = "right" in text
    loc_drawer = "drawer" in text
    loc_slider = "sliding" in text
    loc_table_default = fam_lift and (not loc_drawer) and (not loc_slider)
    dev_led = "led" in text
    dev_lightbulb = "light bulb" in text
    state_turn_on = "turn on" in text
    state_turn_off = "turn off" in text

    values = [
        *fams,
        color_red,
        color_blue,
        color_pink,
        dir_left,
        dir_right,
        loc_drawer,
        loc_slider,
        loc_table_default,
        dev_led,
        dev_lightbulb,
        state_turn_on,
        state_turn_off,
    ]
    return np.asarray([1.0 if v else 0.0 for v in values], dtype=np.float64)


def _safe_norm(vec: np.ndarray) -> float:
    return float(np.linalg.norm(vec))


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= ZERO_NORM_EPS or nb <= ZERO_NORM_EPS:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def extract_v2_blocks(record: dict) -> dict:
    """Extract visual, low-dim, and parsed-lang blocks strictly from public whitelist."""
    feat = _as_feat(record["feat"]).astype(np.float64, copy=False)
    feat0 = _as_feat(record["feat0"]).astype(np.float64, copy=False)
    if feat.shape != feat0.shape:
        raise RuntimeError(f"feat_0 shape {feat0.shape} != feat_t shape {feat.shape}")
    has_prev = bool(record.get("has_prev_boundary_delta"))
    if has_prev:
        prev = _as_feat(record["feat_prev"]).astype(np.float64, copy=False)
        if prev.shape != feat.shape:
            raise RuntimeError("previous boundary feat shape drifted")
        delta_prev = feat - prev
        norm_deltaprev = _safe_norm(delta_prev)
        cos_t_prev = _safe_cos(feat, prev)
    else:
        delta_prev = np.zeros_like(feat)
        norm_deltaprev = 0.0
        cos_t_prev = 0.0

    delta0 = feat - feat0
    robot = _as_robot(record["robot_obs"])
    robot0 = _as_robot(record["robot_obs_0"])
    if robot.shape != robot0.shape:
        raise RuntimeError("robot_obs_0 shape drifted")
    robot_delta0 = robot - robot0

    actions = _as_actions(record["actions"])
    step_t = int(record["t"])
    if step_t <= 0:
        raise RuntimeError(f"boundary t must be positive, got {step_t}")

    a_mean = actions.mean(axis=0)
    a_std = actions.std(axis=0)
    a_last = actions[-1]
    gripper = actions[:, -1]
    gripper_stats = np.asarray(
        [
            float(gripper.mean()),
            float(gripper[-1]),
            float(np.mean(gripper > 0.0)),
            float(np.sum(gripper > 0.0)),
            float(np.sum(gripper < 0.0)),
        ],
        dtype=np.float64,
    )
    time_stats = np.asarray([step_t / float(EP_LEN), float(step_t)], dtype=np.float64)

    derived = np.asarray(
        [
            _safe_norm(feat),
            _safe_norm(delta0),
            _safe_cos(feat, feat0),
            norm_deltaprev,
            cos_t_prev,
            _safe_norm(robot_delta0),
            _safe_norm(robot_delta0[:3]) if robot_delta0.shape[0] >= 3 else 0.0,
            _safe_norm(a_mean[:3]),
            _safe_norm(a_last[:3]),
            _safe_norm(a_std),
        ],
        dtype=np.float64,
    )

    visual = np.ascontiguousarray(np.concatenate([feat, delta0, delta_prev]), dtype=np.float64)
    low_dim = np.ascontiguousarray(
        np.concatenate(
            [
                np.asarray([1.0 if has_prev else 0.0], dtype=np.float64),
                robot,
                robot_delta0,
                a_mean,
                a_std,
                a_last,
                gripper_stats,
                time_stats,
                derived,
            ]
        ),
        dtype=np.float64,
    )
    lang_vec = parse_public_lang(record["lang_text"])
    for name, arr in (("visual", visual), ("low_dim", low_dim), ("lang_vec", lang_vec)):
        if not np.isfinite(arr).all():
            raise RuntimeError(f"V2 block {name} is not finite")
    return {"visual": visual, "low_dim": low_dim, "lang_vec": lang_vec}


def low_dim_names(robot_dim: int) -> list:
    names = ["has_prev_boundary_delta"]
    names += [f"robot_obs_t[{i}]" for i in range(robot_dim)]
    names += [f"robot_delta0[{i}]" for i in range(robot_dim)]
    for stat in ("mean", "std", "last"):
        names += [f"action_{stat}[{i}]" for i in range(ACTION_DIM)]
    names += [
        "gripper_mean",
        "gripper_last",
        "gripper_frac_open",
        "gripper_n_open",
        "gripper_n_close",
        "t_over_360",
        "t",
    ]
    names += list(DERIVED_SCALAR_NAMES)
    return names


def v2_feature_vector(record: dict, mode: str) -> np.ndarray:
    blocks = extract_v2_blocks(record)
    if mode == "v2_main_effects":
        vec = np.concatenate([blocks["visual"], blocks["low_dim"], blocks["lang_vec"]])
    elif mode == "v2_lang_interaction":
        inter = np.outer(blocks["lang_vec"], blocks["low_dim"]).reshape(-1)
        vec = np.concatenate([blocks["visual"], blocks["low_dim"], blocks["lang_vec"], inter])
    elif mode == "v2_low_lang":
        vec = np.concatenate([blocks["low_dim"], blocks["lang_vec"]])
    else:
        raise RuntimeError(f"unknown V2 feature mode: {mode}")
    return np.ascontiguousarray(vec, dtype=np.float64)


def v2_feature_names(feat_dim: int, robot_dim: int, mode: str) -> list:
    vis_names = (
        [f"feat_t[{i}]" for i in range(feat_dim)]
        + [f"feat_delta0[{i}]" for i in range(feat_dim)]
        + [f"feat_deltaprev[{i}]" for i in range(feat_dim)]
    )
    low_names = low_dim_names(robot_dim)
    lang_names = list(LANG_ATTR_NAMES)
    if mode == "v2_main_effects":
        return vis_names + low_names + lang_names
    if mode == "v2_lang_interaction":
        inter_names = [f"{ln}*{dn}" for ln in lang_names for dn in low_names]
        return vis_names + low_names + lang_names + inter_names
    if mode == "v2_low_lang":
        return low_names + lang_names
    raise RuntimeError(f"unknown V2 feature mode: {mode}")


def v2_privileged_invariance(records: Iterable[dict], mode: str, score_fn=None) -> dict:
    """Deleting or shuffling privileged columns must leave V2 vectors and scores bit-exact."""
    base_vecs, del_vecs, shuf_vecs = [], [], []
    rng = np.random.default_rng(0)
    for record in records:
        orig = dict(record)
        for key in PRIVILEGED_KEYS:
            if key not in orig:
                orig[key] = 0 if key == "y" else (False if key == "oracle" else {"marker": key})
        base_vecs.append(v2_feature_vector(orig, mode))
        deleted = dict(orig)
        for key in PRIVILEGED_KEYS:
            deleted.pop(key, None)
        del_vecs.append(v2_feature_vector(deleted, mode))
        shuffled = dict(orig)
        shuffled["oracle"] = 1 - int(bool(orig.get("oracle")))
        shuffled["scene_obs"] = rng.normal(size=24).tolist()
        shuffled["events"] = {"achieved_tasks": ["fake"], "gripper": 99}
        shuffled["physics"] = {"warmStartingFactor": 0.0}
        shuffled["contacts"] = [{"body_name": "shuffled"}]
        shuffled["privileged"] = {"scene_obs_sha256": "0" * 64}
        shuffled["y"] = 1 - int(orig.get("y", 0))
        shuf_vecs.append(v2_feature_vector(shuffled, mode))
    base = np.stack(base_vecs)
    d_arr = np.stack(del_vecs)
    s_arr = np.stack(shuf_vecs)
    vec_diff = float(max(np.max(np.abs(base - d_arr)), np.max(np.abs(base - s_arr))))
    score_diff = 0.0
    if score_fn is not None:
        sb = score_fn(base)
        sd = score_fn(d_arr)
        ss = score_fn(s_arr)
        score_diff = float(max(np.max(np.abs(sb - sd)), np.max(np.abs(sb - ss))))
    return {
        "n": int(len(base_vecs)),
        "mode": mode,
        "vector_max_abs_diff": vec_diff,
        "score_max_abs_diff": score_diff,
        "max_abs_diff": float(max(vec_diff, score_diff)),
        "passed": bool(vec_diff == 0.0 and score_diff == 0.0),
    }
