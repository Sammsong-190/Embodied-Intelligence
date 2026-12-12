"""Public completion features and the locked segment metrics.

The vector reads only the whitelist. Oracle, scene state, events, physics, and
contacts may sit on the same record; they are not inputs.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Iterable

import numpy as np

FEATURE_VERSION = "public-v1"
EP_LEN = 360
ACTION_DIM = 7
CHUNK = 10
PRIVILEGED_KEYS = (
    "oracle",
    "scene_obs",
    "events",
    "physics",
    "contacts",
    "privileged",
    "achieved_tasks",
    "y",
    "oracle_steps",
    "intra_success_reverted",
)


def pack_array(array, dtype) -> dict:
    raw = np.ascontiguousarray(array, dtype=dtype)
    blob = raw.tobytes()
    return {
        "dtype": np.dtype(dtype).name,
        "shape": [int(dim) for dim in raw.shape],
        "sha256": hashlib.sha256(blob).hexdigest(),
        "b64": base64.b64encode(blob).decode("ascii"),
    }


def unpack_array(payload) -> np.ndarray:
    raw = base64.b64decode(payload["b64"].encode("ascii"))
    array = np.frombuffer(raw, dtype=np.dtype(payload["dtype"])).copy().reshape(payload["shape"])
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(array.tobytes()).hexdigest()
    if digest != payload["sha256"]:
        raise RuntimeError("packed array bytes do not match the stored hash")
    return array


def feature_names(feat_dim: int, robot_dim: int) -> list:
    names = [f"feat_t[{i}]" for i in range(feat_dim)]
    names += [f"feat_delta0[{i}]" for i in range(feat_dim)]
    names.append("has_prev_boundary_delta")
    names += [f"feat_deltaprev[{i}]" for i in range(feat_dim)]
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
    return names


def _as_feat(value) -> np.ndarray:
    array = unpack_array(value) if isinstance(value, dict) else np.asarray(value)
    array = np.ascontiguousarray(array, dtype=np.float32).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise RuntimeError("feat vector is empty or not finite")
    return array


def _as_robot(value) -> np.ndarray:
    array = unpack_array(value) if isinstance(value, dict) else np.asarray(value)
    array = np.ascontiguousarray(array, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise RuntimeError("robot_obs is empty or not finite")
    return array


def _as_actions(value) -> np.ndarray:
    array = unpack_array(value) if isinstance(value, dict) else np.asarray(value)
    array = np.ascontiguousarray(array, dtype=np.float64).reshape(CHUNK, ACTION_DIM)
    if not np.isfinite(array).all():
        raise RuntimeError("action chunk is not finite")
    return array


def public_feature_vector(record: dict) -> np.ndarray:
    """Build one boundary vector. Keys outside the whitelist are ignored."""
    feat = _as_feat(record["feat"])
    feat0 = _as_feat(record["feat0"])
    if feat.shape != feat0.shape:
        raise RuntimeError(f"feat_0 shape {feat0.shape} != feat_t shape {feat.shape}")
    has_prev = bool(record.get("has_prev_boundary_delta"))
    if has_prev:
        prev = _as_feat(record["feat_prev"])
        if prev.shape != feat.shape:
            raise RuntimeError("previous boundary feat shape drifted")
        delta_prev = feat - prev
    else:
        delta_prev = np.zeros_like(feat)
    robot = _as_robot(record["robot_obs"])
    robot0 = _as_robot(record["robot_obs_0"])
    if robot.shape != robot0.shape:
        raise RuntimeError("robot_obs_0 shape drifted")
    actions = _as_actions(record["actions"])
    step_t = int(record["t"])
    if step_t <= 0:
        raise RuntimeError(f"boundary t must be positive, got {step_t}")
    mean = actions.mean(axis=0)
    std = actions.std(axis=0)
    last = actions[-1]
    gripper = actions[:, -1]
    pieces = [
        feat.astype(np.float64, copy=False),
        (feat - feat0).astype(np.float64, copy=False),
        np.asarray([1.0 if has_prev else 0.0], dtype=np.float64),
        delta_prev.astype(np.float64, copy=False),
        robot,
        robot - robot0,
        mean,
        std,
        last,
        np.asarray(
            [
                float(gripper.mean()),
                float(gripper[-1]),
                float(np.mean(gripper > 0.0)),
                float(np.sum(gripper > 0.0)),
                float(np.sum(gripper < 0.0)),
            ],
            dtype=np.float64,
        ),
        np.asarray([step_t / float(EP_LEN), float(step_t)], dtype=np.float64),
    ]
    vector = np.concatenate(pieces)
    vector = np.ascontiguousarray(vector, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise RuntimeError("public feature vector is not finite")
    return vector


def whitelist_document(feat_dim: int, robot_dim: int) -> dict:
    return {
        "feature_version": FEATURE_VERSION,
        "description": (
            "Runtime-public inputs only. Offline labels live in labels.json. "
            "The first K=10 boundary of a subtask has no previous-boundary delta; "
            "has_prev_boundary_delta is 0 and that block is zeros. feat_0 is rebuilt "
            "when the source instruction changes."
        ),
        "fields": [
            "feat_t float32 valid-token mean",
            "feat_t - feat_0",
            "has_prev_boundary_delta",
            "feat_t - feat_{t-10} (zeros when the flag is 0)",
            "robot_obs_t",
            "robot_obs_t - robot_obs_0",
            "mean/std/last of the 10 env commands that just finished",
            "gripper mean, last, fraction open, n_open, n_close",
            "t/360 and t",
        ],
        "excluded": list(PRIVILEGED_KEYS),
        "names": feature_names(feat_dim, robot_dim),
        "feat_dim": int(feat_dim),
        "robot_dim": int(robot_dim),
    }


def linear_scores(vectors: np.ndarray, mean, scale, coef, intercept) -> np.ndarray:
    mean = np.ascontiguousarray(mean, dtype=np.float64).reshape(-1)
    scale = np.ascontiguousarray(scale, dtype=np.float64).reshape(-1)
    coef = np.ascontiguousarray(coef, dtype=np.float64).reshape(-1)
    safe = np.array(scale, dtype=np.float64, copy=True)
    safe[safe == 0.0] = 1.0
    scaled = (np.ascontiguousarray(vectors, dtype=np.float64) - mean) / safe
    return scaled @ coef + np.float64(intercept)


def privileged_invariance(records: Iterable[dict], mean, scale, coef, intercept) -> dict:
    """Deleting or shuffling privileged columns must not change the vector or score."""
    base_vectors = []
    deleted_vectors = []
    shuffled_vectors = []
    for record in records:
        original = dict(record)
        for key in PRIVILEGED_KEYS:
            if key not in original:
                if key == "y":
                    original[key] = 0
                elif key == "oracle":
                    original[key] = False
                else:
                    original[key] = {"marker": key, "value": 123}
        base_vectors.append(public_feature_vector(original))
        deleted = dict(original)
        for key in PRIVILEGED_KEYS:
            deleted.pop(key, None)
        deleted_vectors.append(public_feature_vector(deleted))
        shuffled = dict(original)
        shuffled["oracle"] = 1 - int(bool(original.get("oracle")))
        shuffled["scene_obs"] = np.random.default_rng(0).normal(size=24).tolist()
        shuffled["events"] = {"achieved_tasks": ["not-a-real-task"], "gripper": 99}
        shuffled["physics"] = {"engine": {"warmStartingFactor": 0.0}}
        shuffled["contacts"] = [{"body_name": "shuffled"}]
        shuffled["privileged"] = {"scene_obs_sha256": "0" * 64}
        shuffled["y"] = 1 - int(original.get("y", 0))
        shuffled_vectors.append(public_feature_vector(shuffled))
    base = np.stack(base_vectors)
    deleted_diff = float(np.max(np.abs(base - np.stack(deleted_vectors))))
    shuffled_diff = float(np.max(np.abs(base - np.stack(shuffled_vectors))))
    base_scores = linear_scores(base, mean, scale, coef, intercept)
    deleted_scores = linear_scores(np.stack(deleted_vectors), mean, scale, coef, intercept)
    shuffled_scores = linear_scores(np.stack(shuffled_vectors), mean, scale, coef, intercept)
    score_deleted = float(np.max(np.abs(base_scores - deleted_scores))) if len(base_scores) else 0.0
    score_shuffled = float(np.max(np.abs(base_scores - shuffled_scores))) if len(base_scores) else 0.0
    vector_diff = float(max(deleted_diff, shuffled_diff))
    score_diff = float(max(score_deleted, score_shuffled))
    return {
        "n": int(len(base_vectors)),
        "vector_max_abs_diff": vector_diff,
        "score_max_abs_diff": score_diff,
        "max_abs_diff": float(max(vector_diff, score_diff)),
        "passed": bool(vector_diff == 0.0 and score_diff == 0.0),
    }


def segment_sample_weights(groups: list) -> np.ndarray:
    """Each subtask segment has total weight 1. Each of its boundaries has weight 1/N_s."""
    weights = np.zeros(sum(len(group) for group in groups), dtype=np.float64)
    cursor = 0
    for group in groups:
        count = len(group)
        if count < 1:
            raise RuntimeError("empty segment")
        weights[cursor : cursor + count] = 1.0 / float(count)
        cursor += count
    return weights


def weighted_mean_scale(values: np.ndarray, weights: np.ndarray):
    weights = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    values = np.ascontiguousarray(values, dtype=np.float64)
    total = float(weights.sum())
    if total <= 0.0 or len(weights) != len(values):
        raise RuntimeError("sample weights do not match the rows")
    mean = (weights[:, None] * values).sum(axis=0) / total
    var = (weights[:, None] * (values - mean) ** 2).sum(axis=0) / total
    scale = np.sqrt(var)
    scale[scale == 0.0] = 1.0
    return (
        np.ascontiguousarray(mean, dtype=np.float64),
        np.ascontiguousarray(scale, dtype=np.float64),
        np.ascontiguousarray(var, dtype=np.float64),
    )


def _percentile(values, fraction: float):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    rank = max(0, int(np.ceil(fraction * len(ordered))) - 1)
    return float(ordered[min(rank, len(ordered) - 1)])


def _median(values):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float(0.5 * (ordered[mid - 1] + ordered[mid]))


def first_trigger(boundaries: list, tau: float, streak: int):
    run = 0
    for row in boundaries:
        if float(row["score"]) >= float(tau):
            run += 1
        else:
            run = 0
        if run >= int(streak):
            return row
    return None


def score_segments(segments: list, tau: float, streak: int) -> dict:
    """Segment metrics. The observation window is the boundaries through t_b2."""
    false_numer = 0
    false_denom = 0
    recall_numer = 0
    recall_denom = 0
    delays = []
    untriggered = 0
    early_miss = 0
    reversion_segments = 0
    reversion_false = 0
    intra_only = 0
    truncated_360 = 0
    for segment in segments:
        boundaries = list(segment["boundaries"])
        positives = [row for row in boundaries if int(row["y"]) == 1]
        negatives = [row for row in boundaries if int(row["y"]) == 0]
        t_b1 = positives[0]["t"] if positives else None
        reverted = any(
            int(earlier["y"]) == 1 and int(later["y"]) == 0 and int(later["t"]) > int(earlier["t"])
            for earlier in boundaries
            for later in boundaries
        )
        if reverted:
            reversion_segments += 1
        if segment.get("intra_only"):
            intra_only += 1
        if segment.get("truncated_360"):
            truncated_360 += 1
        if negatives:
            false_denom += 1
        if positives:
            recall_denom += 1
        trigger = first_trigger(boundaries, tau, streak)
        if trigger is None:
            if positives:
                untriggered += 1
            continue
        if int(trigger["y"]) == 0:
            false_numer += 1
            if any(int(row["y"]) == 1 and int(row["t"]) < int(trigger["t"]) for row in boundaries):
                reversion_false += 1
            if positives and int(trigger["t"]) < int(t_b1):
                early_miss += 1
        elif positives:
            recall_numer += 1
            delays.append(int(trigger["t"]) - int(t_b1))
    return {
        "tau": float(tau),
        "m": int(streak),
        "false_switch_numer": false_numer,
        "false_switch_denom": false_denom,
        "false_switch_rate": (false_numer / false_denom) if false_denom else None,
        "recall_numer": recall_numer,
        "recall_denom": recall_denom,
        "recall_rate": (recall_numer / recall_denom) if recall_denom else None,
        "delay_median": _median(delays),
        "delay_p90": _percentile(delays, 0.90),
        "delay_n": len(delays),
        "untriggered": untriggered,
        "early_false_then_positive": early_miss,
        "reversion_segments": reversion_segments,
        "reversion_false_triggers": reversion_false,
        "intra_chunk_only_segments": intra_only,
        "truncated_360": truncated_360,
        "n_segments": len(segments),
        "window": "boundaries from t=10 through t_b2; a segment is scored once, at its first trigger",
    }


def select_C(losses: dict) -> dict:
    """Equal-weight segment log-loss. Ties keep the smaller C."""
    ordered = sorted((float(loss), float(C)) for C, loss in losses.items())
    best_loss, best_C = ordered[0]
    return {"C": best_C, "oof_log_loss": best_loss, "grid": {str(key): float(value) for key, value in losses.items()}}


def _band(metrics: dict, false_limit: float) -> bool:
    false_rate = metrics["false_switch_rate"]
    recall = metrics["recall_rate"]
    if false_rate is None or recall is None:
        return False
    return float(false_rate) <= float(false_limit) and float(recall) >= 0.80


def select_operating_point(candidates: list) -> dict:
    """Primary band first. m=1 wins over m=2 when both qualify. Then recall, false rate, higher tau."""

    def sort_key(item):
        return (
            -float(item["recall_rate"]),
            float(item["false_switch_rate"]),
            -float(item["tau"]),
        )

    def pool(limit):
        return [item for item in candidates if _band(item, limit)]

    primary = pool(0.05)
    secondary = pool(0.10)
    if any(int(item["m"]) == 1 for item in primary):
        chosen = sorted((item for item in primary if int(item["m"]) == 1), key=sort_key)[0]
        tier = "primary"
    elif primary:
        chosen = sorted(primary, key=sort_key)[0]
        tier = "primary"
    elif any(int(item["m"]) == 1 for item in secondary):
        chosen = sorted((item for item in secondary if int(item["m"]) == 1), key=sort_key)[0]
        tier = "secondary"
    elif secondary:
        chosen = sorted(secondary, key=sort_key)[0]
        tier = "secondary"
    else:
        viable = [
            item for item in candidates if item["recall_rate"] is not None and item["false_switch_rate"] is not None
        ]
        if not viable:
            raise RuntimeError("operating-point grid is empty")
        ones = [item for item in viable if int(item["m"]) == 1]
        chosen = sorted(ones or viable, key=sort_key)[0]
        tier = "below_secondary"
    return {"tier": tier, "selected": chosen}


def iter_tau():
    value = 0.01
    while value < 0.999:
        yield round(value, 2)
        value = round(value + 0.01, 2)


def self_check_metrics() -> dict:
    """Lock the segment arithmetic on a hand-built batch. No environment is opened."""
    segments = [
        {
            "boundaries": [
                {"t": 10, "y": 0, "score": 0.10},
                {"t": 20, "y": 1, "score": 0.90},
            ],
            "intra_only": False,
            "truncated_360": False,
        },
        {
            "boundaries": [
                {"t": 10, "y": 0, "score": 0.95},
                {"t": 20, "y": 0, "score": 0.10},
                {"t": 360, "y": 0, "score": 0.10},
            ],
            "intra_only": False,
            "truncated_360": False,
        },
        {
            "boundaries": [
                {"t": 10, "y": 0, "score": 0.99},
                {"t": 30, "y": 1, "score": 0.99},
            ],
            "intra_only": False,
            "truncated_360": False,
        },
        {
            "boundaries": [{"t": 10, "y": 0, "score": 0.20}, {"t": 360, "y": 0, "score": 0.20}],
            "intra_only": True,
            "truncated_360": False,
        },
        {
            "boundaries": [{"t": 20, "y": 1, "score": 0.10}, {"t": 30, "y": 0, "score": 0.99}],
            "intra_only": False,
            "truncated_360": False,
        },
    ]
    scored = score_segments(segments, 0.50, 1)
    expected = {
        "false_switch_numer": 3,
        "false_switch_denom": 5,
        "recall_numer": 1,
        "recall_denom": 3,
        "untriggered": 0,
        "early_false_then_positive": 1,
        "reversion_false_triggers": 1,
        "intra_chunk_only_segments": 1,
        "delay_n": 1,
        "delay_median": 0.0,
    }
    mismatches = {key: (scored[key], value) for key, value in expected.items() if scored[key] != value}
    if mismatches:
        raise RuntimeError(f"segment metric self-check failed: {mismatches}")
    both = [
        {"m": 1, "tau": 0.40, "false_switch_rate": 0.04, "recall_rate": 0.81},
        {"m": 2, "tau": 0.20, "false_switch_rate": 0.01, "recall_rate": 0.95},
        {"m": 1, "tau": 0.80, "false_switch_rate": 0.04, "recall_rate": 0.81},
        {"m": 1, "tau": 0.40, "false_switch_rate": 0.02, "recall_rate": 0.90},
    ]
    picked = select_operating_point(both)
    if picked["tier"] != "primary" or int(picked["selected"]["m"]) != 1 or float(picked["selected"]["tau"]) != 0.40:
        raise RuntimeError(f"primary m=1 tie break failed: {picked}")
    if abs(float(picked["selected"]["recall_rate"]) - 0.90) > 0.0:
        raise RuntimeError("higher recall did not win inside m=1")
    tied = [
        {"m": 1, "tau": 0.20, "false_switch_rate": 0.04, "recall_rate": 0.90},
        {"m": 1, "tau": 0.70, "false_switch_rate": 0.04, "recall_rate": 0.90},
    ]
    picked = select_operating_point(tied)
    if float(picked["selected"]["tau"]) != 0.70:
        raise RuntimeError(f"higher tau did not win the tie: {picked}")
    secondary = [
        {"m": 1, "tau": 0.30, "false_switch_rate": 0.09, "recall_rate": 0.80},
        {"m": 2, "tau": 0.70, "false_switch_rate": 0.08, "recall_rate": 0.99},
    ]
    picked = select_operating_point(secondary)
    if picked["tier"] != "secondary" or int(picked["selected"]["m"]) != 1:
        raise RuntimeError(f"secondary m=1 preference failed: {picked}")
    only_m2 = [
        {"m": 1, "tau": 0.20, "false_switch_rate": 0.20, "recall_rate": 0.90},
        {"m": 2, "tau": 0.40, "false_switch_rate": 0.03, "recall_rate": 0.85},
    ]
    picked = select_operating_point(only_m2)
    if picked["tier"] != "primary" or int(picked["selected"]["m"]) != 2:
        raise RuntimeError(f"primary m=2 was not selected when m=1 missed the band: {picked}")
    losses = select_C({1.0: 0.2, 0.01: 0.2, 10.0: 0.5})
    if losses["C"] != 0.01:
        raise RuntimeError(f"smaller C did not win the log-loss tie: {losses}")
    weights = segment_sample_weights([[0, 1], [0]])
    if not np.array_equal(weights, np.asarray([0.5, 0.5, 1.0])):
        raise RuntimeError(f"segment weights drifted: {weights}")
    return {"passed": True, "false_switch_rate": scored["false_switch_rate"], "recall_rate": scored["recall_rate"]}
