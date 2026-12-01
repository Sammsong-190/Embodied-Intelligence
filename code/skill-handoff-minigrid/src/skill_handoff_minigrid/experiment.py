"""Equal-budget boundary samples versus random legal samples."""

from __future__ import annotations

import csv
import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .encoding import read_cell
from .env import (
    FORWARD,
    LEFT,
    PICKUP,
    RIGHT,
    TOGGLE,
    evaluate_action,
    facing_obj,
    failure_mode,
    legal_locomotion,
    make_env,
    path_to_face,
    pose_of,
)
from .rules import history_rule_success, infer_carrying, mask_history, rule_failure_probability, single_frame_success

PROTOCOL_SEED = 20261130
N_TRAIN = 60
N_TEST = 120
N_OOD = 60
EXTRA_CAP = 120
COVERAGE = 0.8
N_BOOT = 2000
MIN_FAILURES_TO_CLAIM = 8
EPSILON = 0.15
P_WRONG_KEY = 0.45
NAV_STEPS = 48
TRAIN_COLORS = ("red", "green", "blue")
OOD_DOOR = "yellow"
OOD_LEFT = "yellow"
OOD_RIGHT = "grey"
STARTS = (
    (4, 5),
    (3, 5),
    (5, 5),
    (4, 4),
    (3, 4),
    (5, 4),
    (2, 5),
    (6, 5),
    (2, 4),
    (6, 4),
)
SKILLS = ("pickup", "unlock")


def feature_names() -> list:
    names = [
        "front_is_target_key",
        "front_is_locked_target_door",
        "front_is_empty",
    ]
    names += [f"dir_{i}" for i in range(4)]
    names += ["door_visible", "door_color_matches_target"]
    names += ["door_state_open", "door_state_closed", "door_state_locked"]
    names += [
        "carry_cell_empty",
        "tracker_holds_target_key",
        "tracker_holds_other",
        "tracker_empty",
        "skill_unlock",
    ]
    return names


def build_protocol(probe: dict) -> dict:
    return {
        "name": "boundary_vs_random_v1",
        "written_before_fit": True,
        "seed": PROTOCOL_SEED,
        "train_episodes": N_TRAIN,
        "test_episodes": N_TEST,
        "ood_episodes": N_OOD,
        "train_episode_ids": [i for i in range(N_TRAIN)],
        "test_episode_ids": [10000 + i for i in range(N_TEST)],
        "ood_episode_ids": [20000 + i for i in range(N_OOD)],
        "train_colors": list(TRAIN_COLORS),
        "ood_attribute_combination": {
            "door_color": OOD_DOOR,
            "left_key": OOD_LEFT,
            "right_key": OOD_RIGHT,
            "note": "yellow and grey do not appear in the train or in-distribution test layouts",
        },
        "behavior_policy": {
            "name": "noisy_shortest_path_v1",
            "epsilon": EPSILON,
            "epsilon_action_set": [LEFT, RIGHT, FORWARD],
            "p_choose_wrong_key": P_WRONG_KEY,
            "navigation_step_cap": NAV_STEPS,
            "locomotion": "left, right, and forward into a non-blocking cell",
            "skill_attempts": "exactly one pickup of the designated key, then exactly one toggle of the door",
            "episode_rng": "numpy Generator seeded by 20261130 + episode_id * 17 + 3",
        },
        "branch_actions": "left, right, and forward only when the front cell does not block",
        "boundary": {"steps_before_handoff": [1, 2, 3], "extra_locomotion": [0, 1, 2], "repeats_if_extra": 2},
        "random_branches_per_skill_per_train_episode": 15,
        "extra_cap_per_skill": EXTRA_CAP,
        "match_rule": "same added sample count and same added failure count per skill; shrink to the smaller pool; do not invent labels",
        "coverage": COVERAGE,
        "coverage_rule": "release the lowest predicted failure probability; ceil(0.8*n); ties broken by episode id then copy index",
        "primary_endpoint": "unweighted mean of the two skills' failure rates at 80% release coverage",
        "advantage_rule": (
            "Boundary is better only if its primary failure rate is lower. "
            "The data support that advantage only if the episode-clustered 95% CI of "
            "(boundary - random) is entirely below 0 and each skill has at least "
            f"{MIN_FAILURES_TO_CLAIM} decisive test failures."
        ),
        "min_test_failures_per_skill_to_claim": MIN_FAILURES_TO_CLAIM,
        "n_bootstrap": N_BOOT,
        "already_satisfied": "excluded from training labels and from scored test metrics; counted separately",
        "classifier": {
            "class": "sklearn.linear_model.LogisticRegression",
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 2000,
            "random_state": 0,
            "class_weight": None,
            "positive_class": "failure",
            "separate_model_per_skill": True,
            "same_hyperparameters_for_boundary_random_and_base": True,
        },
        "features": feature_names(),
        "feature_note": (
            "Carrying cells are masked in the current frame and in every history frame. "
            "Tracker bits come only from those masked frames plus the agent's own actions. "
            "The history rule is a separate non-learned reference, not a training label."
        ),
        "groups": "every branch keeps its parent episode id and stays in that episode's split",
        "encoding": {
            "front_index": probe["front_index"],
            "carry_index": probe["carry_index"],
            "locked_state_measured": probe["locked_state_measured"],
            "empty_encoding": probe["empty_encoding"],
        },
        "actions": {"left": LEFT, "right": RIGHT, "forward": FORWARD, "pickup": PICKUP, "toggle": TOGGLE},
        "retune_after_results": False,
    }


def _layout(index: int, episode_id: int, ood: bool) -> dict:
    if ood:
        door, left, right = OOD_DOOR, OOD_LEFT, OOD_RIGHT
    else:
        door = TRAIN_COLORS[index % 3]
        distractors = [c for c in TRAIN_COLORS if c != door]
        distractor = distractors[(index // 3) % len(distractors)]
        if (index // 6) % 2 == 0:
            left, right = door, distractor
        else:
            left, right = distractor, door
    start = STARTS[index % len(STARTS)]
    return {
        "mode": "room",
        "width": 9,
        "height": 7,
        "view": 3,
        "door_color": door,
        "door_pos": [4, 1],
        "door_locked": True,
        "door_open": False,
        "keys": [{"color": left, "pos": [1, 1]}, {"color": right, "pos": [7, 1]}],
        "balls": [],
        "agent_pos": [int(start[0]), int(start[1])],
        "agent_dir": int(index % 4),
        "carrying": None,
        "mission": "open the locked door",
        "seed": 0,
        "episode_id": int(episode_id),
    }


def _push(env, history):
    obs = env.gen_obs()
    history.append(
        {
            "image": obs["image"].copy(),
            "direction": int(obs["direction"]),
            "mission": str(obs["mission"]),
            "action": None,
        }
    )


def replay(layout, actions):
    env = make_env(layout)
    history = []
    _push(env, history)
    for action in actions:
        history[-1]["action"] = int(action)
        env.step(int(action))
        _push(env, history)
    return env, history


def go_near(env, act, rng, obj_xy, epsilon: float) -> bool:
    for _ in range(NAV_STEPS):
        if facing_obj(env, obj_xy):
            return True
        path = path_to_face(env, obj_xy)
        if not path:
            return False
        action = int(path[0])
        if rng.random() < epsilon:
            action = int(rng.choice((LEFT, RIGHT, FORWARD)))
        act(action)
    return facing_obj(env, obj_xy)


def run_policy_episode(layout, rng, epsilon=EPSILON, p_wrong=P_WRONG_KEY) -> dict:
    env = make_env(layout)
    actions = []

    def act(action):
        actions.append(int(action))
        env.step(int(action))

    door_color = layout["door_color"]
    match = next(key for key in layout["keys"] if key["color"] == door_color)
    wrong = next(key for key in layout["keys"] if key["color"] != door_color)
    target = wrong if rng.random() < p_wrong else match
    reached_key = go_near(env, act, rng, target["pos"], epsilon)
    pickup_pose = list(pose_of(env))
    pickup_index = len(actions)
    act(PICKUP)
    reached_door = go_near(env, act, rng, layout["door_pos"], epsilon)
    unlock_pose = list(pose_of(env))
    unlock_index = len(actions)
    act(TOGGLE)
    return {
        "episode_id": int(layout["episode_id"]),
        "layout": layout,
        "actions": actions,
        "pickup_index": int(pickup_index),
        "unlock_index": int(unlock_index),
        "pickup_target": target["color"],
        "door_color": door_color,
        "reached_key": bool(reached_key),
        "reached_door": bool(reached_door),
        "pickup_pose": pickup_pose,
        "unlock_pose": unlock_pose,
        "chose_wrong_key": target["color"] != door_color,
    }


def _episode_rng(episode_id: int):
    return np.random.default_rng(PROTOCOL_SEED + int(episode_id) * 17 + 3)


def featurize(history, skill: str, target_color: str, probe: dict) -> np.ndarray:
    masked = mask_history(history, probe)
    current = masked[-1]["image"]
    front = read_cell(current, probe["front_index"])
    carry = read_cell(current, probe["carry_index"])
    key_idx = int(probe["object_to_idx"]["key"])
    door_idx = int(probe["object_to_idx"]["door"])
    empty = [int(v) for v in probe["empty_encoding"]]
    color = int(probe["color_to_idx"][target_color])
    locked = int(probe["locked_state_measured"])
    open_state = int(probe["state_to_idx"]["open"])
    closed_state = int(probe["state_to_idx"]["closed"])
    front_key = front[0] == key_idx and front[1] == color
    front_door = front[0] == door_idx and front[1] == color and front[2] == locked
    front_empty = front[0] == empty[0] and front[1] == empty[1] and front[2] == empty[2]
    direction = int(masked[-1]["direction"])
    door_visible = 0
    door_match = 0
    door_state = [0, 0, 0]
    for x in range(current.shape[0]):
        for y in range(current.shape[1]):
            cell = current[x, y]
            if int(cell[0]) != door_idx:
                continue
            door_visible = 1
            door_match = int(int(cell[1]) == color)
            state = int(cell[2])
            if state == open_state:
                door_state[0] = 1
            elif state == closed_state:
                door_state[1] = 1
            elif state == locked:
                door_state[2] = 1
            break
        if door_visible:
            break
    carrying = infer_carrying(masked, probe)
    holds_target = carrying == (key_idx, color)
    holds_other = carrying is not None and not holds_target
    tracker_empty = carrying is None
    carry_empty = carry == empty
    values = [
        float(front_key),
        float(front_door),
        float(front_empty),
        float(direction == 0),
        float(direction == 1),
        float(direction == 2),
        float(direction == 3),
        float(door_visible),
        float(door_match),
        float(door_state[0]),
        float(door_state[1]),
        float(door_state[2]),
        float(carry_empty),
        float(holds_target),
        float(holds_other),
        float(tracker_empty),
        float(skill == "unlock"),
    ]
    names = feature_names()
    if len(values) != len(names):
        raise RuntimeError(f"feature length {len(values)} != {len(names)}")
    return np.asarray(values, dtype=np.float64)


def _sample_from_state(env, history, skill, target, episode_id, source, sample_index, probe):
    action = PICKUP if skill == "pickup" else TOGGLE
    result = evaluate_action(env, action, skill, target)
    if result["already_satisfied"]:
        return None
    mode = failure_mode(env, skill, target, result)
    masked_current = mask_history(history, probe)[-1]["image"]
    single = single_frame_success(masked_current, skill, target, probe)
    history_ok = history_rule_success(history, skill, target, probe)
    return {
        "episode_id": int(episode_id),
        "skill": skill,
        "source": source,
        "sample_index": int(sample_index),
        "target_color": target,
        "y": 1 if result["failure"] else 0,
        "mode": mode,
        "x": featurize(history, skill, target, probe),
        "p_single": rule_failure_probability(single),
        "p_history": rule_failure_probability(history_ok),
    }


def samples_at_attempts(episode, source, probe, index_start=0):
    decisive = []
    already = []
    specs = (
        ("pickup", episode["pickup_index"], episode["pickup_target"], episode["pickup_pose"]),
        ("unlock", episode["unlock_index"], episode["door_color"], episode["unlock_pose"]),
    )
    next_index = index_start
    for skill, action_index, target, expected_pose in specs:
        env, history = replay(episode["layout"], episode["actions"][:action_index])
        if list(pose_of(env)) != list(expected_pose):
            raise RuntimeError(
                f"replay pose {pose_of(env)} != recorded {expected_pose} for episode {episode['episode_id']} {skill}"
            )
        sample = _sample_from_state(
            env, history, skill, target, episode["episode_id"], source, next_index, probe
        )
        next_index += 1
        if sample is None:
            already.append({"episode_id": episode["episode_id"], "skill": skill, "mode": "already_satisfied"})
        else:
            decisive.append(sample)
    return decisive, already


def _extend(env, history, action):
    history[-1]["action"] = int(action)
    env.step(int(action))
    _push(env, history)


def boundary_samples(episode, probe, rng, index_start=0):
    samples = []
    skipped = 0
    next_index = index_start
    specs = (
        ("pickup", episode["pickup_index"], episode["pickup_target"]),
        ("unlock", episode["unlock_index"], episode["door_color"]),
    )
    for skill, action_index, target in specs:
        for k in (1, 2, 3):
            if action_index - k < 0:
                continue
            for extra_len in (0, 1, 2):
                repeats = 1 if extra_len == 0 else 2
                for _ in range(repeats):
                    env, history = replay(episode["layout"], episode["actions"][: action_index - k])
                    for _step in range(extra_len):
                        legal = legal_locomotion(env)
                        action = int(legal[int(rng.integers(0, len(legal)))])
                        _extend(env, history, action)
                    sample = _sample_from_state(
                        env,
                        history,
                        skill,
                        target,
                        episode["episode_id"],
                        "boundary",
                        next_index,
                        probe,
                    )
                    next_index += 1
                    if sample is None:
                        skipped += 1
                    else:
                        samples.append(sample)
    return samples, skipped


def random_samples(episode, probe, rng, index_start=0):
    samples = []
    skipped = 0
    next_index = index_start
    n_actions = len(episode["actions"])
    for skill in SKILLS:
        target = episode["pickup_target"] if skill == "pickup" else episode["door_color"]
        for _ in range(15):
            prefix_len = int(rng.integers(0, n_actions + 1))
            extra_len = int(rng.integers(0, 3))
            env, history = replay(episode["layout"], episode["actions"][:prefix_len])
            for _step in range(extra_len):
                legal = legal_locomotion(env)
                action = int(legal[int(rng.integers(0, len(legal)))])
                _extend(env, history, action)
            sample = _sample_from_state(
                env, history, skill, target, episode["episode_id"], "random", next_index, probe
            )
            next_index += 1
            if sample is None:
                skipped += 1
            else:
                samples.append(sample)
    return samples, skipped


def match_pools(boundary, random_pool, cap: int, seed: int):
    rng = np.random.default_rng(seed)

    def parts(pool):
        fails = [sample for sample in pool if sample["y"] == 1]
        oks = [sample for sample in pool if sample["y"] == 0]
        return fails, oks

    boundary_fail, boundary_ok = parts(boundary)
    random_fail, random_ok = parts(random_pool)
    n_fail = min(len(boundary_fail), len(random_fail))
    n_ok = min(len(boundary_ok), len(random_ok))
    # Recorded protocol: fill the cap with failures first. Once failures
    # cover the cap, successes that are still in the pool stay out of the
    # matched set. The saved metrics used this rule; do not retune it here.
    if n_fail + n_ok > cap:
        n_fail_used = min(n_fail, cap)
        n_ok_used = min(n_ok, cap - n_fail_used)
    else:
        n_fail_used, n_ok_used = n_fail, n_ok

    def take(items, n):
        if n <= 0:
            return []
        chosen = rng.choice(len(items), size=n, replace=False)
        return [items[int(i)] for i in chosen]

    return {
        "boundary": take(boundary_fail, n_fail_used) + take(boundary_ok, n_ok_used),
        "random": take(random_fail, n_fail_used) + take(random_ok, n_ok_used),
        "pool_boundary_n": len(boundary),
        "pool_boundary_failures": len(boundary_fail),
        "pool_random_n": len(random_pool),
        "pool_random_failures": len(random_fail),
        "matched_n": n_fail_used + n_ok_used,
        "matched_failures": n_fail_used,
        "matched_successes": n_ok_used,
    }


def fit_model(samples):
    ordered = sorted(samples, key=lambda sample: (sample["episode_id"], sample["source"], sample["sample_index"]))
    if not ordered:
        return {"kind": "empty", "n": 0, "n_failures": 0, "converged": False}
    y = np.asarray([sample["y"] for sample in ordered], dtype=int)
    n_fail = int(y.sum())
    if len(np.unique(y)) < 2:
        return {"kind": "constant", "p": float(y[0]), "n": int(len(y)), "n_failures": n_fail, "converged": True}
    x = np.stack([sample["x"] for sample in ordered])
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(x, y)
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    return {
        "kind": "lr",
        "clf": clf,
        "n": int(len(y)),
        "n_failures": n_fail,
        "converged": bool(converged),
        "n_iter": int(np.max(clf.n_iter_)),
    }


def predict_failure(model, samples) -> np.ndarray:
    if not samples:
        return np.zeros(0, dtype=np.float64)
    if model["kind"] == "empty":
        return np.full(len(samples), 0.5, dtype=np.float64)
    if model["kind"] == "constant":
        return np.full(len(samples), model["p"], dtype=np.float64)
    x = np.stack([sample["x"] for sample in samples])
    clf = model["clf"]
    proba = clf.predict_proba(x)
    classes = [int(c) for c in clf.classes_]
    if 1 not in classes:
        return np.zeros(len(samples), dtype=np.float64)
    return np.asarray(proba[:, classes.index(1)], dtype=np.float64)


def failure_rate_at_coverage(y, p, episode_ids, copy_ids, coverage=COVERAGE):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n = int(len(y))
    if n == 0:
        return {
            "n": 0,
            "n_failures": 0,
            "released_n": 0,
            "actual_coverage": None,
            "released_failures": 0,
            "failure_rate_at_coverage": None,
            "brier": None,
            "failure_auprc": None,
            "failure_auprc_note": "不可估计",
            "scores_constant": True,
        }
    order = np.lexsort((np.asarray(copy_ids), np.asarray(episode_ids), p))
    y_sorted = y[order]
    k = min(n, max(1, int(math.ceil(coverage * n - 1e-12))))
    released = y_sorted[:k]
    n_fail = int(y.sum())
    if n_fail == 0:
        auprc = None
        note = "不可估计"
    else:
        auprc = float(average_precision_score(y, p))
        note = "estimated"
    return {
        "n": n,
        "n_failures": n_fail,
        "released_n": int(k),
        "actual_coverage": float(k / n),
        "released_failures": int(released.sum()),
        "failure_rate_at_coverage": float(released.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "failure_auprc": auprc,
        "failure_auprc_note": note,
        "scores_constant": bool(np.unique(np.round(p, 6)).size == 1),
    }


def _attach(samples, key, probs):
    for sample, prob in zip(samples, probs):
        sample[key] = float(prob)


def _metric_row(split, skill, method, stats):
    row = {"split": split, "skill": skill, "method": method}
    row.update(stats)
    if row["failure_auprc"] is None:
        row["failure_auprc"] = "不可估计"
    return row


def _curve(y, p, episode_ids):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.lexsort((np.arange(len(y)), np.asarray(episode_ids), p))
    y_sorted = y[order]
    coverages = (np.arange(1, len(y) + 1) / len(y)).tolist()
    rates = (np.cumsum(y_sorted) / np.arange(1, len(y) + 1)).tolist()
    return coverages, rates


def _bootstrap(test_samples, n_boot=N_BOOT):
    by_skill = {skill: [sample for sample in test_samples if sample["skill"] == skill] for skill in SKILLS}
    episodes = sorted({sample["episode_id"] for sample in test_samples})
    indexed = {}
    for skill in SKILLS:
        indexed[skill] = {}
        for sample in by_skill[skill]:
            indexed[skill].setdefault(sample["episode_id"], []).append(sample)
    rng = np.random.default_rng(PROTOCOL_SEED + 99)
    diffs = []
    per_skill = {skill: [] for skill in SKILLS}
    for _ in range(n_boot):
        drawn = rng.choice(episodes, size=len(episodes), replace=True)
        macro_b = []
        macro_r = []
        usable = True
        for skill in SKILLS:
            y, pb, pr, eids, copies = [], [], [], [], []
            for copy_i, episode_id in enumerate(drawn):
                for sample in indexed[skill].get(int(episode_id), []):
                    y.append(sample["y"])
                    pb.append(sample["p_boundary"])
                    pr.append(sample["p_random"])
                    eids.append(int(episode_id))
                    copies.append(copy_i)
            if not y:
                usable = False
                break
            rate_b = failure_rate_at_coverage(y, pb, eids, copies)["failure_rate_at_coverage"]
            rate_r = failure_rate_at_coverage(y, pr, eids, copies)["failure_rate_at_coverage"]
            per_skill[skill].append(rate_b - rate_r)
            macro_b.append(rate_b)
            macro_r.append(rate_r)
        if usable:
            diffs.append(float(np.mean(macro_b) - np.mean(macro_r)))
    diffs = np.asarray(diffs, dtype=float)
    lo, hi = (None, None) if len(diffs) == 0 else [float(v) for v in np.quantile(diffs, [0.025, 0.975])]
    out = {
        "n_bootstrap_used": int(len(diffs)),
        "macro_boundary_minus_random_mean": None if len(diffs) == 0 else float(diffs.mean()),
        "macro_ci95": [lo, hi],
        "per_skill": {},
    }
    for skill in SKILLS:
        arr = np.asarray(per_skill[skill], dtype=float)
        if len(arr) == 0:
            out["per_skill"][skill] = None
            continue
        slo, shi = [float(v) for v in np.quantile(arr, [0.025, 0.975])]
        out["per_skill"][skill] = {
            "mean": float(arr.mean()),
            "ci95": [slo, shi],
            "ci_entirely_below_zero": bool(shi < 0),
            "ci_entirely_above_zero": bool(slo > 0),
        }
    out["ci_entirely_below_zero"] = bool(hi is not None and hi < 0)
    out["ci_entirely_above_zero"] = bool(lo is not None and lo > 0)
    out["ci_includes_zero"] = bool(lo is not None and lo <= 0 <= hi)
    return out


def _conclusion(primary_b, primary_r, primary_base, boot, fail_counts) -> dict:
    enough = all(fail_counts[skill] >= MIN_FAILURES_TO_CLAIM for skill in SKILLS)
    delta = None if primary_b is None or primary_r is None else float(primary_b - primary_r)
    point = "equal"
    if delta is not None and delta < -1e-12:
        point = "boundary_lower_failure_rate"
    elif delta is not None and delta > 1e-12:
        point = "boundary_higher_failure_rate"
    supported = bool(point == "boundary_lower_failure_rate" and boot["ci_entirely_below_zero"] and enough)
    if supported:
        text = "边界采样的主终点失败率更低，episode 聚类 95% 区间整个低于 0，且各技能失败数达到预先规定的下限。"
    elif point == "boundary_lower_failure_rate" and not enough:
        text = "点估计边界采样失败率更低，但至少有一个技能的测试失败数低于预先规定的下限，现有数据不足以支持稳定优势。"
    elif point == "boundary_lower_failure_rate" and boot["ci_includes_zero"]:
        text = "点估计边界采样失败率更低，但 95% 区间包含 0，现有数据不足以支持稳定优势。"
    elif point == "boundary_higher_failure_rate" and boot["ci_entirely_above_zero"] and enough:
        text = "等预算随机采样的主终点失败率更低，区间不包含 0。边界采样没有优于随机采样。"
    elif point == "equal":
        text = "边界采样与等预算随机采样的主终点失败率相同，数据不支持边界采样更优。"
    else:
        text = "边界采样没有表现出被区间支持的稳定优势。"
    return {
        "primary_boundary": primary_b,
        "primary_random": primary_r,
        "primary_base": primary_base,
        "primary_boundary_minus_random": delta,
        "primary_boundary_minus_base": None if primary_b is None or primary_base is None else float(primary_b - primary_base),
        "primary_random_minus_base": None if primary_r is None or primary_base is None else float(primary_r - primary_base),
        "point_comparison": point,
        "test_failure_counts": fail_counts,
        "enough_failures": enough,
        "data_support_boundary_advantage": supported,
        "text": text,
    }


def assert_room_and_planner(probe):
    layout = _layout(0, 0, ood=False)
    env = make_env(layout)
    key_idx = int(probe["object_to_idx"]["key"])
    for pos, direction in (((4, 2), 3), ((3, 1), 0), ((5, 1), 2)):
        env.agent_pos = np.array(pos, dtype=int)
        env.agent_dir = int(direction)
        image = env.gen_obs()["image"]
        seen = [
            (int(x), int(y))
            for x in range(image.shape[0])
            for y in range(image.shape[1])
            if int(image[x, y, 0]) == key_idx
        ]
        if seen:
            raise RuntimeError(f"door-facing pose {pos, direction} still shows a key at {seen}")
    rng = np.random.default_rng(0)
    episode = run_policy_episode(layout, rng, epsilon=0.0, p_wrong=0.0)
    if not episode["reached_key"] or not episode["reached_door"]:
        raise RuntimeError(f"noise-free planner did not reach both targets: {episode['reached_key']}, {episode['reached_door']}")
    env, _history = replay(layout, episode["actions"][: episode["pickup_index"]])
    pickup = evaluate_action(env, PICKUP, "pickup", episode["pickup_target"])
    env, _history = replay(layout, episode["actions"][: episode["unlock_index"]])
    unlock = evaluate_action(env, TOGGLE, "unlock", episode["door_color"])
    if not pickup["success"] or not unlock["success"]:
        raise RuntimeError(f"noise-free skills failed: pickup={pickup}, unlock={unlock}")


def _generate_split(n, id_offset, layout_offset, ood, label):
    episodes = []
    for i in range(n):
        episode_id = id_offset + i
        layout = _layout(layout_offset + i, episode_id, ood=ood)
        episodes.append(run_policy_episode(layout, _episode_rng(episode_id)))
        if (i + 1) % 30 == 0:
            print(f"  generated {label} {i + 1}/{n}", flush=True)
    return episodes


def run_experiment(probe: dict, out_dir: Path) -> dict:
    protocol = build_protocol(probe)
    protocol_path = out_dir / "exp3_protocol.json"
    with protocol_path.open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, ensure_ascii=False, indent=2)
    print("exp3 protocol written before fit", flush=True)
    assert_room_and_planner(probe)
    print("exp3 planner check passed", flush=True)
    train = _generate_split(N_TRAIN, 0, 0, False, "train")
    test = _generate_split(N_TEST, 10000, 1000, False, "test")
    ood = _generate_split(N_OOD, 20000, 0, True, "ood")
    train_ids = {ep["episode_id"] for ep in train}
    test_ids = {ep["episode_id"] for ep in test}
    ood_ids = {ep["episode_id"] for ep in ood}
    if train_ids & test_ids or train_ids & ood_ids or test_ids & ood_ids:
        raise RuntimeError("episode id sets overlap")

    base, base_already = [], []
    test_samples, test_already = [], []
    ood_samples, ood_already = [], []
    for episode in train:
        decisive, already = samples_at_attempts(episode, "base", probe)
        base.extend(decisive)
        base_already.extend(already)
    for episode in test:
        decisive, already = samples_at_attempts(episode, "test", probe)
        test_samples.extend(decisive)
        test_already.extend(already)
    for episode in ood:
        decisive, already = samples_at_attempts(episode, "ood", probe)
        ood_samples.extend(decisive)
        ood_already.extend(already)

    boundary_pool = {skill: [] for skill in SKILLS}
    random_pool = {skill: [] for skill in SKILLS}
    boundary_skipped = 0
    random_skipped = 0
    for episode in train:
        branch_rng = np.random.default_rng(PROTOCOL_SEED + 100000 + episode["episode_id"])
        rand_rng = np.random.default_rng(PROTOCOL_SEED + 200000 + episode["episode_id"])
        b_samples, b_skip = boundary_samples(episode, probe, branch_rng)
        r_samples, r_skip = random_samples(episode, probe, rand_rng)
        boundary_skipped += b_skip
        random_skipped += r_skip
        for sample in b_samples:
            if sample["episode_id"] not in train_ids:
                raise RuntimeError("boundary sample escaped its train episode")
            boundary_pool[sample["skill"]].append(sample)
        for sample in r_samples:
            if sample["episode_id"] not in train_ids:
                raise RuntimeError("random sample escaped its train episode")
            random_pool[sample["skill"]].append(sample)

    matched = {}
    boundary_extra = []
    random_extra = []
    for offset, skill in enumerate(SKILLS):
        record = match_pools(boundary_pool[skill], random_pool[skill], EXTRA_CAP, PROTOCOL_SEED + 300 + offset)
        matched[skill] = {key: value for key, value in record.items() if key not in ("boundary", "random")}
        for sample in record["boundary"]:
            sample["source"] = "boundary"
            boundary_extra.append(sample)
        for sample in record["random"]:
            sample["source"] = "random"
            random_extra.append(sample)
        if record["matched_n"] != len(record["boundary"]) or len(record["boundary"]) != len(record["random"]):
            raise RuntimeError(f"matched sizes differ for {skill}")
        if sum(s["y"] for s in record["boundary"]) != sum(s["y"] for s in record["random"]):
            raise RuntimeError(f"matched failure counts differ for {skill}")
    match_record = {
        "written_before_fit": True,
        "per_skill": matched,
        "boundary_already_satisfied_skipped": boundary_skipped,
        "random_already_satisfied_skipped": random_skipped,
        "base_already_satisfied": len(base_already),
        "test_already_satisfied": len(test_already),
        "ood_already_satisfied": len(ood_already),
    }
    with (out_dir / "exp3_match_record.json").open("w", encoding="utf-8") as handle:
        json.dump(match_record, handle, ensure_ascii=False, indent=2)

    models = {}
    fit_info = {}
    for skill in SKILLS:
        base_skill = [sample for sample in base if sample["skill"] == skill]
        boundary_skill = base_skill + [sample for sample in boundary_extra if sample["skill"] == skill]
        random_skill = base_skill + [sample for sample in random_extra if sample["skill"] == skill]
        models[skill] = {
            "base": fit_model(base_skill),
            "boundary": fit_model(boundary_skill),
            "random": fit_model(random_skill),
        }
        fit_info[skill] = {
            name: {key: value for key, value in model.items() if key != "clf"}
            for name, model in models[skill].items()
        }
        for split_samples in (test_samples, ood_samples):
            skill_samples = [sample for sample in split_samples if sample["skill"] == skill]
            _attach(skill_samples, "p_boundary", predict_failure(models[skill]["boundary"], skill_samples))
            _attach(skill_samples, "p_random", predict_failure(models[skill]["random"], skill_samples))
            _attach(skill_samples, "p_base", predict_failure(models[skill]["base"], skill_samples))

    def rows_for(split, samples):
        rows = []
        per_skill = {}
        for skill in SKILLS:
            group = [sample for sample in samples if sample["skill"] == skill]
            methods = {
                "boundary_lr": [sample["p_boundary"] for sample in group],
                "random_lr": [sample["p_random"] for sample in group],
                "base_lr": [sample["p_base"] for sample in group],
                "single_frame_rule": [sample["p_single"] for sample in group],
                "history_tracker": [sample["p_history"] for sample in group],
            }
            y = [sample["y"] for sample in group]
            eids = [sample["episode_id"] for sample in group]
            copies = [0 for _ in group]
            per_skill[skill] = {}
            for method, probs in methods.items():
                stats = failure_rate_at_coverage(y, probs, eids, copies)
                per_skill[skill][method] = stats
                rows.append(_metric_row(split, skill, method, stats))
        return rows, per_skill

    test_rows, test_stats = rows_for("test", test_samples)
    ood_rows, ood_stats = rows_for("ood", ood_samples)
    boot = _bootstrap(test_samples)

    def primary(stats, method):
        rates = [stats[skill][method]["failure_rate_at_coverage"] for skill in SKILLS]
        if any(rate is None for rate in rates):
            return None
        return float(np.mean(rates))

    fail_counts = {skill: int(test_stats[skill]["boundary_lr"]["n_failures"]) for skill in SKILLS}
    conclusion = _conclusion(
        primary(test_stats, "boundary_lr"),
        primary(test_stats, "random_lr"),
        primary(test_stats, "base_lr"),
        boot,
        fail_counts,
    )
    request_summary = []
    distribution = []
    for split_name, episodes, samples, already in (
        ("test", test, test_samples, test_already),
        ("ood", ood, ood_samples, ood_already),
    ):
        for skill in SKILLS:
            group = [sample for sample in samples if sample["skill"] == skill]
            n_already = sum(item["skill"] == skill for item in already)
            n_fail = sum(sample["y"] for sample in group)
            n_success = sum(sample["y"] == 0 for sample in group)
            request_summary.append(
                {
                    "split": split_name,
                    "skill": skill,
                    "n_requests": len(group) + n_already,
                    "n_already_satisfied": n_already,
                    "n_decisive": len(group),
                    "n_failures": int(n_fail),
                    "n_successes": int(n_success),
                    "failure_rate_among_decisive": None if not group else float(n_fail / len(group)),
                }
            )
            modes = {}
            for sample in group:
                modes[sample["mode"]] = modes.get(sample["mode"], 0) + 1
            if n_already:
                modes["already_satisfied"] = n_already
            for mode, count in sorted(modes.items()):
                distribution.append({"split": split_name, "skill": skill, "mode": mode, "n": int(count)})

    carry_index = feature_names().index("carry_cell_empty")
    carry_ok = all(float(sample["x"][carry_index]) == 1.0 for sample in test_samples + ood_samples + base)
    if not carry_ok:
        raise RuntimeError("masked carry cell was not empty in a model feature; the mask leaked")

    payload = {
        "request_summary": request_summary,
        "fit": fit_info,
        "match": match_record,
        "test_metrics": test_stats,
        "ood_metrics": ood_stats,
        "bootstrap": boot,
        "conclusion": conclusion,
        "carry_cell_empty_on_all_scored_features": carry_ok,
        "policy_test_wrong_key_rate": float(np.mean([ep["chose_wrong_key"] for ep in test])),
        "policy_test_reached_door_rate": float(np.mean([ep["reached_door"] for ep in test])),
        "policy_test_reached_key_rate": float(np.mean([ep["reached_key"] for ep in test])),
    }
    with (out_dir / "exp3_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    test_summary = [row for row in request_summary if row["split"] == "test"]
    test_modes = [row for row in distribution if row["split"] == "test"]
    _write_csv(out_dir / "exp3_test_failure_distribution.csv", test_summary)
    _write_csv(out_dir / "exp3_test_failure_modes.csv", test_modes)
    _write_csv(out_dir / "exp3_test_metrics.csv", test_rows)
    _write_csv(out_dir / "exp3_ood_comparison.csv", ood_rows)
    _write_curves(out_dir, test_samples, ood_samples)
    _plot(out_dir / "figures" / "risk_coverage.png", test_samples, ood_samples)
    return payload


def _write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    # Distribution and summary rows do not share a schema. Write them as separate
    # logical tables only when the caller passes one schema. Here each call is
    # homogeneous except the combined distribution file, which is split below.
    fieldnames = list(rows[0].keys())
    extra = [key for row in rows for key in row.keys() if key not in fieldnames]
    for key in extra:
        if key not in fieldnames:
            fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_curves(out_dir, test_samples, ood_samples):
    rows = []
    for split, samples in (("test", test_samples), ("ood", ood_samples)):
        for skill in SKILLS:
            group = [sample for sample in samples if sample["skill"] == skill]
            if not group:
                continue
            y = [sample["y"] for sample in group]
            eids = [sample["episode_id"] for sample in group]
            methods = {
                "boundary_lr": [sample["p_boundary"] for sample in group],
                "random_lr": [sample["p_random"] for sample in group],
                "base_lr": [sample["p_base"] for sample in group],
                "single_frame_rule": [sample["p_single"] for sample in group],
                "history_tracker": [sample["p_history"] for sample in group],
            }
            for method, probs in methods.items():
                coverages, rates = _curve(y, probs, eids)
                for coverage, rate in zip(coverages, rates):
                    rows.append(
                        {
                            "split": split,
                            "skill": skill,
                            "method": method,
                            "coverage": coverage,
                            "failure_rate": rate,
                        }
                    )
    _write_csv(out_dir / "exp3_risk_coverage_curves.csv", rows)


def _plot(path, test_samples, ood_samples):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2), sharex=True, sharey=True)
    panels = (
        (axes[0, 0], test_samples, "pickup", "Test PickUp"),
        (axes[0, 1], test_samples, "unlock", "Test UnlockDoor"),
        (axes[1, 0], ood_samples, "pickup", "OOD PickUp"),
        (axes[1, 1], ood_samples, "unlock", "OOD UnlockDoor"),
    )
    styles = (
        ("boundary_lr", "p_boundary", "#0072B2", "-"),
        ("random_lr", "p_random", "#D55E00", "-"),
        ("base_lr", "p_base", "#009E73", "-"),
        ("single_frame_rule", "p_single", "#CC79A7", "--"),
        ("history_tracker", "p_history", "#000000", "--"),
    )
    for ax, samples, skill, title in panels:
        group = [sample for sample in samples if sample["skill"] == skill]
        if not group:
            ax.set_title(title)
            ax.text(0.5, 0.5, "no decisive requests", ha="center", transform=ax.transAxes)
            continue
        y = [sample["y"] for sample in group]
        eids = [sample["episode_id"] for sample in group]
        for label, key, color, style in styles:
            coverages, rates = _curve(y, [sample[key] for sample in group], eids)
            ax.plot(coverages, rates, color=color, linestyle=style, linewidth=1.8, label=label)
        ax.axvline(0.8, color="0.45", linestyle=":", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, linewidth=0.4, alpha=0.5)
    for ax in axes[1, :]:
        ax.set_xlabel("Release coverage")
    for ax in axes[:, 0]:
        ax.set_ylabel("Failure rate among released")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Risk-coverage under masked carrying", y=1.06)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
