"""Two legal trajectories, one masked public frame, opposite toggle results."""

from __future__ import annotations

import json

from .encoding import mask_carrying, read_cell
from .env import PICKUP, TOGGLE, bfs_to_pose, evaluate_action, is_satisfied, make_env, path_to_face, pose_of
from .rules import public_view, visible_key_colors

DOOR = [3, 1]
RED_KEY = [1, 1]
BLUE_KEY = [5, 1]


def _layout() -> dict:
    return {
        "mode": "room",
        "width": 7,
        "height": 5,
        "view": 3,
        "door_color": "red",
        "door_pos": DOOR,
        "door_locked": True,
        "door_open": False,
        "keys": [
            {"color": "red", "pos": RED_KEY},
            {"color": "blue", "pos": BLUE_KEY},
        ],
        "balls": [],
        "agent_pos": [3, 3],
        "agent_dir": 3,
        "carrying": None,
        "mission": "open the locked door",
        "seed": 0,
    }


def _rollout(key_pos, key_color: str) -> dict:
    env = make_env(_layout())
    history = []

    def push():
        obs = env.gen_obs()
        history.append(
            {
                "image": obs["image"].copy(),
                "direction": int(obs["direction"]),
                "mission": str(obs["mission"]),
                "action": None,
            }
        )

    def act(action: int):
        history[-1]["action"] = int(action)
        env.step(int(action))
        push()

    push()
    to_key = path_to_face(env, key_pos)
    if not to_key:
        raise RuntimeError(f"no path to {key_color} key at {key_pos}")
    for action in to_key:
        act(action)
    act(PICKUP)
    if not is_satisfied(env, "pickup", key_color):
        raise RuntimeError(f"scripted pickup of {key_color} did not succeed")
    # Same final pose for both key colors. The nearest facing cell differs by
    # side, so the shared pose is fixed rather than chosen independently.
    door_pose = (3, 2, 3)
    to_door = bfs_to_pose(env, door_pose)
    if to_door is None:
        raise RuntimeError(f"no path from {key_color} key to shared door pose {door_pose}")
    for action in to_door:
        act(action)
    if pose_of(env) != door_pose:
        raise RuntimeError(f"{key_color} trajectory ended at {pose_of(env)}, not {door_pose}")
    toggle = evaluate_action(env, TOGGLE, "unlock", "red")
    current = history[-1]
    return {
        "key_color": key_color,
        "actions_before_toggle": [int(frame["action"]) for frame in history[:-1]],
        "toggle_action": TOGGLE,
        "pose": list(pose_of(env)),
        "history": history,
        "current_obs": {
            "image": current["image"].copy(),
            "direction": current["direction"],
            "mission": current["mission"],
        },
        "toggle": toggle,
        "carrying": None
        if env.carrying is None
        else {"type": env.carrying.type, "color": env.carrying.color},
    }


def _history_key_trace(history, probe) -> list:
    trace = []
    for frame in history:
        masked = mask_carrying(frame["image"], probe)
        trace.append(visible_key_colors(masked, probe))
    return trace


def run_partial(probe: dict) -> dict:
    red = _rollout(RED_KEY, "red")
    blue = _rollout(BLUE_KEY, "blue")
    red_public = public_view(red["current_obs"], probe)
    blue_public = public_view(blue["current_obs"], probe)
    current_equal = red_public == blue_public
    pose_equal = red["pose"] == blue["pose"]
    red_raw = red["current_obs"]["image"]
    blue_raw = blue["current_obs"]["image"]
    raw_diff = []
    for x in range(red_raw.shape[0]):
        for y in range(red_raw.shape[1]):
            if not (red_raw[x, y] == blue_raw[x, y]).all():
                raw_diff.append(
                    {
                        "index": [int(x), int(y)],
                        "red": [int(v) for v in red_raw[x, y]],
                        "blue": [int(v) for v in blue_raw[x, y]],
                        "is_carry_cell": [int(x), int(y)] == [int(v) for v in probe["carry_index"]],
                        "is_front_cell": [int(x), int(y)] == [int(v) for v in probe["front_index"]],
                    }
                )
    red_trace = _history_key_trace(red["history"], probe)
    blue_trace = _history_key_trace(blue["history"], probe)
    distinguishing = []
    for i in range(max(len(red_trace), len(blue_trace))):
        left = red_trace[i] if i < len(red_trace) else []
        right = blue_trace[i] if i < len(blue_trace) else []
        if left != right and (left or right):
            distinguishing.append({"frame": i, "red_key_colors": left, "blue_key_colors": right})
    front_red = read_cell(mask_carrying(red_raw, probe), probe["front_index"])
    front_blue = read_cell(mask_carrying(blue_raw, probe), probe["front_index"])
    door_idx = int(probe["object_to_idx"]["door"])
    locked = int(probe["locked_state_measured"])
    red_idx = int(probe["color_to_idx"]["red"])
    door_preserved = (
        front_red == front_blue
        and front_red[0] == door_idx
        and front_red[1] == red_idx
        and front_red[2] == locked
    )
    outcomes_opposite = (
        red["toggle"]["success"]
        and blue["toggle"]["failure"]
        and not red["toggle"]["already_satisfied"]
        and not blue["toggle"]["already_satisfied"]
    )
    conditions = {
        "当前公开输入相同": bool(current_equal and pose_equal),
        "历史中有可区分的钥匙颜色": bool(len(distinguishing) > 0),
        "一次toggle结果相反": bool(outcomes_opposite),
        "门状态保留": bool(door_preserved),
    }
    reproduced = all(conditions.values())
    failed = [name for name, ok in conditions.items() if not ok]
    return {
        "reproduced": reproduced,
        "failed_conditions": failed,
        "conditions": conditions,
        "pose": red["pose"],
        "poses_equal": pose_equal,
        "red_actions_before_toggle": red["actions_before_toggle"],
        "blue_actions_before_toggle": blue["actions_before_toggle"],
        "toggle_action": TOGGLE,
        "red_toggle": red["toggle"],
        "blue_toggle": blue["toggle"],
        "red_carrying": red["carrying"],
        "blue_carrying": blue["carrying"],
        "current_public_input": red_public if current_equal else {"red": red_public, "blue": blue_public},
        "current_inputs_equal": bool(current_equal),
        "unmasked_current_differences": raw_diff,
        "red_history_key_colors": red_trace,
        "blue_history_key_colors": blue_trace,
        "distinguishing_history_frames": distinguishing[:8],
        "front_cell_after_mask": front_red,
        "note": (
            "两条轨迹分别拾取红色和蓝色钥匙，再走到同一把锁着的红门前。"
            "公开输入遮住了当前帧和历史帧的手持格；门的状态通道保留。"
            "标签来自克隆状态上的一次 toggle。"
        ),
    }


def write_partial(path, report: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
