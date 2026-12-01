"""Measure the installed MiniGrid image encoding. Do not hard-code indices."""

from __future__ import annotations

import numpy as np
from minigrid.core.constants import COLOR_TO_IDX, IDX_TO_COLOR, IDX_TO_OBJECT, OBJECT_TO_IDX, STATE_TO_IDX
from minigrid.core.world_object import Key

from .env import PICKUP, clone_env, front_xy, make_env


def _hits(image, typ_idx, color_idx):
    found = []
    for x in range(image.shape[0]):
        for y in range(image.shape[1]):
            if int(image[x, y, 0]) == typ_idx and int(image[x, y, 1]) == color_idx:
                found.append((x, y))
    return found


def _room(agent_pos, agent_dir, balls, keys, door_pos, door_color, carrying=None):
    return {
        "mode": "room",
        "width": 7,
        "height": 5,
        "view": 3,
        "door_color": door_color,
        "door_pos": list(door_pos),
        "door_locked": True,
        "keys": [{"color": c, "pos": list(p)} for c, p in keys],
        "balls": [{"color": c, "pos": list(p)} for c, p in balls],
        "agent_pos": list(agent_pos),
        "agent_dir": int(agent_dir),
        "carrying": carrying,
        "mission": "open the locked door",
        "seed": 0,
    }


def run_probe() -> dict:
    ball_idx = int(OBJECT_TO_IDX["ball"])
    key_idx = int(OBJECT_TO_IDX["key"])
    door_idx = int(OBJECT_TO_IDX["door"])
    empty_idx = int(OBJECT_TO_IDX["empty"])
    yellow = int(COLOR_TO_IDX["yellow"])
    blue = int(COLOR_TO_IDX["blue"])
    red = int(COLOR_TO_IDX["red"])

    front_by_dir = {}
    for direction, agent_pos, ball_pos in (
        (0, (2, 2), (3, 2)),
        (1, (3, 2), (3, 3)),
        (2, (4, 2), (3, 2)),
        (3, (3, 2), (3, 1)),
    ):
        # Keep the locked door off the probed front cell.
        door_pos = (5, 1) if ball_pos != (5, 1) else (1, 1)
        if ball_pos == door_pos:
            door_pos = (5, 3)
        layout = _room(agent_pos, direction, [("yellow", ball_pos)], [], door_pos, "red")
        env = make_env(layout)
        fx, fy = front_xy(env)
        if (fx, fy) != ball_pos:
            raise RuntimeError(f"front cell {fx, fy} is not the probe ball {ball_pos}")
        image = env.gen_obs()["image"]
        hits = _hits(image, ball_idx, yellow)
        rel = env.relative_coords(ball_pos[0], ball_pos[1])
        front_by_dir[str(direction)] = {
            "world_front": [int(fx), int(fy)],
            "relative_coords": None if rel is None else [int(rel[0]), int(rel[1])],
            "encoding_hits": [list(h) for h in hits],
            "image": image.tolist(),
        }
        if rel is None or len(hits) != 1 or tuple(hits[0]) != (int(rel[0]), int(rel[1])):
            raise RuntimeError(f"front-cell encoding did not match relative_coords: {front_by_dir[str(direction)]}")

    front_index = tuple(front_by_dir["3"]["encoding_hits"][0])
    if any(tuple(item["encoding_hits"][0]) != front_index for item in front_by_dir.values()):
        raise RuntimeError(f"front index is not stable across directions: {front_by_dir}")

    layout = _room((3, 2), 3, [("yellow", (3, 1))], [], (5, 1), "red")
    env = make_env(layout)
    before = env.gen_obs()["image"].copy()
    empty_front_layout = _room((3, 2), 3, [], [], (5, 1), "red")
    empty_env = make_env(empty_front_layout)
    empty_image = empty_env.gen_obs()["image"]
    empty_encoding = [int(v) for v in empty_image[front_index[0], front_index[1]]]

    eval_env = clone_env(env)
    result_obs, _, _, _, _ = eval_env.step(PICKUP)
    after = result_obs["image"]
    if eval_env.carrying is None or eval_env.carrying.type != "ball":
        raise RuntimeError("pickup of the probe ball did not set env.carrying")
    carry_hits = _hits(after, ball_idx, yellow)
    if len(carry_hits) != 1:
        raise RuntimeError(f"expected the carried ball in exactly one image cell, found {carry_hits}")
    carry_index = tuple(carry_hits[0])
    if carry_index == front_index:
        raise RuntimeError("carry index and front index coincide; masking would hide the front cell")

    # Assign a key directly and confirm the same cell changes. This separates
    # the carrying slot from a ball that merely stayed in view.
    keyed = clone_env(empty_env)
    keyed.carrying = Key("blue")
    keyed_image = keyed.gen_obs()["image"]
    key_hits = _hits(keyed_image, key_idx, blue)
    if key_hits != [carry_index]:
        raise RuntimeError(f"carried key hits {key_hits} != measured carry cell {carry_index}")

    door_layout = _room((3, 2), 3, [], [("red", (1, 1))], (3, 1), "red", carrying={"type": "key", "color": "red"})
    door_env = make_env(door_layout)
    door_obs = door_env.gen_obs()["image"]
    door_cell = [int(v) for v in door_obs[front_index[0], front_index[1]]]
    carry_cell = [int(v) for v in door_obs[carry_index[0], carry_index[1]]]
    if door_cell[0] != door_idx or door_cell[1] != red:
        raise RuntimeError(f"front cell is not the locked red door: {door_cell}")
    if carry_cell[0] != key_idx or carry_cell[1] != red:
        raise RuntimeError(f"carry cell is not the red key: {carry_cell}")
    locked_state = int(door_cell[2])

    opened = clone_env(door_env)
    opened.step(5)  # toggle, checked against Actions below
    from .env import TOGGLE

    if TOGGLE != 5:
        opened = clone_env(door_env)
        opened.step(TOGGLE)
    opened_front = [int(v) for v in opened.gen_obs()["image"][front_index[0], front_index[1]]]
    door_after = None
    for x in range(opened.width):
        for y in range(opened.height):
            cell = opened.grid.get(x, y)
            if cell is not None and cell.type == "door":
                door_after = {
                    "is_locked": bool(cell.is_locked),
                    "is_open": bool(cell.is_open),
                    "image_state": opened_front[2] if opened_front[0] == door_idx else None,
                }

    view = int(door_env.agent_view_size)
    source_front = (view // 2, view - 2)
    source_carry = (view // 2, view - 1)

    probe = {
        "minigrid_expectation": {
            "image_axis": "image[x, y], x along width, y along height, agent rotated to face up",
            "front_index_from_source": list(source_front),
            "carry_index_from_source": list(source_carry),
            "source_note": "minigrid 2.3.1 gen_obs_grid places env.carrying at (view//2, view-1) after visibility is computed",
        },
        "image_shape": list(door_obs.shape),
        "front_index": list(front_index),
        "carry_index": list(carry_index),
        "front_matches_source": list(front_index) == list(source_front),
        "carry_matches_source": list(carry_index) == list(source_carry),
        "empty_encoding": empty_encoding,
        "empty_type_idx": empty_idx,
        "carried_ball_encoding": [int(v) for v in after[carry_index[0], carry_index[1]]],
        "carried_key_encoding": carry_cell,
        "locked_door_encoding": door_cell,
        "locked_state_measured": locked_state,
        "locked_state_constant": int(STATE_TO_IDX["locked"]),
        "locked_state_matches_constant": locked_state == int(STATE_TO_IDX["locked"]),
        "after_matching_toggle": door_after,
        "front_by_direction": front_by_dir,
        "object_to_idx": {k: int(v) for k, v in OBJECT_TO_IDX.items()},
        "idx_to_object": {str(k): v for k, v in IDX_TO_OBJECT.items()},
        "color_to_idx": {k: int(v) for k, v in COLOR_TO_IDX.items()},
        "idx_to_color": {str(k): v for k, v in IDX_TO_COLOR.items()},
        "state_to_idx": {k: int(v) for k, v in STATE_TO_IDX.items()},
        "ball_was_in_front_before_pickup": [int(v) for v in before[front_index[0], front_index[1]]],
    }
    if not probe["front_matches_source"] or not probe["carry_matches_source"]:
        probe["index_warning"] = "measured indices differ from the v2.3.1 source comments; rules use the measured indices"
    if empty_encoding[0] != empty_idx:
        probe["empty_warning"] = "the visible empty cell is not OBJECT_TO_IDX['empty']; masking uses the measured triple"
    return probe


def mask_carrying(image: np.ndarray, probe: dict) -> np.ndarray:
    out = np.array(image, copy=True)
    x, y = probe["carry_index"]
    empty = probe["empty_encoding"]
    out[int(x), int(y), 0] = int(empty[0])
    out[int(x), int(y), 1] = int(empty[1])
    out[int(x), int(y), 2] = int(empty[2])
    return out


def read_cell(image: np.ndarray, index) -> list:
    x, y = index
    return [int(image[int(x), int(y), 0]), int(image[int(x), int(y), 1]), int(image[int(x), int(y), 2])]
