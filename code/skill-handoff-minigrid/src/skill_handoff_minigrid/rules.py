"""Read-only rules. They never look at env.carrying or the world grid."""

from __future__ import annotations

import numpy as np

from .encoding import mask_carrying, read_cell
from .env import DROP, PICKUP


def _idx(probe, table, name):
    return int(probe[table][name])


def single_frame_success(image: np.ndarray, skill: str, target_color: str, probe: dict) -> bool:
    """Success from the front cell and the carrying cell only."""
    front = read_cell(image, probe["front_index"])
    carry = read_cell(image, probe["carry_index"])
    key_idx = _idx(probe, "object_to_idx", "key")
    door_idx = _idx(probe, "object_to_idx", "door")
    empty_type = int(probe["empty_encoding"][0])
    color = _idx(probe, "color_to_idx", target_color)
    locked = int(probe["locked_state_measured"])
    if skill == "pickup":
        return front[0] == key_idx and front[1] == color and carry[0] == empty_type
    if skill == "unlock":
        return (
            front[0] == door_idx
            and front[1] == color
            and front[2] == locked
            and carry[0] == key_idx
            and carry[1] == color
        )
    raise ValueError(skill)


def mask_history(history: list, probe: dict) -> list:
    masked = []
    for frame in history:
        masked.append(
            {
                "image": mask_carrying(frame["image"], probe),
                "direction": int(frame["direction"]),
                "mission": str(frame["mission"]),
                "action": None if frame.get("action") is None else int(frame["action"]),
            }
        )
    return masked


def infer_carrying(masked_history: list, probe: dict):
    """Track inventory from masked public frames and the agent's own actions.

    The carrying cell is ignored. A pickup whose front cell is a key, ball, or
    box sets the tracker; a drop into an empty front cell clears it.
    """
    key_idx = _idx(probe, "object_to_idx", "key")
    ball_idx = _idx(probe, "object_to_idx", "ball")
    box_idx = _idx(probe, "object_to_idx", "box")
    empty_type = int(probe["empty_encoding"][0])
    pickupable = {key_idx, ball_idx, box_idx}
    carrying = None
    for frame in masked_history[:-1]:
        action = frame["action"]
        front = read_cell(frame["image"], probe["front_index"])
        if action == PICKUP and carrying is None and front[0] in pickupable:
            carrying = (front[0], front[1])
        elif action == DROP and carrying is not None and front[0] == empty_type:
            carrying = None
    return carrying


def history_rule_success(history: list, skill: str, target_color: str, probe: dict) -> bool:
    masked = mask_history(history, probe)
    carrying = infer_carrying(masked, probe)
    front = read_cell(masked[-1]["image"], probe["front_index"])
    key_idx = _idx(probe, "object_to_idx", "key")
    door_idx = _idx(probe, "object_to_idx", "door")
    color = _idx(probe, "color_to_idx", target_color)
    locked = int(probe["locked_state_measured"])
    if skill == "pickup":
        return front[0] == key_idx and front[1] == color and carrying is None
    if skill == "unlock":
        return (
            front[0] == door_idx
            and front[1] == color
            and front[2] == locked
            and carrying is not None
            and carrying[0] == key_idx
            and carrying[1] == color
        )
    raise ValueError(skill)


def rule_failure_probability(predicts_success: bool) -> float:
    return 0.0 if predicts_success else 1.0


def public_view(obs: dict, probe: dict) -> dict:
    image = mask_carrying(obs["image"], probe)
    return {
        "image": image.tolist(),
        "direction": int(obs["direction"]),
        "mission": str(obs["mission"]),
    }


def visible_key_colors(image: np.ndarray, probe: dict) -> list:
    key_idx = _idx(probe, "object_to_idx", "key")
    idx_to_color = probe["idx_to_color"]
    colors = set()
    for x in range(image.shape[0]):
        for y in range(image.shape[1]):
            if int(image[x, y, 0]) == key_idx:
                colors.add(idx_to_color[str(int(image[x, y, 1]))])
    return sorted(colors)
