"""CALVIN play-table scene names.

Manifest conditions use ``red_block``. The loaded scene uses ``block_red``.
Looking up the condition key returns no object, so callers must use the scene
name and fail immediately when it is absent.
"""

from __future__ import annotations

SCENE_BLOCKS = ("block_red", "block_blue", "block_pink")
REQUIRED_BUTTONS = ("base__button",)
REQUIRED_SWITCHES = ("base__switch",)
REQUIRED_LIGHTS = ("led", "lightbulb")


def target_block(task_name: str):
    """Return the scene object moved by a language task, or None."""
    if not task_name:
        return None
    for color in ("pink", "blue", "red"):
        if f"{color}_block" in task_name:
            return f"block_{color}"
    return None


def movable_objects(info):
    return (info or {}).get("scene_info", {}).get("movable_objects", {}) or {}


def require_movable(info, name: str):
    movable = movable_objects(info)
    obj = movable.get(name)
    if not obj:
        known = sorted(movable)
        raise RuntimeError(
            f"scene object {name!r} cannot be resolved; movable_objects={known}"
        )
    return obj


def object_pose(info, block: str, names):
    obj = require_movable(info, block)
    bodies = []
    for point in obj.get("contacts") or []:
        uid = int(point[2])
        bodies.append(names.get(uid, str(uid)))
    return {
        "name": block,
        "present": True,
        "pos": [round(float(value), 5) for value in obj["current_pos"]],
        "orn_xyzw": [round(float(value), 5) for value in obj["current_orn"]],
        "n_contacts": len(obj.get("contacts") or []),
        "contact_bodies": sorted(set(bodies)),
    }


def pose_set(info, names, focus=None):
    blocks = list(SCENE_BLOCKS)
    if focus and focus not in blocks:
        blocks.append(focus)
    return [object_pose(info, block, names) for block in blocks]


def require_live_scene(env):
    """Resolve blocks and scene parts. An obsolete condition key must raise."""
    info = env.get_info()
    for name in SCENE_BLOCKS:
        require_movable(info, name)
    buttons = {obj.name for obj in env.scene.buttons}
    switches = {obj.name for obj in env.scene.switches}
    lights = {obj.name for obj in env.scene.lights}
    missing = []
    for name in REQUIRED_BUTTONS:
        if name not in buttons:
            missing.append(f"button:{name}")
    for name in REQUIRED_SWITCHES:
        if name not in switches:
            missing.append(f"switch:{name}")
    for name in REQUIRED_LIGHTS:
        if name not in lights:
            missing.append(f"light:{name}")
    if missing:
        raise RuntimeError(
            f"scene parts missing {missing}; buttons={sorted(buttons)} "
            f"switches={sorted(switches)} lights={sorted(lights)}"
        )
    try:
        require_movable(info, "red_block")
    except RuntimeError:
        return info
    raise RuntimeError("obsolete scene name red_block was accepted")
