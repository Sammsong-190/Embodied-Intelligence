"""Small fully scripted grid. Targets are unique by public type and color."""

from __future__ import annotations

import numpy as np
from minigrid.core.actions import Actions
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Ball, Door, Key, Wall
from minigrid.minigrid_env import MiniGridEnv

MISSION = "open the locked door"
LEFT = int(Actions.left)
RIGHT = int(Actions.right)
FORWARD = int(Actions.forward)
PICKUP = int(Actions.pickup)
DROP = int(Actions.drop)
TOGGLE = int(Actions.toggle)
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def make_object(desc: dict):
    typ = desc["type"]
    if typ == "wall":
        return Wall()
    if typ == "key":
        return Key(desc["color"])
    if typ == "ball":
        return Ball(desc["color"])
    if typ == "door":
        is_open = bool(desc.get("is_open", False))
        is_locked = bool(desc.get("is_locked", False)) and not is_open
        return Door(desc["color"], is_open=is_open, is_locked=is_locked)
    raise ValueError(f"unsupported object type: {typ}")


class HandoffRoom(MiniGridEnv):
    """Room whose contents come from a layout dict, not from the RNG."""

    def __init__(self, width: int, height: int, agent_view_size: int = 3, max_steps: int = 10000):
        self.layout = None
        super().__init__(
            mission_space=MissionSpace(mission_func=lambda: MISSION),
            width=width,
            height=height,
            max_steps=max_steps,
            see_through_walls=False,
            agent_view_size=agent_view_size,
            render_mode=None,
        )

    def reset(self, *, seed=None, options=None):
        if options is not None:
            self.layout = options
        if not self.layout:
            raise RuntimeError("HandoffRoom.reset requires a layout")
        obs, info = super().reset(seed=seed)
        carry = self.layout.get("carrying")
        if carry:
            self.carrying = make_object(carry)
        if "step_count" in self.layout:
            self.step_count = int(self.layout["step_count"])
        self.agent_pos = np.asarray(self.agent_pos, dtype=int)
        obs = self.gen_obs()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(int(action))
        # MiniGrid stores a tuple after a successful forward. The next call
        # adds that tuple to a numpy direction vector. Keep an array so a
        # multi-step episode does not depend on that combination.
        self.agent_pos = np.asarray(self.agent_pos, dtype=int)
        return obs, reward, terminated, truncated, info

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        layout = self.layout
        if layout.get("mode") == "state":
            self.door = None
            for rec in layout["objects"]:
                obj = make_object(rec)
                self.grid.set(int(rec["x"]), int(rec["y"]), obj)
                if obj.type == "door":
                    self.door = obj
        else:
            self.grid.wall_rect(0, 0, width, height)
            door_pos = layout["door_pos"]
            is_open = bool(layout.get("door_open", False))
            is_locked = bool(layout.get("door_locked", True)) and not is_open
            self.door = Door(layout["door_color"], is_open=is_open, is_locked=is_locked)
            self.put_obj(self.door, int(door_pos[0]), int(door_pos[1]))
            for key in layout.get("keys", []):
                self.put_obj(Key(key["color"]), int(key["pos"][0]), int(key["pos"][1]))
            for ball in layout.get("balls", []):
                self.put_obj(Ball(ball["color"]), int(ball["pos"][0]), int(ball["pos"][1]))
        ax, ay = layout["agent_pos"]
        self.agent_pos = np.array([int(ax), int(ay)], dtype=int)
        self.agent_dir = int(layout["agent_dir"])
        self.mission = layout.get("mission", MISSION)


def make_env(layout: dict) -> HandoffRoom:
    env = HandoffRoom(
        width=int(layout["width"]),
        height=int(layout["height"]),
        agent_view_size=int(layout.get("view", 3)),
    )
    env.reset(seed=int(layout.get("seed", 0)), options=layout)
    return env


def capture_state(env: HandoffRoom) -> dict:
    objects = []
    for x in range(env.width):
        for y in range(env.height):
            cell = env.grid.get(x, y)
            if cell is None:
                continue
            rec = {"type": cell.type, "x": int(x), "y": int(y)}
            if cell.type != "wall":
                rec["color"] = cell.color
            if cell.type == "door":
                rec["is_open"] = bool(cell.is_open)
                rec["is_locked"] = bool(cell.is_locked)
            objects.append(rec)
    carrying = None
    if env.carrying is not None:
        carrying = {"type": env.carrying.type, "color": env.carrying.color}
    return {
        "mode": "state",
        "width": int(env.width),
        "height": int(env.height),
        "view": int(env.agent_view_size),
        "objects": objects,
        "agent_pos": [int(env.agent_pos[0]), int(env.agent_pos[1])],
        "agent_dir": int(env.agent_dir),
        "carrying": carrying,
        "step_count": int(env.step_count),
        "mission": str(env.mission),
        "seed": 0,
    }


def clone_env(env: HandoffRoom) -> HandoffRoom:
    return make_env(capture_state(env))


def pose_of(env: HandoffRoom):
    return (int(env.agent_pos[0]), int(env.agent_pos[1]), int(env.agent_dir))


def front_xy(env: HandoffRoom):
    x, y, d = pose_of(env)
    dx, dy = DIRS[d]
    return x + dx, y + dy


def carrying_desc(env: HandoffRoom):
    if env.carrying is None:
        return None
    return {"type": env.carrying.type, "color": env.carrying.color}


def find_objects(env: HandoffRoom, typ: str, color: str):
    found = []
    for x in range(env.width):
        for y in range(env.height):
            cell = env.grid.get(x, y)
            if cell is not None and cell.type == typ and getattr(cell, "color", None) == color:
                found.append(cell)
    if env.carrying is not None and env.carrying.type == typ and env.carrying.color == color:
        found.append(env.carrying)
    return found


def is_satisfied(env: HandoffRoom, skill: str, color: str) -> bool:
    if skill == "pickup":
        return (
            env.carrying is not None
            and env.carrying.type == "key"
            and env.carrying.color == color
        )
    if skill == "unlock":
        doors = []
        for x in range(env.width):
            for y in range(env.height):
                cell = env.grid.get(x, y)
                if cell is not None and cell.type == "door" and cell.color == color:
                    doors.append(cell)
        if len(doors) != 1:
            raise RuntimeError(f"expected one {color} door, found {len(doors)}")
        return not bool(doors[0].is_locked)
    raise ValueError(skill)


def evaluate_action(env: HandoffRoom, action: int, skill: str, color: str) -> dict:
    before = is_satisfied(env, skill, color)
    cloned = clone_env(env)
    cloned.step(int(action))
    after = is_satisfied(cloned, skill, color)
    return {
        "already_satisfied": bool(before),
        "success": bool((not before) and after),
        "failure": bool((not before) and (not after)),
        "satisfied_after": bool(after),
    }


def failure_mode(env: HandoffRoom, skill: str, color: str, result: dict) -> str:
    if result["already_satisfied"]:
        return "already_satisfied"
    if result["success"]:
        return "success"
    fx, fy = front_xy(env)
    front = None
    if 0 <= fx < env.width and 0 <= fy < env.height:
        front = env.grid.get(fx, fy)
    if skill == "pickup":
        if env.carrying is not None:
            return "hands_full"
        if front is None or front.type != "key" or front.color != color:
            return "wrong_orientation_or_wrong_cell"
        return "unexpected_failure"
    if front is None or front.type != "door" or front.color != color:
        return "wrong_orientation_or_wrong_cell"
    if env.carrying is None:
        return "missing_key"
    if env.carrying.type != "key":
        return "hands_full"
    if env.carrying.color != color:
        return "wrong_key_color"
    return "unexpected_failure"


def cell_blocks(cell) -> bool:
    if cell is None:
        return False
    if cell.type == "door" and cell.is_open:
        return False
    return True


def legal_locomotion(env: HandoffRoom):
    acts = [LEFT, RIGHT]
    fx, fy = front_xy(env)
    if 0 <= fx < env.width and 0 <= fy < env.height:
        if not cell_blocks(env.grid.get(fx, fy)):
            acts.append(FORWARD)
    return acts


def blocked_map(env: HandoffRoom):
    blocked = np.ones((env.width, env.height), dtype=bool)
    for x in range(env.width):
        for y in range(env.height):
            blocked[x, y] = cell_blocks(env.grid.get(x, y))
    return blocked


def bfs_to_pose(env: HandoffRoom, goal):
    start = pose_of(env)
    if start == tuple(goal):
        return []
    blocked = blocked_map(env)
    goal = (int(goal[0]), int(goal[1]), int(goal[2]))
    if not (0 <= goal[0] < env.width and 0 <= goal[1] < env.height):
        return None
    if blocked[goal[0], goal[1]]:
        return None
    queue = [start]
    prev = {start: None}
    prev_a = {}
    head = 0
    found = False
    while head < len(queue):
        x, y, d = queue[head]
        head += 1
        neighbors = (
            (LEFT, x, y, (d + 3) % 4),
            (RIGHT, x, y, (d + 1) % 4),
        )
        dx, dy = DIRS[d]
        nx, ny = x + dx, y + dy
        if 0 <= nx < env.width and 0 <= ny < env.height and not blocked[nx, ny]:
            neighbors = neighbors + ((FORWARD, nx, ny, d),)
        for a, sx, sy, sd in neighbors:
            state = (sx, sy, sd)
            if state in prev:
                continue
            prev[state] = (x, y, d)
            prev_a[state] = a
            if state == goal:
                found = True
                break
            queue.append(state)
        if found:
            break
    if goal not in prev:
        return None
    path = []
    state = goal
    while prev[state] is not None:
        path.append(prev_a[state])
        state = prev[state]
    path.reverse()
    return path


def path_to_face(env: HandoffRoom, obj_xy):
    ox, oy = int(obj_xy[0]), int(obj_xy[1])
    candidates = (
        (ox - 1, oy, 0),
        (ox, oy - 1, 1),
        (ox + 1, oy, 2),
        (ox, oy + 1, 3),
    )
    best = None
    for pose in candidates:
        path = bfs_to_pose(env, pose)
        if path is None:
            continue
        if best is None or len(path) < len(best):
            best = path
    return best


def facing_obj(env: HandoffRoom, obj_xy) -> bool:
    return front_xy(env) == (int(obj_xy[0]), int(obj_xy[1]))
