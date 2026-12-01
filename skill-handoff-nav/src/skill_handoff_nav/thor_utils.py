"""AI2-THOR helpers for skill-handoff state collection.

The controller always uses CloudRendering. Object and agent fields are read
with a few aliases so small metadata differences across AI2-THOR builds do not
silently drop a state.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from PIL import Image


class ThorError(RuntimeError):
    """Raised when the simulator cannot produce a usable state."""


EXPECTED_PYTHON_PREFIX = "/gluster/envs/users/songhaoxuan/skillnav39"

STRUCTURAL_OBJECT_TYPES = {
    "Floor",
    "Wall",
    "Ceiling",
    "Window",
    "Door",
    "Doorway",
    "Doorframe",
    "Room",
}


def create_controller(
    scene: str,
    width: int = 300,
    height: int = 300,
    visibility_distance: float = 15.0,
    grid_size: float = 0.25,
    rotate_step_degrees: int = 90,
    field_of_view: int = 90,
):
    """Start a headless AI2-THOR controller.

    ``visibility_distance`` is intentionally larger than the approach radius.
    LocateTarget should be able to see a target that is still too far to
    interact with. The approach threshold itself is applied later in Python.
    """

    try:
        from ai2thor.controller import Controller
        from ai2thor.platform import CloudRendering
    except Exception as exc:
        raise ThorError(
            "Could not import ai2thor. Run this project with "
            f"{EXPECTED_PYTHON_PREFIX}/bin/python. Import error: {exc}"
        ) from exc

    kwargs = dict(
        scene=scene,
        platform=CloudRendering,
        width=int(width),
        height=int(height),
        renderDepthImage=True,
        renderInstanceSegmentation=False,
        gridSize=float(grid_size),
        rotateStepDegrees=int(rotate_step_degrees),
        visibilityDistance=float(visibility_distance),
        fieldOfView=int(field_of_view),
        snapToGrid=True,
    )
    try:
        controller = Controller(**kwargs)
    except TypeError as exc:
        raise ThorError(
            "This AI2-THOR build rejected Controller kwargs. "
            "Do not switch to the old vlnce environment. "
            f"kwargs={sorted(kwargs)}. error={exc}"
        ) from exc
    except Exception as exc:
        raise ThorError(
            "AI2-THOR CloudRendering failed to start. "
            f"scene={scene}. error={exc}"
        ) from exc
    return controller


def get_reachable_positions(controller) -> List[Dict[str, float]]:
    event = controller.step(action="GetReachablePositions")
    positions = None
    if event is not None and event.metadata is not None:
        positions = event.metadata.get("actionReturn")
    if not positions:
        message = ""
        if event is not None and event.metadata is not None:
            message = str(event.metadata.get("errorMessage") or "")
        raise ThorError(f"GetReachablePositions returned no positions. {message}".strip())

    cleaned: List[Dict[str, float]] = []
    for pos in positions:
        try:
            cleaned.append(
                {
                    "x": float(pos["x"]),
                    "y": float(pos["y"]),
                    "z": float(pos["z"]),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ThorError(f"Unreadable reachable position: {pos!r}") from exc
    if not cleaned:
        raise ThorError("GetReachablePositions produced an empty position list.")
    return cleaned


def teleport_agent(controller, position: Mapping[str, float], yaw: float, horizon: float):
    """Teleport with TeleportFull and return the event.

    Returns None when the simulator rejects the pose. Callers skip that pose.
    A raised ThorError means the action itself could not be issued.
    """

    pos = {
        "x": float(position["x"]),
        "y": float(position["y"]),
        "z": float(position["z"]),
    }
    rotation = {"x": 0.0, "y": float(yaw), "z": 0.0}
    try:
        event = controller.step(
            action="TeleportFull",
            position=pos,
            rotation=rotation,
            horizon=float(horizon),
            standing=True,
        )
    except TypeError:
        # Older action signatures take flat coordinates instead of a position dict.
        try:
            event = controller.step(
                action="TeleportFull",
                x=pos["x"],
                y=pos["y"],
                z=pos["z"],
                rotation=rotation,
                horizon=float(horizon),
                standing=True,
            )
        except Exception as exc:
            raise ThorError(f"TeleportFull could not be issued: {exc}") from exc
    except Exception as exc:
        raise ThorError(f"TeleportFull could not be issued: {exc}") from exc

    if event is None or event.metadata is None:
        raise ThorError("TeleportFull returned an empty event.")
    if not bool(event.metadata.get("lastActionSuccess", False)):
        return None
    return event


def find_object_by_id(metadata: Mapping[str, Any], object_id: str) -> Dict[str, Any]:
    objects = metadata.get("objects") or []
    for obj in objects:
        if obj.get("objectId") == object_id or obj.get("object_id") == object_id:
            return obj
    raise ThorError(f"Target objectId {object_id!r} is not in this event.")


def find_objects_by_type(objects: Iterable[Mapping[str, Any]], object_type: str) -> List[Mapping[str, Any]]:
    return [obj for obj in objects if obj.get("objectType") == object_type or obj.get("object_type") == object_type]


def finite_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def position_dict(value: Any, what: str) -> Dict[str, float]:
    if not isinstance(value, Mapping):
        raise ThorError(f"{what} position is missing or not a mapping: {value!r}")
    try:
        return {"x": float(value["x"]), "y": float(value["y"]), "z": float(value["z"])}
    except (KeyError, TypeError, ValueError) as exc:
        raise ThorError(f"{what} position is unreadable: {value!r}") from exc


def euclidean_distance(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    return math.sqrt(
        (float(a["x"]) - float(b["x"])) ** 2
        + (float(a["y"]) - float(b["y"])) ** 2
        + (float(a["z"]) - float(b["z"])) ** 2
    )


def xz_distance(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    return math.sqrt((float(a["x"]) - float(b["x"])) ** 2 + (float(a["z"]) - float(b["z"])) ** 2)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _first_key(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def read_agent_state(metadata: Mapping[str, Any]) -> Dict[str, Any]:
    agent = metadata.get("agent")
    if not isinstance(agent, Mapping):
        raise ThorError("Event metadata has no agent block after teleport.")
    position = position_dict(_first_key(agent, ("position",)) or agent.get("position"), "agent")
    rotation_raw = _first_key(agent, ("rotation",))
    rotation = position_dict(rotation_raw, "agent rotation")
    horizon = finite_float(_first_key(agent, ("cameraHorizon", "horizon", "camera_horizon")))
    if horizon is None:
        horizon = finite_float(metadata.get("cameraHorizon"))
    if horizon is None:
        raise ThorError(f"Agent cameraHorizon is missing: {agent!r}")
    return {
        "position": position,
        "rotation": rotation,
        "cameraHorizon": horizon,
    }


def read_target_state(obj: Mapping[str, Any], agent_position: Mapping[str, float]) -> Dict[str, Any]:
    object_id = obj.get("objectId") or obj.get("object_id")
    object_type = obj.get("objectType") or obj.get("object_type")
    if not object_id or not object_type:
        raise ThorError(f"Object is missing objectId or objectType: {obj!r}")

    if "visible" in obj:
        visible = _as_bool(obj.get("visible"))
    elif "isVisible" in obj:
        visible = _as_bool(obj.get("isVisible"))
    else:
        raise ThorError(
            "Object metadata has neither 'visible' nor 'isVisible'. "
            f"objectId={object_id} keys={sorted(obj.keys())}"
        )

    interactable_value = _first_key(obj, ("isInteractable", "interactable", "objectInteractable"))
    if interactable_value is None and not any(key in obj for key in ("isInteractable", "interactable", "objectInteractable")):
        raise ThorError(
            "Object metadata has no interactable field. "
            f"objectId={object_id} keys={sorted(obj.keys())}"
        )
    interactable = _as_bool(interactable_value)

    position = position_dict(obj.get("position"), "target")
    distance = finite_float(_first_key(obj, ("distance", "distanceToAgent", "dist")))
    distance_source = "metadata"
    if distance is None:
        distance = euclidean_distance(agent_position, position)
        distance_source = "euclidean"
    return {
        "object_id": str(object_id),
        "object_type": str(object_type),
        "visible": bool(visible),
        "interactable": bool(interactable),
        "distance": float(distance),
        "distance_source": distance_source,
        "position": position,
    }


def label_handoff(visible: bool, interactable: bool, distance: Optional[float], ready_distance: float = 1.0) -> Dict[str, Any]:
    """Label LocateTarget completion and ApproachTarget readiness.

    When several failure reasons apply, the first match in this order wins:
    ready, target_not_visible, target_visible_but_too_far,
    target_visible_but_not_interactable, target_visible_but_not_ready.
    """

    distance_ok = distance is not None and float(distance) <= float(ready_distance)
    if visible and interactable and distance_ok:
        failure_type = "ready"
        current_complete = 1
        next_ready = 1
    elif not visible:
        failure_type = "target_not_visible"
        current_complete = 0
        next_ready = 0
    elif distance is not None and float(distance) > float(ready_distance):
        failure_type = "target_visible_but_too_far"
        current_complete = 1
        next_ready = 0
    elif not interactable:
        failure_type = "target_visible_but_not_interactable"
        current_complete = 1
        next_ready = 0
    else:
        failure_type = "target_visible_but_not_ready"
        current_complete = 1
        next_ready = 0
    premature = 1 if current_complete == 1 and next_ready == 0 else 0
    return {
        "current_skill_complete": current_complete,
        "next_skill_ready": next_ready,
        "premature_handoff": premature,
        "failure_type": failure_type,
    }


def save_rgb(frame: np.ndarray, path: str) -> None:
    if frame is None:
        raise ThorError(f"RGB frame is missing, cannot write {path}")
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ThorError(f"Unexpected RGB shape {array.shape} for {path}")
    if array.shape[-1] == 4:
        array = array[:, :, :3]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def save_depth(depth_frame: np.ndarray, path: str) -> None:
    if depth_frame is None:
        raise ThorError(
            f"Depth frame is missing, cannot write {path}. "
            "Controller must be created with renderDepthImage=True."
        )
    array = np.asarray(depth_frame, dtype=np.float32)
    if array.ndim != 2:
        raise ThorError(f"Unexpected depth shape {array.shape} for {path}")
    np.save(path, array)


def yaw_towards(agent_position: Mapping[str, float], target_position: Mapping[str, float]) -> float:
    """Unity/AI2-THOR yaw that looks from the agent toward the target on the floor plane."""

    dx = float(target_position["x"]) - float(agent_position["x"])
    dz = float(target_position["z"]) - float(agent_position["z"])
    if abs(dx) < 1e-6 and abs(dz) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(dx, dz))


def snap_yaw(yaw: float, candidates: Sequence[int] = (0, 90, 180, 270)) -> int:
    def angular_distance(a: float, b: float) -> float:
        diff = abs(a - b) % 360.0
        return min(diff, 360.0 - diff)

    return int(min(candidates, key=lambda candidate: angular_distance(yaw, float(candidate))))


def object_types_in_scene(objects: Iterable[Mapping[str, Any]]) -> List[str]:
    types = set()
    for obj in objects:
        object_type = obj.get("objectType") or obj.get("object_type")
        if object_type:
            types.add(str(object_type))
    return sorted(types)
