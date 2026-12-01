"""Collect LocateTarget -> ApproachTarget handoff states in AI2-THOR.

Each scene contributes at least 60 poses. Sampling is stratified so the set
contains target-visible-but-not-ready states, not only poses next to the target.
"""

from __future__ import annotations

import json
import random
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from skill_handoff_nav.thor_utils import (
    EXPECTED_PYTHON_PREFIX,
    STRUCTURAL_OBJECT_TYPES,
    ThorError,
    create_controller,
    find_object_by_id,
    find_objects_by_type,
    get_reachable_positions,
    label_handoff,
    object_types_in_scene,
    read_agent_state,
    read_target_state,
    save_depth,
    save_rgb,
    snap_yaw,
    teleport_agent,
    xz_distance,
    yaw_towards,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "outputs" / "dataset"
RGB_DIR = DATASET_DIR / "rgb"
DEPTH_DIR = DATASET_DIR / "depth"
JSONL_PATH = DATASET_DIR / "handoff_states.jsonl"
CONFIG_PATH = DATASET_DIR / "generation_config.json"

SCENES = [
    "FloorPlan1",
    "FloorPlan2",
    "FloorPlan3",
    "FloorPlan4",
    "FloorPlan5",
    "FloorPlan201",
    "FloorPlan202",
    "FloorPlan203",
    "FloorPlan204",
    "FloorPlan205",
]
PREFERRED_TYPES = ["Chair", "Sofa", "Bed", "Toilet", "Television", "Mug", "Book"]
YAWS = (0, 90, 180, 270)
HORIZONS = (0, -30, 30)

SEED = 42
MIN_SAMPLES_PER_SCENE = 60
READY_DISTANCE_M = 1.0
VISIBILITY_DISTANCE_M = 15.0
IMAGE_SIZE = 300
MAX_ATTEMPTS_PER_SCENE = 520

REQUIRED_COUNTS = {
    "ready": 8,
    "target_visible_but_too_far": 8,
    "target_not_visible": 8,
}
KEEP_CAPS = {
    "ready": 18,
    "target_visible_but_too_far": 30,
    "target_not_visible": 18,
    "target_visible_but_not_interactable": 12,
    "target_visible_but_not_ready": 12,
}


def log(message: str) -> None:
    print(message, flush=True)


def assert_interpreter() -> None:
    executable = str(Path(sys.executable).resolve())
    prefix = str(Path(EXPECTED_PYTHON_PREFIX).resolve())
    if not executable.startswith(prefix + "/"):
        raise SystemExit(
            "Refusing to generate data with the wrong interpreter.\n"
            f"current python: {executable}\n"
            f"required prefix: {prefix}"
        )


def choose_target(
    objects: Sequence[Mapping[str, Any]],
    reachable: Sequence[Mapping[str, float]],
    scene_index: int,
    rng: random.Random,
) -> Mapping[str, Any]:
    present = object_types_in_scene(objects)
    preferred_present = [name for name in PREFERRED_TYPES if name in present]
    if preferred_present:
        object_type = preferred_present[scene_index % len(preferred_present)]
    else:
        fallback = [name for name in present if name not in STRUCTURAL_OBJECT_TYPES]
        if not fallback:
            fallback = list(present)
        if not fallback:
            raise ThorError("Scene has no objects to use as a navigation target.")
        object_type = fallback[rng.randrange(len(fallback))]
        log(f"preferred types missing; fallback target type={object_type}")

    instances = list(find_objects_by_type(objects, object_type))
    if not instances:
        raise ThorError(f"Selected type {object_type} disappeared from the object list.")

    center_x = sorted(float(pos["x"]) for pos in reachable)[len(reachable) // 2]
    center_z = sorted(float(pos["z"]) for pos in reachable)[len(reachable) // 2]

    def centrality(obj: Mapping[str, Any]) -> Tuple[float, str]:
        position = obj.get("position") or {}
        dx = float(position.get("x", 0.0)) - center_x
        dz = float(position.get("z", 0.0)) - center_z
        return (dx * dx + dz * dz, str(obj.get("objectId", "")))

    return min(instances, key=centrality)


def pose_key(position: Mapping[str, float], yaw: int, horizon: int) -> Tuple[float, float, float, int, int]:
    return (
        round(float(position["x"]), 3),
        round(float(position["y"]), 3),
        round(float(position["z"]), 3),
        int(yaw) % 360,
        int(horizon),
    )


def build_schedule(
    positions: Sequence[Mapping[str, float]],
    target_position: Mapping[str, float],
    rng: random.Random,
) -> Tuple[List[Tuple[Dict[str, float], int, int]], List[Tuple[Dict[str, float], int, int]]]:
    near: List[Dict[str, float]] = []
    mid: List[Dict[str, float]] = []
    far: List[Dict[str, float]] = []
    for pos in positions:
        item = {"x": float(pos["x"]), "y": float(pos["y"]), "z": float(pos["z"])}
        distance = xz_distance(item, target_position)
        if distance <= 1.3:
            near.append(item)
        elif distance <= 3.2:
            mid.append(item)
        else:
            far.append(item)
    rng.shuffle(near)
    rng.shuffle(mid)
    rng.shuffle(far)

    priority: List[Tuple[Dict[str, float], int, int]] = []

    def add(pos: Mapping[str, float], yaw: int, horizon: int) -> None:
        priority.append(
            ({"x": float(pos["x"]), "y": float(pos["y"]), "z": float(pos["z"])}, int(yaw) % 360, int(horizon))
        )

    for pos in near[:36]:
        facing = snap_yaw(yaw_towards(pos, target_position))
        add(pos, facing, 0)
        add(pos, facing, -30)
    for pos in mid[:36]:
        facing = snap_yaw(yaw_towards(pos, target_position))
        for horizon in HORIZONS:
            add(pos, facing, horizon)
    for pos in far[:28]:
        facing = snap_yaw(yaw_towards(pos, target_position))
        away = (facing + 180) % 360
        add(pos, facing, 0)
        add(pos, facing, 30)
        add(pos, away, 0)

    extra: List[Tuple[Dict[str, float], int, int]] = []
    for pos in positions:
        item = {"x": float(pos["x"]), "y": float(pos["y"]), "z": float(pos["z"])}
        for yaw in YAWS:
            extra.append((item, int(yaw), 0))
    rng.shuffle(extra)

    def dedup(items: Sequence[Tuple[Dict[str, float], int, int]], seen: set) -> List[Tuple[Dict[str, float], int, int]]:
        unique: List[Tuple[Dict[str, float], int, int]] = []
        for pos, yaw, horizon in items:
            key = pose_key(pos, yaw, horizon)
            if key in seen:
                continue
            seen.add(key)
            unique.append((pos, yaw, horizon))
        return unique

    seen: set = set()
    return dedup(priority, seen), dedup(extra, seen)


def requirements_met(counts: Counter) -> bool:
    return all(counts[name] >= need for name, need in REQUIRED_COUNTS.items())


def should_keep(failure_type: str, counts: Counter, total: int, filling: bool) -> bool:
    if total >= MIN_SAMPLES_PER_SCENE and requirements_met(counts):
        return False
    cap = KEEP_CAPS.get(failure_type, MIN_SAMPLES_PER_SCENE)
    if counts[failure_type] >= cap:
        return False
    if filling:
        return total < MIN_SAMPLES_PER_SCENE
    required = REQUIRED_COUNTS.get(failure_type)
    if required is not None and counts[failure_type] < required:
        return True
    if failure_type not in REQUIRED_COUNTS:
        return True
    return False


def make_record(
    episode_id: str,
    scene: str,
    agent_state: Mapping[str, Any],
    target_state: Mapping[str, Any],
    labels: Mapping[str, Any],
    rgb_path: Path,
    depth_path: Path,
) -> Dict[str, Any]:
    return {
        "episode_id": episode_id,
        "scene": scene,
        "target_object_id": target_state["object_id"],
        "target_object_type": target_state["object_type"],
        "current_skill": "LocateTarget",
        "next_skill": "ApproachTarget",
        "current_skill_complete": int(labels["current_skill_complete"]),
        "next_skill_ready": int(labels["next_skill_ready"]),
        "premature_handoff": int(labels["premature_handoff"]),
        "failure_type": labels["failure_type"],
        "target_visible": bool(target_state["visible"]),
        "target_interactable": bool(target_state["interactable"]),
        "target_distance": float(target_state["distance"]),
        "target_distance_source": target_state["distance_source"],
        "agent_position": agent_state["position"],
        "agent_rotation": agent_state["rotation"],
        "agent_camera_horizon": float(agent_state["cameraHorizon"]),
        "target_position": target_state["position"],
        "rgb_path": str(rgb_path.relative_to(PROJECT_ROOT)),
        "depth_path": str(depth_path.relative_to(PROJECT_ROOT)),
    }


def collect_scene(controller, scene: str, scene_index: int, rng: random.Random, reset_scene: bool) -> List[Dict[str, Any]]:
    log(f"scene={scene} ({scene_index + 1}/{len(SCENES)}) reset={reset_scene}")
    if reset_scene:
        controller.reset(scene=scene)
    initial = controller.last_event
    if initial is None or initial.metadata is None:
        raise ThorError(f"{scene}: simulator returned no metadata after scene load.")
    objects = initial.metadata.get("objects") or []
    reachable = get_reachable_positions(controller)
    target = choose_target(objects, reachable, scene_index, rng)
    target_id = str(target.get("objectId"))
    target_type = str(target.get("objectType"))
    target_position = target.get("position") or {}
    log(
        f"scene={scene} target_type={target_type} target_id={target_id} "
        f"reachable={len(reachable)}"
    )

    priority, extra = build_schedule(reachable, target_position, rng)
    samples: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    attempts = 0
    rejected_poses = 0

    def visit(schedule: Sequence[Tuple[Dict[str, float], int, int]], filling: bool) -> None:
        nonlocal attempts, rejected_poses
        for position, yaw, horizon in schedule:
            if len(samples) >= MIN_SAMPLES_PER_SCENE and requirements_met(counts):
                return
            if attempts >= MAX_ATTEMPTS_PER_SCENE:
                return
            attempts += 1
            event = teleport_agent(controller, position, yaw, horizon)
            if event is None:
                rejected_poses += 1
                if attempts % 25 == 0:
                    log(
                        f"scene={scene} progress attempts={attempts} valid={len(samples)}/{MIN_SAMPLES_PER_SCENE} "
                        f"target_type={target_type} rejected_poses={rejected_poses} failure_counts={dict(counts)}"
                    )
                continue
            agent_state = read_agent_state(event.metadata)
            target_obj = find_object_by_id(event.metadata, target_id)
            target_state = read_target_state(target_obj, agent_state["position"])
            labels = label_handoff(
                target_state["visible"],
                target_state["interactable"],
                target_state["distance"],
                READY_DISTANCE_M,
            )
            failure_type = str(labels["failure_type"])
            if not should_keep(failure_type, counts, len(samples), filling):
                if attempts % 25 == 0:
                    log(
                        f"scene={scene} progress attempts={attempts} valid={len(samples)}/{MIN_SAMPLES_PER_SCENE} "
                        f"target_type={target_type} failure_counts={dict(counts)} last={failure_type}"
                    )
                continue

            episode_id = f"{scene}_{target_type}_{len(samples):04d}"
            rgb_path = RGB_DIR / f"{episode_id}.png"
            depth_path = DEPTH_DIR / f"{episode_id}.npy"
            save_rgb(event.frame, str(rgb_path))
            save_depth(event.depth_frame, str(depth_path))
            samples.append(make_record(episode_id, scene, agent_state, target_state, labels, rgb_path, depth_path))
            counts[failure_type] += 1
            log(
                f"scene={scene} progress attempts={attempts} valid={len(samples)}/{MIN_SAMPLES_PER_SCENE} "
                f"target_type={target_type} failure_counts={dict(counts)}"
            )

    visit(priority, filling=False)
    if len(samples) < MIN_SAMPLES_PER_SCENE or not requirements_met(counts):
        visit(extra, filling=True)

    premature = sum(int(sample["premature_handoff"]) for sample in samples)
    visible = sum(1 for sample in samples if sample["target_visible"])
    log(
        f"scene={scene} done valid={len(samples)} attempts={attempts} rejected_poses={rejected_poses} "
        f"target_type={target_type} failure_counts={dict(counts)} premature={premature} visible={visible}"
    )
    if len(samples) < MIN_SAMPLES_PER_SCENE:
        raise ThorError(
            f"{scene} produced {len(samples)} samples, fewer than {MIN_SAMPLES_PER_SCENE}. "
            f"failure_counts={dict(counts)} reachable={len(reachable)} attempts={attempts} "
            f"rejected_poses={rejected_poses}."
        )
    if premature <= 0 or counts["target_visible_but_too_far"] <= 0:
        raise ThorError(
            f"{scene} did not yield a visible-but-not-ready handoff state. "
            f"failure_counts={dict(counts)} premature={premature} visible={visible}.\n"
            "Checks: (1) mid/far reachable poses facing the target were tried; "
            "(2) visible-but-not-interactable states are kept when they appear; "
            "(3) visible, isInteractable, and distance are read from object metadata, "
            "with Euclidean distance only if metadata distance is missing; "
            "(4) near poses are capped so the scene is not sampled only beside the target; "
            "(5) TeleportFull poses with lastActionSuccess=false are dropped, so a failed "
            "teleport is not stored as a state."
        )
    return samples


def dependency_versions() -> str:
    lines = [f"python: {sys.version}", f"executable: {sys.executable}"]
    try:
        import numpy

        lines.append(f"numpy: {numpy.__version__} ({numpy.__file__})")
    except Exception as exc:
        lines.append(f"numpy import failed: {exc}")
    try:
        import ai2thor

        lines.append(f"ai2thor: {getattr(ai2thor, '__version__', 'unknown')} ({ai2thor.__file__})")
    except Exception as exc:
        lines.append(f"ai2thor import failed: {exc}")
    return "\n".join(lines)


def suggest_fix(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(token in text for token in ("cloud", "vulkan", "display", "renderer", "libgl", "egl")):
        return (
            "CloudRendering failed. Inspect the traceback, python path, and LD_LIBRARY_PATH. "
            "Do not switch to the vlnce environment, do not delete skillnav39, and do not edit system libraries."
        )
    if any(token in text for token in ("premature", "visible", "too_far", "samples")):
        return (
            "Sampling did not separate LocateTarget completion from ApproachTarget readiness. "
            "Check visibilityDistance, TeleportFull success, and the visible / isInteractable / distance fields "
            "before changing the conclusion."
        )
    return (
        "Stop at this error. Use the traceback, the command, and the dependency versions above. "
        "Do not continue with a partial dataset."
    )


def write_dataset(samples: Sequence[Mapping[str, Any]]) -> None:
    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JSONL_PATH.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=True) + "\n")


def write_config() -> None:
    payload = {
        "seed": SEED,
        "scenes": SCENES,
        "preferred_types": PREFERRED_TYPES,
        "min_samples_per_scene": MIN_SAMPLES_PER_SCENE,
        "ready_distance_m": READY_DISTANCE_M,
        "visibility_distance_m": VISIBILITY_DISTANCE_M,
        "image_size": IMAGE_SIZE,
        "yaws": list(YAWS),
        "horizons": list(HORIZONS),
        "platform": "CloudRendering",
        "depth_format": "float32 npy meters",
        "notes": (
            "visibility_distance_m is larger than ready_distance_m so a target can be visible "
            "before ApproachTarget is ready. Handoff labels still use the 1.0m rule."
        ),
    }
    CONFIG_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run() -> None:
    assert_interpreter()
    RGB_DIR.mkdir(parents=True, exist_ok=True)
    DEPTH_DIR.mkdir(parents=True, exist_ok=True)
    log(dependency_versions())
    write_config()
    rng = random.Random(SEED)
    controller = None
    all_samples: List[Dict[str, Any]] = []
    try:
        log(f"starting CloudRendering scene={SCENES[0]} visibility_distance={VISIBILITY_DISTANCE_M}")
        controller = create_controller(
            SCENES[0],
            width=IMAGE_SIZE,
            height=IMAGE_SIZE,
            visibility_distance=VISIBILITY_DISTANCE_M,
        )
        for scene_index, scene in enumerate(SCENES):
            all_samples.extend(collect_scene(controller, scene, scene_index, rng, reset_scene=scene_index > 0))
    finally:
        if controller is not None:
            controller.stop()

    write_dataset(all_samples)
    counts = Counter(sample["failure_type"] for sample in all_samples)
    premature = sum(int(sample["premature_handoff"]) for sample in all_samples)
    log(
        f"dataset_done samples={len(all_samples)} premature={premature} "
        f"failure_counts={dict(counts)} jsonl={JSONL_PATH}"
    )


def main() -> None:
    try:
        run()
    except Exception as exc:
        print("DATASET_GENERATION_FAILED", file=sys.stderr)
        print(f"command: {' '.join(sys.argv)}", file=sys.stderr)
        print(dependency_versions(), file=sys.stderr)
        traceback.print_exc()
        print(f"suggested_fix: {suggest_fix(exc)}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
