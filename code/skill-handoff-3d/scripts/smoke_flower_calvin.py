#!/usr/bin/env python3
"""One-chain or 24-chain CALVIN D smoke test.

The rollout follows the official switch: model.reset() at each subtask, a
cached K=10 action chunk, the task oracle after every environment step, and a
360-step cap. It does not import flower_evaluate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from skill_handoff_3d.offline import enable_offline
from skill_handoff_3d.scene_objects import object_pose, pose_set, target_block

enable_offline()

ROOT = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d")
FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
DEBUG_ROOT = Path("/home/songhaoxuan/embodied-nav/data/calvin/calvin_debug_dataset/validation")
MERGED_CONFIG = DEBUG_ROOT / ".hydra" / "merged_config.yaml"
STATISTICS = DEBUG_ROOT / "statistics.yaml"
MANIFEST = ROOT / "outputs" / "manifests" / "gate_dev.json"
TRANSFORMS = FLOWER_ROOT / "conf" / "datamodule" / "transforms" / "calvin_transforms.yaml"
ANNOTATIONS = FLOWER_ROOT / "conf" / "annotations" / "new_playtable_validation.yaml"
OUT_DIR = ROOT / "outputs" / "smoke"
EP_LEN = 360
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
OBS_SPACE = {
    "rgb_obs": ["rgb_static", "rgb_gripper"],
    "depth_obs": [],
    "state_obs": ["robot_obs"],
    "actions": ["rel_actions"],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_chains(max_chains: int):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    wanted = manifest["script2_reference_chain_ids"][:max_chains]
    if len(wanted) != max_chains:
        raise RuntimeError(f"manifest has {len(wanted)} reference ids, wanted {max_chains}")
    by_id = {record["chain_id"]: record for record in manifest["chains"]}
    return [by_id[chain_id] for chain_id in wanted]


def load_annotations():
    from omegaconf import OmegaConf

    return OmegaConf.to_container(OmegaConf.load(ANNOTATIONS), resolve=True)


def val_transforms():
    import hydra
    from omegaconf import OmegaConf
    from torchvision import transforms
    from flower.utils.transforms import ScaleImageTensor

    cfg = OmegaConf.load(TRANSFORMS)
    official = {
        camera: transforms.Compose([hydra.utils.instantiate(item) for item in cfg.val[camera]])
        for camera in ("rgb_static", "rgb_gripper")
    }
    slim = {
        camera: transforms.Compose(
            [
                transforms.Resize(224, antialias=True),
                ScaleImageTensor(),
                transforms.Normalize(mean=MEAN, std=STD),
            ]
        )
        for camera in ("rgb_static", "rgb_gripper")
    }
    return official, slim


def _as_model_input(processed):
    import torch

    return {
        "rgb_obs": {
            key: value.unsqueeze(0)
            for key, value in processed["rgb_obs"].items()
        }
    }


def official_preprocess(frames, official):
    import torch
    from flower.datasets.utils.episode_utils import process_rgb

    flat = {key: frames[key] for key in ("rgb_static", "rgb_gripper")}
    processed = process_rgb(flat, OBS_SPACE, official, device=torch.device("cpu"))
    return _as_model_input(processed)


def slim_preprocess(frames, slim):
    import numpy as np
    import torch

    tensors = {}
    for key, image in frames.items():
        array = np.ascontiguousarray(image)
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        tensors[key] = slim[key](tensor).unsqueeze(0)
    return {"rgb_obs": tensors}


def discretize_gripper(action):
    """The only environment action entry. The array that reaches env.step is float32."""
    from skill_handoff_3d.env_action import env_command

    return env_command(action)


def compare_preprocess_and_actions(model, frames):
    import torch

    official, slim = val_transforms()
    official_obs = official_preprocess(frames, official)
    slim_obs = slim_preprocess(frames, slim)
    input_diff = {}
    for key in ("rgb_static", "rgb_gripper"):
        delta = (official_obs["rgb_obs"][key] - slim_obs["rgb_obs"][key]).abs()
        input_diff[key] = {
            "shape": list(official_obs["rgb_obs"][key].shape),
            "max_abs_diff": float(delta.max().item()),
            "equal": bool(torch.equal(official_obs["rgb_obs"][key], slim_obs["rgb_obs"][key])),
        }
        if not input_diff[key]["equal"]:
            raise RuntimeError(f"{key} preprocess max diff {input_diff[key]['max_abs_diff']}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(123)
    noise = torch.randn(1, 10, 7, generator=generator)
    text = "pick up the red block"

    def run(obs):
        real = torch.randn

        def fixed(*args, **kwargs):
            return noise.to(device=kwargs.get("device", obs["rgb_obs"]["rgb_static"].device))

        torch.randn = fixed
        try:
            with torch.inference_mode():
                return model(obs, {"lang_text": text}).detach().cpu()
        finally:
            torch.randn = real

    official_action = run(official_obs)
    slim_action = run(slim_obs)
    action_delta = (official_action - slim_action).abs()
    official_gripper = [int(1 if value > 0 else -1) for value in official_action[0, :, -1].tolist()]
    slim_gripper = [int(1 if value > 0 else -1) for value in slim_action[0, :, -1].tolist()]
    report = {
        "input_diff": input_diff,
        "action_shape": list(official_action.shape),
        "action_max_abs_diff": float(action_delta.max().item()),
        "action_equal": bool(torch.equal(official_action, slim_action)),
        "first_action_equal": bool(torch.equal(official_action[0, 0], slim_action[0, 0])),
        "gripper_commands_equal": official_gripper == slim_gripper,
        "first_gripper_command": official_gripper[0],
        "gripper_commands": official_gripper,
    }
    if not report["action_equal"] or not report["gripper_commands_equal"]:
        raise RuntimeError(f"action alignment failed: {report}")
    return report


def build_env(backend="pybullet_direct"):
    """Build one play-table env.

    ``pybullet_direct`` is the TinyRenderer DIRECT path. ``mesa_surfaceless_egl``
    loads the PyBullet EGL plugin and is only used from a CPU subprocess.
    """
    import hydra
    from omegaconf import OmegaConf

    if backend not in ("pybullet_direct", "mesa_surfaceless_egl"):
        raise RuntimeError(f"unknown render backend {backend}")
    cfg = OmegaConf.load(MERGED_CONFIG)
    del cfg.cameras["tactile"]
    cfg.env.use_egl = backend == "mesa_surfaceless_egl"
    cfg.env.use_vr = False
    cfg.env.show_gui = False
    cfg.env.use_scene_info = True
    OmegaConf.resolve(cfg)
    env = hydra.utils.instantiate(cfg.env)
    use_egl = bool(cfg.env.use_egl)
    if backend == "pybullet_direct":
        render_backend = "pybullet_direct_cpu_software"
    else:
        render_backend = "mesa_surfaceless_egl"
    effective = {
        "merged_config": str(MERGED_CONFIG),
        "merged_config_sha256": sha256_file(MERGED_CONFIG),
        "statistics": str(STATISTICS),
        "statistics_sha256": sha256_file(STATISTICS),
        "cameras": {
            name: {"width": int(cfg.cameras[name].width), "height": int(cfg.cameras[name].height)}
            for name in cfg.cameras
        },
        "use_egl": use_egl,
        "use_vr": bool(cfg.env.use_vr),
        "show_gui": bool(cfg.env.show_gui),
        "use_scene_info": bool(cfg.env.use_scene_info),
        "render_device": render_backend,
        "render_backend": render_backend,
        "requested_backend": backend,
        "cuda_device": "cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None) else "cpu",
        "physical_gpu_uuid": os.environ.get("SKILL3D_GPU_UUID"),
        "physical_gpu_pci": os.environ.get("SKILL3D_GPU_PCI"),
        "ep_start_end_ids_used": False,
    }
    if use_egl != (backend == "mesa_surfaceless_egl"):
        raise RuntimeError(f"environment config was not applied: {effective}")
    if list(effective["cameras"]) != ["static", "gripper"]:
        raise RuntimeError(f"environment config was not applied: {effective}")
    if int(env.cid) != 0:
        raise RuntimeError(f"play table client is {env.cid}, expected the only client 0")
    return env, effective, hydra.utils.instantiate(cfg.tasks)


def nvml_snapshot():
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=2",
            "--query-gpu=uuid,pci.bus_id,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, pci, used, free, util = [part.strip() for part in gpu.split(",")]
    apps_raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=2",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    apps = []
    if apps_raw:
        for line in apps_raw.splitlines():
            pid_text, memory_text = [part.strip() for part in line.split(",")]
            apps.append({"pid": int(pid_text), "used_memory_mib": int(memory_text)})
    self_pid = os.getpid()
    visible = [item["pid"] for item in apps]
    return {
        "uuid": uuid,
        "pci_bus_id": pci,
        "memory_used_mib": int(used),
        "memory_free_mib": int(free),
        "utilization_gpu_percent": int(util),
        "apps": apps,
        "container_pid": self_pid,
        "nvml_self_pid": self_pid if self_pid in visible else None,
        "shared_gpu_measurement": True,
        "experiment_nvml_memory_mib": None,
    }


def save_png(path: Path, image):
    import numpy as np
    from PIL import Image

    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)
    return {
        "path": str(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "min": int(array.min()),
        "max": int(array.max()),
    }


def task_family(name: str) -> str:
    if name.startswith("rotate_"):
        return "rotate"
    if name.startswith("push_"):
        return "push"
    if name.startswith("lift_"):
        return "lift"
    if name.startswith("move_slider"):
        return "slider"
    if "drawer" in name:
        return "drawer"
    if name.startswith("turn_") or "light" in name or name.endswith("_led"):
        return "light"
    if "stack" in name:
        return "stack"
    if name.startswith("place_"):
        return "place"
    return "other"


def body_names(env):
    names = {}
    robot = getattr(env, "robot", None)
    if robot is not None and getattr(robot, "robot_uid", None) is not None:
        names[int(robot.robot_uid)] = "robot"
    scene = getattr(env, "scene", None)
    if scene is None:
        return names
    for attr in ("movable_objects", "fixed_objects", "doors", "buttons", "switches", "lights"):
        for obj in getattr(scene, attr, []) or []:
            uid = getattr(obj, "uid", None)
            if uid is not None:
                names[int(uid)] = obj.name
    return names


def chunk_brief(chunks):
    import numpy as np

    if not chunks:
        return None

    def pack(chunk):
        return np.round(np.asarray(chunk, dtype=np.float32), 4).tolist()

    return {
        "n_chunks": len(chunks),
        "first": pack(chunks[0]),
        "mid": pack(chunks[len(chunks) // 2]),
        "last": pack(chunks[-1]),
    }


def action_stats(actions):
    import numpy as np

    if not actions:
        return None
    values = np.stack(actions).astype(np.float32)
    return {
        "min": np.round(values.min(axis=0), 4).tolist(),
        "max": np.round(values.max(axis=0), 4).tolist(),
        "mean": np.round(values.mean(axis=0), 4).tolist(),
        "finite": bool(np.isfinite(values).all()),
    }


def gripper_summary(commands):
    runs = []
    for value in commands:
        if not runs or runs[-1]["value"] != value:
            runs.append({"value": int(value), "count": 1})
        else:
            runs[-1]["count"] += 1
    return {
        "n": len(commands),
        "n_open": sum(1 for value in commands if value > 0),
        "n_close": sum(1 for value in commands if value < 0),
        "runs": runs,
    }


def time_stats(samples):
    if not samples:
        return {"n": 0, "sum": 0.0, "min": None, "max": None, "mean": None}
    total = float(sum(samples))
    return {
        "n": len(samples),
        "sum": total,
        "min": min(samples),
        "max": max(samples),
        "mean": total / len(samples),
    }


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_chunk(seed: int, chain_id: str, subtask_idx: int, chunk_idx: int) -> dict:
    """Lock Torch CPU and CUDA noise before one new action chunk."""
    import torch

    material = f"{int(seed)}|{chain_id}|{int(subtask_idx)}|{int(chunk_idx)}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    value = int(digest[:16], 16) % (2**31 - 1)
    torch.manual_seed(value)
    cuda_hash = None
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
        cuda_hash = hashlib.sha256(torch.cuda.get_rng_state().detach().cpu().numpy().tobytes()).hexdigest()
    cpu_hash = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    return {
        "material": material,
        "material_sha256": digest,
        "torch_seed": int(value),
        "cpu_rng_sha256": cpu_hash,
        "cuda_rng_sha256": cuda_hash,
        "subtask_idx": int(subtask_idx),
        "chunk_idx": int(chunk_idx),
    }


MESA_EXTRA = {"SKILL3D_RENDERER_MODE": "passthrough", "LP_NUM_THREADS": "8"}
MESA_JSONL = OUT_DIR / "ref24_mesa_chains.jsonl"
MESA_SUMMARY = OUT_DIR / "ref24_mesa_summary.json"
MESA_FRAMES = OUT_DIR / "ref24_mesa_frames"
MESA_PRECHECK = ROOT / "outputs" / "audits" / "mesa_backend_cpu_precheck.json"
DIRECT_SUMMARY = OUT_DIR / "ref24_direct_summary.json"
DIRTY_PREFIXES = (
    "code/skill-handoff-3d/logs/",
    "logs/",
    "code/skill-handoff-3d/outputs/smoke/ref24_mesa",
    "code/skill-handoff-3d/outputs/audits/branch_replay_mesa_4",
    "code/skill-handoff-3d/outputs/calib_100",
    "code/skill-handoff-3d/outputs/calib_200_299/",
    "code/skill-handoff-3d/outputs/calib_300_359/",
    # Verified Gate 1A generated data only (not scripts/tests/configs/docs).
    "code/skill-handoff-3d/outputs/gate1a_287/chains/",
    "code/skill-handoff-3d/outputs/gate1a_287/cpu_precheck.json",
    # Gate 1B four-chain GPU pilot outputs (reports / chain ledgers).
    "code/skill-handoff-3d/outputs/gate1b_4chain_gpu/",
    # Gate 1B Natural 100 outputs.
    "code/skill-handoff-3d/outputs/gate1b_natural_100/",
    # Gate 1B Directed non-overlap 187 outputs.
    "code/skill-handoff-3d/outputs/gate1b_directed_187/",
)


def code_dirty():
    text = subprocess.check_output(["git", "-C", "/home/songhaoxuan/embodied-nav", "status", "--porcelain"], text=True)
    revision = git_revision()
    bad = []
    for line in text.splitlines():
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip().strip('"')
        if path.startswith(DIRTY_PREFIXES):
            continue
        bad.append(line)
    return revision, bad


def _sha256_rgb(image) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(image, dtype=np.uint8).tobytes()).hexdigest()


def _block_poses(obs) -> dict:
    from skill_handoff_3d.scene_objects import SCENE_BLOCKS

    blocks = (obs.get("physics") or {}).get("blocks") or {}
    found = {}
    for name in SCENE_BLOCKS:
        item = blocks.get(name)
        if not item or len(item.get("pos") or []) != 3:
            raise RuntimeError(f"scene object {name!r} cannot be resolved; blocks={sorted(blocks)}")
        found[name] = {"pos": [float(value) for value in item["pos"]], "orn": [float(value) for value in item["orn"]]}
    return found


def _assert_mesa_boot(boot) -> None:
    path = boot.get("image_path") or {}
    if path.get("mode") != "passthrough" or path.get("injected") or path.get("argument") != "not_intercepted":
        raise RuntimeError(f"getCameraImage was not left untouched: {path}")
    if str(boot.get("lp_num_threads") or "") != "8":
        raise RuntimeError(f"LP_NUM_THREADS is {boot.get('lp_num_threads')!r}")
    plugins = [item.get("return") for item in boot.get("plugins") or []]
    if plugins != [4] and 4 not in plugins:
        raise RuntimeError(f"EGL plugin return is {plugins}")
    gl = boot.get("gl") or {}
    if "llvmpipe" not in str(gl.get("GL_RENDERER") or "").lower():
        raise RuntimeError(f"GL_RENDERER is {gl.get('GL_RENDERER')}")
    if "mesa" not in str(gl.get("GL_VENDOR") or "").lower():
        raise RuntimeError(f"GL_VENDOR is {gl.get('GL_VENDOR')}")
    cameras = (boot.get("effective") or {}).get("cameras") or {}
    if cameras.get("static") != {"width": 200, "height": 200} or cameras.get("gripper") != {"width": 84, "height": 84}:
        raise RuntimeError(f"camera config {cameras}")
    plank = (boot.get("table_links") or {}).get("plank_link") or {}
    if plank.get("body_name") != "table" or plank.get("joint_name") != "base__plank":
        raise RuntimeError(f"table/base__plank is {plank}")
    _block_poses(boot)


def _render_fingerprint(obs) -> dict:
    static = obs["rgb"]["rgb_static"]
    gripper = obs["rgb"]["rgb_gripper"]
    if tuple(static.shape) != (200, 200, 3) or tuple(gripper.shape) != (84, 84, 3):
        raise RuntimeError(f"camera shapes {static.shape} {gripper.shape}")
    return {
        "rgb_static_sha256": _sha256_rgb(static),
        "rgb_gripper_sha256": _sha256_rgb(gripper),
        "rgb_static_shape": list(static.shape),
        "rgb_gripper_shape": list(gripper.shape),
        "rgb_stats": obs.get("rgb_stats"),
    }


def _holder_pids():
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        path = Path("/proc") / entry / "cmdline"
        try:
            text = path.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "hold_gpu.py" in text:
            found.append(int(entry))
    return tuple(sorted(found))


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", "/home/songhaoxuan/embodied-nav", "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def rollout_chain(env, tasks, model, chain, annotations, official, chain_index, frame_dir, failure_slots):
    import numpy as np
    import torch
    from skill_handoff_3d.initial_condition import OFFICIAL_KEY_ORDER, rebuild_initial_condition
    from flower.evaluation.utils import get_env_state_for_initial_condition

    condition = rebuild_initial_condition(chain["initial_condition"])
    if list(condition) != OFFICIAL_KEY_ORDER:
        raise RuntimeError(f"initial condition order {list(condition)}")
    import pyhash

    seed = int(pyhash.fnv1_32()(str(condition.values())))
    robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
    env.reset(robot_obs=np.array(robot_obs), scene_obs=np.array(scene_obs))
    names = body_names(env)
    forward_times = []
    env_times = []
    started_chain = time.perf_counter()
    subtasks = []
    completed = 0
    first_failure = None
    nan_actions = 0
    shape_ok = True
    image_range = {}
    with torch.inference_mode():
        for name in chain["sequence"]:
            raw = env.get_obs()
            for camera in ("rgb_static", "rgb_gripper"):
                image = np.asarray(raw["rgb_obs"][camera])
                slot = image_range.setdefault(
                    camera,
                    {"shape": list(image.shape), "dtype": str(image.dtype), "min": int(image.min()), "max": int(image.max())},
                )
                slot["min"] = min(slot["min"], int(image.min()))
                slot["max"] = max(slot["max"], int(image.max()))
            lang = annotations[name][0]
            goal = {"lang_text": lang}
            model.reset()
            start_info = env.get_info()
            start_frames = {
                camera: np.array(raw["rgb_obs"][camera], copy=True)
                for camera in ("rgb_static", "rgb_gripper")
            }
            success = False
            reason = None
            steps = 0
            input_shape = None
            actions = []
            grippers = []
            chunks = []
            finite = True
            print(f"chain {chain_index} subtask_start {name}", flush=True)
            for _ in range(EP_LEN):
                obs = official_preprocess(
                    {
                        "rgb_static": raw["rgb_obs"]["rgb_static"],
                        "rgb_gripper": raw["rgb_obs"]["rgb_gripper"],
                    },
                    official,
                )
                input_shape = {
                    camera: list(obs["rgb_obs"][camera].shape)
                    for camera in ("rgb_static", "rgb_gripper")
                }
                if any(shape != [1, 1, 3, 224, 224] for shape in input_shape.values()):
                    shape_ok = False
                    reason = "input_shape"
                    break
                if steps % 10 == 0:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    action = model.step(obs, goal)
                    torch.cuda.synchronize()
                    forward_times.append(time.perf_counter() - started)
                    chunk = model.pred_action_seq.detach().float().cpu().numpy().reshape(10, 7)
                    chunks.append(chunk.copy())
                    if not np.isfinite(chunk).all():
                        finite = False
                        nan_actions += 1
                else:
                    action = model.step(obs, goal)
                values = action.detach().float().cpu().numpy().reshape(-1)
                if values.shape != (7,) or not np.isfinite(values).all():
                    nan_actions += 1
                    finite = False
                    reason = "nan_action"
                    break
                actions.append(values.copy())
                command = discretize_gripper(values)
                grippers.append(int(command[-1]))
                started = time.perf_counter()
                raw, _reward, _done, current = env.step(command)
                env_times.append(time.perf_counter() - started)
                steps += 1
                if steps % 60 == 0:
                    print(f"chain {chain_index} subtask_progress {name} steps={steps}", flush=True)
                if len(tasks.get_task_info_for_set(start_info, current, {name})) > 0:
                    success = True
                    break
            if reason is None and not success:
                reason = "timeout_360"
            diagnose = name.startswith("rotate_") or not success
            frames = None
            if not success and failure_slots[0] < 3 and frame_dir is not None:
                frame_dir.mkdir(parents=True, exist_ok=True)
                stem = f"chain{chain_index:02d}_{chain['chain_id'][:8]}_{name}"
                frames = {
                    "start_static": save_png(frame_dir / f"{stem}_start_static.png", start_frames["rgb_static"]),
                    "start_gripper": save_png(frame_dir / f"{stem}_start_gripper.png", start_frames["rgb_gripper"]),
                }
                if steps > 0:
                    frames["end_static"] = save_png(frame_dir / f"{stem}_end_static.png", raw["rgb_obs"]["rgb_static"])
                    frames["end_gripper"] = save_png(frame_dir / f"{stem}_end_gripper.png", raw["rgb_obs"]["rgb_gripper"])
                failure_slots[0] += 1
            end_info = env.get_info()
            record = {
                "name": name,
                "family": task_family(name),
                "lang": lang,
                "steps": steps,
                "success": success,
                "failure": None if success else reason,
                "input_shape": input_shape,
                "input_shape_ok": input_shape == {
                    "rgb_static": [1, 1, 3, 224, 224],
                    "rgb_gripper": [1, 1, 3, 224, 224],
                },
                "actions_finite": finite and nan_actions == 0,
                "target_block": target_block(name),
            }
            if diagnose:
                focus = target_block(name)
                record["action_chunks"] = chunk_brief(chunks)
                record["action_stats"] = action_stats(actions)
                record["gripper"] = gripper_summary(grippers)
                record["object_pose"] = {
                    "start": pose_set(start_info, names, focus),
                    "end": pose_set(end_info, names, focus),
                }
                if frames is not None:
                    record["failure_frames"] = frames
            print(
                f"chain {chain_index} subtask_end {name} steps={steps} success={success} failure={reason}",
                flush=True,
            )
            subtasks.append(record)
            if success:
                completed += 1
            else:
                first_failure = {"name": name, "steps": steps, "reason": reason}
                break
    elapsed = time.perf_counter() - started_chain
    total_steps = sum(item["steps"] for item in subtasks)
    return {
        "chain_index": chain_index,
        "chain_id": chain["chain_id"],
        "sequence": list(chain["sequence"]),
        "initial_condition_key_order": list(condition),
        "seed": seed,
        "completed_prefix": completed,
        "first_failure": first_failure,
        "subtasks": subtasks,
        "nan_actions": nan_actions,
        "input_shape_ok": shape_ok,
        "crash": False,
        "image_range": image_range,
        "channel_order": "RGB",
        "forward_seconds": time_stats(forward_times),
        "env_step_seconds": time_stats(env_times),
        "env_steps": total_steps,
        "elapsed_seconds": elapsed,
        "steps_per_second": total_steps / elapsed if elapsed else 0.0,
        "shared_gpu_measurement": True,
        "render_backend": "pybullet_direct_cpu_software",
        "cuda_device": "cuda:0",
        "physical_gpu_pci": "00000000:38:00.0",
    }


def cpu_env_check():
    from skill_handoff_3d.initial_condition import OFFICIAL_KEY_ORDER, rebuild_initial_condition
    from flower.evaluation.utils import get_env_state_for_initial_condition
    import numpy as np

    env, effective, _tasks = build_env()
    try:
        chain = reference_chains(1)[0]
        condition = rebuild_initial_condition(chain["initial_condition"])
        if list(condition) != OFFICIAL_KEY_ORDER:
            raise RuntimeError(list(condition))
        robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
        env.reset(robot_obs=np.array(robot_obs), scene_obs=np.array(scene_obs))
        rgb, _depth = env.get_camera_obs()
        report = {
            "effective_env": effective,
            "chain_id": chain["chain_id"],
            "cameras": {key: list(value.shape) for key, value in rgb.items()},
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        }
    finally:
        env.close()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "cpu_env_check.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["cuda_visible_devices"] != "":
        raise SystemExit(1)


def build_report(max_chains, chains, meta, effective, alignment, pngs, load_memory, inference_memory, nvml):
    histogram = {str(index): 0 for index in range(6)}
    families = {}
    rows = []
    diagnostics = []
    first_success = 0
    nan_actions = 0
    shape_errors = 0
    crashes = 0
    forward_sum = 0.0
    forward_n = 0
    env_sum = 0.0
    env_n = 0
    env_steps = 0
    elapsed = 0.0
    image_range = {}
    for chain in chains:
        prefix = int(chain.get("completed_prefix") or 0)
        histogram[str(min(prefix, 5))] += 1
        if chain.get("crash"):
            crashes += 1
        else:
            if chain.get("subtasks") and chain["subtasks"][0]["success"]:
                first_success += 1
            nan_actions += int(chain.get("nan_actions") or 0)
            if not chain.get("input_shape_ok", False):
                shape_errors += 1
            forward = chain.get("forward_seconds") or {}
            env_stat = chain.get("env_step_seconds") or {}
            forward_sum += float(forward.get("sum") or 0.0)
            forward_n += int(forward.get("n") or 0)
            env_sum += float(env_stat.get("sum") or 0.0)
            env_n += int(env_stat.get("n") or 0)
            env_steps += int(chain.get("env_steps") or 0)
            elapsed += float(chain.get("elapsed_seconds") or 0.0)
            for camera, slot in (chain.get("image_range") or {}).items():
                current = image_range.setdefault(
                    camera, {"shape": slot["shape"], "dtype": slot["dtype"], "min": slot["min"], "max": slot["max"]}
                )
                current["min"] = min(current["min"], slot["min"])
                current["max"] = max(current["max"], slot["max"])
            for sub in chain["subtasks"]:
                family = families.setdefault(sub["family"], {"attempts": 0, "success": 0, "tasks": {}})
                family["attempts"] += 1
                family["success"] += int(bool(sub["success"]))
                task = family["tasks"].setdefault(sub["name"], {"attempts": 0, "success": 0})
                task["attempts"] += 1
                task["success"] += int(bool(sub["success"]))
                failed_name = (chain.get("first_failure") or {}).get("name")
                if sub["name"].startswith("rotate_") or failed_name == sub["name"]:
                    diagnostics.append(
                        {
                            "chain_index": chain["chain_index"],
                            "chain_id": chain["chain_id"],
                            "name": sub["name"],
                            "steps": sub["steps"],
                            "success": sub["success"],
                            "failure": sub["failure"],
                            "target_block": sub.get("target_block"),
                            "action_chunks": sub.get("action_chunks"),
                            "action_stats": sub.get("action_stats"),
                            "gripper": sub.get("gripper"),
                            "object_pose": sub.get("object_pose"),
                            "failure_frames": sub.get("failure_frames"),
                        }
                    )
        rows.append(
            {
                "chain_index": chain.get("chain_index"),
                "chain_id": chain.get("chain_id"),
                "sequence": chain.get("sequence"),
                "seed": chain.get("seed"),
                "completed_prefix": prefix,
                "first_failure": chain.get("first_failure"),
                "nan_actions": chain.get("nan_actions", 0),
                "input_shape_ok": chain.get("input_shape_ok"),
                "crash": bool(chain.get("crash")),
                "env_steps": chain.get("env_steps"),
                "elapsed_seconds": chain.get("elapsed_seconds"),
                "forward_seconds": chain.get("forward_seconds"),
                "env_step_seconds": chain.get("env_step_seconds"),
            }
        )
    for family in families.values():
        family["success_rate"] = family["success"] / family["attempts"] if family["attempts"] else 0.0
        for task in family["tasks"].values():
            task["success_rate"] = task["success"] / task["attempts"] if task["attempts"] else 0.0
    count = len(chains)
    prefix_sum = sum(int(chain.get("completed_prefix") or 0) for chain in chains)
    return {
        "max_chains": max_chains,
        "n_records": count,
        "records_complete": count == max_chains and all(len(chain.get("sequence") or []) == 5 for chain in chains),
        "first_task_success": first_success,
        "first_task_success_of": f"{first_success}/{count}",
        "first_task_threshold": ">=20/24",
        "completed_prefix_sum": prefix_sum,
        "completed_prefix_of": f"{prefix_sum}/{count * 5}",
        "completed_prefix_threshold": ">=72/120",
        "mean_completed_prefix": prefix_sum / count if count else 0.0,
        "mean_completed_prefix_threshold": ">=3.0/5",
        "prefix_histogram": {key: f"{histogram[key]}/{count}" for key in histogram},
        "prefix_histogram_counts": histogram,
        "zero_crash": crashes == 0 and count == max_chains,
        "zero_nan_actions": nan_actions == 0 and crashes == 0,
        "zero_input_shape_errors": shape_errors == 0 and crashes == 0,
        "n_crashes": crashes,
        "nan_actions": nan_actions,
        "input_shape_errors": shape_errors,
        "meta": meta,
        "effective_env": effective,
        "alignment_action_equal": alignment["action_equal"],
        "alignment_input_equal": all(item["equal"] for item in alignment["input_diff"].values()),
        "warmup_frames": pngs,
        "image_range": image_range,
        "channel_order": "RGB",
        "load_memory": load_memory,
        "inference_memory": inference_memory,
        "nvml": nvml,
        "timing": {
            "forward_seconds_sum": forward_sum,
            "forward_calls": forward_n,
            "forward_seconds_mean": forward_sum / forward_n if forward_n else None,
            "env_step_seconds_sum": env_sum,
            "env_steps": env_n,
            "env_step_seconds_mean": env_sum / env_n if env_n else None,
            "elapsed_seconds": elapsed,
            "steps_per_second": env_steps / elapsed if elapsed else 0.0,
            "shared_gpu_measurement": True,
        },
        "chains": rows,
        "diagnostics": diagnostics,
        "task_families": families,
        "shared_gpu_measurement": True,
    }


def run_gpu(max_chains: int):
    import numpy as np
    import torch
    from skill_handoff_3d.flower_loader import (
        _force_local_from_pretrained,
        build_cpu_flower,
        load_local_paths,
    )
    from transformers import AutoModelForCausalLM, AutoProcessor

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("GPU smoke must see only physical GPU 2")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("cuda:0 is not the single visible device")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    identity = nvml_snapshot()
    if identity["uuid"] != "GPU-3da2d8bd-25d0-349b-f88c-da4e93c7b230":
        raise RuntimeError(f"unexpected GPU uuid {identity['uuid']}")
    if identity["pci_bus_id"] != "00000000:38:00.0":
        raise RuntimeError(f"unexpected GPU pci {identity['pci_bus_id']}")
    paths = load_local_paths()
    calls = []
    _force_local_from_pretrained(AutoProcessor, calls)
    _force_local_from_pretrained(AutoModelForCausalLM, calls)
    model, captured = build_cpu_flower(paths, calls)
    torch.cuda.reset_peak_memory_stats()
    model = model.to("cuda:0")
    torch.cuda.synchronize()
    load_memory = {
        "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "device_name": torch.cuda.get_device_name(0),
    }
    model.eval()
    rng = np.random.default_rng(0)
    synthetic = {
        "rgb_static": rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8),
        "rgb_gripper": rng.integers(0, 256, size=(84, 84, 3), dtype=np.uint8),
    }
    alignment = compare_preprocess_and_actions(model, synthetic)
    env, effective, tasks = build_env()
    official, _slim = val_transforms()
    annotations = load_annotations()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        chain = reference_chains(max_chains)[0]
        from skill_handoff_3d.initial_condition import rebuild_initial_condition
        from flower.evaluation.utils import get_env_state_for_initial_condition

        condition = rebuild_initial_condition(chain["initial_condition"])
        robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
        env.reset(robot_obs=np.array(robot_obs), scene_obs=np.array(scene_obs))
        raw = env.get_obs()
        pngs = None
        if max_chains == 1:
            pngs = {
                "rgb_static": save_png(OUT_DIR / "chain0_static.png", raw["rgb_obs"]["rgb_static"]),
                "rgb_gripper": save_png(OUT_DIR / "chain0_gripper.png", raw["rgb_obs"]["rgb_gripper"]),
            }
        warmup_obs = official_preprocess(
            {"rgb_static": raw["rgb_obs"]["rgb_static"], "rgb_gripper": raw["rgb_obs"]["rgb_gripper"]},
            official,
        )
        if list(warmup_obs["rgb_obs"]["rgb_static"].shape[-2:]) != [224, 224]:
            raise RuntimeError(warmup_obs["rgb_obs"]["rgb_static"].shape)
        with torch.inference_mode():
            warmup = model.step(warmup_obs, {"lang_text": annotations[chain["sequence"][0]][0]})
        warmup_values = discretize_gripper(warmup.detach().cpu().numpy())
        if warmup_values[-1] not in (-1.0, 1.0) or not np.isfinite(model.pred_action_seq.detach().cpu().numpy()).all():
            raise RuntimeError("warmup action was not finite or the gripper was not discrete")
        model.reset()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        # The warmup already stepped the policy, not the simulator. Roll the chain
        # from this same reset state.
        if effective["render_backend"] != "pybullet_direct_cpu_software" or effective["use_egl"]:
            raise RuntimeError(f"render backend is not PyBullet DIRECT: {effective}")
        weights = Path(paths["pretrained_model_path"])
        config_path = Path(paths["flower_config"])
        meta = {
            "checkpoint_path": str(weights),
            "checkpoint_sha256": sha256_file(weights),
            "flower_config": str(config_path),
            "flower_config_sha256": sha256_file(config_path),
            "preprocess_config": str(TRANSFORMS),
            "preprocess_config_sha256": sha256_file(TRANSFORMS),
            "merged_config_sha256": effective["merged_config_sha256"],
            "statistics_sha256": effective["statistics_sha256"],
            "git_revision": git_revision(),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "render_backend": "pybullet_direct_cpu_software",
            "channel_order": "RGB",
            "cuda_device": "cuda:0",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "physical_gpu_uuid": identity["uuid"],
            "physical_gpu_pci": identity["pci_bus_id"],
            "load_device_before_move": captured["device"],
            "rope_table_count": captured["rope_table_count"],
            "rope_tables_equal": captured["rope_tables_equal"],
            "prompt_embeds_unchanged_after_load": captured["prompt_embeds_unchanged_after_load"],
            "prompt_embeds_text": captured["prompt_embeds_text"],
            "shared_weight_is_embed_tokens": captured["shared_weight_is_embed_tokens"],
            "ep_len": EP_LEN,
            "action_chunk": 10,
            "manifest_sha256": sha256_file(MANIFEST),
            "shared_gpu_measurement": True,
        }
        if meta["manifest_sha256"] != "70f9efa3910272b2aaa60beed5bad586f8dfbc3a1fba81b5656cd73691d7c5e1":
            raise RuntimeError(f"gate_dev.json hash changed: {meta['manifest_sha256']}")
        if max_chains == 24:
            jsonl_path = OUT_DIR / "ref24_direct_chains.jsonl"
            summary_path = OUT_DIR / "ref24_direct_summary.json"
            frame_dir = OUT_DIR / "ref24_frames"
            jsonl_path.write_text("", encoding="utf-8")
        else:
            jsonl_path = None
            summary_path = OUT_DIR / f"smoke_max_chains_{max_chains}.json"
            frame_dir = None
        chains = []
        failure_slots = [0]
        selected = reference_chains(max_chains)
        for index, record in enumerate(selected):
            try:
                chain_record = rollout_chain(
                    env, tasks, model, record, annotations, official, index, frame_dir, failure_slots
                )
            except Exception as exc:
                import traceback

                chain_record = {
                    "chain_index": index,
                    "chain_id": record["chain_id"],
                    "sequence": list(record["sequence"]),
                    "seed": None,
                    "completed_prefix": 0,
                    "first_failure": {"name": None, "steps": None, "reason": "crash"},
                    "subtasks": [],
                    "nan_actions": 0,
                    "input_shape_ok": False,
                    "crash": True,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "shared_gpu_measurement": True,
                    "render_backend": "pybullet_direct_cpu_software",
                    "cuda_device": "cuda:0",
                    "physical_gpu_pci": "00000000:38:00.0",
                }
                print(f"chain {index} crash {chain_record['error']}", flush=True)
            chain_record["meta"] = meta
            chains.append(chain_record)
            if jsonl_path is not None:
                append_jsonl(jsonl_path, chain_record)
                write_json(
                    summary_path,
                    build_report(
                        max_chains,
                        chains,
                        meta,
                        effective,
                        alignment,
                        pngs,
                        load_memory,
                        None,
                        None,
                    ),
                )
            print(
                f"chain_flushed {index + 1}/{max_chains} prefix={chain_record['completed_prefix']}",
                flush=True,
            )
        torch.cuda.synchronize()
        inference_memory = {
            "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        }
        nvml = nvml_snapshot()
        report = build_report(
            max_chains, chains, meta, effective, alignment, pngs, load_memory, inference_memory, nvml
        )
        write_json(summary_path, report)
    finally:
        env.close()
    printable = {
        "summary": str(summary_path),
        "n_records": report["n_records"],
        "first_task_success": report["first_task_success"],
        "completed_prefix_sum": report["completed_prefix_sum"],
        "mean_completed_prefix": report["mean_completed_prefix"],
        "prefix_histogram": report["prefix_histogram"],
        "zero_crash": report["zero_crash"],
        "zero_nan_actions": report["zero_nan_actions"],
        "zero_input_shape_errors": report["zero_input_shape_errors"],
        "load_memory": load_memory,
        "inference_memory": inference_memory,
        "nvml_self_pid": report["nvml"]["nvml_self_pid"],
        "nvml_used_mib": report["nvml"]["memory_used_mib"],
        "nvml_free_mib": report["nvml"]["memory_free_mib"],
        "nvml_util_percent": report["nvml"]["utilization_gpu_percent"],
    }
    print(json.dumps(printable, indent=2), flush=True)


def _official_state(chain):
    import numpy as np
    from flower.evaluation.utils import get_env_state_for_initial_condition
    from skill_handoff_3d.env_action import pack_f64
    from skill_handoff_3d.initial_condition import OFFICIAL_KEY_ORDER, rebuild_initial_condition

    condition = rebuild_initial_condition(chain["initial_condition"])
    if list(condition) != OFFICIAL_KEY_ORDER:
        raise RuntimeError(f"initial condition order {list(condition)}")
    robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
    return (
        pack_f64(np.array(robot_obs, dtype=np.float64, copy=True)),
        pack_f64(np.array(scene_obs, dtype=np.float64, copy=True)),
        list(condition),
    )


def _slim_boot(boot) -> dict:
    return {
        "pid": boot.get("pid"),
        "cid": boot.get("cid"),
        "other_clients": boot.get("other_clients"),
        "cuda_visible_devices": boot.get("cuda_visible_devices"),
        "lp_num_threads": boot.get("lp_num_threads"),
        "plugins": boot.get("plugins"),
        "gl": boot.get("gl"),
        "image_path": boot.get("image_path"),
        "use_egl": (boot.get("effective") or {}).get("use_egl"),
        "render_backend": (boot.get("effective") or {}).get("render_backend"),
        "cameras": (boot.get("effective") or {}).get("cameras"),
        "table_plank": (boot.get("table_links") or {}).get("plank_link"),
    }


def rollout_mesa_chain(session, model, chain, annotations, official, chain_index, frame_dir, failure_slots):
    import numpy as np
    import torch
    from skill_handoff_3d.scene_objects import target_block

    boot = session.boot
    _assert_mesa_boot(boot)
    robot_b64, scene_b64, key_order = _official_state(chain)
    session.reset(robot_b64, scene_b64)
    first = session.observe(True)
    second = session.observe(True)
    fingerprint = _render_fingerprint(first)
    again = _render_fingerprint(second)
    if fingerprint != again or not np.array_equal(first["rgb"]["rgb_static"], second["rgb"]["rgb_static"]):
        raise RuntimeError(f"chain {chain_index} repeat render diverged")
    if not np.array_equal(first["rgb"]["rgb_gripper"], second["rgb"]["rgb_gripper"]):
        raise RuntimeError(f"chain {chain_index} gripper repeat render diverged")
    poses = _block_poses(first)
    forward_times = []
    env_times = []
    noises = []
    started_chain = time.perf_counter()
    subtasks = []
    completed = 0
    first_failure = None
    nan_actions = 0
    shape_ok = True
    image_range = {}
    with torch.inference_mode():
        for subtask_idx, name in enumerate(chain["sequence"]):
            session.begin_task(name)
            raw = session.observe(True)
            _block_poses(raw)
            focus = target_block(name)
            if focus is not None and focus not in raw["physics"]["blocks"]:
                raise RuntimeError(f"target {focus} is missing at {name}")
            for camera in ("rgb_static", "rgb_gripper"):
                image = np.asarray(raw["rgb"][camera])
                slot = image_range.setdefault(
                    camera,
                    {"shape": list(image.shape), "dtype": str(image.dtype), "min": int(image.min()), "max": int(image.max())},
                )
                slot["min"] = min(slot["min"], int(image.min()))
                slot["max"] = max(slot["max"], int(image.max()))
            lang = annotations[name][0]
            goal = {"lang_text": lang}
            model.reset()
            if int(model.rollout_step_counter) != 0 or int(model.multistep) != 10:
                raise RuntimeError(f"policy chunk state {model.rollout_step_counter} / {model.multistep}")
            start_frames = {camera: np.array(raw["rgb"][camera], copy=True) for camera in ("rgb_static", "rgb_gripper")}
            start_pose = _block_poses(raw)
            success = False
            reason = None
            steps = 0
            input_shape = None
            actions = []
            grippers = []
            chunks = []
            finite = True
            chunk_idx = 0
            print(f"chain {chain_index} subtask_start {name}", flush=True)
            for _ in range(EP_LEN):
                obs = official_preprocess(
                    {"rgb_static": raw["rgb"]["rgb_static"], "rgb_gripper": raw["rgb"]["rgb_gripper"]},
                    official,
                )
                input_shape = {camera: list(obs["rgb_obs"][camera].shape) for camera in ("rgb_static", "rgb_gripper")}
                if any(shape != [1, 1, 3, 224, 224] for shape in input_shape.values()):
                    shape_ok = False
                    reason = "input_shape"
                    break
                if int(model.rollout_step_counter) % int(model.multistep) == 0:
                    noises.append(seed_chunk(0, chain["chain_id"], subtask_idx, chunk_idx))
                    chunk_idx += 1
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    action = model.step(obs, goal)
                    torch.cuda.synchronize()
                    forward_times.append(time.perf_counter() - started)
                    chunk = model.pred_action_seq.detach().float().cpu().numpy().reshape(10, 7)
                    chunks.append(chunk.copy())
                    if not np.isfinite(chunk).all():
                        finite = False
                        nan_actions += 1
                else:
                    action = model.step(obs, goal)
                values = action.detach().float().cpu().numpy().reshape(-1)
                if values.shape != (7,) or not np.isfinite(values).all():
                    nan_actions += 1
                    finite = False
                    reason = "nan_action"
                    break
                actions.append(values.copy())
                started = time.perf_counter()
                raw = session.step(values, include_images=True, timeout=300)
                env_times.append(time.perf_counter() - started)
                grippers.append(int(raw["command"]["values"][-1]))
                steps += 1
                if steps % 60 == 0:
                    print(f"chain {chain_index} subtask_progress {name} steps={steps}", flush=True)
                if bool(raw["oracle"]):
                    success = True
                    break
            if reason is None and not success:
                reason = "timeout_360"
            end_pose = _block_poses(raw)
            frames = None
            if not success and failure_slots[0] < 3 and frame_dir is not None:
                frame_dir.mkdir(parents=True, exist_ok=True)
                stem = f"chain{chain_index:02d}_{chain['chain_id'][:8]}_{name}"
                frames = {
                    "start_static": save_png(frame_dir / f"{stem}_start_static.png", start_frames["rgb_static"]),
                    "start_gripper": save_png(frame_dir / f"{stem}_start_gripper.png", start_frames["rgb_gripper"]),
                }
                if steps > 0:
                    frames["end_static"] = save_png(frame_dir / f"{stem}_end_static.png", raw["rgb"]["rgb_static"])
                    frames["end_gripper"] = save_png(frame_dir / f"{stem}_end_gripper.png", raw["rgb"]["rgb_gripper"])
                failure_slots[0] += 1
            record = {
                "name": name,
                "family": task_family(name),
                "lang": lang,
                "steps": steps,
                "success": success,
                "failure": None if success else reason,
                "input_shape": input_shape,
                "input_shape_ok": input_shape == {
                    "rgb_static": [1, 1, 3, 224, 224],
                    "rgb_gripper": [1, 1, 3, 224, 224],
                },
                "actions_finite": finite and nan_actions == 0,
                "target_block": focus,
                "noise_chunks": chunk_idx,
            }
            if name.startswith("rotate_") or not success:
                record["action_chunks"] = chunk_brief(chunks)
                record["action_stats"] = action_stats(actions)
                record["gripper"] = gripper_summary(grippers)
                record["object_pose"] = {"start": start_pose, "end": end_pose}
                if frames is not None:
                    record["failure_frames"] = frames
            print(f"chain {chain_index} subtask_end {name} steps={steps} success={success} failure={reason}", flush=True)
            subtasks.append(record)
            if success:
                completed += 1
            else:
                first_failure = {"name": name, "steps": steps, "reason": reason}
                break
    elapsed = time.perf_counter() - started_chain
    total_steps = sum(item["steps"] for item in subtasks)
    return {
        "chain_index": chain_index,
        "chain_id": chain["chain_id"],
        "sequence": list(chain["sequence"]),
        "initial_condition_key_order": key_order,
        "seed": 0,
        "policy_seed": 0,
        "completed_prefix": completed,
        "first_failure": first_failure,
        "subtasks": subtasks,
        "noise": noises,
        "nan_actions": nan_actions,
        "input_shape_ok": shape_ok,
        "crash": False,
        "image_range": image_range,
        "channel_order": "RGB",
        "forward_seconds": time_stats(forward_times),
        "env_step_seconds": time_stats(env_times),
        "env_steps": total_steps,
        "elapsed_seconds": elapsed,
        "steps_per_second": total_steps / elapsed if elapsed else 0.0,
        "shared_gpu_measurement": True,
        "render_backend": "mesa_surfaceless_egl",
        "renderer_mode": "passthrough",
        "lp_num_threads": boot.get("lp_num_threads"),
        "plugins": boot.get("plugins"),
        "gl": boot.get("gl"),
        "image_path": boot.get("image_path"),
        "repeat_render": fingerprint,
        "block_poses": poses,
        "worker_pid": boot.get("pid"),
        "worker_cid": boot.get("cid"),
        "cuda_device": "cuda:0",
        "physical_gpu_pci": "00000000:38:00.0",
    }


def _enable_deterministic():
    import warnings
    import torch

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    warnings.filterwarnings("ignore", message=".*Deterministic.*")


def run_mesa_cpu_precheck():
    import traceback

    import numpy as np
    from skill_handoff_3d.worker_session import WorkerSession

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    before = _holder_pids()
    reasons = []
    report = {
        "passed": False,
        "protocol": "mesa_passthrough_llvmpipe_lp8",
        "parent_cuda_visible_devices": "",
        "holders_before": list(before),
    }
    try:
        if "pybullet" in sys.modules:
            raise RuntimeError("parent imported pybullet")
        child = os.environ.copy()
        child["CUDA_VISIBLE_DEVICES"] = "99"
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "test_cuda_visible_unchanged.py")], env=child)
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
            raise RuntimeError("import test changed the parent CUDA_VISIBLE_DEVICES")
        chain = reference_chains(1)[0]
        robot_b64, scene_b64, _order = _official_state(chain)

        def capture():
            session = WorkerSession("mesa_surfaceless_egl", extra_env=dict(MESA_EXTRA))
            try:
                _assert_mesa_boot(session.boot)
                if session.boot.get("cuda_visible_devices") not in ("", None) or int(session.boot.get("cid", -1)) != 0:
                    raise RuntimeError(f"worker isolation failed: {session.boot.get('cid')} {session.boot.get('cuda_visible_devices')}")
                if session.boot.get("other_clients"):
                    raise RuntimeError(f"extra physics clients {session.boot.get('other_clients')}")
                session.reset(robot_b64, scene_b64)
                first = session.observe(True)
                second = session.observe(True)
                _block_poses(first)
                if not np.array_equal(first["rgb"]["rgb_static"], second["rgb"]["rgb_static"]) or not np.array_equal(
                    first["rgb"]["rgb_gripper"], second["rgb"]["rgb_gripper"]
                ):
                    raise RuntimeError("second render in the same process changed pixels")
                return _slim_boot(session.boot), first["rgb"]["rgb_static"].copy(), first["rgb"]["rgb_gripper"].copy(), _block_poses(first)
            finally:
                session.close()

        boot_a, static_a, gripper_a, blocks = capture()
        boot_b, static_b, gripper_b, _blocks_b = capture()
        report["boot"] = boot_a
        report["second_boot_lp_num_threads"] = boot_b.get("lp_num_threads")
        report["independent_render_equal"] = bool(np.array_equal(static_a, static_b) and np.array_equal(gripper_a, gripper_b))
        report["repeat_sha256"] = {"rgb_static": _sha256_rgb(static_a), "rgb_gripper": _sha256_rgb(gripper_a)}
        report["block_poses"] = blocks
        report["chain_id"] = chain["chain_id"]
        if not report["independent_render_equal"]:
            reasons.append("independent subprocess renders differ")
        if "pybullet" in sys.modules:
            reasons.append("parent imported pybullet")
    except Exception as exc:
        reasons.append(f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
    after = _holder_pids()
    report["holders_after"] = list(after)
    report["holder_unchanged"] = before == after
    if before != after:
        reasons.append(f"hold_gpu.py pids changed {before} -> {after}")
    report["reasons"] = reasons
    report["passed"] = not reasons
    MESA_PRECHECK.parent.mkdir(parents=True, exist_ok=True)
    write_json(MESA_PRECHECK, report)
    print(json.dumps({"passed": report["passed"], "reasons": reasons, "out": str(MESA_PRECHECK)}, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


def _focus_tasks(chains) -> dict:
    found = {}
    for chain in chains:
        for sub in chain.get("subtasks") or []:
            name = sub["name"]
            if name == "place_in_slider" or name.startswith("rotate_") or name.startswith("lift_"):
                slot = found.setdefault(name, {"attempts": 0, "success": 0})
                slot["attempts"] += 1
                slot["success"] += int(bool(sub["success"]))
    for slot in found.values():
        slot["success_rate"] = slot["success"] / slot["attempts"] if slot["attempts"] else 0.0
    return found


def run_mesa_ref24():
    import traceback

    import numpy as np
    import torch
    from skill_handoff_3d.flower_loader import _force_local_from_pretrained, build_cpu_flower, load_local_paths
    from skill_handoff_3d.worker_session import WorkerSession
    from transformers import AutoModelForCausalLM, AutoProcessor

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("Mesa reference must see only physical GPU 2")
    if "pybullet" in sys.modules:
        raise RuntimeError("parent imported pybullet")
    revision, dirty = code_dirty()
    if dirty:
        raise RuntimeError(f"working tree is dirty: {dirty[:12]}")
    _enable_deterministic()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("cuda:0 is not the single visible device")
    identity = nvml_snapshot()
    if identity["uuid"] != "GPU-3da2d8bd-25d0-349b-f88c-da4e93c7b230":
        raise RuntimeError(f"unexpected GPU uuid {identity['uuid']}")
    if identity["pci_bus_id"] != "00000000:38:00.0":
        raise RuntimeError(f"unexpected GPU pci {identity['pci_bus_id']}")
    direct_mtime = DIRECT_SUMMARY.stat().st_mtime
    paths = load_local_paths()
    calls = []
    _force_local_from_pretrained(AutoProcessor, calls)
    _force_local_from_pretrained(AutoModelForCausalLM, calls)
    model, captured = build_cpu_flower(paths, calls)
    torch.cuda.reset_peak_memory_stats()
    model = model.to("cuda:0")
    torch.cuda.synchronize()
    load_memory = {
        "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "device_name": torch.cuda.get_device_name(0),
    }
    model.eval()
    rng = np.random.default_rng(0)
    synthetic = {
        "rgb_static": rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8),
        "rgb_gripper": rng.integers(0, 256, size=(84, 84, 3), dtype=np.uint8),
    }
    alignment = compare_preprocess_and_actions(model, synthetic)
    model.reset()
    official, _slim = val_transforms()
    annotations = load_annotations()
    manifest_sha = sha256_file(MANIFEST)
    if manifest_sha != "70f9efa3910272b2aaa60beed5bad586f8dfbc3a1fba81b5656cd73691d7c5e1":
        raise RuntimeError(f"gate_dev.json hash changed: {manifest_sha}")
    weights = Path(paths["pretrained_model_path"])
    meta = {
        "checkpoint_path": str(weights),
        "checkpoint_sha256": sha256_file(weights),
        "flower_config": str(Path(paths["flower_config"])),
        "flower_config_sha256": sha256_file(Path(paths["flower_config"])),
        "preprocess_config": str(TRANSFORMS),
        "preprocess_config_sha256": sha256_file(TRANSFORMS),
        "git_revision": revision,
        "git_dirty": False,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "render_backend": "mesa_surfaceless_egl",
        "renderer_mode": "passthrough",
        "lp_num_threads": "8",
        "camera_call": "upstream getCameraImage, renderer argument not injected",
        "policy_seed": 0,
        "channel_order": "RGB",
        "cuda_device": "cuda:0",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu_uuid": identity["uuid"],
        "physical_gpu_pci": identity["pci_bus_id"],
        "env_gpu_uuid": os.environ.get("SKILL3D_GPU_UUID"),
        "env_gpu_pci": os.environ.get("SKILL3D_GPU_PCI"),
        "load_device_before_move": captured["device"],
        "ep_len": EP_LEN,
        "action_chunk": 10,
        "manifest_sha256": manifest_sha,
        "shared_gpu_measurement": True,
        "direct_summary_mtime": direct_mtime,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MESA_JSONL.write_text("", encoding="utf-8")
    selected = reference_chains(24)
    chains = []
    failure_slots = [0]
    for index, record in enumerate(selected):
        session = WorkerSession("mesa_surfaceless_egl", extra_env=dict(MESA_EXTRA))
        try:
            chain_record = rollout_mesa_chain(
                session, model, record, annotations, official, index, MESA_FRAMES, failure_slots
            )
            chain_record["worker_exit"] = session.close() or (None if session.proc is None else session.proc.returncode)
        except Exception as exc:
            chain_record = {
                "chain_index": index,
                "chain_id": record["chain_id"],
                "sequence": list(record["sequence"]),
                "seed": 0,
                "completed_prefix": 0,
                "first_failure": {"name": None, "steps": None, "reason": "crash"},
                "subtasks": [],
                "nan_actions": 0,
                "input_shape_ok": False,
                "crash": True,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "render_backend": "mesa_surfaceless_egl",
                "cuda_device": "cuda:0",
                "physical_gpu_pci": "00000000:38:00.0",
            }
            print(f"chain {index} crash {chain_record['error']}", flush=True)
            session.close()
        if "pybullet" in sys.modules:
            raise RuntimeError("parent imported pybullet")
        chain_record["meta"] = {"git_revision": revision, "git_dirty": False}
        chains.append(chain_record)
        append_jsonl(MESA_JSONL, chain_record)
        print(f"chain_flushed {index + 1}/24 prefix={chain_record.get('completed_prefix')}", flush=True)
    torch.cuda.synchronize()
    inference_memory = {
        "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
    }
    nvml = nvml_snapshot()
    if DIRECT_SUMMARY.stat().st_mtime != direct_mtime:
        raise RuntimeError("DIRECT 24-chain summary was modified")
    report = build_report(24, chains, meta, {"render_backend": "mesa_surfaceless_egl", "use_egl": True}, alignment, None, load_memory, inference_memory, nvml)
    report["focus_tasks"] = _focus_tasks(chains)
    report["passed"] = bool(
        report["first_task_success"] >= 20
        and report["completed_prefix_sum"] >= 72
        and report["mean_completed_prefix"] >= 3.0
        and report["zero_crash"]
        and report["zero_nan_actions"]
        and report["zero_input_shape_errors"]
        and report["n_records"] == 24
    )
    write_json(MESA_SUMMARY, report)
    print(
        json.dumps(
            {
                "summary": str(MESA_SUMMARY),
                "passed": report["passed"],
                "first_task_success": report["first_task_success_of"],
                "completed_prefix": report["completed_prefix_of"],
                "mean_completed_prefix": report["mean_completed_prefix"],
            },
            indent=2,
        ),
        flush=True,
    )
    if not report["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-chains", type=int, choices=(1, 24))
    parser.add_argument("--cpu-env-check", action="store_true")
    parser.add_argument("--mesa-cpu-precheck", action="store_true")
    parser.add_argument("--mesa-ref24", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(FLOWER_ROOT))
    if args.cpu_env_check:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        cpu_env_check()
        return
    if args.mesa_cpu_precheck:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        run_mesa_cpu_precheck()
        return
    if args.mesa_ref24:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        run_mesa_ref24()
        return
    if args.max_chains is None:
        raise SystemExit("pass --max-chains 1 or 24, --cpu-env-check, --mesa-cpu-precheck, or --mesa-ref24")
    run_gpu(args.max_chains)


if __name__ == "__main__":
    main()
