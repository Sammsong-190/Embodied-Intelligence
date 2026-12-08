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
    import numpy as np

    values = np.array(action, dtype=np.float32).reshape(-1).copy()
    if values.shape != (7,):
        raise RuntimeError(f"expected 7 actions, got {values.shape}")
    values[-1] = 1.0 if values[-1] > 0 else -1.0
    return values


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


def build_env():
    import hydra
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(MERGED_CONFIG)
    del cfg.cameras["tactile"]
    cfg.env.use_egl = False
    cfg.env.use_vr = False
    cfg.env.show_gui = False
    cfg.env.use_scene_info = True
    OmegaConf.resolve(cfg)
    env = hydra.utils.instantiate(cfg.env)
    effective = {
        "merged_config": str(MERGED_CONFIG),
        "merged_config_sha256": sha256_file(MERGED_CONFIG),
        "statistics": str(STATISTICS),
        "statistics_sha256": sha256_file(STATISTICS),
        "cameras": {
            name: {"width": int(cfg.cameras[name].width), "height": int(cfg.cameras[name].height)}
            for name in cfg.cameras
        },
        "use_egl": bool(cfg.env.use_egl),
        "use_vr": bool(cfg.env.use_vr),
        "show_gui": bool(cfg.env.show_gui),
        "use_scene_info": bool(cfg.env.use_scene_info),
        "render_device": "cpu_pybullet_direct",
        "cuda_device": "cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None) else "cpu",
        "physical_gpu_uuid": os.environ.get("SKILL3D_GPU_UUID"),
        "physical_gpu_pci": os.environ.get("SKILL3D_GPU_PCI"),
        "ep_start_end_ids_used": False,
    }
    if effective["use_egl"] or list(effective["cameras"]) != ["static", "gripper"]:
        raise RuntimeError(f"environment config was not applied: {effective}")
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


def rollout_chain(env, tasks, model, chain, annotations, official):
    import numpy as np
    import torch
    from skill_handoff_3d.initial_condition import rebuild_initial_condition
    from flower.evaluation.utils import get_env_state_for_initial_condition

    condition = rebuild_initial_condition(chain["initial_condition"])
    robot_obs, scene_obs = get_env_state_for_initial_condition(condition)
    env.reset(robot_obs=np.array(robot_obs), scene_obs=np.array(scene_obs))
    render_times = []
    forward_times = []
    original_camera = env.get_camera_obs

    def timed_camera():
        started = time.perf_counter()
        result = original_camera()
        render_times.append(time.perf_counter() - started)
        return result

    env.get_camera_obs = timed_camera
    started_chain = time.perf_counter()
    subtasks = []
    completed = 0
    try:
        with torch.inference_mode():
            for name in chain["sequence"]:
                raw = env.get_obs()
                lang = annotations[name][0]
                goal = {"lang_text": lang}
                model.reset()
                start_info = env.get_info()
                success = False
                steps = 0
                first_chunk_finite = None
                first_gripper = None
                input_shape = None
                print(f"subtask_start {name}", flush=True)
                for _ in range(EP_LEN):
                    obs = official_preprocess(
                        {
                            "rgb_static": raw["rgb_obs"]["rgb_static"],
                            "rgb_gripper": raw["rgb_obs"]["rgb_gripper"],
                        },
                        official,
                    )
                    input_shape = list(obs["rgb_obs"]["rgb_static"].shape)
                    if steps % 10 == 0:
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        action = model.step(obs, goal)
                        torch.cuda.synchronize()
                        forward_times.append(time.perf_counter() - t0)
                    else:
                        action = model.step(obs, goal)
                    values = action.detach().float().cpu().numpy()
                    if first_chunk_finite is None:
                        chunk = model.pred_action_seq.detach().float().cpu().numpy()
                        first_chunk_finite = bool(np.isfinite(chunk).all())
                        first_gripper = int(discretize_gripper(values)[-1])
                        if not first_chunk_finite or list(chunk.shape) != [1, 10, 7]:
                            raise RuntimeError(f"first action chunk invalid: shape={chunk.shape}")
                    command = discretize_gripper(values)
                    raw, _reward, _done, current = env.step(command)
                    steps += 1
                    if steps % 30 == 0:
                        print(f"subtask_progress {name} steps={steps}", flush=True)
                    if len(tasks.get_task_info_for_set(start_info, current, {name})) > 0:
                        success = True
                        break
                print(f"subtask_end {name} steps={steps} success={success}", flush=True)
                subtasks.append(
                    {
                        "name": name,
                        "lang": lang,
                        "steps": steps,
                        "success": success,
                        "failure": None if success else "timeout_360",
                        "input_shape": input_shape,
                        "first_chunk_finite": first_chunk_finite,
                        "first_gripper_command": first_gripper,
                    }
                )
                if success:
                    completed += 1
                else:
                    break
    finally:
        env.get_camera_obs = original_camera
    elapsed = time.perf_counter() - started_chain
    total_steps = sum(item["steps"] for item in subtasks)
    return {
        "chain_id": chain["chain_id"],
        "sequence": list(chain["sequence"]),
        "completed_prefix": completed,
        "subtasks": subtasks,
        "render_seconds": render_times,
        "forward_seconds": forward_times,
        "env_steps": total_steps,
        "elapsed_seconds": elapsed,
        "steps_per_second": total_steps / elapsed if elapsed else 0.0,
        "shared_gpu_measurement": True,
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
        env.reset(robot_obs=np.array(robot_obs), scene_obs=np.array(scene_obs))
        chains = []
        for record in reference_chains(max_chains):
            chains.append(rollout_chain(env, tasks, model, record, annotations, official))
        torch.cuda.synchronize()
        inference_memory = {
            "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        }
    finally:
        env.close()
    report = {
        "max_chains": max_chains,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu_uuid": os.environ.get("SKILL3D_GPU_UUID"),
        "physical_gpu_pci": os.environ.get("SKILL3D_GPU_PCI"),
        "load_device_before_move": captured["device"],
        "rope_table_count": captured["rope_table_count"],
        "rope_tables_equal": captured["rope_tables_equal"],
        "prompt_embeds_unchanged_after_load": captured["prompt_embeds_unchanged_after_load"],
        "prompt_embeds_text": captured["prompt_embeds_text"],
        "shared_weight_is_embed_tokens": captured["shared_weight_is_embed_tokens"],
        "effective_env": effective,
        "alignment": alignment,
        "raw_frames": pngs,
        "load_memory": load_memory,
        "inference_memory": inference_memory,
        "nvml": nvml_snapshot(),
        "chains": chains,
        "shared_gpu_measurement": True,
    }
    path = OUT_DIR / f"smoke_max_chains_{max_chains}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {
        "report": str(path),
        "completed_prefix": chains[0]["completed_prefix"],
        "subtasks": [
            {"name": item["name"], "steps": item["steps"], "success": item["success"]}
            for item in chains[0]["subtasks"]
        ],
        "load_memory": load_memory,
        "inference_memory": inference_memory,
        "nvml_self_pid": report["nvml"]["nvml_self_pid"],
        "nvml_free_mib": report["nvml"]["memory_free_mib"],
        "nvml_util_percent": report["nvml"]["utilization_gpu_percent"],
        "alignment_action_equal": alignment["action_equal"],
        "rope_tables_equal": captured["rope_tables_equal"],
    }
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-chains", type=int, choices=(1, 24))
    parser.add_argument("--cpu-env-check", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(FLOWER_ROOT))
    if args.cpu_env_check:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        cpu_env_check()
        return
    if args.max_chains is None:
        raise SystemExit("pass --max-chains 1 or 24, or --cpu-env-check")
    run_gpu(args.max_chains)


if __name__ == "__main__":
    main()
