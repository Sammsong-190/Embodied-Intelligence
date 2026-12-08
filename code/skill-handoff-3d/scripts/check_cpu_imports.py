#!/usr/bin/env python3
"""Import the CPU inference stack and prove the locked versions did not move."""

from __future__ import annotations

import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from skill_handoff_3d.offline import enable_offline

enable_offline()

REQUIRED = {
    "numpy": "1.26.4",
    "torch": "2.2.2+cu121",
    "torchvision": "0.17.2+cu121",
    "lightning": "2.0.8",
}


def main() -> None:
    import numpy
    import torch
    import torchvision
    import lightning
    import pytorch_lightning
    import pybullet
    import transformers
    import hydra
    import omegaconf
    import cv2
    import gym
    import pyhash
    import einops
    import einops_exts
    import timm
    from timm.layers.mlp import Mlp
    from timm.models.vision_transformer import RmsNorm
    import wandb
    import git
    import safetensors
    import PIL
    import quaternion

    sys.path.insert(0, "/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
    sys.path.insert(0, "/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/scripts")
    import flower.models.flower
    import flower.evaluation.utils
    from calvin_env.envs.play_table_env import PlayTableSimEnv
    from calvin_env.robot.robot import Robot
    from flower.wrappers.hulc_wrapper import HulcWrapper
    import smoke_flower_calvin

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("enable_offline changed CUDA_VISIBLE_DEVICES")

    versions = {
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "lightning": lightning.__version__,
        "pytorch_lightning": pytorch_lightning.__version__,
        "pybullet": pybullet.__version__ if hasattr(pybullet, "__version__") else "imported",
        "transformers": transformers.__version__,
        "hydra": hydra.__version__,
        "omegaconf": omegaconf.__version__,
        "cv2": cv2.__version__,
        "gym": gym.__version__,
        "pyhash": getattr(pyhash, "__version__", "imported"),
        "einops": einops.__version__,
        "einops_exts": getattr(einops_exts, "__version__", "imported"),
        "timm": timm.__version__,
        "wandb": wandb.__version__,
        "safetensors": safetensors.__version__,
        "pillow": PIL.__version__,
        "numpy_quaternion": getattr(quaternion, "__version__", "imported"),
    }
    mismatches = {
        name: versions[name] for name, expected in REQUIRED.items() if versions[name] != expected
    }
    hasher = pyhash.fnv1_32()
    report = {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "versions": versions,
        "locked_mismatches": mismatches,
        "timm_mlp": Mlp.__name__,
        "timm_rms_norm": RmsNorm.__name__,
        "pyhash_fnv1_32": hasher("led"),
        "flower_model": flower.models.flower.FLOWERVLA.__name__,
        "get_env_state": flower.evaluation.utils.get_env_state_for_initial_condition.__name__,
        "git": git.Git.__name__,
        "play_table_sim_env": PlayTableSimEnv.__name__,
        "calvin_robot": Robot.__name__,
        "hulc_wrapper": HulcWrapper.__name__,
        "smoke_script": smoke_flower_calvin.__name__,
    }
    out = "/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/outputs/audits/cpu_imports.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if mismatches or report["cuda_available"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
