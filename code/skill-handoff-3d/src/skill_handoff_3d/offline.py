"""Offline switches that must be set before transformers or huggingface_hub."""

from __future__ import annotations

import os

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_DATASETS_OFFLINE": "1",
    "WANDB_MODE": "offline",
    "HF_MODULES_CACHE": "/home/songhaoxuan/.cache/huggingface/modules",
    "HF_HOME": "/home/songhaoxuan/.cache/huggingface",
    "HUGGINGFACE_HUB_CACHE": "/home/songhaoxuan/.cache/huggingface/hub",
    "WANDB_DIR": "/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/logs/wandb",
    "TMPDIR": "/home/songhaoxuan/.tmp",
    "TOKENIZERS_PARALLELISM": "false",
}


def enable_offline() -> None:
    """Set local-cache switches. Does not read or write CUDA_VISIBLE_DEVICES."""
    for key, value in OFFLINE_ENV.items():
        os.environ[key] = value
    os.makedirs(os.environ["HF_MODULES_CACHE"], exist_ok=True)
    os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)
    os.makedirs(os.environ["TMPDIR"], exist_ok=True)
