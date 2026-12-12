#!/usr/bin/env python3
"""Importing the project must leave a preset CUDA_VISIBLE_DEVICES value alone."""

from __future__ import annotations

import importlib
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "99"
sys.path.insert(0, "/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/src")
sys.path.insert(0, "/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/scripts")

from skill_handoff_3d.offline import enable_offline

enable_offline()
import skill_handoff_3d.scene_objects
import skill_handoff_3d.snapshot_replay
import skill_handoff_3d.flower_loader
import skill_handoff_3d.initial_condition
import skill_handoff_3d.env_action
import skill_handoff_3d.replay_metrics
import skill_handoff_3d.worker_session
import skill_handoff_3d.policy_state
import skill_handoff_3d.rng_codec
import smoke_flower_calvin
import audit_branch_replay
import audit_mesa_replay_4
import eval_mesa_direct_paired
import pilot_mesa_concurrency_2
import pilot_mesa_concurrency_4
import skill_handoff_3d.completion_features
import skill_handoff_3d.flower_split
import collect_train_calib_100
import train_eval_completion_detector

importlib.reload(skill_handoff_3d.offline)
skill_handoff_3d.offline.enable_offline()

if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
    raise SystemExit(f"CUDA_VISIBLE_DEVICES changed to {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
if "flower_loader" not in sys.modules["skill_handoff_3d.flower_loader"].__name__:
    raise SystemExit("flower loader did not import")
print("cuda_visible_devices=99 unchanged")
print("smoke", smoke_flower_calvin.__name__)
