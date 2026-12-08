#!/usr/bin/env python3
"""Build the Florence processor, load Calvin-D FLOWER on CPU, and run one forward."""

from __future__ import annotations

import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from skill_handoff_3d.offline import enable_offline

enable_offline()

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

from skill_handoff_3d.flower_loader import (
    SPOT_KEYS,
    _force_local_from_pretrained,
    build_cpu_flower,
    load_local_paths,
    spot_check,
)

OUT = "/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/outputs/audits/weight_load.json"
CALVIN_MEAN = (0.48145466, 0.4578275, 0.40821073)
CALVIN_STD = (0.26862954, 0.26130258, 0.27577711)


def calvin_tensor(frame: np.ndarray) -> torch.Tensor:
    image = torch.from_numpy(frame).permute(2, 0, 1).float().div(255.0)
    mean = torch.tensor(CALVIN_MEAN).view(3, 1, 1)
    std = torch.tensor(CALVIN_STD).view(3, 1, 1)
    return ((image - mean) / std).view(1, 1, 3, 224, 224)


def main() -> None:
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible during the CPU weight audit")
    torch.set_num_threads(8)
    paths = load_local_paths()
    calls = []
    _force_local_from_pretrained(AutoProcessor, calls)
    _force_local_from_pretrained(AutoModelForCausalLM, calls)

    processor = AutoProcessor.from_pretrained(
        paths["florence_processor"],
        trust_remote_code=True,
        local_files_only=True,
    )
    rng = np.random.default_rng(0)
    static = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    gripper = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    processed = processor(
        text="pick up the red block",
        images=[Image.fromarray(static), Image.fromarray(gripper)],
        return_tensors="pt",
    )
    model, captured = build_cpu_flower(paths, calls)
    mapping_report, _mapping = spot_check(model, paths)
    obs = {
        "rgb_obs": {
            "rgb_static": calvin_tensor(static),
            "rgb_gripper": calvin_tensor(gripper),
        }
    }
    with torch.inference_mode():
        actions = model(obs, {"lang_text": "pick up the red block"})
    report = {
        "cuda_available": bool(torch.cuda.is_available()),
        "read_path": captured["read_path"],
        "load_device": captured["device"],
        "from_pretrained_calls": calls,
        "n_official_missing_keys": len(captured["official_missing_keys"]),
        "n_official_unexpected_keys": len(captured["official_unexpected_keys"]),
        "official_missing_keys": captured["official_missing_keys"],
        "official_unexpected_keys": captured["official_unexpected_keys"],
        "adapter_loaded_keys": captured["adapter_loaded_keys"],
        "prompt_embeds_calls": captured["prompt_embeds_calls"],
        "prompt_embeds_text": captured["prompt_embeds_text"],
        "prompt_embeds_unchanged_after_load": captured["prompt_embeds_unchanged_after_load"],
        "prompt_embeds_sha256": captured["prompt_embeds_sha256"],
        "rope_table_count": captured["rope_table_count"],
        "rope_tables_equal": captured["rope_tables_equal"],
        "rope_tables": captured["rope_tables"],
        "shared_weight_is_embed_tokens": captured["shared_weight_is_embed_tokens"],
        "n_missing_keys": len(captured["missing_keys"]),
        "n_unexpected_keys": len(captured["unexpected_keys"]),
        "missing_keys": captured["missing_keys"],
        "unexpected_keys": captured["unexpected_keys"],
        "key_mapping": mapping_report,
        "spot_keys": SPOT_KEYS,
        "processor_image_shape": list(processed["pixel_values"].shape),
        "action_shape": list(actions.shape),
        "action_finite": bool(torch.isfinite(actions).all().item()),
    }
    failed = [
        role
        for role, item in mapping_report["spot_checks"].items()
        if not item["torch_equal"] or item["max_abs_diff"] != 0.0
    ]
    report["spot_checks_passed"] = not failed
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    summary = {
        "read_path": report["read_path"],
        "load_device": report["load_device"],
        "config_query_seq_len": captured["config_query_seq_len"],
        "checkpoint_query_seq_len": captured["checkpoint_query_seq_len"],
        "n_from_pretrained_calls": len(calls),
        "from_pretrained_local_only": all(
            item["local_files_only"] and item["trust_remote_code"] for item in calls
        ),
        "n_official_missing_keys": len(captured["official_missing_keys"]),
        "n_official_unexpected_keys": len(captured["official_unexpected_keys"]),
        "adapter_loaded_keys": captured["adapter_loaded_keys"],
        "prompt_embeds_unchanged_after_load": captured["prompt_embeds_unchanged_after_load"],
        "rope_table_count": captured["rope_table_count"],
        "rope_tables_equal": captured["rope_tables_equal"],
        "shared_weight_is_embed_tokens": captured["shared_weight_is_embed_tokens"],
        "n_missing_keys": report["n_missing_keys"],
        "n_unexpected_keys": report["n_unexpected_keys"],
        "n_checkpoint_keys": mapping_report["n_checkpoint_keys"],
        "n_remapped_keys": mapping_report["n_remapped_keys"],
        "spot_checks": mapping_report["spot_checks"],
        "action_shape": report["action_shape"],
        "action_finite": report["action_finite"],
        "processor_image_shape": report["processor_image_shape"],
    }
    print(json.dumps(summary, indent=2))
    if (
        failed
        or not summary["from_pretrained_local_only"]
        or not report["action_finite"]
        or not captured["rope_tables_equal"]
        or not captured["prompt_embeds_unchanged_after_load"]
        or not captured["shared_weight_is_embed_tokens"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
