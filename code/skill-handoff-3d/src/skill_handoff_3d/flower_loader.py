"""Load the local Calvin-D FLOWER policy without touching the network."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, List, Tuple

from skill_handoff_3d.offline import enable_offline

enable_offline()

import torch
from omegaconf import OmegaConf
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoProcessor

FLOWER_ROOT = Path("/home/songhaoxuan/embodied-nav/third_party/flower_vla_calvin")
PATHS_FILE = Path("/home/songhaoxuan/embodied-nav/code/skill-handoff-3d/conf/local_paths.yaml")

SPOT_KEYS = {
    "vision_encoder": "vlm.vision_tower.blocks.0.0.channel_block.channel_attn.fn.proj.weight",
    "flow_model": "dit.0.adaLN_modulation.1.weight",
    "action_head": "action_decoders.eef_delta.weight",
}

# The pinned loader rewrites language_encoder names, but these two Calvin-D
# keys use a shorter prefix than the Florence module that was just built.
ADAPTER_KEY_MAP = {
    "vlm.language_final_logits_bias": "vlm.language_model.final_logits_bias",
    "vlm.language_shared.weight": "vlm.language_model.model.shared.weight",
}


def remap_checkpoint_key(key: str) -> str:
    """Same replacements as FLOWERVLA._load_pretrained_weights."""
    new_key = key.replace("agent.", "")
    if "vlm.language_encoder." in new_key:
        new_key = new_key.replace(
            "vlm.language_encoder.",
            "vlm.language_model.model.encoder.",
        )
    new_key = new_key.replace(".mlp.c_fc1.", ".mlp.fc1.")
    new_key = new_key.replace(".mlp.c_fc2.", ".mlp.fc2.")
    new_key = new_key.replace(".mlp.c_proj.", ".mlp.proj.")
    return new_key


def _force_local_from_pretrained(cls, calls: List[dict]):
    original = cls.from_pretrained

    def wrapped(pretrained_model_name_or_path, *args, **kwargs):
        kwargs["trust_remote_code"] = True
        kwargs["local_files_only"] = True
        calls.append(
            {
                "class": cls.__name__,
                "path": str(pretrained_model_name_or_path),
                "trust_remote_code": True,
                "local_files_only": True,
            }
        )
        return original(pretrained_model_name_or_path, *args, **kwargs)

    cls.from_pretrained = staticmethod(wrapped)
    return original


def install_torch22_sdpa_shim() -> None:
    """Torch 2.2 rejects is_causal=True together with an explicit mask.

    FlowerAttention builds the causal mask itself and still passes is_causal.
    Keep the explicit mask and clear the flag only in that combination.
    """
    import torch.nn.functional as F

    if getattr(F.scaled_dot_product_attention, "_skill3d_torch22_shim", False):
        return
    original = F.scaled_dot_product_attention

    def shim(*args, **kwargs):
        attn_mask = kwargs.get("attn_mask")
        if attn_mask is None and len(args) >= 4:
            attn_mask = args[3]
        if attn_mask is not None and kwargs.get("is_causal"):
            kwargs["is_causal"] = False
        return original(*args, **kwargs)

    shim._skill3d_torch22_shim = True
    F.scaled_dot_product_attention = shim


def load_local_paths() -> dict:
    paths = OmegaConf.to_container(OmegaConf.load(PATHS_FILE), resolve=True)
    florence = Path(paths["vlm_path"])
    weights = Path(paths["pretrained_model_path"])
    if not florence.is_dir():
        raise FileNotFoundError(florence)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if paths["florence_processor"] != paths["vlm_path"]:
        raise RuntimeError("Florence model and processor paths differ")
    if not paths["load_pretrained"]:
        raise RuntimeError("load_pretrained must be true so the Calvin-D weights load")
    return paths


def _assert_rope_tables(model, weight_path: str) -> List[dict]:
    """The 18 DiT layers store cos/sin tables. Compare them to the file, do not rebuild them."""
    checks = []
    state = model.state_dict()
    with safe_open(weight_path, framework="pt", device="cpu") as handle:
        for layer in range(18):
            for name in ("cos", "sin"):
                key = f"dit.{layer}.self_attn.{name}"
                reference = handle.get_tensor(key)
                loaded = state[key].detach().cpu()
                equal = torch.equal(loaded, reference)
                checks.append(
                    {
                        "key": key,
                        "shape": list(reference.shape),
                        "torch_equal": bool(equal),
                    }
                )
                if not equal:
                    raise RuntimeError(f"RoPE table {key} does not match the safetensors file")
    if len(checks) != 36:
        raise RuntimeError(f"expected 36 RoPE tables, checked {len(checks)}")
    return checks


def _assert_tied_embeddings(model) -> None:
    shared = model.vlm.language_model.model.shared.weight
    tokens = model.vlm.language_model.model.encoder.embed_tokens.weight
    if shared is not tokens:
        raise RuntimeError("shared.weight is not encoder.embed_tokens.weight")


def build_cpu_flower(paths: dict, calls: List[dict]):
    """Build on CPU. CUDA may be visible; this function does not move the module."""
    import sys

    from pytorch_lightning import seed_everything

    sys.path.insert(0, str(FLOWER_ROOT))
    install_torch22_sdpa_shim()
    seed_everything(0, workers=True)
    from flower.models.flower import FLOWERVLA

    captured: Dict[str, Any] = {}
    prompt_calls = {"n": 0, "text": None}
    original_create = FLOWERVLA._create_prompt_embed

    def counted_create(self, prompt_text):
        prompt_calls["n"] += 1
        prompt_calls["text"] = prompt_text
        return original_create(self, prompt_text)

    FLOWERVLA._create_prompt_embed = counted_create
    original_load = FLOWERVLA._load_pretrained_weights

    def wrapped_load(self, pretrained_model_path: str, mean_resizing: bool = False):
        if prompt_calls["n"] != 1 or prompt_calls["text"] != "<Flow>":
            raise RuntimeError(f"prompt embedding was not created before the load: {prompt_calls}")
        prompt_before = self.prompt_embeds.detach().cpu().clone()
        prompt_ptr = self.prompt_embeds.data_ptr()
        missing, unexpected = original_load(
            self, pretrained_model_path, mean_resizing=mean_resizing
        )
        missing = list(missing)
        unexpected = list(unexpected)
        captured["official_missing_keys"] = list(missing)
        captured["official_unexpected_keys"] = list(unexpected)
        adapter_loaded = []
        with safe_open(pretrained_model_path, framework="pt", device="cpu") as handle:
            state = self.state_dict()
            for source, target in ADAPTER_KEY_MAP.items():
                if source not in handle.keys() or target not in state:
                    continue
                reference = handle.get_tensor(source)
                loaded = state[target]
                if tuple(loaded.shape) != tuple(reference.shape):
                    raise RuntimeError(
                        f"{source} -> {target} shape {tuple(reference.shape)} != {tuple(loaded.shape)}"
                    )
                with torch.no_grad():
                    loaded.copy_(reference)
                if not torch.equal(loaded.detach().cpu(), reference):
                    raise RuntimeError(f"{target} did not copy {source}")
                adapter_loaded.append({"checkpoint_key": source, "model_key": target})
                if target in missing:
                    missing.remove(target)
                if source in unexpected:
                    unexpected.remove(source)
        if prompt_calls["n"] != 1:
            raise RuntimeError("prompt_embeds was recreated from the vocabulary after the load")
        if self.prompt_embeds.data_ptr() != prompt_ptr:
            raise RuntimeError("prompt_embeds was replaced after the load")
        if not torch.equal(self.prompt_embeds.detach().cpu(), prompt_before):
            raise RuntimeError("prompt_embeds changed during the load")
        _assert_tied_embeddings(self)
        rope_checks = _assert_rope_tables(self, pretrained_model_path)
        captured["read_path"] = str(pretrained_model_path)
        captured["device"] = str(self.device)
        captured["adapter_loaded_keys"] = adapter_loaded
        captured["missing_keys"] = missing
        captured["unexpected_keys"] = unexpected
        captured["prompt_embeds_calls"] = prompt_calls["n"]
        captured["prompt_embeds_text"] = prompt_calls["text"]
        captured["prompt_embeds_unchanged_after_load"] = True
        captured["prompt_embeds_sha256"] = __import__("hashlib").sha256(
            prompt_before.contiguous().numpy().tobytes()
        ).hexdigest()
        captured["rope_table_count"] = len(rope_checks)
        captured["rope_tables_equal"] = all(item["torch_equal"] for item in rope_checks)
        captured["rope_tables"] = rope_checks
        captured["shared_weight_is_embed_tokens"] = True
        return missing, unexpected

    FLOWERVLA._load_pretrained_weights = wrapped_load
    cfg = OmegaConf.load(paths["flower_config"])
    raw = OmegaConf.to_container(cfg.model, resolve=True)
    accepted = set(inspect.signature(FLOWERVLA.__init__).parameters)
    kwargs = {key: value for key, value in raw.items() if key in accepted}
    kwargs["vlm_path"] = paths["vlm_path"]
    kwargs["load_pretrained"] = True
    kwargs["pretrained_model_path"] = paths["pretrained_model_path"]
    with safe_open(paths["pretrained_model_path"], framework="pt", device="cpu") as handle:
        rope = handle.get_tensor("dit.0.self_attn.cos")
    captured["config_query_seq_len"] = int(kwargs["query_seq_len"])
    captured["checkpoint_query_seq_len"] = int(rope.shape[0])
    kwargs["query_seq_len"] = int(rope.shape[0])
    seed_everything(0, workers=True)
    model = FLOWERVLA(**kwargs)
    model.eval()
    if "read_path" not in captured:
        raise RuntimeError("FLOWERVLA did not call _load_pretrained_weights")
    if captured["read_path"] != paths["pretrained_model_path"]:
        raise RuntimeError(f"loaded a different file: {captured['read_path']}")
    if captured["device"] != "cpu":
        raise RuntimeError(f"weights were loaded onto {captured['device']}")
    if not captured["rope_tables_equal"] or captured["rope_table_count"] != 36:
        raise RuntimeError("RoPE tables were not an exact 36/36 match")
    return model, captured


def spot_check(model, paths: dict) -> Tuple[dict, dict]:
    weight_path = paths["pretrained_model_path"]
    with safe_open(weight_path, framework="pt", device="cpu") as handle:
        file_keys = list(handle.keys())
        mapping = {key: remap_checkpoint_key(key) for key in file_keys}
        changed = [
            {"checkpoint_key": old, "model_key": new}
            for old, new in mapping.items()
            if old != new
        ]
        state = model.state_dict()
        checks = {}
        for role, key in SPOT_KEYS.items():
            if key not in file_keys:
                raise RuntimeError(f"spot-check key missing from safetensors: {key}")
            mapped = mapping[key]
            if mapped not in state:
                raise RuntimeError(f"spot-check key missing from model: {mapped}")
            reference = handle.get_tensor(key)
            loaded = state[mapped].detach().cpu()
            equal = torch.equal(loaded, reference)
            diff = (loaded.float() - reference.float()).abs()
            checks[role] = {
                "checkpoint_key": key,
                "model_key": mapped,
                "shape": list(reference.shape),
                "dtype": str(reference.dtype).replace("torch.", ""),
                "torch_equal": bool(equal),
                "max_abs_diff": float(diff.max().item()) if diff.numel() else 0.0,
            }
            if not equal:
                raise RuntimeError(f"{role} tensor does not match the safetensors file")
    report = {
        "n_checkpoint_keys": len(file_keys),
        "n_remapped_keys": len(changed),
        "remapped_keys": changed,
        "spot_checks": checks,
    }
    return report, mapping
