"""Split FLOWER's inference into one encode and one action sample.

``FLOWERVLA.forward`` encodes, draws one ``torch.randn`` noise tensor, then
calls ``sample_actions``. The split path does those steps in the same order
and reuses that encoding for the action chunk. It does not call ``forward``.
"""

from __future__ import annotations

import hashlib

import numpy as np


def observation_batch(obs: dict, goal: dict) -> dict:
    rgb = obs["rgb_obs"]
    return {
        "rgb_obs": {
            "rgb_static": rgb["rgb_static"],
            "rgb_gripper": rgb["rgb_gripper"],
        },
        "lang_text": [goal["lang_text"]],
    }


def valid_token_mean(features):
    """Mean of attention-mask-valid encoder tokens, as one float32 vector."""
    import torch

    hidden = features["features"]
    mask = features["attention_mask"].to(dtype=hidden.dtype)
    weights = mask.unsqueeze(-1)
    denom = weights.sum(dim=1).clamp(min=1)
    mean = (hidden * weights).sum(dim=1) / denom
    vector = mean[0].detach().to(dtype=torch.float32).contiguous()
    if vector.ndim != 1 or vector.dtype != torch.float32:
        raise RuntimeError(f"valid-token mean is {tuple(vector.shape)} {vector.dtype}")
    return vector


def split_encode_and_sample(model, obs: dict, goal: dict, sample: bool = True):
    """Encode once. Sampling, when requested, consumes that same encoding."""
    import torch

    batch = observation_batch(obs, goal)
    features = model.encode_observations(batch)
    feat = valid_token_mean(features)
    if not sample:
        return None, feat, features, None
    noise = torch.randn(
        len(features["features"]),
        int(model.act_window_size),
        int(model.action_dim),
        device=features["features"].device,
    )
    actions = model.sample_actions(noise, features, inference=True)
    return actions, feat, features, noise


def _seed(torch_seed: int) -> None:
    import torch

    torch.manual_seed(int(torch_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(torch_seed))


def _capture_randn(torch_module):
    seen = []
    real = torch_module.randn

    def hooked(*args, **kwargs):
        tensor = real(*args, **kwargs)
        seen.append(tensor.detach().contiguous().cpu().clone())
        return tensor

    return seen, hooked, real


def _noise_blob(seen) -> bytes:
    blob = b""
    for array in seen:
        raw = np.ascontiguousarray(array.numpy()).tobytes()
        blob += len(raw).to_bytes(8, "little") + raw
    return blob


def assert_split_matches_forward(model, obs: dict, goal: dict, torch_seed: int = 0) -> dict:
    """The split chunk must match ``model.forward`` bit for bit, with one noise draw."""
    import torch

    model.eval()
    _seed(torch_seed)
    forward_seen, forward_hook, real = _capture_randn(torch)
    torch.randn = forward_hook
    try:
        with torch.inference_mode():
            forward_action = model.forward(obs, goal).detach().cpu()
    finally:
        torch.randn = real
    _seed(torch_seed)
    split_seen, split_hook, real = _capture_randn(torch)
    torch.randn = split_hook
    try:
        with torch.inference_mode():
            split_action, feat, _features, _noise = split_encode_and_sample(model, obs, goal, sample=True)
        split_action = split_action.detach().cpu()
    finally:
        torch.randn = real
    forward_blob = _noise_blob(forward_seen)
    split_blob = _noise_blob(split_seen)
    action_equal = bool(torch.equal(forward_action, split_action))
    noise_equal = forward_blob == split_blob and len(forward_seen) == 1 and len(split_seen) == 1
    feat_np = np.ascontiguousarray(feat.detach().cpu().numpy(), dtype=np.float32)
    report = {
        "action_equal": action_equal,
        "noise_equal": noise_equal,
        "forward_randn_calls": len(forward_seen),
        "split_randn_calls": len(split_seen),
        "action_shape": [int(dim) for dim in forward_action.shape],
        "feat_dtype": "float32",
        "feat_shape": [int(feat_np.shape[0])],
        "feat_sha256": hashlib.sha256(feat_np.tobytes()).hexdigest(),
        "max_abs_diff": float((forward_action.float() - split_action.float()).abs().max().item())
        if forward_action.shape == split_action.shape
        else None,
    }
    if not action_equal or not noise_equal or feat.dtype != torch.float32:
        raise RuntimeError(f"split encode/sample diverged from FLOWERVLA.forward: {report}")
    return report
