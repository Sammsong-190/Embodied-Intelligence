"""Policy cache and parent-process RNG. This module does not import PyBullet."""

from __future__ import annotations

import random

import numpy as np

from skill_handoff_3d.rng_codec import pack_pickle, unpack_pickle


def _device(model):
    device = getattr(model, "device", None)
    if device is not None:
        return device
    return next(model.parameters()).device


def _iter_generators(model):
    import torch

    seen = set()
    for module in model.modules():
        try:
            items = vars(module).items()
        except TypeError:
            continue
        for key, value in items:
            if isinstance(value, torch.Generator) and id(value) not in seen:
                seen.add(id(value))
                yield module, key, value


def capture_policy(model):
    if model is None:
        return None
    import torch

    sequence = None
    if model.pred_action_seq is not None:
        array = np.ascontiguousarray(model.pred_action_seq.detach().float().cpu().numpy(), dtype=np.float32)
        sequence = {
            "shape": [int(dim) for dim in array.shape],
            "bits": array.reshape(-1).view(np.uint32).tolist(),
        }
    generators = []
    for _module, key, value in _iter_generators(model):
        blob = np.ascontiguousarray(value.get_state().detach().cpu().numpy(), dtype=np.uint8).tobytes()
        generators.append({"key": str(key), "blob": pack_pickle(blob)})
    return {
        "pred_action_seq": sequence,
        "rollout_step_counter": int(model.rollout_step_counter),
        "generators": generators,
    }


def restore_policy(model, policy) -> None:
    if model is None or policy is None:
        return
    import torch

    model.eval()
    sequence = policy.get("pred_action_seq")
    if sequence is None:
        model.pred_action_seq = None
    else:
        values = np.array(sequence["bits"], dtype=np.uint32).view(np.float32).reshape(sequence["shape"]).copy()
        model.pred_action_seq = torch.from_numpy(values).to(device=_device(model))
    model.rollout_step_counter = int(policy["rollout_step_counter"])
    expected = list(policy.get("generators") or [])
    index = 0
    for _module, key, value in _iter_generators(model):
        if index >= len(expected) or expected[index]["key"] != key:
            raise RuntimeError("torch.Generator layout does not match the snapshot")
        blob = unpack_pickle(expected[index]["blob"])
        value.set_state(torch.tensor(np.frombuffer(blob, dtype=np.uint8).copy()))
        index += 1
    if index != len(expected):
        raise RuntimeError(f"restored {index} generators, snapshot has {len(expected)}")


def capture_parent_rng(model):
    payload = {
        "python": pack_pickle(random.getstate()),
        "numpy": pack_pickle(np.random.get_state()),
        "torch": None,
        "cuda": None,
    }
    if model is None:
        return payload
    import torch

    torch_state = np.ascontiguousarray(torch.get_rng_state().detach().cpu().numpy(), dtype=np.uint8).tobytes()
    payload["torch"] = pack_pickle(torch_state)
    if torch.cuda.is_available():
        payload["cuda"] = [
            pack_pickle(np.ascontiguousarray(state.detach().cpu().numpy(), dtype=np.uint8).tobytes())
            for state in torch.cuda.get_rng_state_all()
        ]
    return payload


def restore_parent_rng(model, payload) -> None:
    if payload is None:
        return
    random.setstate(unpack_pickle(payload["python"]))
    np.random.set_state(unpack_pickle(payload["numpy"]))
    if payload.get("torch") is None:
        return
    import torch

    torch.set_rng_state(torch.tensor(np.frombuffer(unpack_pickle(payload["torch"]), dtype=np.uint8).copy()))
    cuda = payload.get("cuda")
    if cuda and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [torch.tensor(np.frombuffer(unpack_pickle(blob), dtype=np.uint8).copy()) for blob in cuda]
        )
