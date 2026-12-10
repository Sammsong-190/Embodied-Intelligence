"""The one float32 command that is allowed to reach PlayTableSimEnv.step."""

from __future__ import annotations

import base64
import hashlib

import numpy as np


def env_command(action) -> np.ndarray:
    """Return the 7-vector that env.step must receive.

    Discovery, prefix replay, and closed-loop replay all call this function.
    A second call is a no-op on the bits, including the discretized gripper.
    """
    if hasattr(action, "detach"):
        action = action.detach().to("cpu").float().numpy()
    values = np.array(action, dtype=np.float32, copy=True).reshape(-1)
    if values.shape != (7,):
        raise ValueError(f"expected 7 actions, got {values.shape}")
    gripper = np.float32(1.0 if float(values[-1]) > 0.0 else -1.0)
    values[-1] = gripper
    if values.dtype != np.float32 or not values.flags.c_contiguous:
        raise RuntimeError("env command is not a contiguous float32 vector")
    return values


def command_bits(action) -> list:
    command = env_command(action)
    return np.ascontiguousarray(command, dtype=np.float32).view(np.uint32).tolist()


def command_from_bits(bits) -> np.ndarray:
    raw = np.array(bits, dtype=np.uint32).view(np.float32).copy()
    command = env_command(raw)
    return command


def command_sha256(action) -> str:
    command = np.ascontiguousarray(env_command(action), dtype=np.float32)
    return hashlib.sha256(command.tobytes()).hexdigest()


def relative_command(delta_xyz, gripper, max_rel_pos, magic_pos) -> np.ndarray:
    """Float32 relative action. The residual is applied to the control target, not integrated from TCP error."""
    scale = np.float32(max_rel_pos) * np.float32(magic_pos)
    action = np.zeros(7, dtype=np.float32)
    if float(scale) > 0.0:
        residual = np.asarray(delta_xyz, dtype=np.float32).reshape(3)
        action[:3] = np.clip(residual / scale, np.float32(-1.0), np.float32(1.0))
    action[-1] = np.float32(gripper)
    return env_command(action)


def pack_f64(array) -> str:
    raw = np.ascontiguousarray(array, dtype=np.float64).tobytes()
    return base64.b64encode(raw).decode("ascii")


def unpack_f64(payload: str) -> np.ndarray:
    raw = base64.b64decode(payload.encode("ascii"))
    if len(raw) % 8 != 0:
        raise ValueError("float64 payload is not aligned")
    return np.frombuffer(raw, dtype=np.float64).copy()
