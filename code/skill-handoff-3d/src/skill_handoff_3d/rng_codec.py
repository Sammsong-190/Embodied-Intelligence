"""Bit-exact RNG blobs for the parent process and the Bullet worker."""

from __future__ import annotations

import base64
import pickle

import numpy as np


def pack_pickle(value) -> str:
    raw = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    return base64.b64encode(raw).decode("ascii")


def unpack_pickle(payload: str):
    return pickle.loads(base64.b64decode(payload.encode("ascii")))


def _is_generator(obj) -> bool:
    bit = getattr(obj, "bit_generator", None)
    return bit is not None and hasattr(bit, "state") and not isinstance(bit, type(np.random))


def pack_np_random(obj) -> dict:
    if obj is None:
        return None
    if _is_generator(obj):
        return {"kind": "generator", "blob": pack_pickle(obj.bit_generator.state)}
    return {"kind": "legacy", "blob": pack_pickle(obj.get_state())}


def apply_np_random(obj, packed) -> None:
    if obj is None or packed is None:
        return
    state = unpack_pickle(packed["blob"])
    if packed["kind"] == "generator":
        obj.bit_generator.state = state
        return
    obj.set_state(state)
