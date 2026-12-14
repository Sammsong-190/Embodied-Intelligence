"""Explicit, auditable chain split protocol for completion-detector work."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SPLIT_PATH = Path(__file__).resolve().parents[2] / "configs" / "spatial_completion_splits.json"
REQUIRED = (
    "development", "independent_holdout", "historical_used", "sealed",
    "future_development", "future_independent_holdout", "reserve",
)


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def load_split_protocol(path: Path = SPLIT_PATH) -> tuple[dict, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("protocol") != "spatial-completion-splits-v1":
        raise RuntimeError("unsupported split protocol")
    for name in REQUIRED:
        values = payload.get(name)
        if not isinstance(values, list) or any(not isinstance(x, int) for x in values):
            raise RuntimeError(f"invalid split list: {name}")
        if len(values) != len(set(values)) or values != sorted(values):
            raise RuntimeError(f"split {name} must be sorted and deduplicated")
        if any(x < 0 or x > 412 for x in values):
            raise RuntimeError(f"split {name} contains an out-of-range chain index")
    sets = {name: set(payload[name]) for name in REQUIRED}
    forbidden_pairs = (
        ("development", "independent_holdout"),
        ("development", "sealed"),
        ("development", "historical_used"),
        ("independent_holdout", "historical_used"),
        ("future_development", "future_independent_holdout"),
        ("future_development", "reserve"),
        ("future_independent_holdout", "reserve"),
    )
    for left, right in forbidden_pairs:
        overlap = sets[left] & sets[right]
        if overlap:
            raise RuntimeError(f"split overlap {left}/{right}: {sorted(overlap)}")
    if sets["sealed"] != sets["independent_holdout"]:
        raise RuntimeError("sealed must equal the historical independent holdout")
    if sets["future_development"] | sets["future_independent_holdout"] | sets["reserve"] != set(range(200, 413)):
        raise RuntimeError("future splits must partition 200..412")
    if payload.get("order_hash") != "09baa9643028b06687c396cde3f65d9dc70ee5ecffd7e80aa9d0a12039b2cab5":
        raise RuntimeError("unexpected Train-Calib order hash")
    return payload, hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def validate_order(order: list[str], protocol: dict) -> None:
    if len(order) != 413 or len(set(order)) != len(order):
        raise RuntimeError("chain order must contain 413 unique IDs")
    if protocol["development"] != list(range(80)) + list(range(100, 160)):
        raise RuntimeError("current development split drifted")
    for index, chain_id in enumerate(order):
        if not isinstance(chain_id, str) or len(chain_id) != 64:
            raise RuntimeError(f"invalid chain ID at index {index}")
        if chain_id != order[index]:
            raise RuntimeError("chain order identity mismatch")


def validate_actual_ids(actual: list[int], expected: list[int], name: str) -> None:
    if len(actual) != len(set(actual)):
        raise RuntimeError(f"duplicate chain index in actual {name} IDs")
    if sorted(actual) != expected:
        raise RuntimeError(f"actual {name} IDs do not match explicit split")
