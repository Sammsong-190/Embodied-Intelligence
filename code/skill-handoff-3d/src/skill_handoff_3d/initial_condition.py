"""Rebuild CALVIN initial conditions in the generator's insertion order."""

from __future__ import annotations

OFFICIAL_KEY_ORDER = [
    "led",
    "lightbulb",
    "slider",
    "drawer",
    "red_block",
    "blue_block",
    "pink_block",
    "grasped",
]


def rebuild_initial_condition(condition: dict) -> dict:
    """Copy a manifest condition into the order used by get_sequences.

    JSON manifests were written with sorted keys. The official scene seed is
    pyhash.fnv1_32 of str(initial_condition.values()), so the key order has to
    be restored before get_env_state_for_initial_condition.
    """
    missing = [key for key in OFFICIAL_KEY_ORDER if key not in condition]
    extra = [key for key in condition if key not in OFFICIAL_KEY_ORDER]
    if missing or extra:
        raise RuntimeError(f"initial_condition keys missing={missing} extra={extra}")
    return {key: condition[key] for key in OFFICIAL_KEY_ORDER}
