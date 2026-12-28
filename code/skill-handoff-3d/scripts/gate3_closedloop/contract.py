"""Layer 1/2 data contracts for closed-loop arbitration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

DIRECT_ARMS = ("direct_continue", "direct_handoff", "direct_repair")


@dataclass
class BoundaryObservation:
    """Online-visible boundary state. Oracle fields are forbidden."""

    task_name: str
    subtask_idx: int
    is_last_subtask: bool
    t_phys: int
    remaining_steps: int
    detector_score: float
    is_stalled: bool
    trigger_reason: str
    interventions_used: int
    repairs_used: int
    prefix_blocks: list
    feature_record: dict
    flower_valid_token_mean: Optional[object] = None
    rgb_static: Optional[object] = None
    rgb_gripper: Optional[object] = None
    lang_cur: Optional[str] = None
    lang_next: Optional[str] = None

    def assert_no_oracle(self) -> None:
        blob = {
            "task_name": self.task_name,
            "trigger_reason": self.trigger_reason,
            "feature_record": self.feature_record,
        }
        _reject_oracle(blob)


@dataclass
class ArmPrediction:
    p_joint: dict
    p_cur: Optional[dict] = None
    p_next_given_cur: Optional[dict] = None
    metadata: dict = field(default_factory=dict)

    def validate(self, allowed_arms=DIRECT_ARMS) -> None:
        if set(self.p_joint) != set(DIRECT_ARMS):
            raise RuntimeError(f"arm keys drifted: {sorted(self.p_joint)}")
        for arm, value in self.p_joint.items():
            if not isinstance(value, float) or value != value or value < 0.0 or value > 1.0:
                raise RuntimeError(f"invalid probability {arm}={value}")
        _ = allowed_arms


def _reject_oracle(value, path="obs") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).startswith("oracle") or str(key) in {"oracle_last", "oracle_steps", "oracle_any"}:
                raise RuntimeError(f"online path read oracle field {path}.{key}")
            _reject_oracle(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _reject_oracle(item, f"{path}[{i}]")
