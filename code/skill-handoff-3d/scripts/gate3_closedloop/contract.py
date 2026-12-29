"""Layer 1/2 data contracts for closed-loop arbitration."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

DIRECT_ARMS = ("direct_continue", "direct_handoff", "direct_repair")


@dataclass
class BoundaryObservation:
    """Only public inputs. Detector rows keep their 10-step clock after repair."""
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
        _reject_oracle(vars(self))
        if not 0 <= self.detector_score <= 1:
            raise RuntimeError("invalid detector probability")
        if not 0 <= self.subtask_idx <= 4 or self.is_last_subtask != (self.subtask_idx == 4):
            raise RuntimeError("subtask index drift")
        if self.is_last_subtask and self.lang_next is not None:
            raise RuntimeError("tail has no next instruction")


@dataclass
class ArmPrediction:
    p_joint: dict
    p_cur: Optional[dict] = None
    p_next_given_cur: Optional[dict] = None
    metadata: dict = field(default_factory=dict)

    def validate(self, allowed_arms=DIRECT_ARMS) -> None:
        if (self.p_cur is None) != (self.p_next_given_cur is None):
            raise RuntimeError("factorized predictions need both heads")
        for head in (self.p_joint, self.p_cur, self.p_next_given_cur):
            if head is None:
                if self.p_joint is None:
                    raise RuntimeError("missing joint probabilities")
                continue
            if set(head) != set(DIRECT_ARMS) or not set(allowed_arms) <= set(head):
                raise RuntimeError(f"arm keys drifted: {sorted(head)}")
            for arm, value in head.items():
                if not isinstance(value, float) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise RuntimeError(f"invalid probability {arm}={value}")
        if self.p_cur is not None:
            for arm in DIRECT_ARMS:
                if abs(self.p_cur[arm] * self.p_next_given_cur[arm] - self.p_joint[arm]) > 1e-6:
                    raise RuntimeError("inconsistent factorized prediction")


def _reject_oracle(value, path="obs") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if "oracle" in str(key).lower() or key in {"privileged", "events", "achieved_tasks", "get_task_info"}:
                raise RuntimeError(f"online path read oracle field {path}.{key}")
            _reject_oracle(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _reject_oracle(item, f"{path}[{i}]")
