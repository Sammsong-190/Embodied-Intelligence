"""Layer 2 scorers."""
from __future__ import annotations

from gate3_closedloop.contract import DIRECT_ARMS, ArmPrediction, BoundaryObservation


class DetectorThresholdScorer:
    """Two-arm threshold policy. Never selects repair."""

    def __init__(self, tau: float):
        self.tau = float(tau)
        if not 0 <= self.tau <= 1:
            raise ValueError("invalid threshold")

    def score_arms(self, obs: BoundaryObservation) -> ArmPrediction:
        handoff = float(obs.detector_score) >= self.tau
        p = {
            "direct_continue": 0.0 if handoff else 1.0,
            "direct_handoff": 1.0 if handoff else 0.0,
            "direct_repair": 0.0,
        }
        return ArmPrediction(p_joint=p, metadata={"scorer": "detector_threshold", "tau": self.tau})


class TabularDirect3Scorer:
    def __init__(self, model_bundle, allowed_arms=DIRECT_ARMS):
        self.bundle = model_bundle
        self.allowed_arms = tuple(allowed_arms)

    def score_arms(self, obs: BoundaryObservation) -> ArmPrediction:
        record = obs.feature_record
        probs = self.bundle.predict_record(record, obs.t_phys)
        p = {arm: float(probs[arm]) for arm in DIRECT_ARMS}
        for arm in DIRECT_ARMS:
            if arm not in self.allowed_arms:
                p[arm] = 0.0
        return ArmPrediction(
            p_joint=p,
            metadata={"scorer": "tabular_direct3", "family": self.bundle.family, "allowed_arms": list(self.allowed_arms)},
        )
