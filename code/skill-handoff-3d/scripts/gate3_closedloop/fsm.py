"""Layer 3: pure-Python boundary arbiter. No GPU, no simulator."""
from __future__ import annotations

from dataclasses import dataclass, field

from gate3_closedloop.scorers import DetectorThresholdScorer
from gate3_closedloop.contract import DIRECT_ARMS, BoundaryObservation

MAX_INTERVENTIONS = 2
MAX_REPAIRS = 1
TAU_DEFAULT = 0.88
TAU_LOW = 0.35
TAU_HIGH = 0.98
COOLDOWN = 6
REPAIR_MIN_REMAINING = 34  # 4 retreat + 30 recover
EP_LEN = 360


@dataclass
class Decision:
    kind: str  # continue | handoff | repair | timeout
    arm: str | None
    priority: str
    queried: bool
    returned_to_default_088: bool
    interventions_used: int
    repairs_used: int
    query_cooldown_left: int
    suppress_088_left: int
    trigger_armed: bool
    has_dipped: bool
    legal_arms: tuple = ()
    scores: dict = field(default_factory=dict)
    reason: str = ""
    factorized: dict = field(default_factory=dict)


class BoundaryArbiterFSM:
    def __init__(self, scorer, allowed_arms=DIRECT_ARMS):
        self.scorer = scorer
        self.allowed_arms = tuple(allowed_arms)
        self.reset_subtask()

    def reset_subtask(self) -> None:
        self.interventions_used = 0
        self.repairs_used = 0
        self.query_cooldown_left = 0
        self.suppress_088_left = 0
        self.trigger_armed = True
        self.has_dipped = False
        self.deferred_high_score = False
        self.default_088_returns = 0

    def snapshot(self) -> dict:
        return {
            "interventions_used": self.interventions_used,
            "repairs_used": self.repairs_used,
            "query_cooldown_left": self.query_cooldown_left,
            "suppress_088_left": self.suppress_088_left,
            "trigger_armed": self.trigger_armed,
            "has_dipped": self.has_dipped,
        }

    def legal_arms(self, obs: BoundaryObservation) -> tuple:
        legal = [arm for arm in DIRECT_ARMS if arm in self.allowed_arms]
        if (
            self.repairs_used >= MAX_REPAIRS
            or obs.remaining_steps < REPAIR_MIN_REMAINING
            or "direct_repair" not in self.allowed_arms
        ):
            legal = [arm for arm in legal if arm != "direct_repair"]
        if obs.t_phys >= EP_LEN:
            legal = ["direct_handoff"] if "direct_handoff" in self.allowed_arms else legal
        if not legal:
            raise RuntimeError("empty legal arm set")
        return tuple(legal)

    def _choose(self, obs: BoundaryObservation) -> tuple:
        legal = self.legal_arms(obs)
        pred = self.scorer.score_arms(obs)
        pred.validate(legal)
        if pred.p_cur is not None:
            self.heads = {"p_cur": pred.p_cur, "p_next_given_cur": pred.p_next_given_cur}
        # Illegal arms do not participate. Ties: handoff > continue > repair.
        priority = {"direct_handoff": 0, "direct_continue": 1, "direct_repair": 2}
        best = max(pred.p_joint[arm] for arm in legal)
        tied = [arm for arm in legal if pred.p_joint[arm] == best]
        chosen = min(tied, key=lambda arm: priority[arm])
        return chosen, legal, dict(pred.p_joint)

    def _decision(self, kind, arm, priority, queried, returned, legal=(), scores=None, reason="") -> Decision:
        return Decision(
            kind=kind,
            arm=arm,
            priority=priority,
            queried=queried,
            returned_to_default_088=returned,
            interventions_used=self.interventions_used,
            repairs_used=self.repairs_used,
            query_cooldown_left=self.query_cooldown_left,
            suppress_088_left=self.suppress_088_left,
            trigger_armed=self.trigger_armed,
            has_dipped=self.has_dipped,
            legal_arms=tuple(legal),
            scores=scores or {},
            reason=reason,
            factorized=self.heads,
        )

    def _handoff(self, priority, queried, returned, legal=(), scores=None, reason="") -> Decision:
        return self._decision("handoff", "direct_handoff", priority, queried, returned, legal, scores, reason)

    def _continue(self, priority, queried, reason="") -> Decision:
        return self._decision("continue", "direct_continue", priority, queried, False, reason=reason)

    def on_repair_finished(self, handed_off: bool) -> None:
        """Step D of a failed repair: re-arm and flush the retreat pulse."""
        if handed_off:
            return
        self.trigger_armed = True
        self.query_cooldown_left = COOLDOWN

    def decide(self, obs: BoundaryObservation) -> Decision:
        obs.assert_no_oracle()
        score = float(obs.detector_score)

        self.heads = {}
        # Scalar controls are pure first-crossing policies, never queried or cooled down.
        if isinstance(self.scorer, DetectorThresholdScorer):
            pred = self.scorer.score_arms(obs)
            pred.validate()
            if pred.p_joint["direct_handoff"] == 1.0:
                return self._handoff("threshold", False, False, reason="first_crossing")
            if obs.t_phys < EP_LEN:
                return self._continue("threshold", False, reason="below_threshold")
            return self._decision("timeout", None, "threshold", False, False, reason="step_cap")

        # The last OBSERVED boundary is still eligible for an unconditional handoff.
        if score >= TAU_HIGH:
            return self._handoff("P0", False, False, reason="tau_high")
        if obs.t_phys >= EP_LEN:
            if score >= TAU_DEFAULT and not self.suppress_088_left:
                return self._handoff("P0", False, True, reason="final_default_088")
            return self._decision("timeout", None, "P0", False, False, reason="step_cap")

        # P1 high-score suppression window.
        if self.suppress_088_left > 0:
            self.suppress_088_left -= 1
            if score < TAU_DEFAULT:
                self.has_dipped = True
                self.trigger_armed = True
            if self.has_dipped and score >= TAU_DEFAULT:
                self.suppress_088_left = 0
                return self._p2(obs, score)
            if self.suppress_088_left == 0:
                self.trigger_armed = True
            return self._continue("P1", False, reason="suppress_hold")

        # P2 high band preempts the low-score query cooldown.
        if TAU_DEFAULT <= score < TAU_HIGH:
            return self._p2(obs, score)

        # P3 uncertain or stalled band.
        if (TAU_LOW <= score < TAU_DEFAULT) or obs.is_stalled:
            if self.interventions_used < MAX_INTERVENTIONS and self.query_cooldown_left == 0:
                chosen, legal, scores = self._choose(obs)
                if chosen == "direct_handoff":
                    self.interventions_used += 1
                    return self._handoff("P3", True, False, legal, scores, reason="early_handoff")
                if chosen == "direct_repair":
                    self.interventions_used += 1
                    self.repairs_used += 1
                    return self._decision("repair", "direct_repair", "P3", True, False, legal, scores, reason="repair")
                self.query_cooldown_left = COOLDOWN
                return self._decision("continue", "direct_continue", "P3", True, False, legal, scores, reason="low_continue")
            self.query_cooldown_left = max(0, self.query_cooldown_left - 1)
            return self._continue("P3", False, reason="p3_cooldown")

        # P4 low score and not stalled.
        self.query_cooldown_left = max(0, self.query_cooldown_left - 1)
        return self._continue("P4", False, reason="low_score")

    def _p2(self, obs: BoundaryObservation, score: float) -> Decision:
        self.query_cooldown_left = 0
        if self.interventions_used >= MAX_INTERVENTIONS:
            self.default_088_returns += 1
            return self._handoff("P2", False, True, reason="budget_default_088")
        chosen, legal, scores = self._choose(obs)
        if chosen == "direct_handoff":
            return self._handoff("P2", True, False, legal, scores, reason="high_handoff")
        if chosen == "direct_continue":
            self.interventions_used += 1
            self.deferred_high_score = True
            self.suppress_088_left = COOLDOWN
            self.trigger_armed = False
            self.has_dipped = False
            return self._decision("continue", "direct_continue", "P2", True, False, legal, scores, reason="suppress_088")
        if chosen == "direct_repair":
            self.deferred_high_score = True
            self.interventions_used += 1
            self.repairs_used += 1
            return self._decision("repair", "direct_repair", "P2", True, False, legal, scores, reason="high_repair")
        raise RuntimeError(f"unknown arm {chosen}")
