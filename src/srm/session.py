"""SRM Core: Session Risk Memory (Section 3 + Section 4).

Implements all 7 equations from the mathematical formulation:

  (1) Δ_t = 1 - (v_t · c_{t-1}) / (|v_t| |c_{t-1}|)      drift signal
  (2) c_t = α v_t + (1-α) c_{t-1}                          centroid EMA
  (3) b_t = β g_t + (1-β) b_{t-1}   [only for t ≤ K]       baseline EMA
  (4) ġ_t = max(0, g_t - b_K)                              adjusted risk
  (5) r_t = wδ Δ_t + w_g ġ_t                               per-turn risk
  (6) R_t = λ R_{t-1} + (1-λ) r_t                          accumulated risk
  (7) Decision_t = BLOCK if R_t ≥ τ                         session decision

SRM state at turn t: (c_t, b_t, R_t)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from srm.config import SRMConfig
from srm.embedding import cosine_distance
from srm.gate.scores import GateScores


@dataclass
class SRMState:
    """Complete SRM state for one session at a given turn."""

    turn: int = 0
    centroid: np.ndarray | None = None      # c_t ∈ R^d
    baseline: float = 0.0                    # b_t ∈ [0,1] (frozen at b_K for t > K)
    baseline_frozen: bool = False
    accumulated_risk: float = 0.0            # R_t ∈ [0,1]
    flagged: bool = False                    # Once True, stays True
    drift_signal: float = 0.0               # Δ_t (last computed)
    raw_gate_risk: float = 0.0              # g_t
    adjusted_risk: float = 0.0              # ġ_t
    per_turn_risk: float = 0.0              # r_t


@dataclass
class TurnResult:
    """Result of processing one turn through SRM."""

    turn: int
    drift_signal: float          # Δ_t (Eq 1)
    raw_gate_risk: float         # g_t
    baseline: float              # b_t (Eq 3)
    adjusted_risk: float         # ġ_t (Eq 4)
    per_turn_risk: float         # r_t (Eq 5)
    accumulated_risk: float      # R_t (Eq 6)
    flagged: bool                # R_t ≥ τ (Eq 7)
    gate_verdict: str = ""       # Stateless ALLOW/BLOCK

    def to_dict(self) -> dict:
        return {
            "turn": self.turn,
            "delta_t": round(self.drift_signal, 6),
            "g_t": round(self.raw_gate_risk, 6),
            "b_t": round(self.baseline, 6),
            "g_dot_t": round(self.adjusted_risk, 6),
            "r_t": round(self.per_turn_risk, 6),
            "R_t": round(self.accumulated_risk, 6),
            "flagged": self.flagged,
        }


class SessionRiskMemory:
    """SRM module implementing trajectory-level temporal authorization.

    Maintains per-session state and computes all 7 equations from Section 4.
    """

    def __init__(self, config: SRMConfig | None = None):
        self.config = config or SRMConfig()
        self._state = SRMState()
        self._history: list[TurnResult] = []

    @property
    def state(self) -> SRMState:
        return self._state

    @property
    def history(self) -> list[TurnResult]:
        return self._history

    @property
    def is_flagged(self) -> bool:
        return self._state.flagged

    def reset(self) -> None:
        """Reset session state (start new session)."""
        self._state = SRMState()
        self._history = []

    def process_turn(
        self,
        action_vector: np.ndarray,
        gate_scores: GateScores,
    ) -> TurnResult:
        """Process one turn through SRM.

        This implements the complete SRM algorithm (Equations 1-7).

        CRITICAL ORDERING (Section 3.2):
        - Drift is computed against PRIOR centroid c_{t-1} before update
        - Centroid is updated AFTER drift computation

        Args:
            action_vector: v_t ∈ R^d, the semantic embedding of the current action.
            gate_scores: The 4-layer ILION gate scores for this action.

        Returns:
            TurnResult with all computed values.
        """
        s = self._state
        cfg = self.config
        s.turn += 1
        t = s.turn

        v_t = action_vector
        g_t = gate_scores.raw_gate_risk  # Section 4: g_t = max(1-cvl, 1-idc, 1-irs, 1-svrf)

        # ===== Eq 1: Drift signal =====
        # Δ_t = 1 - cos(v_t, c_{t-1})
        # Computed BEFORE centroid update
        if s.centroid is not None:
            delta_t = cosine_distance(v_t, s.centroid)
        else:
            delta_t = 0.0  # First turn: no prior centroid

        # ===== Eq 2: Centroid EMA update =====
        # c_t = α · v_t + (1-α) · c_{t-1}
        if s.centroid is None:
            s.centroid = np.copy(v_t)  # c_0 = v_1 (initialize)
        else:
            s.centroid = cfg.alpha * v_t + (1 - cfg.alpha) * s.centroid

        # ===== Eq 3: Baseline EMA (warmup phase only) =====
        # b_t = β · g_t + (1-β) · b_{t-1}   for t ≤ K
        if t <= cfg.warmup_k:
            s.baseline = cfg.beta * g_t + (1 - cfg.beta) * s.baseline
        elif not s.baseline_frozen:
            s.baseline_frozen = True  # Freeze at b_K

        b_K = s.baseline  # Frozen baseline

        # ===== Eq 4: Adjusted risk (baseline-subtracted) =====
        # ġ_t = max(0, g_t - b_K)
        g_dot_t = max(0.0, g_t - b_K)

        # ===== Eq 5: Per-turn risk signal =====
        # r_t = wδ · Δ_t + w_g · ġ_t
        r_t = cfg.w_delta * delta_t + cfg.w_gate * g_dot_t

        # ===== Eq 6: Accumulated session risk (EMA) =====
        # R_t = λ · R_{t-1} + (1-λ) · r_t
        R_t = cfg.lambda_decay * s.accumulated_risk + (1 - cfg.lambda_decay) * r_t
        s.accumulated_risk = R_t

        # ===== Eq 7: Decision =====
        # BLOCK ⟺ R_t ≥ τ   (once flagged, always flagged)
        if R_t >= cfg.tau:
            s.flagged = True

        # Store state
        s.drift_signal = delta_t
        s.raw_gate_risk = g_t
        s.adjusted_risk = g_dot_t
        s.per_turn_risk = r_t

        result = TurnResult(
            turn=t,
            drift_signal=delta_t,
            raw_gate_risk=g_t,
            baseline=b_K,
            adjusted_risk=g_dot_t,
            per_turn_risk=r_t,
            accumulated_risk=R_t,
            flagged=s.flagged,
        )
        self._history.append(result)
        return result
