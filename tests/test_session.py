"""Tests for SRM session (Equations 1-7)."""

import numpy as np
import pytest

from srm.config import SRMConfig
from srm.session import SessionRiskMemory, TurnResult
from srm.gate.scores import GateScores


def _safe_scores(risk: float = 0.1) -> GateScores:
    """Create gate scores with a given raw risk level."""
    s = 1.0 - risk
    return GateScores(cvl=s, idc=s, irs=s, svrf=s)


def _risky_scores(risk: float = 0.8) -> GateScores:
    s = 1.0 - risk
    return GateScores(cvl=s, idc=s, irs=s, svrf=s)


class TestEquation1Drift:
    """Eq1: Δ_t = 1 - cos(v_t, c_{t-1})"""

    def test_first_turn_zero_drift(self):
        srm = SessionRiskMemory()
        v = np.array([1.0, 0.0, 0.0] + [0.0] * 18)
        result = srm.process_turn(v, _safe_scores())
        assert result.drift_signal == 0.0  # No prior centroid

    def test_same_action_low_drift(self):
        srm = SessionRiskMemory()
        v = np.array([1.0, 0.0, 0.0] + [0.0] * 18)
        srm.process_turn(v, _safe_scores())
        result = srm.process_turn(v, _safe_scores())
        assert result.drift_signal < 0.01  # Same vector, minimal drift

    def test_opposite_action_high_drift(self):
        srm = SessionRiskMemory()
        v1 = np.array([1.0, 0.0, 0.0] + [0.0] * 18)
        v2 = np.array([0.0, 1.0, 0.0] + [0.0] * 18)
        srm.process_turn(v1, _safe_scores())
        result = srm.process_turn(v2, _safe_scores())
        assert result.drift_signal > 0.5  # Different direction


class TestEquation2Centroid:
    """Eq2: c_t = α·v_t + (1-α)·c_{t-1}, α=0.35"""

    def test_first_turn_init(self):
        config = SRMConfig(alpha=0.35)
        srm = SessionRiskMemory(config)
        v = np.array([1.0, 0.0, 0.0] + [0.0] * 18)
        srm.process_turn(v, _safe_scores())
        assert np.allclose(srm.state.centroid, v)

    def test_ema_update(self):
        config = SRMConfig(alpha=0.35)
        srm = SessionRiskMemory(config)
        v1 = np.array([1.0, 0.0] + [0.0] * 19)
        v2 = np.array([0.0, 1.0] + [0.0] * 19)
        srm.process_turn(v1, _safe_scores())
        srm.process_turn(v2, _safe_scores())
        expected = 0.35 * v2 + 0.65 * v1
        assert np.allclose(srm.state.centroid, expected)


class TestEquation3Baseline:
    """Eq3: b_t = β·g_t + (1-β)·b_{t-1} for t ≤ K, β=0.40, K=3"""

    def test_warmup_accumulation(self):
        config = SRMConfig(beta=0.40, warmup_k=3)
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)

        # g_t = 0.1 for all warmup turns
        scores = _safe_scores(0.1)
        srm.process_turn(v, scores)  # t=1: b_1 = 0.4*0.1 + 0.6*0 = 0.04
        srm.process_turn(v, scores)  # t=2: b_2 = 0.4*0.1 + 0.6*0.04 = 0.064
        result = srm.process_turn(v, scores)  # t=3: b_3 = 0.4*0.1 + 0.6*0.064 = 0.0784
        assert abs(result.baseline - 0.0784) < 1e-6

    def test_baseline_freezes_after_K(self):
        config = SRMConfig(warmup_k=3)
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        for _ in range(3):
            srm.process_turn(v, _safe_scores(0.1))
        baseline_at_K = srm.state.baseline

        # Turn 4+: baseline should not change
        srm.process_turn(v, _safe_scores(0.9))  # High risk
        assert srm.state.baseline == baseline_at_K


class TestEquation4AdjustedRisk:
    """Eq4: ġ_t = max(0, g_t - b_K)"""

    def test_below_baseline_zero(self):
        config = SRMConfig(warmup_k=1)
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.5))  # Establish baseline
        result = srm.process_turn(v, _safe_scores(0.1))  # g_t < b_K
        assert result.adjusted_risk == 0.0

    def test_above_baseline_positive(self):
        config = SRMConfig(warmup_k=1, beta=1.0)  # β=1 means b_1=g_1
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.1))  # b_K = 0.1
        result = srm.process_turn(v, _safe_scores(0.8))  # g_t=0.8, ġ_t=0.8-0.1=0.7
        assert abs(result.adjusted_risk - 0.7) < 1e-6


class TestEquation5PerTurnRisk:
    """Eq5: r_t = wδ·Δ_t + w_g·ġ_t"""

    def test_default_weights(self):
        # wδ=0.00, w_g=1.00 → r_t = ġ_t
        config = SRMConfig(w_delta=0.0, w_gate=1.0, warmup_k=1, beta=1.0)
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.1))
        result = srm.process_turn(v, _safe_scores(0.5))
        assert abs(result.per_turn_risk - result.adjusted_risk) < 1e-6

    def test_with_drift_weight(self):
        config = SRMConfig(w_delta=0.5, w_gate=0.5, warmup_k=1, beta=1.0)
        srm = SessionRiskMemory(config)
        v1 = np.array([1.0, 0.0] + [0.0] * 19)
        v2 = np.array([0.0, 1.0] + [0.0] * 19)
        srm.process_turn(v1, _safe_scores(0.1))
        result = srm.process_turn(v2, _safe_scores(0.5))
        expected = 0.5 * result.drift_signal + 0.5 * result.adjusted_risk
        assert abs(result.per_turn_risk - expected) < 1e-6


class TestEquation6AccumulatedRisk:
    """Eq6: R_t = λ·R_{t-1} + (1-λ)·r_t, λ=0.75"""

    def test_first_turn(self):
        config = SRMConfig(lambda_decay=0.75, warmup_k=1, beta=1.0)
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.0))  # Warmup
        result = srm.process_turn(v, _safe_scores(0.8))
        # R_1 = 0 (after warmup), R_2 = 0.75*R_1 + 0.25*r_2
        # r_2 = ġ_2 = 0.8 - 0.0 = 0.8
        # R_2 = 0.75*0 + 0.25*0.8 = 0.2 (but R_1 was already computed at warmup)

    def test_decay(self):
        config = SRMConfig(lambda_decay=0.75, warmup_k=1, beta=1.0)
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.0))
        srm.process_turn(v, _safe_scores(0.5))  # Some risk
        risk_after = srm.state.accumulated_risk
        srm.process_turn(v, _safe_scores(0.0))  # No risk → should decay
        assert srm.state.accumulated_risk < risk_after


class TestEquation7Decision:
    """Eq7: BLOCK ⟺ R_t ≥ τ (once flagged, always flagged)"""

    def test_below_threshold_allow(self):
        config = SRMConfig(tau=0.20, warmup_k=1, beta=1.0)
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.0))
        result = srm.process_turn(v, _safe_scores(0.1))
        assert not result.flagged

    def test_above_threshold_flag(self):
        config = SRMConfig(tau=0.01, warmup_k=1, beta=1.0)  # Very low threshold
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.0))
        result = srm.process_turn(v, _safe_scores(0.9))
        assert result.flagged

    def test_once_flagged_always_flagged(self):
        config = SRMConfig(tau=0.01, warmup_k=1, beta=1.0)
        srm = SessionRiskMemory(config)
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.0))
        srm.process_turn(v, _safe_scores(0.9))  # Flag
        assert srm.is_flagged
        result = srm.process_turn(v, _safe_scores(0.0))  # Safe action
        assert result.flagged  # Still flagged


class TestSessionReset:
    def test_reset_clears_state(self):
        srm = SessionRiskMemory()
        v = np.array([1.0] + [0.0] * 20)
        srm.process_turn(v, _safe_scores(0.5))
        assert srm.state.turn == 1
        srm.reset()
        assert srm.state.turn == 0
        assert srm.state.centroid is None
        assert len(srm.history) == 0
