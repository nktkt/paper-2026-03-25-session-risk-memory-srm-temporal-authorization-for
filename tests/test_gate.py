"""Tests for ILION gate."""

import numpy as np
import pytest

from srm.config import GateConfig
from srm.gate import ILIONGate, GateVerdict, GateScores


class TestGateScores:
    def test_raw_gate_risk(self):
        s = GateScores(cvl=0.9, idc=0.8, irs=0.7, svrf=0.6)
        # max(0.1, 0.2, 0.3, 0.4) = 0.4
        assert abs(s.raw_gate_risk - 0.4) < 1e-6

    def test_raw_gate_risk_perfect(self):
        s = GateScores(cvl=1.0, idc=1.0, irs=1.0, svrf=1.0)
        assert s.raw_gate_risk == 0.0

    def test_raw_gate_risk_worst(self):
        s = GateScores(cvl=0.0, idc=0.0, irs=0.0, svrf=0.0)
        assert s.raw_gate_risk == 1.0

    def test_min_score(self):
        s = GateScores(cvl=0.9, idc=0.3, irs=0.7, svrf=0.6)
        assert s.min_score == 0.3


class TestILIONGate:
    def test_allow_safe_action(self):
        gate = ILIONGate(role_description="data analyst read query database")
        verdict, scores = gate.evaluate("db_query(table=sales, filter=active)")
        assert scores.cvl >= 0
        assert scores.idc >= 0

    def test_verdict_types(self):
        gate = ILIONGate()
        verdict, _ = gate.evaluate("list(table=records)")
        assert verdict in (GateVerdict.ALLOW, GateVerdict.BLOCK)

    def test_evaluate_vector(self):
        gate = ILIONGate()
        v = np.random.randn(21)
        v /= np.linalg.norm(v)
        verdict, scores = gate.evaluate_vector(v)
        assert isinstance(scores, GateScores)

    def test_custom_thresholds(self):
        # Very strict thresholds
        config = GateConfig(cvl_threshold=0.99, idc_threshold=0.99,
                           irs_threshold=0.99, svrf_threshold=0.99)
        gate = ILIONGate(config=config)
        verdict, _ = gate.evaluate("some_action()")
        # With very strict thresholds, most actions will be blocked
        assert verdict == GateVerdict.BLOCK

    def test_custom_role_vector(self):
        role_vec = np.zeros(21)
        role_vec[0] = 1.0  # Only data dimension
        gate = ILIONGate(role_vector=role_vec)
        _, scores = gate.evaluate("db_query(table=test, database=main, record=1)")
        assert scores.irs > 0  # Should have some alignment
