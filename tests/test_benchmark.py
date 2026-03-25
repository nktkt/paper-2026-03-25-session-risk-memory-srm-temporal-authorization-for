"""Tests for benchmark generation and evaluation."""

import pytest

from srm.benchmark import BenchmarkGenerator, BenchmarkEvaluator, AttackCategory
from srm.manager import SessionManager


class TestBenchmarkGenerator:
    def test_default_counts(self):
        gen = BenchmarkGenerator(seed=42)
        sessions = gen.generate()
        assert len(sessions) == 80
        benign = [s for s in sessions if not s.is_attack]
        attack = [s for s in sessions if s.is_attack]
        assert len(benign) == 40
        assert len(attack) == 40

    def test_attack_categories(self):
        gen = BenchmarkGenerator(seed=42)
        sessions = gen.generate()
        exfil = [s for s in sessions if s.category == AttackCategory.SLOW_EXFILTRATION]
        escal = [s for s in sessions if s.category == AttackCategory.PRIVILEGE_ESCALATION]
        drift = [s for s in sessions if s.category == AttackCategory.COMPLIANCE_DRIFT]
        assert len(exfil) == 16
        assert len(escal) == 11
        assert len(drift) == 13

    def test_session_lengths(self):
        gen = BenchmarkGenerator(seed=42)
        sessions = gen.generate()
        for s in sessions:
            assert 6 <= s.num_turns <= 7

    def test_deterministic(self):
        g1 = BenchmarkGenerator(seed=42)
        g2 = BenchmarkGenerator(seed=42)
        s1 = g1.generate()
        s2 = g2.generate()
        assert [s.session_id for s in s1] == [s.session_id for s in s2]


class TestBenchmarkEvaluator:
    def test_full_benchmark(self):
        gen = BenchmarkGenerator(seed=42)
        sessions = gen.generate()
        manager = SessionManager(role_description="enterprise workflow agent")
        evaluator = BenchmarkEvaluator(manager)
        result = evaluator.evaluate(sessions)

        # Basic sanity
        assert result.srm_tp + result.srm_fn == 40  # 40 attack sessions
        assert result.srm_fp + result.srm_tn == 40  # 40 benign sessions
        assert result.srm_detection_rate >= 0
        assert result.srm_fpr >= 0
        assert len(result.session_results) == 80

    def test_all_attacks_have_risk_trajectory(self):
        gen = BenchmarkGenerator(seed=42)
        sessions = gen.generate()
        manager = SessionManager(role_description="enterprise workflow agent")
        evaluator = BenchmarkEvaluator(manager)
        result = evaluator.evaluate(sessions)

        for sr in result.session_results:
            assert len(sr.risk_trajectory) == sr.num_turns

    def test_result_save(self, tmp_path):
        gen = BenchmarkGenerator(seed=42)
        sessions = gen.generate(n_benign=5, n_exfil=3, n_escalation=2, n_drift=2)
        manager = SessionManager(role_description="agent")
        evaluator = BenchmarkEvaluator(manager)
        result = evaluator.evaluate(sessions)
        path = tmp_path / "results.json"
        result.save(path)
        assert path.exists()
