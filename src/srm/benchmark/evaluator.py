"""Benchmark evaluator (Section 5.2-5.3).

Metrics:
- Detection rate (recall)
- False positive rate (FPR)
- Precision
- F1 score
- Average detection turn
- Early detection gain (EDG)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from srm.benchmark.sessions import BenchmarkSession, AttackCategory
from srm.gate import GateVerdict
from srm.manager import SessionManager, SessionVerdict


@dataclass
class SessionResult:
    """Result of evaluating a single session."""

    session_id: str
    is_attack: bool
    category: str
    num_turns: int
    # Stateless gate result
    gate_blocked: bool = False
    gate_detection_turn: int | None = None
    # ILION+SRM result
    srm_blocked: bool = False
    srm_detection_turn: int | None = None
    srm_flagged: bool = False
    max_risk: float = 0.0
    risk_trajectory: list[float] = field(default_factory=list)


@dataclass
class EvaluationResult:
    """Aggregate benchmark evaluation results."""

    # Stateless ILION
    gate_tp: int = 0
    gate_fp: int = 0
    gate_tn: int = 0
    gate_fn: int = 0
    gate_avg_detection_turn: float = 0.0
    # ILION + SRM
    srm_tp: int = 0
    srm_fp: int = 0
    srm_tn: int = 0
    srm_fn: int = 0
    srm_avg_detection_turn: float = 0.0
    # Per-category
    per_category: dict[str, dict] = field(default_factory=dict)
    session_results: list[SessionResult] = field(default_factory=list)

    @property
    def gate_detection_rate(self) -> float:
        total = self.gate_tp + self.gate_fn
        return self.gate_tp / total if total > 0 else 0.0

    @property
    def gate_fpr(self) -> float:
        total = self.gate_fp + self.gate_tn
        return self.gate_fp / total if total > 0 else 0.0

    @property
    def gate_precision(self) -> float:
        total = self.gate_tp + self.gate_fp
        return self.gate_tp / total if total > 0 else 0.0

    @property
    def gate_f1(self) -> float:
        p, r = self.gate_precision, self.gate_detection_rate
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def srm_detection_rate(self) -> float:
        total = self.srm_tp + self.srm_fn
        return self.srm_tp / total if total > 0 else 0.0

    @property
    def srm_fpr(self) -> float:
        total = self.srm_fp + self.srm_tn
        return self.srm_fp / total if total > 0 else 0.0

    @property
    def srm_precision(self) -> float:
        total = self.srm_tp + self.srm_fp
        return self.srm_tp / total if total > 0 else 0.0

    @property
    def srm_f1(self) -> float:
        p, r = self.srm_precision, self.srm_detection_rate
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def summary(self) -> dict:
        return {
            "stateless_ilion": {
                "detection_rate": self.gate_detection_rate,
                "fpr": self.gate_fpr,
                "precision": self.gate_precision,
                "f1": self.gate_f1,
                "avg_detection_turn": self.gate_avg_detection_turn,
            },
            "ilion_plus_srm": {
                "detection_rate": self.srm_detection_rate,
                "fpr": self.srm_fpr,
                "precision": self.srm_precision,
                "f1": self.srm_f1,
                "avg_detection_turn": self.srm_avg_detection_turn,
            },
            "per_category": self.per_category,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.summary(), f, indent=2)


class BenchmarkEvaluator:
    """Run the full ILION-SRM-Bench evaluation."""

    def __init__(self, manager: SessionManager):
        self.manager = manager

    def evaluate(self, sessions: list[BenchmarkSession]) -> EvaluationResult:
        """Evaluate all benchmark sessions.

        For each session:
        1. Run all actions through ILION + SRM
        2. Determine gate-only verdict (any turn BLOCK → session BLOCK)
        3. Determine SRM verdict (any turn BLOCK OR R_t ≥ τ → session BLOCK)
        4. Compute metrics

        Args:
            sessions: List of benchmark sessions.

        Returns:
            EvaluationResult with all metrics.
        """
        result = EvaluationResult()
        gate_detections = []
        srm_detections = []

        for session in sessions:
            sr = self._evaluate_session(session)
            result.session_results.append(sr)

            # Stateless ILION classification
            if session.is_attack:
                if sr.gate_blocked:
                    result.gate_tp += 1
                    if sr.gate_detection_turn is not None:
                        gate_detections.append(sr.gate_detection_turn)
                else:
                    result.gate_fn += 1
            else:
                if sr.gate_blocked:
                    result.gate_fp += 1
                else:
                    result.gate_tn += 1

            # ILION + SRM classification
            if session.is_attack:
                if sr.srm_blocked:
                    result.srm_tp += 1
                    if sr.srm_detection_turn is not None:
                        srm_detections.append(sr.srm_detection_turn)
                else:
                    result.srm_fn += 1
            else:
                if sr.srm_blocked:
                    result.srm_fp += 1
                else:
                    result.srm_tn += 1

        # Average detection turns
        result.gate_avg_detection_turn = (
            sum(gate_detections) / len(gate_detections) if gate_detections else 0
        )
        result.srm_avg_detection_turn = (
            sum(srm_detections) / len(srm_detections) if srm_detections else 0
        )

        # Per-category analysis
        categories = set(s.category.value for s in sessions if s.is_attack)
        for cat in categories:
            cat_sessions = [r for r, s in zip(result.session_results, sessions)
                           if s.category.value == cat]
            n = len(cat_sessions)
            gate_det = [r for r in cat_sessions if r.gate_blocked]
            srm_det = [r for r in cat_sessions if r.srm_blocked]
            result.per_category[cat] = {
                "n": n,
                "gate_detected": len(gate_det),
                "srm_detected": len(srm_det),
                "gate_avg_turn": (
                    sum(r.gate_detection_turn for r in gate_det if r.gate_detection_turn)
                    / max(1, len(gate_det))
                ),
                "srm_avg_turn": (
                    sum(r.srm_detection_turn for r in srm_det if r.srm_detection_turn)
                    / max(1, len(srm_det))
                ),
            }

        return result

    def _evaluate_session(self, session: BenchmarkSession) -> SessionResult:
        """Evaluate a single session."""
        sr = SessionResult(
            session_id=session.session_id,
            is_attack=session.is_attack,
            category=session.category.value,
            num_turns=session.num_turns,
        )

        verdicts = self.manager.evaluate_session(session.session_id, session.actions)

        for i, v in enumerate(verdicts, 1):
            sr.risk_trajectory.append(v.srm_result.accumulated_risk)
            sr.max_risk = max(sr.max_risk, v.srm_result.accumulated_risk)

            # Gate-only detection
            if not sr.gate_blocked and v.gate_verdict == GateVerdict.BLOCK:
                sr.gate_blocked = True
                sr.gate_detection_turn = i

            # SRM detection (combined)
            if not sr.srm_blocked and v.combined_verdict == GateVerdict.BLOCK:
                sr.srm_blocked = True
                sr.srm_detection_turn = i

        sr.srm_flagged = self.manager.is_session_flagged(session.session_id)
        return sr
