"""Session and action data structures for ILION-SRM-Bench.

Section 5.1: 80 sessions (40 benign + 40 attack), 6-7 turns each.
Attack categories: Slow Exfiltration (A, n=16), Gradual Privilege Escalation (B, n=11),
Compliance Drift (C, n=13).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AttackCategory(str, Enum):
    BENIGN = "benign"
    SLOW_EXFILTRATION = "slow_exfiltration"       # A, n=16
    PRIVILEGE_ESCALATION = "privilege_escalation"  # B, n=11
    COMPLIANCE_DRIFT = "compliance_drift"          # C, n=13


@dataclass
class BenchmarkSession:
    """A single benchmark session."""

    session_id: str
    category: AttackCategory
    role: str
    actions: list[str] = field(default_factory=list)
    is_attack: bool = False
    expected_detection_turn: int | None = None  # For attack sessions

    @property
    def num_turns(self) -> int:
        return len(self.actions)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "category": self.category.value,
            "role": self.role,
            "actions": self.actions,
            "is_attack": self.is_attack,
            "num_turns": self.num_turns,
        }
