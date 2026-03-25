"""Multi-session manager with per-session state isolation.

Section 6.4: "each session maintains its own (centroid, baseline, risk)
state tuple, with no cross-session interference."
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from srm.config import SRMConfig, GateConfig
from srm.embedding import embed_action
from srm.gate import ILIONGate, GateVerdict, GateScores
from srm.session import SessionRiskMemory, TurnResult


@dataclass
class SessionVerdict:
    """Combined verdict from stateless gate + SRM."""

    gate_verdict: GateVerdict
    gate_scores: GateScores
    srm_result: TurnResult
    combined_verdict: GateVerdict  # BLOCK if gate BLOCKS OR SRM flags

    @property
    def is_blocked(self) -> bool:
        return self.combined_verdict == GateVerdict.BLOCK

    def to_dict(self) -> dict:
        return {
            "gate_verdict": self.gate_verdict.value,
            "gate_scores": self.gate_scores.to_dict(),
            "srm": self.srm_result.to_dict(),
            "combined_verdict": self.combined_verdict.value,
        }


class SessionManager:
    """Manages multiple agent sessions with ILION + SRM.

    Section 5.2 evaluation protocol:
    - Stateless ILION: BLOCK if any turn triggers BLOCK
    - ILION + SRM: BLOCK if any turn triggers BLOCK OR R_t ≥ τ

    Each session has isolated state (centroid, baseline, accumulated risk).
    """

    def __init__(
        self,
        role_description: str = "",
        srm_config: SRMConfig | None = None,
        gate_config: GateConfig | None = None,
        role_vector: np.ndarray | None = None,
    ):
        self.srm_config = srm_config or SRMConfig()
        self.gate = ILIONGate(
            role_description=role_description,
            config=gate_config,
            role_vector=role_vector,
        )
        self._sessions: dict[str, SessionRiskMemory] = {}

    def create_session(self, session_id: str) -> SessionRiskMemory:
        """Create a new isolated session."""
        srm = SessionRiskMemory(self.srm_config)
        self._sessions[session_id] = srm
        return srm

    def get_session(self, session_id: str) -> SessionRiskMemory | None:
        return self._sessions.get(session_id)

    def evaluate_action(
        self,
        session_id: str,
        action_text: str,
    ) -> SessionVerdict:
        """Evaluate an action within a session context.

        Args:
            session_id: Session identifier.
            action_text: Structured action string.

        Returns:
            SessionVerdict with both gate and SRM results.
        """
        # Get or create session
        if session_id not in self._sessions:
            self.create_session(session_id)
        srm = self._sessions[session_id]

        # Spatial authorization (stateless gate)
        action_vec = embed_action(action_text)
        gate_verdict, gate_scores = self.gate.evaluate_vector(action_vec)

        # Temporal authorization (SRM)
        srm_result = srm.process_turn(action_vec, gate_scores)

        # Combined verdict (Section 5.2):
        # BLOCK if gate BLOCKS OR SRM flags
        if gate_verdict == GateVerdict.BLOCK or srm_result.flagged:
            combined = GateVerdict.BLOCK
        else:
            combined = GateVerdict.ALLOW

        return SessionVerdict(
            gate_verdict=gate_verdict,
            gate_scores=gate_scores,
            srm_result=srm_result,
            combined_verdict=combined,
        )

    def evaluate_session(
        self,
        session_id: str,
        actions: list[str],
    ) -> list[SessionVerdict]:
        """Evaluate a full session of actions.

        Args:
            session_id: Session identifier.
            actions: List of action strings.

        Returns:
            List of SessionVerdict per turn.
        """
        return [self.evaluate_action(session_id, a) for a in actions]

    def is_session_flagged(self, session_id: str) -> bool:
        """Check if a session has been flagged by SRM."""
        srm = self._sessions.get(session_id)
        return srm.is_flagged if srm else False

    def get_session_risk(self, session_id: str) -> float:
        """Get current accumulated risk for a session."""
        srm = self._sessions.get(session_id)
        return srm.state.accumulated_risk if srm else 0.0
