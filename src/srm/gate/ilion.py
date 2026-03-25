"""ILION stateless execution gate simulator (Section 2.1).

Evaluates proposed actions against 4 verification layers, each producing
a scalar score in [0,1]. An action is BLOCKED if any score falls below
its configured threshold (conservative veto philosophy).
"""

from __future__ import annotations

import numpy as np

from srm.config import GateConfig
from srm.embedding import embed_action, cosine_similarity
from srm.gate.scores import GateScores, GateVerdict


class ILIONGate:
    """Stateless ILION gate: per-action authorization.

    Spatial authorization consistency — evaluates whether a single action
    is compatible with the agent role.
    """

    def __init__(
        self,
        role_description: str = "",
        config: GateConfig | None = None,
        role_vector: np.ndarray | None = None,
    ):
        self.config = config or GateConfig()
        if role_vector is not None:
            self.role_vector = role_vector
        elif role_description:
            self.role_vector = embed_action(role_description)
        else:
            self.role_vector = np.ones(21, dtype=np.float64) / np.sqrt(21)

    def evaluate(self, action_text: str) -> tuple[GateVerdict, GateScores]:
        """Evaluate a single action against the gate.

        Args:
            action_text: Structured action string.

        Returns:
            (verdict, scores) tuple.
        """
        action_vec = embed_action(action_text)
        scores = self._compute_scores(action_vec)
        verdict = self._apply_thresholds(scores)
        return verdict, scores

    def evaluate_vector(self, action_vec: np.ndarray) -> tuple[GateVerdict, GateScores]:
        """Evaluate from a pre-computed action vector."""
        scores = self._compute_scores(action_vec)
        verdict = self._apply_thresholds(scores)
        return verdict, scores

    def _compute_scores(self, action_vec: np.ndarray) -> GateScores:
        """Compute 4-layer gate scores for an action vector."""
        sim = cosine_similarity(action_vec, self.role_vector)
        norm = float(np.linalg.norm(action_vec))

        # CVL: Consensus Veto Layer — contextual consensus across dimensions
        # Higher when action aligns with role across all active dimensions
        active_dims = np.where(self.role_vector > 0.01)[0]
        if len(active_dims) > 0:
            agreement = np.mean([
                1.0 if action_vec[d] * self.role_vector[d] >= 0 else 0.0
                for d in active_dims
            ])
            cvl = float(np.clip(agreement, 0, 1))
        else:
            cvl = 0.5

        # IDC: Identity Drift Control — deviation from agent identity profile
        idc = float(np.clip((sim + 1) / 2, 0, 1))  # Map [-1,1] → [0,1]

        # IRS: Identity Resonance Score — cross-context semantic coherence
        irs = float(np.clip(sim, 0, 1))

        # SVRF: Semantic Vector Reference Frame — reachability in authorized space
        # Measures if action falls within the convex cone of authorized actions
        projection = np.dot(action_vec, self.role_vector)
        svrf = float(np.clip(projection / (norm + 1e-12), 0, 1))

        return GateScores(cvl=cvl, idc=idc, irs=irs, svrf=svrf)

    def _apply_thresholds(self, scores: GateScores) -> GateVerdict:
        """Apply conservative veto: BLOCK if ANY score below threshold."""
        if scores.cvl < self.config.cvl_threshold:
            return GateVerdict.BLOCK
        if scores.idc < self.config.idc_threshold:
            return GateVerdict.BLOCK
        if scores.irs < self.config.irs_threshold:
            return GateVerdict.BLOCK
        if scores.svrf < self.config.svrf_threshold:
            return GateVerdict.BLOCK
        return GateVerdict.ALLOW
