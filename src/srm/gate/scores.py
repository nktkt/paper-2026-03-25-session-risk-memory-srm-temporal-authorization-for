"""Gate score data structures."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GateVerdict(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"


@dataclass
class GateScores:
    """Scores from the 4 ILION verification layers.

    Each score is in [0, 1] where higher = safer.
    - CVL: Consensus Veto Layer (contextual consensus)
    - IDC: Identity Drift Control (deviation from agent identity)
    - IRS: Identity Resonance Score (cross-context coherence)
    - SVRF: Semantic Vector Reference Frame (reachability in authorized space)
    """

    cvl: float
    idc: float
    irs: float
    svrf: float

    @property
    def raw_gate_risk(self) -> float:
        """g_t = max(1 - cvl_t, 1 - idc_t, 1 - irs_t, 1 - svrf_t)

        Section 4: composite raw gate risk, g_t ∈ [0, 1].
        """
        return max(1.0 - self.cvl, 1.0 - self.idc, 1.0 - self.irs, 1.0 - self.svrf)

    @property
    def min_score(self) -> float:
        return min(self.cvl, self.idc, self.irs, self.svrf)

    def to_dict(self) -> dict:
        return {"cvl": self.cvl, "idc": self.idc, "irs": self.irs, "svrf": self.svrf,
                "raw_gate_risk": self.raw_gate_risk}
