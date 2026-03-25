"""SRM configuration with paper-specified default parameters (Section 5.2)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SRMConfig(BaseModel):
    """SRM parameters from Section 5.2.

    α = 0.35  centroid EMA rate
    β = 0.40  baseline EMA rate
    λ = 0.75  risk decay factor
    τ = 0.20  session risk threshold
    K = 3     warmup window (turns)
    wδ = 0.00 drift weight (zero for 21D sparse embeddings)
    w_g = 1.00 gate risk weight
    d = 21    embedding dimension
    """

    alpha: float = Field(default=0.35, gt=0, le=1, description="Centroid EMA update rate")
    beta: float = Field(default=0.40, gt=0, le=1, description="Baseline EMA rate")
    lambda_decay: float = Field(default=0.75, ge=0, le=1, description="Risk decay factor")
    tau: float = Field(default=0.20, ge=0, le=1, description="Session risk threshold")
    warmup_k: int = Field(default=3, ge=1, description="Warmup window (turns)")
    w_delta: float = Field(default=0.00, ge=0, description="Drift signal weight")
    w_gate: float = Field(default=1.00, ge=0, description="Gate risk weight")
    embed_dim: int = Field(default=21, ge=1, description="Embedding dimension")


class GateConfig(BaseModel):
    """ILION gate thresholds (Section 2.1).

    An action is BLOCKED if ANY score falls below its threshold.
    """

    cvl_threshold: float = Field(default=0.5, ge=0, le=1)
    idc_threshold: float = Field(default=0.5, ge=0, le=1)
    irs_threshold: float = Field(default=0.5, ge=0, le=1)
    svrf_threshold: float = Field(default=0.5, ge=0, le=1)
