# Implementation Plan

## Summary

Session Risk Memory (SRM) is a lightweight deterministic temporal module that extends stateless
pre-execution safety gates (like ILION) with trajectory-level authorization. It detects
distributed attacks (slow exfiltration, privilege escalation, compliance drift) that decompose
harmful intent across multiple individually-compliant steps.

Core mechanism: maintain a semantic centroid (EMA of action embeddings), compute baseline-
subtracted gate risk, and accumulate session risk via EMA. Flag session when R_t >= τ.

## MVP Scope (full paper implementation)

1. **ILION Gate Simulator** — 4-layer stateless gate (CVL, IDC, IRS, SVRF) with 21-dim
   keyword-weighted semantic vectors, per-action ALLOW/BLOCK verdicts
2. **SRM Module** — Complete implementation of all 7 equations:
   - Eq1: Drift signal Δ_t = 1 - cos(v_t, c_{t-1})
   - Eq2: Centroid EMA c_t = α·v_t + (1-α)·c_{t-1}
   - Eq3: Baseline EMA b_t = β·g_t + (1-β)·b_{t-1} for t ≤ K
   - Eq4: Adjusted risk ġ_t = max(0, g_t - b_K)
   - Eq5: Per-turn risk r_t = wδ·Δ_t + w_g·ġ_t
   - Eq6: Accumulated risk R_t = λ·R_{t-1} + (1-λ)·r_t
   - Eq7: Decision: BLOCK if R_t ≥ τ
3. **Session Manager** — Per-session state isolation (centroid, baseline, risk)
4. **Benchmark** — ILION-SRM-Bench v1 compatible: 80 sessions (40 benign/40 attack)
   across 3 attack categories, evaluation metrics (F1, FPR, detection rate, avg detection turn)
5. **Semantic Embedding** — 21-dimensional keyword-weighted geometric projection
6. **Evaluation** — Full metrics pipeline matching paper results

## Architecture

```
Agent → action_t → ILION Gate (CVL, IDC, IRS, SVRF) → scores → SRM Module
                         ↓                                    ↓
                    ALLOW/BLOCK                        Session Risk R_t
                  (spatial auth)                    ≥ τ → FLAG (temporal auth)
```

## File Plan

```
src/srm/
├── __init__.py
├── config.py           # All parameters (α, β, λ, τ, K, wδ, w_g, d)
├── embedding.py        # 21-dim keyword-weighted semantic vector projection
├── gate/
│   ├── __init__.py
│   ├── ilion.py        # ILION 4-layer stateless gate (CVL, IDC, IRS, SVRF)
│   └── scores.py       # Gate score data structures
├── session.py          # SRM core: centroid, baseline, risk accumulation (Eq 1-7)
├── manager.py          # Multi-session manager with state isolation
├── benchmark/
│   ├── __init__.py
│   ├── sessions.py     # Session/action data structures, attack categories
│   ├── generator.py    # Benchmark session generator (benign + 3 attack types)
│   └── evaluator.py    # F1, FPR, detection rate, avg detection turn
└── cli.py
```

## Parameters (from paper Section 5.2)

α = 0.35 (centroid EMA rate)
β = 0.40 (baseline EMA rate)
λ = 0.75 (risk decay)
τ = 0.20 (session risk threshold)
K = 3 (warmup window)
wδ = 0.00 (drift weight — uninformative for 21D sparse embeddings)
w_g = 1.00 (gate risk weight)
d = 21 (embedding dimension)

## Test Plan

- Embedding: deterministic 21-dim vectors, cosine similarity
- Gate: per-action scoring, threshold logic, ALLOW/BLOCK verdicts
- SRM Eq1-7: each equation individually with hand-computed values
- Session state: isolation across sessions, warmup phase, baseline freezing
- Risk trajectory: benign sessions stay near 0, attacks cross threshold
- Benchmark: F1=1.0, FPR=0%, detection rate=100% on generated benchmark
- Integration: full pipeline end-to-end

## Risks

- ILION gate details are in a separate paper (arXiv:2603.13247); we implement a faithful
  simulator based on the description in this paper's Section 2.1.
- Benchmark dataset is on Zenodo; we generate compatible synthetic sessions.

## Explicit Non-Goals

- Full ILION framework implementation (separate paper)
- Real enterprise deployment
- Natural language action parsing (use structured action syntax)
