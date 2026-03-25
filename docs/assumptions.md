# Assumptions and Limitations

## Assumptions

1. **ILION gate scores** are in [0,1] where higher = safer. We implement the 4 verification
   layers (CVL, IDC, IRS, SVRF) as described in Section 2.1.
2. **21-dimensional embeddings** use keyword-weighted geometric projection. We implement a
   deterministic keyword-matching projection following the paper's description.
3. **Raw gate risk** g_t = max(1-cvl_t, 1-idc_t, 1-irs_t, 1-svrf_t) per Section 4.
4. **Cosine distance** Δ_t is computed against the PRIOR centroid c_{t-1}, before update.
5. **Baseline freezes** at b_K after K=3 warmup turns and never changes again.
6. **"Once suspicious, always flagged"** — R_t >= τ at any turn flags the entire session.
7. **Benchmark sessions** contain 6-7 turns each, matching paper Section 5.1.
8. **Action syntax** follows structured format: e.g., db_query(table=customers, fields=pii).

## Known Limitations

1. **ILION is simulated** — The full ILION framework is in a separate paper. Our gate simulator
   faithfully reproduces the described 4-layer scoring behavior.
2. **Benchmark is synthetic** — We generate sessions matching the paper's 80-session structure
   (40 benign, 40 attack across 3 categories) but not the exact Zenodo dataset.
3. **Embedding space** — The 21-dim keyword-weighted projection is a faithful interpretation
   of the paper's description, but exact keyword sets may differ from the original.
4. **wδ = 0.00** — Drift signal weight is zero in the paper's implementation, making Δ_t
   unused in practice. The code retains it as a configurable parameter.
