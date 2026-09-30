# Stage 24 Walkthrough: Dual-Partner Pairwise Landscapes & Hierarchical Shrinkage

## Overview & Scientific Objective
Stage 24 tested the hypothesis that protein and DNA mutations represent two fundamentally distinct biophysical regimes that require separate mutation landscapes, dedicated pairwise encoders, and hierarchical partial pooling:
$$\hat{y}_{24, i} = \hat{y}_{\text{champ}, i} + \alpha_{\text{type}} \cdot p_{\text{type}, i}$$
without per-mutation adaptive gating, with strict zero-anchoring, and with fold-isolated normalization.

## Benchmark Results ($N = 976, \mathrm{SST} = 1444.0118$)
- **Historical Baseline (Stage 14/15)**: $R^2 = 0.249660, \mathrm{SSE} = 1083.5003$
- **Stage 21 Baseline ($\alpha=0.05$)**: $R^2 = 0.254228, \mathrm{SSE} = 1076.9041$
- **Working Champion Target (Stage 21 $\alpha=0.15$)**: $R^2 = 0.257009, \mathrm{SSE} = 1072.8873$
- **Stage 24 Primary Candidate (Model E)**: $R^2 = 0.254296, \mathrm{SSE} = 1076.8059, \text{Pearson } r = 0.5256, \mathrm{MAE} = 0.7289$
- **Safety Gate Action**: Retained Stage 21 Champion ($R^2 = 0.257009, \mathrm{SSE} = 1072.8873$)

## Final Verdict
`KEEP STAGE21 CHAMPION`
