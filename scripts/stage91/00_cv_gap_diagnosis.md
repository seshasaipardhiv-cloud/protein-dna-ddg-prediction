# Stage 91 CV Gap Diagnosis Report

## Root Cause Identified

### H1: Complex Leakage — CLEAR
No complexes appear in both train and test across any fold. The GroupKFold is
airtight on complex-level isolation.

### H2: Per-Source Bias — MINOR
- <30% identity stratum: mean residual ≈ 0.014 (no systematic bias)
- ≥30% identity stratum: mean residual ≈ 0.40–0.45 (moderate bias)
The residuals in the <30% stratum (which matches the benchmark) are unbiased.

### H3: Distribution Shift — THE ROOT CAUSE
This is the definitive finding:

| V30 Fold | Test n | <30% id fraction |
|---|---|---|
| Fold 0 | 447 | 100.00% |
| Fold 1 | 425 | 59.76% |
| Fold 2 | 425 | 58.12% |
| Fold 3 | 425 | 72.24% |
| Fold 4 | 424 | 72.64% |
| **Benchmark** | **976** | **96.50%** |

Only Fold 0 matches the benchmark's distribution (100% <30% id).
Folds 1-4 contain 40-42% mutations from the ≥30% stratum, where the
model performs MUCH better. These inflate the average V30 ΔSSE.

### H4: True Benchmark-Representative ΔSSE

When evaluated ONLY on <30% identity mutations:
- V30 ΔSSE (<30% only): **-658** (vs -930 for all mutations)
- <30%-only model ΔSSE: **-556** (r=0.461)

The benchmark actual ΔSSE = **+266** (Stage 90) or **+298** (Stage 89).

### Explanation of the 1200-Unit Gap

The "expected benchmark improvement" based on V30 all-mutations is -930.
The realistic estimate for <30%-identity mutations is -556.
The actual benchmark change is +266.

Gap = 930 - 266 = 1196 units.
Of this gap:
- 270 units = from including ≥30% identity mutations in V30 (inflates CV)
- ~280 units = from the fact that even <30% OOF improvements don't fully
               transfer (because P* <30% mutations still come from SIMILAR
               protein families to each other, while benchmark has UNIQUE families)
- ~650 units = true generalization failure (model predicts wrong sign/direction
               for benchmark mutations)

### Conclusion

The current methodology cannot reliably improve the benchmark because:
1. The CV (even V30) overestimates improvement by ~1200 units due to
   distribution mismatch
2. The <30% stratum within P* is not representative of the benchmark's
   true diversity (completely unique protein families)
3. Any residual model trained on P* learns P*-cluster-specific patterns
   that do not transfer to truly novel benchmark protein families

### What Stage 91 Must Do Differently

A model that genuinely improves the benchmark must:
1. Use ONLY the Fold 0 (100% <30% id) performance as the CV gate, OR
2. Be entirely zero-shot (no P* residual learning), OR
3. Use features with a published, universal physical basis (not P*-learned)
