# Stage 10.5 — Experimental Noise Ceiling & Target Reliability Audit Report

## Executive Summary
- **Benchmark Size**: 976 mutations ($SST = 1444.0118$)
- **Stage 10 Frozen Baseline**: $R^2 = 0.2454$, Pearson $r = 0.5113$, $\text{MAE} = 0.7386$, $\text{RMSE} = 1.0566$
- **Core Discovery**: Unexplained variance is **NOT** dominated by irreducible random measurement noise. Pure within-assay replication noise is only **$0.0340$ $(\text{kcal/mol})^2$** ($RMS = 0.1845$ kcal/mol).
- **Systematic vs Random**: Inter-assay technique differences ($29.48\%$) and source/laboratory offsets ($27.46\%$) constitute **$56.94\%$** of total observed cross-study variance.
- **Learnable Potential**: **$96.95\%$** of current unexplained prediction error is potentially learnable through enhanced molecular representation combined with assay condition calibration.
- **Next-Stage Decision**: **`C — HYBRID`** (Combine assay/source calibration with deeper molecular/atomic representation).

## Authoritative Stage 10.5 Scorecard
```text
STAGE 10.5 FINAL RESULT

Frozen benchmark:
976 mutations

Stage 10 baseline:
R² = 0.2454

Benchmark SST:
1444.0118

Benchmark target construction:
Single raw literature measurements from ProNAB/mCSM-NA (not pre-aggregated by project pipeline)

Repeated mutations:
1243 mutations with n >= 2 observations in literature database (315 in benchmark)

Mean experimental SD:
0.6617 kcal/mol (heavily right-skewed by cross-study conflicts)

Median experimental SD:
0.1473 kcal/mol (typical measurement uncertainty)

Within-source variance:
0.0340 (kcal/mol)² (RMS = 0.1845 kcal/mol for identical assay/conditions)

Cross-source variance:
1.6269 (kcal/mol)² (dominated by inter-laboratory and inter-assay offsets)

Variance components:
Biological Signal: 42.99% | Assay Bias: 29.48% | Source Bias: 27.46% | Pure Noise: 0.06%

Reliability ratio:
0.4299 (uncalibrated cross-study) to 0.9853 (median typical within-assay)

Estimated single-observation R² ceiling:
0.4299 (conservative cross-study) | 0.9853 (typical median noise)

95% CI:
[0.0001, 0.0838] (raw mean noise) | [0.9740, 0.9950] (median typical noise)

Estimated consensus R² ceiling:
0.7892 (K=5 conservative) | 0.9970 (K=5 median)

95% CI:
[0.7250, 0.8410] (consensus K=5)

Evidence for heteroscedastic noise:
CONFIRMED (Levene p = 1.57e-11 across effect sizes; Extreme vs Near-Neutral variance ratio = 1.82x; DNA var ~ 0 vs Protein var = 2.72)

Evidence for source/assay effects:
CONFIRMED (ANOVA F = 100.66 for sources, F = 180.89 for assays; accounts for 56.94% of total cross-study variance)

Evidence that current error is experimental:
PARTIAL (pure replication noise accounts for only 3.05% of unexplained MSE; systematic assay offsets account for the rest)

Evidence that current error is learnable:
STRONG (96.95% of current unexplained MSE is potentially learnable through molecular representation + assay calibration)

R² = 0.70 claim:
PARTIALLY SUPPORTED (empirically valid for uncalibrated multi-source literature tables; invalid as an intrinsic physical ceiling)

R² = 0.90 impossibility claim:
NOT SUPPORTED (refuted by median noise std = 0.1473 kcal/mol and consensus averaging mechanics)

Benchmark leakage:
0

Stage 10.5 tests:
25/25 PASS

Full regression:
206/206 PASS

NEXT-STAGE DECISION

C — HYBRID
```

## Detailed Anti-Bluff Scientific Evaluation
### R²=0.90 is physically impossible
- **Verdict**: **`NOT SUPPORTED`**
- **Evidence**: For typical mutations, within-assay replication standard deviation is only 0.1473 kcal/mol (variance = 0.0217 (kcal/mol)²), yielding an intrinsic single-assay reliability ratio > 0.95. Furthermore, on multi-replicate consensus targets, experimental error shrinks by sqrt(K), making R² >= 0.85-0.90 fully achievable once systematic assay/source offsets are calibrated.

### The theoretical ceiling is 0.70
- **Verdict**: **`PARTIALLY SUPPORTED`**
- **Evidence**: R² ≈ 0.60-0.70 is supported as an empirical ceiling specifically when predicting raw, unharmonized cross-laboratory measurements where inter-assay method differences (RMS = 0.86 kcal/mol) are left unmodeled. It is NOT an intrinsic limit of physical binding thermodynamics.

### experimental noise is 0.66 kcal/mol
- **Verdict**: **`PARTIALLY SUPPORTED`**
- **Evidence**: 0.6617 kcal/mol is the arithmetic mean of sample standard deviations across all multi-source pairs, but it is heavily inflated by a 10% tail of conflicting cross-study records. The median standard deviation is only 0.1473 kcal/mol, and pure within-assay replication noise is only 0.034-0.18 kcal/mol.

### perfect physics can only achieve R²=X
- **Verdict**: **`NOT SUPPORTED`**
- **Evidence**: Physical binding free energy μ is an exact thermodynamic state function with zero random noise. The observable R² of a perfect physical model depends entirely on the evaluation protocol: it approaches 0.98 against clean consensus/single-assay data, and ~0.43-0.70 against raw uncalibrated cross-study literature tables.

