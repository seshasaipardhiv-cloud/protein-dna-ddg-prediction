# Stage 51 Report — Source-Held-Out Residual Transport + Measurement-Bias Invariance

**Date:** 2026-09-29 14:57 UTC
**Stage:** 51
**Verdict:** `NO_IMPROVEMENT`

---

## 0. Governance

| Reference | R² | SSE | Status |
|---|---|---|---|
| Stage 41 (Validated Champion) | 0.278143 | 1042.3707 | VALIDATED_ZERO_SHOT_BASELINE |
| Stage 47 (Provisional Reference) | 0.280716 | 1038.6539 | CURRENT_PROVISIONAL_CHAMPION |
| Stage 48 | 0.270525 | 1053.3704 | NO_IMPROVEMENT |
| Stage 49 | 0.263040 | 1064.1793 | NO_IMPROVEMENT |
| Stage 50 | 0.194255 | 1163.5057 | NO_IMPROVEMENT |

**Target:** R² > 0.280716, SSE < 1038.6539
**Benchmark:** N = 976, 93 complexes, SST = 1444.0118

---

## 1. Scientific Objective

Stage 51 asked:

> Can a transport rule learned **exclusively** from repeated source-held-out
> experiments (leave-one-source-out pseudo-benchmarks) inside the development
> pool generalize to the completely untouched frozen benchmark?

**Key hypothesis:** Stage 48–50 established that amplitude mismatch
(β_dev ≈ 1.8–2.5 vs β_bm ≈ 0.25) cannot be explained by structural
descriptors (Stage 49) or observable domain shift (Stage 50). Stage 51
tests whether simulating the scenario of "one source is fully unseen" provides
a more representative calibration target.

---

## 2. Source Group Analysis

- **Source column used:** `source`
- **Distinct sources in development pool:** N/A
- **Usable sources (≥20 mutations):** 5
- **Feasibility:** FEASIBLE

Source sizes:
{}

---

## 3. Pre-Registered Candidates (9 total)

| ID | Name | Amplitude Selection |
|---|---|---|
| A | Stage41_Baseline | None |
| B | Sign_Only_Transport | Grid search LOSO |
| C | Clipped_Linear_Transport | Grid search LOSO |
| D | Isotonic_Calibrated_Transport | Isotonic regression |
| E | Rank_Normalized_Transport | Grid search LOSO |
| F | Median_Amplitude_Transport | Median ratio |
| G | Robust_Huber_Transport | Huber regression |
| H | Stage47_Direct_Application | Frozen Stage 47 |
| I | Conservative_Sign_Shrinkage | Consistency-gated |

**Stopping rule:** Best candidate must improve Stage41 LOSO-SSE by ≥0.5%.

---

## 4. LOSO Evaluation Results

```
candidate_id  mean_loso_sse  mean_delta_sse_vs_s41  n_folds  n_improving_folds  frac_improving_folds  mean_loso_r2  mean_loso_mae
           G     314.474879              -6.109995        5                  4                   0.8     -0.072623       0.831809
           A     320.584874               0.000000        5                  0                   0.0     -0.090439       0.834494
           F     320.584874               0.000000        5                  0                   0.0     -0.090439       0.834494
           I     320.584874               0.000000        5                  0                   0.0     -0.090439       0.834494
           C     321.517834               0.932960        5                  0                   0.0     -0.093183       0.835400
           B     323.286803               2.701929        5                  0                   0.0     -0.098107       0.836404
           D     325.243534               4.658660        5                  0                   0.0     -0.107298       0.843086
           E     325.648242               5.063368        5                  0                   0.0     -0.104970       0.838454
           H     325.681451               5.096577        5                  0                   0.0     -0.105547       0.839493
```

**Decision:** `PROCEED`
**Winner:** Candidate [G], type=`huber_regression`
**Reason:** Candidate G beats Stage41 LOSO-SSE by 1.906% >= threshold 0.5%

---

## 5. Amplitude Stability Audit

| Statistic | Value |
|---|---|
| β_opt mean (held-out sources) | -0.8125 |
| β_opt std (held-out sources)  | 0.5007 |
| β_opt median (held-out sources) | -0.6517 |
| β_opt mean (training portions) | -1.0282 |

**Key finding:** High amplitude variance across LOSO folds indicates the contact residual amplitude is source-specific and cannot be reliably predicted from target-free descriptors.

---

## 6. LOCO Stability (Development Pool)

- Total complexes: 258
- Total delta SSE (S51 - S41): -45.4305
- Fraction of complexes improved: 0.333
- Sign consistent: False

---

## 7. Frozen Benchmark Results

| Metric | Stage 41 | Stage 47 | Stage 51 |
|---|---|---|---|
| Capital R² | 0.278143 | 0.280716 | 0.266732 |
| SSE | 1042.3707 | 1038.6539 | 1058.8483 |
| MAE | 0.7204 | 0.7201 | 0.7324 |
| Pearson r | 0.5366 | 0.5379 | 0.5241 |

**ΔR² vs Stage 41:** -0.011411
**ΔSSE vs Stage 41:** +16.4776
**ΔR² vs Stage 47:** -0.013985
**ΔSSE vs Stage 47:** +20.1944

---

## 8. Statistical Validation

| Test | Result |
|---|---|
| Beats Stage 41 numerically | False |
| Beats Stage 47 numerically | False |
| Mutation bootstrap 95% CI (ΔR² vs S41) | [-0.022016, -0.001023] |
| CI excludes zero (vs S41) | False |
| Permutation p-value | 0.5030 |
| **Statistically Validated** | **False** |

---

## 9. Leakage Audit

Overall audit: `PASSED`

---

## 10. Verdict & Governance Update

**Stage 51 Verdict: `NO_IMPROVEMENT`**

- Stage 41 Validated Champion: R² = 0.278143 — **RETAINED**
- Stage 47 Provisional Reference: R² = 0.280716 — **RETAINED**
- Stage 51: R² = 0.266732 — **NO_IMPROVEMENT**
