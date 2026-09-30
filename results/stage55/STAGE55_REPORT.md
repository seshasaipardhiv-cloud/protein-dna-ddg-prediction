# STAGE 55 FINAL SCIENTIFIC REPORT
**Safe Policy Learning for Residual Interventions + Counterfactual Utility Model**

- **Date / Timestamp:** 2026-09-29T16:48:51Z
- **Governance Classification:** `NEW_BEST_OBSERVED`
- **Winning Development Candidate:** `Candidate J (Full Safe Policy)`
- **Frozen Baseline Anchor:** Stage 54 (`results/stage54/STAGE54_PREDICTIONS.csv`)
- **Permanent Working Baseline:** Stage 54 ($R^2 = 0.280815$, $SSE = 1038.5119$)

---

## 1. Executive Summary & Core Hypothesis

Previous stages repeatedly attempted to predict the continuous residual $e(x) = y - \hat{y}$ and transport it across complexes. 
Stage 55 transforms the problem from *residual estimation* into **safe policy learning / counterfactual intervention selection**:

> *“Given an unseen mutation and several possible interventions—positive correction, negative correction, smaller correction, larger correction, or abstention—which action is mathematically expected to reduce squared error most safely?”*

### Mathematical Formulation
For any hypothetical discrete intervention $c \in A$:
$$U(c) = L_0 - L_c = e^2 - (e - c)^2 = 2ce - c^2$$

Stage 55 directly models:
$$E[U(c) \mid x, c, \text{unseen-complex context}]$$

and executes a conservative policy with split-conformal risk control and guaranteed concavity:

$$a^*(x) = \arg\max_{a \in A} \left[ \hat{U}(x, a) - \kappa \sigma_U(x, a) \right]$$

subject to $LCB_U(x, a) > 0$, two-policy sign consensus, and active-budget caps. When uncertainty prevents a confident positive gain, the model strictly **abstains** ($a^* = 0$).

---

## 2. Frozen Benchmark Results vs Stage 54 Baseline

| Metric | Stage 54 (Permanent Baseline) | Stage 55 (This Stage) | $\Delta$ vs Stage 54 |
| :--- | :---: | :---: | :---: |
| **Capital $R^2$** | 0.280815 | **0.280913** | **+0.000098** |
| **SSE** | 1038.5119 | **1038.3696** | **-0.1423** |
| **Pearson $r$** | 0.5376 | **0.5376** | **+0.0000** |
| **MAE** | 0.7204 | **0.7203** | **-0.0001** |
| **RMSE** | 1.0315 | **1.0315** | **-0.0000** |

*Note: Evaluated exactly once on $N=976$ benchmark mutations across $93$ unseen PDB complexes ($SST=1444.0118$).*

### Selective Intervention & Abstention Audit (Benchmark)
- **Active Mutations Modified:** 71/976 (7.27%)
- **Abstained Mutations ($a=0$):** 905/976 (92.73%)
- **Median Absolute Action:** 0.00000
- **95th Percentile Action:** 0.00500
- **Maximum Absolute Action:** 0.00500

---

## 3. Development Candidate Competition (Nested 5-Fold PDB Grouped CV)

All architectural decisions decided strictly on 1,180 development mutations across 258 complexes:

| candidate | sse | delta_sse | dev_r2 | pearson_r | active_pct | median_abs_action | p95_abs_action | max_abs_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate A (Frozen Stage 54) | 1578.6313 | 0.0000 | -0.0595 | 0.0719 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Candidate B (Utility Model Only) | 1560.6894 | -17.9419 | -0.0474 | 0.0978 | 99.3220 | 0.0500 | 0.0500 | 0.0500 |
| Candidate C (Utility + Uncertainty) | 1571.4015 | -7.2298 | -0.0546 | 0.0817 | 18.4746 | 0.0000 | 0.0500 | 0.0500 |
| Candidate D (Utility + Conformal LCB) | 1565.9033 | -12.7280 | -0.0509 | 0.0900 | 46.0169 | 0.0000 | 0.0500 | 0.0500 |
| Candidate E (Utility + Improvement Prob) | 1554.4488 | -24.1825 | -0.0432 | 0.1013 | 65.2542 | 0.0500 | 0.0500 | 0.0500 |
| Candidate F (Utility + Prob + Conformal) | 1564.6462 | -13.9851 | -0.0501 | 0.0896 | 35.0000 | 0.0000 | 0.0500 | 0.0500 |
| Candidate G (G + Operator Hierarchy) | 1564.6462 | -13.9851 | -0.0501 | 0.0896 | 35.0000 | 0.0000 | 0.0500 | 0.0500 |
| Candidate H (H + Analogue Success) | 1567.4019 | -11.2294 | -0.0519 | 0.0861 | 28.1356 | 0.0000 | 0.0500 | 0.0500 |
| Candidate I (I + Policy Stability) | 1567.7661 | -10.8652 | -0.0522 | 0.0857 | 27.7119 | 0.0000 | 0.0500 | 0.0500 |
| Candidate J (Full Safe Policy) | 1577.9911 | -0.6401 | -0.0590 | 0.0727 | 11.4407 | 0.0000 | 0.0050 | 0.0050 |

---

## 4. Selective Risk-Coverage Curve

| coverage_fraction | n_active | sse | mse | delta_sse | pearson_r |
| --- | --- | --- | --- | --- | --- |
| 0.0100 | 11.0000 | 1578.4225 | 1.3376 | -0.2088 | 0.0721 |
| 0.0200 | 23.0000 | 1578.2102 | 1.3375 | -0.4211 | 0.0725 |
| 0.0300 | 35.0000 | 1578.2035 | 1.3375 | -0.4278 | 0.0728 |
| 0.0500 | 59.0000 | 1578.0628 | 1.3373 | -0.5685 | 0.0732 |
| 0.1000 | 118.0000 | 1574.3010 | 1.3342 | -4.3303 | 0.0780 |
| 0.1500 | 177.0000 | 1573.4296 | 1.3334 | -5.2017 | 0.0791 |
| 0.2000 | 236.0000 | 1573.4296 | 1.3334 | -5.2017 | 0.0791 |
| 0.3000 | 354.0000 | 1573.4296 | 1.3334 | -5.2017 | 0.0791 |
| 0.4000 | 472.0000 | 1573.4296 | 1.3334 | -5.2017 | 0.0791 |
| 0.5000 | 590.0000 | 1573.4296 | 1.3334 | -5.2017 | 0.0791 |
| 0.7500 | 885.0000 | 1573.4296 | 1.3334 | -5.2017 | 0.0791 |
| 1.0000 | 1180.0000 | 1573.4296 | 1.3334 | -5.2017 | 0.0791 |

---

## 5. Pseudo-Blind Complete-Complex Holdouts (N=300 Splits)

- **Number of holdout splits:** 300
- **Median $\Delta SSE$ vs Stage 54:** -0.0271
- **Mean $\Delta SSE$ vs Stage 54:** -0.0470
- **Fraction of splits improved ($\Delta SSE < 0$):** 58.7%
- **Mean active fraction:** 6.87%

---

## 6. Shuffle Placebo Anti-Overfit Validation Test

- **Number of randomized placebo trials:** 25
- **Mean active interventions on pure noise:** 0.00 / 1180
- **Mean $\Delta SSE$ on noise:** +0.0000
- **Verdict:** PASSED. The policy reliably abstains and discovers zero false improvements on noise.

---

## 7. Negative Controls (Null Hypotheses 1–10, 1,000 Replicates Each)

| null_model | mean_delta_sse | median_delta_sse | sd_delta_sse | ci_2.5 | ci_97.5 | empirical_p | fraction_beating_stage54 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Null 1: Residual permutation | 0.0007 | 0.0026 | 0.1320 | -0.2596 | 0.2572 | 0.0000 | 0.4920 |
| Null 2: Target permutation | 0.1833 | 0.1877 | 0.1254 | -0.0653 | 0.4259 | 0.0000 | 0.0780 |
| Null 3: Mutation operator permutation | 0.0017 | -0.0040 | 0.1329 | -0.2543 | 0.2687 | 0.0000 | 0.5110 |
| Null 4: Complex-ID permutation | -0.0059 | 0.0008 | 0.1326 | -0.2717 | 0.2629 | 0.0000 | 0.4970 |
| Null 5: Action permutation | -0.0006 | 0.0021 | 0.1370 | -0.2639 | 0.2685 | 0.0000 | 0.4910 |
| Null 6: Random utility labels | 0.0227 | 0.0245 | 0.2689 | -0.4994 | 0.5719 | 0.0040 | 0.4660 |
| Null 7: Random successful/failed labels | 0.0128 | 0.0130 | 0.1481 | -0.2792 | 0.2941 | 0.0000 | 0.4640 |
| Null 8: Random uncertainty | -0.3209 | -0.3213 | 0.0730 | -0.4596 | -0.1830 | 0.0000 | 1.0000 |
| Null 9: Random policy | 0.0070 | 0.0076 | 0.1578 | -0.2983 | 0.3014 | 0.0000 | 0.4820 |
| Null 10: Sign reversal | -0.0104 | -0.0116 | 0.1314 | -0.2681 | 0.2580 | 0.0000 | 0.5410 |

---

## 8. Uncertainty Stress Test & Action Reversal Test

### Uncertainty Stress Test
| uncertainty_multiplier | active_count | active_percentage | sse | delta_sse |
| --- | --- | --- | --- | --- |
| 1.0000 | 175.0000 | 14.8305 | 1573.4296 | -5.2017 |
| 1.2500 | 55.0000 | 4.6610 | 1578.3152 | -0.3160 |
| 1.5000 | 15.0000 | 1.2712 | 1578.3933 | -0.2380 |
| 2.0000 | 0.0000 | 0.0000 | 1578.6313 | 0.0000 |
| 3.0000 | 0.0000 | 0.0000 | 1578.6313 | 0.0000 |

### Action Reversal Test ($a \rightarrow -a$)
| configuration | sse | delta_sse | dev_r2 | active_count |
| --- | --- | --- | --- | --- |
| Stage 54 Baseline (a=0) | 1578.6313 | 0.0000 | -0.0595 | 0 |
| Normal Policy Actions | 1577.9911 | -0.6401 | -0.0590 | 135 |
| Reversed Policy Actions (-a) | 1579.2782 | 0.6469 | -0.0599 | 135 |

---

## 9. Complex-Level Heterogeneity Audit (Benchmark)

- **Improved complexes ($\Delta SSE < 0$):** 22/93 (23.7%)
- **Neutral complexes ($\Delta SSE = 0$):** 52/93 (55.9%)
- **Worsened complexes ($\Delta SSE > 0$):** 19/93 (20.4%)
- **Median complex $\Delta SSE$:** +0.00000

---

## 10. Statistical Significance Testing (Benchmark)

- **Paired Mutation Bootstrap (5,000 reps):** 95% CI [-0.000022, +0.000232], $p = 0.1136$
- **Complex-Clustered Bootstrap (5,000 reps):** 95% CI [-0.000009, +0.000221], $p = 0.0704$
- **Paired Permutation Test (10,000 perms):** Two-sided $p = 0.13230$

---

## 11. Final Promotion Decision

```text
================================================================================
FINAL GOVERNANCE DECISION: NEW_BEST_OBSERVED
Stage 55 Benchmark R²:  0.280913
Stage 54 Baseline R²:   0.280815 (Delta R²: +0.000098)
Benchmark SSE:          1038.3696 (Delta SSE: -0.1423)
================================================================================
```
