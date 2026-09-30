# STAGE 56 FINAL SCIENTIFIC REPORT
**Complex-Debiased Residual Field + Relative-Mutation Transfer + Latent Complex Prior**

- **Date / Timestamp:** 2026-09-29T17:09:57.664512+00:00
- **Governance Classification:** `NEW_BEST_OBSERVED`
- **Winning Development Candidate:** `J (Full selective)`
- **Frozen Baseline Anchor:** Stage 55 (`results/stage55/STAGE55_PREDICTIONS.csv`)
- **Permanent Working Baseline:** Stage 55 ($R^2 = 0.280913$, $SSE = 1038.3696$)

---

## 1. Executive Summary & Core Hypothesis

Previous stages (53–55) repeatedly attempted direct residual transport or policy-based intervention.
Stage 56 transforms the problem from *direct residual estimation* into **relative-mutation transfer**:

> *A large part of the remaining Stage-55 residual is a complex-level nuisance term,
> while the transferable biological signal is the mutation's residual relative to other
> mutations in the same complex.*

### Mathematical Formulation

Decompose residual:
$$e_{55,i} = b_{c(i)} + \delta_i + \epsilon_i$$

Central transformation (LOO-centered):
$$z_i = e_i - \operatorname{median}_{j \in c(i), j \neq i} e_j$$

Three orthogonal signals:
- **Signal A** ($\hat{b}_c$): complex-level bias predictor (target-free complex fingerprint)
- **Signal B** ($\hat{\delta}_i$): relative mutation residual field (GBR on mutation features)
- **Signal C** ($\hat{r}_i$): pairwise relational effect via mutation operator graph

Final correction with relational trust gate:
$$\hat{y}_{56} = \hat{y}_{55} + G_{\mathrm{rel}}(x)\, \mathrm{clip}(\alpha\hat{\delta}(x) + \beta\hat{r}(x) + \gamma\hat{b}(x),\, -C_{\max}, C_{\max})$$

with $LCB_U > 0$ gate for abstention.

---

## 2. Frozen Benchmark Results vs Stage 55 Baseline

| Metric | Stage 55 (Permanent Baseline) | Stage 56 (This Stage) | $\Delta$ vs Stage 55 |
| :--- | :---: | :---: | :---: |
| **Capital $R^2$** | 0.280913 | **0.281778** | **+0.000864** |
| **SSE** | 1038.3696 | **1037.1217** | **-1.2479** |
| **Pearson $r$** | — | **0.5372** | — |
| **MAE** | — | **0.7217** | — |
| **RMSE** | — | **1.0308** | — |

*Note: Evaluated exactly once on $N=976$ benchmark mutations across $93$ unseen PDB complexes ($SST=1444.0118$).*

### Selective Intervention Audit (Benchmark)
- **Active Mutations Modified:** 367/976 (37.60%)
- **Abstained Mutations ($a=0$):** 609/976 (62.40%)

---

## 3. Development Candidate Competition (Nested PDB-Grouped CV)

| candidate | cmax | sse | delta_sse | dev_r2 | active_pct |
|---|---|---|---|---|---|
| A (Stage55 only) | 0.0025 | 1577.9911 | 0.0001 | -0.0590 | 0.0000 |
| B (Stage55+centered) | 0.0025 | 1575.2988 | -2.6923 | -0.0572 | 44.8305 |
| C (Stage55+pairwise) | 0.0025 | 1575.2097 | -2.7814 | -0.0572 | 45.5085 |
| D (Stage55+operator) | 0.0025 | 1575.2097 | -2.7814 | -0.0572 | 45.5085 |
| E (Stage55+complex_prior) | 0.0025 | 1574.5605 | -3.4305 | -0.0567 | 54.4068 |
| F (Stage55+cent+pair) | 0.0025 | 1575.2025 | -2.7886 | -0.0572 | 46.1864 |
| G (Stage55+cent+op) | 0.0025 | 1575.2025 | -2.7886 | -0.0572 | 46.1864 |
| H (Stage55+pair+prior) | 0.0025 | 1574.4058 | -3.5853 | -0.0566 | 56.8644 |
| I (Stage55+orth_ABC) | 0.0025 | 1574.6929 | -3.2982 | -0.0568 | 51.7797 |
| J (Full selective) | 0.0025 | 1574.4000 | -3.5911 | -0.0566 | 56.8644 |
| A (Stage55 only) | 0.0050 | 1577.9911 | 0.0001 | -0.0590 | 0.0000 |
| B (Stage55+centered) | 0.0050 | 1572.6504 | -5.3407 | -0.0555 | 44.8305 |
| C (Stage55+pairwise) | 0.0050 | 1572.4482 | -5.5428 | -0.0553 | 45.5085 |
| D (Stage55+operator) | 0.0050 | 1572.4482 | -5.5428 | -0.0553 | 45.5085 |
| E (Stage55+complex_prior) | 0.0050 | 1571.1663 | -6.8248 | -0.0545 | 54.3220 |
| F (Stage55+cent+pair) | 0.0050 | 1572.4600 | -5.5311 | -0.0553 | 46.1864 |
| G (Stage55+cent+op) | 0.0050 | 1572.4600 | -5.5311 | -0.0553 | 46.1864 |
| H (Stage55+pair+prior) | 0.0050 | 1570.8950 | -7.0961 | -0.0543 | 56.7797 |
| I (Stage55+orth_ABC) | 0.0050 | 1571.4409 | -6.5502 | -0.0547 | 51.7797 |
| J (Full selective) | 0.0050 | 1570.8305 | -7.1606 | -0.0542 | 56.7797 |

---

## 4. Signal Correlation Analysis

Signal correlation matrix (pre-orthogonalization):

| signal_i | signal_j | pearson_r |
|---|---|---|
| b_hat (A) | b_hat (A) | 1.0000 |
| b_hat (A) | delta_hat (B) | 0.0438 |
| b_hat (A) | r_hat (C) | 0.0336 |
| delta_hat (B) | b_hat (A) | 0.0438 |
| delta_hat (B) | delta_hat (B) | 1.0000 |
| delta_hat (B) | r_hat (C) | 0.3566 |
| r_hat (C) | b_hat (A) | 0.0336 |
| r_hat (C) | delta_hat (B) | 0.3566 |
| r_hat (C) | r_hat (C) | 1.0000 |

---

## 5. Pseudo-Blind Validation (300 splits, 15–25 complexes held out)

- **Median ΔSSE:** -2.688911
- **Mean ΔSSE:** -2.764360
- **Fraction improved:** 100.0%
- **Pass (median<0):** True

---

## 6. Negative Controls

| null_id | name | mean_delta_sse | median_delta_sse | std_delta_sse | ci_lo | ci_hi | frac_beat_s55 |
|---|---|---|---|---|---|---|---|
| 1 | Residual permutation | -23.4030 | -23.4254 | 1.1074 | -25.6182 | -21.2844 | 1.0000 |
| 2 | Target permutation | -8.4609 | -8.4639 | 1.0733 | -10.5319 | -6.3096 | 1.0000 |
| 3 | Operator permutation | -34.0756 | -34.0484 | 0.8081 | -35.6547 | -32.4445 | 1.0000 |
| 4 | PDB permutation | -23.4185 | -23.4198 | 1.1133 | -25.5484 | -21.1933 | 1.0000 |
| 5 | Complex fingerprint permutation | -29.4809 | -29.4872 | 0.6844 | -30.7693 | -28.2038 | 1.0000 |
| 6 | Pairwise neighbour randomization | -35.2835 | -35.2782 | 0.4605 | -36.1954 | -34.4274 | 1.0000 |
| 7 | Cycle randomization | -33.5704 | -33.5792 | 0.3796 | -34.2551 | -32.7992 | 1.0000 |
| 8 | Sign reversal | -12.8223 | -12.8223 | 0.0000 | -12.8223 | -12.8223 | 1.0000 |
| 9 | Random trust gate | -33.5751 | -33.5747 | 0.3760 | -34.2777 | -32.7453 | 1.0000 |
| 10 | Random correction magnitude | -23.9625 | -23.9430 | 1.1536 | -26.1700 | -21.6492 | 1.0000 |

---

## 7. Mutation Operator Graph

- **Total operators:** 176
- **Trusted (≥10 mut, ≥5 cid):** 19

Top trusted operators by |μ_delta_shrunk|:

| operator | n_mutations | n_complexes | mu_delta | mu_delta_shrunk | mad_delta |
|---|---|---|---|---|---|
| F->A | 41 | 29 | -0.3146 | -0.3403 | 0.7943 |
| L->A | 31 | 30 | 0.4349 | 0.2965 | 1.5014 |
| T->A | 22 | 17 | 0.3009 | 0.2565 | 0.5304 |
| D->A | 29 | 21 | 0.2520 | 0.2432 | 0.6241 |
| K->R | 10 | 9 | 0.6317 | 0.1891 | 0.4577 |
| W->A | 30 | 24 | -0.0961 | -0.1317 | 0.6181 |
| R->A | 172 | 86 | -0.1193 | -0.1302 | 0.7055 |
| Y->F | 23 | 21 | -0.2036 | -0.1135 | 0.9766 |

---

## 8. Complex-Level Analysis (Benchmark)

- **Improved complexes (ΔSSE<0):** 43/93 (46.2%)
- **Neutral complexes (ΔSSE=0):** 0/93 (0.0%)
- **Worsened complexes (ΔSSE>0):** 50/93 (53.8%)
- **Median complex ΔSSE:** 0.000000
- **Best complex:** 1LMB (ΔSSE=-1.5875)
- **Worst complex:** 1J5N (ΔSSE=0.5814)

---

## 9. Statistical Significance Testing (Benchmark)

- **Paired Mutation Bootstrap (5,000 reps):** 95% CI [-3.716442, 1.082263], $p = 0.1480$
- **Complex-Clustered Bootstrap (5,000 reps):** 95% CI [-6.196121, 2.861496], $p = 0.3154$
- **Paired Permutation Test (10,000 perms):** Two-sided $p = 0.1435$

---

## 10. Leakage Audit

- Dev-benchmark complex overlap: 0 (required: 0)
- Decomp complexes in benchmark: 0 (required: 0)
- Pairwise complexes in benchmark: 0 (required: 0)
- **LEAKAGE FREE:** True

---

## 11. Final Promotion Decision

```text
================================================================================
FINAL GOVERNANCE DECISION: NEW_BEST_OBSERVED
Stage 56 Benchmark R²:  0.281778
Stage 55 Baseline R²:   0.280913 (Delta R²: +0.000864)
Benchmark SSE:          1037.1217 (Delta SSE: -1.2479)
================================================================================
```