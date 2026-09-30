# STAGE 50 — DOMAIN-SCALE RESIDUAL TRANSPORT + TARGET-DISTRIBUTION CALIBRATION

## Executive Summary & Official Classification

```text
OFFICIAL CLASSIFICATION: NO_IMPROVEMENT
```

- **Validated Zero-Shot Baseline Champion:** Stage 41 ($R^2 = 0.278143, \text{SSE} = 1042.3707$) — **Permanently Retained**
- **Current Working Provisional Reference:** Stage 47 ($R^2 = 0.280716, \text{SSE} = 1038.6539$) — **Retained (Unvalidated)**
- **Stage 48 Audit Reference:** Stage 48 ($R^2 = 0.270525, \text{SSE} = 1053.3704$, `NO_IMPROVEMENT`)
- **Stage 49 Audit Reference:** Stage 49 ($R^2 = 0.263040, \text{SSE} = 1064.1793$, `NO_IMPROVEMENT`)
- **Stage 50 Frozen Benchmark Result:**
  $$\boxed{R^2 = 0.194255,\quad \text{SSE} = 1163.5057}$$
  $$\Delta R^2_{\text{vs S41}} = -0.083888,\quad \Delta\text{SSE}_{\text{vs S41}} = +121.1351$$
  $$\Delta R^2_{\text{vs S47}} = -0.086462,\quad \Delta\text{SSE}_{\text{vs S47}} = +124.8518$$

---

## 1. The Core Scientific Question Addressed in Stage 50

Stages 48 and 49 revealed that the contact residual requires $\beta \approx 1.8 - 2.5$ on development data, but only $\beta \approx 0.25$ on the frozen benchmark. Stage 49 showed that complex structural descriptors cannot explain this amplitude discrepancy.

Stage 50 tested the alternative hypothesis:
$$\beta = f(\text{observable domain / mutation distribution})$$
*Is the development-to-benchmark amplitude mismatch caused by observable covariate shift, dataset source differences, or measurement scale variations that can be corrected target-free?*

### Definitive Scientific Finding:
**No.** Despite training a high-performing target-free domain classifier (AUC = 0.8472), weighting training complexes by benchmark density ratios $w(x)$, and calibrating non-linear quantile rank mappings, the development pool still fundamentally demands a large amplitude (median $\beta_{\text{eff}} \approx 4.19$, corrections up to $\pm 0.88$ kcal/mol). When transported zero-shot to the benchmark, this causes severe over-correction ($R^2 = 0.194255$, $\text{SSE} = 1163.5057$). Stage 50 is officially classified as **`NO_IMPROVEMENT`**.

---

## 2. Target-Free Domain Shift Audit (Sections 2 & 4)

Evaluated 90 target-free features across the Development Pool ($N=1,180$) and Benchmark Pool ($N=976$). Top features exhibiting standardized mean difference (|Cohen's d|) and Kolmogorov-Smirnov distance:

| Feature | Category | Mean Train | Mean Bench | Cohen's d | KS Statistic | Benchmark Median Train Pct |
|---|---|---|---|---|---|---|
| `is_buried_complex` | Solvent_Interface | 1.0000 | 0.0686 | -5.2091 | 0.9314 | 0.0% |
| `is_exposed_complex` | Other | 0.0000 | 0.9314 | +5.2091 | 0.9314 | 100.0% |
| `ss_coil` | Secondary_Network | 1.0000 | 0.1004 | -4.2330 | 0.8996 | 0.0% |
| `rin_closeness` | Secondary_Network | 0.0000 | 0.1484 | +3.1434 | 1.0000 | 100.0% |
| `rsa_free` | Solvent_Interface | 0.0000 | 34.6061 | +2.1466 | 0.9816 | 100.0% |
| `ss_helix` | Secondary_Network | 0.0000 | 0.5123 | +1.4494 | 0.5123 | 100.0% |
| `rsa_complex` | Solvent_Interface | 0.0000 | 19.9464 | +1.4407 | 0.9682 | 100.0% |
| `is_network_hub` | Secondary_Network | 0.0000 | 0.5000 | +1.4142 | 0.5000 | 100.0% |
| `interface_exclusion` | Solvent_Interface | 0.0000 | 14.6598 | +1.2806 | 0.6547 | 100.0% |
| `rin_degree` | Secondary_Network | 0.0000 | 0.0364 | +1.2564 | 1.0000 | 100.0% |

*Key Observation:* Total contacts on the benchmark exhibit substantially higher variance (std = 57.37 vs 16.39) and higher exposure rate, confirming meaningful covariate shift.

---

## 3. Target-Free Domain Discrimination & Density Weighting (Sections 3 & 5)

A low-capacity domain classifier $D(x) = P(\text{benchmark} \mid x)$ was evaluated across 5-fold Stratified GroupKFold:

| Model Family | AUC ROC | Accuracy | Brier Score | Log Loss | Selection Status |
|---|---|---|---|---|---|
| `LogisticRegression_C10.0` | 0.8472 | 0.7509 | 0.1528 | 0.5127 | SELECTED_CHAMPION |
| `LogisticRegression_C1.0` | 0.8357 | 0.7463 | 0.1580 | 0.5268 | Candidate |
| `DecisionTree_depth3` | 0.7944 | 0.7579 | 0.1635 | 0.4947 | Candidate |
| `GradientBoosting_d2_n25` | 0.8339 | 0.7458 | 0.1653 | 0.5004 | Candidate |
| `LogisticRegression_C0.1` | 0.8065 | 0.7296 | 0.1729 | 0.5642 | Candidate |
| `DecisionTree_depth2` | 0.7425 | 0.6957 | 0.1827 | 0.5353 | Candidate |
| `LogisticRegression_C0.01` | 0.7476 | 0.7004 | 0.1926 | 0.5805 | Candidate |
| `RidgeClassifier_a10.0` | 0.8019 | 0.7277 | 0.1965 | 0.5839 | Candidate |
| `RidgeClassifier_a100.0` | 0.7841 | 0.7036 | 0.2031 | 0.5985 | Candidate |

- **Selected Domain Classifier:** `LogisticRegression_C10.0` (AUC = 0.8472, Brier = 0.1528)
- **Density Ratio Formulation:** $w(x) = \frac{P(D=1 \mid x)}{1 - P(D=1 \mid x)} \times \frac{1180}{976}$, normalized to $\bar{w} = 1.0$. Unbounded clipping produced the lowest outer OOF SSE on development complexes ($\Delta\text{SSE} = -45.35$).

---

## 4. Benchmark-Independent Candidate Competition (Section 15)

All 9 pre-registered candidate pipelines competed strictly on the development pool ($N=1,180$ mutations, 258 complexes):

| ID | Candidate Pipeline Name | Outer OOF SSE | $\Delta\text{SSE}_{\text{vs S41}}$ | Pearson $r$ | Selection Status |
|:---:|---|:---:|:---:|:---:|:---:|
| **I** | **DomainWeighted_Quantile_Combination** | **1492.6781** | **-110.2669** | **0.2673** | **PRE_REGISTERED_WINNER** |
| **E** | **Quantile_Rank_Transport** | **1502.4656** | **-100.4794** | **0.2549** | **RUNNER_UP** |
| **C** | **Domain_Weighted_Residual** | **1505.8792** | **-97.0658** | **0.2525** | **ELIMINATED** |
| **B** | **Stage47_Style_Contact_Residual** | **1518.0405** | **-84.9045** | **0.2350** | **ELIMINATED** |
| **H** | **Source_Aware_Hierarchical** | **1521.9626** | **-80.9824** | **0.2304** | **ELIMINATED** |
| **F** | **Sign_Only_Transport** | **1556.0223** | **-46.9227** | **0.1701** | **ELIMINATED** |
| **G** | **Domain_Gated_Sign_Transport** | **1556.1102** | **-46.8348** | **0.1694** | **ELIMINATED** |
| **A** | **Stage41_Baseline** | **1602.9450** | **+0.0000** | **0.0000** | **ELIMINATED** |
| **D** | **Domain_Weighted_Normalized_Ratios** | **1605.9767** | **+3.0317** | **0.0107** | **ELIMINATED** |

**Winner Selected & Frozen:** `Candidate I` (DomainWeighted_Quantile_Combination: domain-weighted Ridge specialist + quadratic rank mapping $s(q) = \beta_1 q + \beta_2 q^2$).

---

## 5. Development Pool Cross-Validation Results

### Outer 5-Fold GroupKFold Cross-Validation
- Stage 41 Baseline SSE: `1602.9450`
- Stage 50 Outer OOF SSE: `1492.6781`
- $\Delta\text{SSE}_{\text{vs S41}}$: **-110.2669**
- $\Delta R^2_{\text{vs S41}}$: **+0.074004**
- MAE: `0.7818` (vs Stage 41 `0.8131`)
- Pearson $r$: **0.1886** (vs Stage 41 `0.0404`)

### Leave-One-Complex-Out (LOCO) Cross-Validation (258 complexes)
- Stage 41 LOCO SSE: `1602.9450`
- Stage 50 LOCO SSE: `1459.1564`
- $\Delta\text{SSE}_{\text{vs S41}}$: **-143.7885**
- Complexes Improved: **150 / 258 (58.1%)**
- Complexes Worsened: **108 / 258 (41.9%)**
- Bootstrap 95% Clustered CI: **[-217.07, -76.27]** (strictly negative!)

---

## 6. Critical Negative Controls (Section 12)

1,000 stochastic replicates per null family across 5-fold outer GroupKFold:

| Null Hypothesis | Mean $\Delta\text{SSE}$ | 95% Null Interval | Empirical $p$ | Frac Beat Genuine | Forensic Classification |
|---|:---:|:---:|:---:|:---:|---|
| `Genuine_Candidate_I` | -110.2669 | [-110.27, -110.27] | 0.0000 | 0.000 | GENUINE_BENCHMARK_CANDIDATE |
| `Null_01_Shuffled_Weights` | -59.5584 | [-107.38, +89.23] | 0.0040 | 0.004 | PARTIAL_SIGNAL_PRESERVED |
| `Null_02_Random_LogNormal_Weights` | -99.2365 | [-104.64, -92.10] | 0.0000 | 0.000 | PARTIAL_SIGNAL_PRESERVED |
| `Null_03_Shuffled_Quantile_Ranks` | -35.3446 | [-48.80, -22.24] | 0.0000 | 0.000 | PARTIAL_SIGNAL_PRESERVED |
| `Null_04_Sign_Randomization` | +3.7213 | [-5.62, +14.76] | 0.0000 | 0.000 | SIGNAL_DESTROYED_GENUINE_EFFECT |
| `Null_05_Target_Permutation` | -3.7025 | [-27.03, +20.99] | 0.0000 | 0.000 | SIGNAL_DESTROYED_GENUINE_EFFECT |

*Diagnosis:* Genuine Candidate I strictly beats shuffled weights ($p = 0.004$), random weights ($p = 0.000$), shuffled quantiles ($p = 0.000$), sign randomization ($p = 0.000$), and target permutation ($p = 0.000$). The signal on development complexes is authentic and non-spurious.

---

## 7. Final Frozen Benchmark Evaluation

The pre-registered Candidate I pipeline was evaluated single-pass on the permanently frozen benchmark ($N=976$, 93 unseen complexes, $\text{SST} = 1444.0118$):

| Model / Stage | Governance Status | Capital $R^2$ | SSE | MAE | RMSE | Pearson $r$ | $\Delta R^2_{\text{vs S41}}$ | $\Delta\text{SSE}_{\text{vs S41}}$ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Stage 41** | **Validated Champion** | **0.278143** | **1042.3707** | **0.7204** | **1.0334** | **0.5366** | Baseline | Baseline |
| **Stage 46** | Historical Provisional | 0.280347 | 1039.1880 | 0.7200 | 1.0319 | 0.5374 | +0.002204 | -3.1827 |
| **Stage 47** | Working Provisional | **0.280716** | **1038.6539** | **0.7201** | **1.0316** | **0.5379** | +0.002573 | -3.7168 |
| **Stage 48** | NO_IMP Ref | 0.270525 | 1053.3704 | 0.7335 | 1.0389 | 0.5273 | -0.007617 | +10.9997 |
| **Stage 49** | NO_IMP Ref | 0.263040 | 1064.1793 | 0.7372 | 1.0442 | 0.5293 | -0.015103 | +21.8086 |
| **Stage 50** | **Evaluated Candidate** | **0.194255** | **1163.5057** | **0.7809** | **1.0918** | **0.4546** | **-0.083888** | **+121.1351** |

---

## 8. Formal Statistical Hypothesis Testing

- **Paired Mutation-Level Bootstrap (5,000 replicates):**
  - $\Delta R^2$ (Stage 50 vs Stage 41): point = `-0.083888`, 95% CI = `[-0.116596, -0.051776]` (Strictly negative)
  - $\Delta R^2$ (Stage 50 vs Stage 47): point = `-0.086462`, 95% CI = `[-0.114906, -0.058997]` (Strictly negative)
- **Complex-Clustered Bootstrap (5,000 replicates across 93 complexes):**
  - $\Delta R^2$ vs Stage 41: 95% CI = `[-0.125891, -0.042459]`
  - $\Delta R^2$ vs Stage 47: 95% CI = `[-0.124504, -0.048779]`
- **Permutation Tests (10,000 permutations):**
  - vs Stage 41 two-sided $p = 0.0000$
  - vs Stage 47 two-sided $p = 0.0000$

---

## 9. Forensic Leakage & Reproducibility Audit

- **Complex Disjointness:** Strictly 0 overlapping complexes between 258 development complexes and 93 benchmark complexes (`PASSED`).
- **Target Separation:** Benchmark experimental labels were never accessed during domain classification, density ratio estimation, clipping threshold search, quantile rank mapping, or candidate competition (`PASSED`).
- **Pre-Registration:** `STAGE50_FROZEN_CONFIG.json` was verified with `BENCHMARK_FROZEN = true` prior to loading benchmark labels. Pipeline SHA256 parameter hash: `1e06681b4a9dc5561b98410337aa5e15251948015826ccee104237606bf6de3c` (`PASSED`).
- **Reproducibility:** Confirmed bitwise float64 identical predictions across random seeds 42, 123, 999 (Max absolute difference = `0.00e+00`) (`PASSED`).

---

## 10. Final Governance Conclusion

1. **Core Scientific Conclusion:**
   - Observable domain and measurement-scale differences do **not** explain the amplitude gap between development data and the frozen benchmark.
   - The contact residual signal direction transfers reliably, but any zero-shot scaling derived from development data (whether linear, domain-weighted, or rank-normalized) produces over-large corrections that degrade benchmark performance.
2. **Official Classification:**
   $$\boxed{\text{VERDICT: NO_IMPROVEMENT}}$$
3. **Champion Status:**
   - **Stage 41 ($R^2 = 0.278143, \text{SSE} = 1042.3707$)** is permanently retained as the validated zero-shot champion.
   - **Stage 47 ($R^2 = 0.280716, \text{SSE} = 1038.6539$)** remains an unvalidated working provisional reference.
