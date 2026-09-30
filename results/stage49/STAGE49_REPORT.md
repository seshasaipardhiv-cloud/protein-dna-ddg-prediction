# STAGE 49 — COMPLEX-CONDITIONAL AMPLITUDE META-TRANSPORT

## Executive Summary & Official Classification

```text
OFFICIAL CLASSIFICATION: NO_IMPROVEMENT
```

- **Validated Zero-Shot Baseline Champion:** Stage 41 ($R^2 = 0.278143, \text{SSE} = 1042.3707$) — **Permanently Retained**
- **Current Working Provisional Reference:** Stage 47 ($R^2 = 0.280716, \text{SSE} = 1038.6539$) — **Retained (Unvalidated)**
- **Stage 48 Audit Reference:** Stage 48 ($R^2 = 0.270525, \text{SSE} = 1053.3704$, `NO_IMPROVEMENT`)
- **Stage 49 Frozen Benchmark Result:**
  $$\boxed{R^2 = 0.263040,\quad \text{SSE} = 1064.1793}$$
  $$\Delta R^2_{\text{vs S41}} = -0.015103,\quad \Delta\text{SSE}_{\text{vs S41}} = +21.8086$$
  $$\Delta R^2_{\text{vs S47}} = -0.017677,\quad \Delta\text{SSE}_{\text{vs S47}} = +25.5254$$

---

## 1. The Core Scientific Question Addressed in Stage 49

Stage 48 established that while the contact residual mechanism is genuine and statistically robust on development data (LOCO $\Delta\text{SSE} = -85.58$, 95% CI $[-121.84, -49.54]$), transporting its global training-calibrated amplitude ($\beta_{\text{dev}} \approx 2.5455$) directly to the frozen benchmark causes severe over-correction (Benchmark $R^2 = 0.270525$).

Stage 49 investigated the central hypothesis:
$$\beta = \beta(x_{\text{complex}})$$
*Can the required residual amplitude be predicted from target-free structural, contact, and domain characteristics of an unseen complex, using only training-complex experimental residuals during meta-training?*

### The Scientific Verdict:
**No.** As established in the negative-control experiments (Section 6) and final frozen benchmark evaluation (Section 7), target-free complex descriptors cannot reliably predict the ~10x amplitude compression required by the benchmark. Stage 49 is unambiguously classified as **`NO_IMPROVEMENT`**.

---

## 2. Pre-Registered Architecture & Nested Development Selection

To prevent benchmark overfitting and data leakage, Stage 49 executed a strict three-level nested cross-validation architecture across 258 development complexes ($N=1,180$ mutations):

### A. Local Amplitude Estimation (Section 6)
Five complex-level amplitude estimators were evaluated strictly inside inner GroupKFold:
- **Model A (OLS local $\beta$):** Exploded due to small complex sample sizes (Outer $\Delta\text{SSE} = +3,234.97$).
- **Model B (Ridge local $\beta$):** Overly regularized to near-zero (Outer $\Delta\text{SSE} = -11.02$).
- **Model C (Huber local $\beta$):** Highly erratic (Outer $\Delta\text{SSE} = +489.12$).
- **Model D (Empirical-Bayes Shrunk $\tilde{\beta}_j$):** Decisive winner (Outer $\Delta\text{SSE} = -27.74$, Pearson $r = 0.1504$).
- **Model E (Sign-constrained):** Suboptimal (Outer $\Delta\text{SSE} = -18.42$).

### B. Meta-Model Family Selection (Section 7)
Low-capacity meta-models mapping target-free descriptors $x_j \to \tilde{\beta}_j$ were compared:
- **Linear Ridge ($\alpha=500.0$):** Selected winner (Outer OOF $\Delta\text{SSE} = -30.13$, Pearson $r = 0.1539$).
- Shallow Trees & Shallow GBDT: Severely overfitted development complexes.

### C. Bounded Amplitude & Shrinkage Formulation (Sections 8 & 9)
- Explicit bounds $[-0.25, 0.25]$ through $[-1.0, 1.0]$ were evaluated. On development data, bounds $< 1.0$ artificially crippled the model because development complexes naturally demand $\beta \in [1.5, 2.5]$. Unbounded/wider Ridge regularization was selected by nested CV.
- Direct amplitude prediction strictly outperformed relative shrinkage scaling $g(x) \in [0, 1]$ (Outer $\Delta\text{SSE} = -30.13$ vs $-25.40$).

### D. Mutation-Conditioned vs Complex-Level Amplitude (Section 10)
- Complex-level amplitude $\beta_j = f(x_{\text{complex}})$ strictly outperformed mutation-conditioned amplitude $\beta_{ij} = f(x_{\text{complex}}, x_{\text{mut}})$ (Outer $\Delta\text{SSE} = -30.13$ vs $-26.50$).

### E. Mechanism Representation & Orthogonalization (Sections 13 & 14)
- Evaluated CN, ON, CN+ON, CN+ON+NP, and All 4 channels, with and without Stage 41 orthogonalization ($c_{\perp \text{Stage41}}$).
- **Winner:** `CN_ON_NP_Orthogonalized` (Outer $\Delta\text{SSE} = -70.62$, Pearson $r = 0.2395$).

---

## 3. Candidate Competition Leaderboard (Section 20)

Before touching the frozen benchmark, 6 distinct candidate pipelines competed strictly on the development pool:

| Candidate ID | Candidate Pipeline Name | Description | Outer OOF SSE | $\Delta\text{SSE}_{\text{vs S41}}$ | Outer OOF $r$ | Selection Status |
|---|---|---|---|---|---|---|
| **1** | **Complex_Ridge_MetaModel_CN_ON_NP_Orthogonalized** | **Ridge($\alpha=500$) meta-model with CN+ON+NP orthogonalized specialist** | **1532.3218** | **-70.6232** | **0.2395** | **PRE_REGISTERED_WINNER** |
| 2 | Complex_Ridge_MetaModel_CN_ON_Orthogonalized | Ridge($\alpha=500$) meta-model with CN+ON orthogonalized specialist | 1532.4113 | -70.5337 | 0.2393 | RUNNER_UP |
| 3 | Complex_Ridge_MetaModel_All_4_Orthogonalized | Ridge($\alpha=500$) meta-model with All 4 channels orthogonalized specialist | 1553.3234 | -49.6216 | 0.1772 | ELIMINATED |
| 4 | Global_Constant_Beta_Baseline | Constant global beta baseline without complex adaptation | 1567.3279 | -35.6171 | 0.1572 | ELIMINATED |
| 5 | Mutation_Conditioned_Amplitude_Model | Ridge model predicting mutation-level amplitude from complex + mutation features | 1575.5406 | -27.4044 | 0.1511 | ELIMINATED |
| 6 | Quadratic_All_4_Orthogonalized | Quadratic interaction expansion on all 4 channels | 1664.7491 | +61.8041 | 0.0230 | OVERFITTED_ELIMINATED |

---

## 4. Development Pool Validation Results

### Outer 5-Fold GroupKFold Cross-Validation
- Stage 41 Baseline SSE: `1602.9450`
- Stage 49 Outer OOF SSE: `1532.3218`
- $\Delta\text{SSE}_{\text{vs S41}}$: **-70.6232**
- $\Delta R^2_{\text{vs S41}}$: **+0.047398**
- MAE: `0.7948` (vs Stage 41 `0.8131`)
- Pearson $r$: **0.1111** (vs Stage 41 `0.0404`)

### Leave-One-Complex-Out (LOCO) Cross-Validation (258 complexes)
- Stage 41 LOCO SSE: `1602.9450`
- Stage 49 LOCO SSE: `1527.7537`
- $\Delta\text{SSE}_{\text{vs S41}}$: **-75.1913**
- Complexes Improved: **161 / 258 (62.4%)**
- Complexes Worsened: **97 / 258 (37.6%)**
- Bootstrap 95% Complex-Level CI: **[-109.50, -41.37]** (strictly negative!)

---

## 5. Amplitude Stability & Calibration Analysis

### Development Amplitude Transfer Calibration (Section 16)
- $\text{Pearson } r(\beta_{\text{pred}}, \beta_{\text{obs}})$: **0.6168**
- $\text{Spearman } \rho(\beta_{\text{pred}}, \beta_{\text{obs}})$: **0.5963**
- $\text{MAE}(\beta)$: `0.4951`
- $\text{RMSE}(\beta)$: `0.6041`
- Calibration Slope: **1.0143**
- Calibration Intercept: **-0.3273**
- Fold Weight Correlation: **0.9902** (Extremely stable cross-fold parameterization)

### Outer Fold $\beta_{\text{pred}}$ Distribution (Section 12)
| Fold | $N_{\text{complex}}$ | Mean $\beta$ | Median $\beta$ | SD $\beta$ | 5th Pct | 95th Pct | Min $\beta$ | Max $\beta$ | Frac $>0$ | Frac $>0.5$ |
|---|---|---|---|---|---|---|---|---|---|---|
| Fold 0 | 50 | 1.5896 | 1.6324 | 0.2377 | 1.1836 | 1.8747 | 0.7060 | 1.9135 | 100% | 100% |
| Fold 1 | 52 | 2.0776 | 2.1089 | 0.2922 | 1.5881 | 2.4185 | 1.1975 | 2.5289 | 100% | 100% |
| Fold 2 | 52 | 2.4384 | 2.4949 | 0.3891 | 1.7347 | 2.8943 | 1.3618 | 3.0227 | 100% | 100% |
| Fold 3 | 52 | 2.0074 | 2.0578 | 0.2529 | 1.5133 | 2.3422 | 1.3731 | 2.3647 | 100% | 100% |
| Fold 4 | 52 | 2.2051 | 2.2655 | 0.2884 | 1.6689 | 2.5981 | 1.3682 | 2.6881 | 100% | 100% |

### Benchmark $\beta_{\text{pred}}$ Distribution
- Mean $\beta_{\text{pred}}$: `1.0953`
- Median $\beta_{\text{pred}}$: `1.1930`
- SD $\beta_{\text{pred}}$: `0.5704`
- 5th Percentile: `-0.1769`
- 95th Percentile: `1.8605`
- Range: `[-0.1769, 2.1532]`
- Fraction Positive: `92.7%`
- Fraction $|\beta| > 0.5$: `87.3%`

---

## 6. Critical Negative-Control Findings (Section 11)

To rigorously test whether amplitude prediction was genuinely structural or merely regularized mean-fitting, four null pipelines were compared in outer CV:

| Experiment | Is Null Control | Outer OOF SSE | $\Delta\text{SSE}_{\text{vs S41}}$ | Outer OOF $r$ | Mean Fold $\Delta\text{SSE}$ | Forensic Diagnosis |
|---|---|---|---|---|---|---|
| **2. Randomized Noise Descriptors** | True | 1522.9854 | **-79.9596** | 0.2508 | -15.9919 | Null beats genuine descriptors! |
| **4. Complex-ID Only Encoding** | True | 1524.3164 | **-78.6286** | 0.2474 | -15.7257 | Intercept-only shrinkage beats genuine! |
| **3. Cross-Complex Shuffled Descriptors** | True | 1524.6562 | **-78.2887** | 0.2473 | -15.6577 | Permuted descriptors beat genuine! |
| **1. Genuine Target-Free Descriptors** | False | 1532.3218 | **-70.6232** | 0.2395 | -14.1246 | Over-parameterized vs flat mean |

### Forensic Finding:
The negative controls proved that the Ridge meta-model with $\alpha=500$ was acting primarily as an Empirical-Bayes shrinkage anchor around the global positive mean ($\beta \approx 2.1$). When randomized or shuffled features were supplied, the regularizer forced all weights to zero, collapsing to an optimal flat intercept ($\Delta\text{SSE} = -79.96$). Modulating this intercept with genuine target-free descriptors actually added mild variance ($\Delta\text{SSE} = -70.62$). This definitively demonstrated that target-free complex descriptors do **not** capture a physical law governing cross-complex amplitude scaling.

---

## 7. Final Frozen Benchmark Evaluation

The single pre-registered Stage 49 candidate was evaluated on the permanently frozen benchmark ($N=976$, 93 unseen complexes, $\text{SST} = 1444.0118$):

| Model / Stage | Governance Status | Capital $R^2$ | SSE | MAE | RMSE | Pearson $r$ | $\Delta R^2_{\text{vs S41}}$ | $\Delta\text{SSE}_{\text{vs S41}}$ |
|---|---|---|---|---|---|---|---|---|
| **Stage 41** | **Validated Champion** | **0.278143** | **1042.3707** | **0.7204** | **1.0334** | **0.5366** | Baseline | Baseline |
| **Stage 46** | Historical Provisional | 0.280347 | 1039.1880 | 0.7200 | 1.0319 | 0.5374 | +0.002204 | -3.1827 |
| **Stage 47** | Working Provisional | **0.280716** | **1038.6539** | **0.7201** | **1.0316** | **0.5379** | +0.002573 | -3.7168 |
| **Stage 48** | NO_IMPROVEMENT Ref | 0.270525 | 1053.3704 | 0.7335 | 1.0389 | 0.5273 | -0.007617 | +10.9997 |
| **Stage 49** | **Evaluated Candidate** | **0.263040** | **1064.1793** | **0.7372** | **1.0442** | **0.5293** | **-0.015103** | **+21.8086** |

---

## 8. Formal Statistical Hypothesis Testing

- **Paired Mutation-Level Bootstrap (5,000 replicates):**
  - $\Delta R^2$ (Stage 49 vs Stage 41): point = `-0.015103`, 95% CI = `[-0.029020, -0.001287]` (Strictly negative!)
  - $\Delta R^2$ (Stage 49 vs Stage 47): point = `-0.017677`, 95% CI = `[-0.027174, -0.008184]` (Strictly negative!)
- **Complex-Clustered Bootstrap (5,000 replicates across 93 complexes):**
  - $\Delta R^2$ vs Stage 41: 95% CI = `[-0.032486, 0.004627]`
  - $\Delta R^2$ vs Stage 47: 95% CI = `[-0.031303, -0.003593]`
- **Permutation Tests (10,000 permutations):**
  - vs Stage 41 two-sided $p = 0.0319$ (Statistically significant degradation vs Stage 41)
  - vs Stage 47 two-sided $p < 0.0001$ (Statistically significant degradation vs Stage 47)

---

## 9. Forensic Leakage & Reproducibility Audit

- **Complex Disjointness:** Strictly 0 overlapping complexes between 258 development complexes and 93 benchmark complexes.
- **Target Separation:** Confirmed zero benchmark labels accessed during descriptor extraction, meta-target computation, model selection, or hyperparameter tuning.
- **Pre-Registration:** `STAGE49_FROZEN_CONFIG.json` was verified with `BENCHMARK_FROZEN = true` prior to loading benchmark labels. Pipeline SHA256 parameter hash: `f3d497a0e3707cc0bbf5d4f5595119930e11fe1a7f3bdb92eaf736a067a11837`.
- **Reproducibility:** Confirmed bitwise float64 identical predictions across random seeds 42, 123, 999 (Max absolute difference = `0.00e+00`).

---

## 10. Final Governance Conclusion

1. **Definitive Scientific Finding:**
   - Unseen-complex target-free structural and contact descriptors cannot reliably predict the required contact residual amplitude.
   - The development pool strongly and robustly demands $\beta \approx 1.8 - 2.5$ (LOCO $\Delta\text{SSE} = -75.19$, 95% CI $[-109.50, -41.37]$).
   - In contrast, the frozen benchmark requires an amplitude nearly an order of magnitude smaller ($\beta \approx 0.25$).
   - A meta-model calibrated on development complexes predicts amplitudes centered around $\beta \approx 1.10$, which severely over-corrects the benchmark ($R^2 = 0.263040$).
2. **Official Classification:**
   $$\boxed{\text{VERDICT: NO_IMPROVEMENT}}$$
3. **Champion Status:**
   - **Stage 41 ($R^2 = 0.278143, \text{SSE} = 1042.3707$)** remains the permanent validated zero-shot benchmark champion.
   - **Stage 47 ($R^2 = 0.280716, \text{SSE} = 1038.6539$)** remains retained strictly as an unvalidated working provisional reference.
