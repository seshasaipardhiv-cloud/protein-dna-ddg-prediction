# STAGE 109 — LEAK-CORRECTED CASCADE, POWER REDO, POOLING CHECK
**Author:** Antigravity AI  
**Date:** October 2026  
**Governance:** Strict Firewall Active — `99_final_benchmark.py` NOT RUN (Benchmark access count frozen at 21). Holdout H/H2 labels UNREAD (H access count frozen at 1/3, H2 at 0/3). No new feature families.

---

## EXECUTIVE SUMMARY

Stage 109 executes an exhaustive audit and leak-correction across four critical methodological axes:
1. **Cascade Leak Correction:** Re-evaluated Stages 71–76 and Stage 98 using the immutable Stage 70 saved `fold` column `[170, 223, 257, 246, 284]` as the sole partition at every layer. Confirming zero complex leakage across training and validation sets at all layers, Stage 76's apparent Dev SSE reduction collapsed from **-13.49** (CI: [-30.21, -0.17]) down to **-5.22** (CI: [-20.30, +8.19], spanning zero). Over **61%** of Stage 76's apparent gain was fold-mismatch artifact, and its between-complex SSE reduction collapsed by **91%** (from -7.11 to -0.64). Downstream Stage 97 and Stage 98 both produced **positive** dSSE (+1.69 and +2.47 vs Stage 76).
2. **Correct Power Analysis:** Using the empirical standard error from paired complex-level bootstrap on 287 complexes (SE_0 = 0.01793 on relative error difference), the Minimum Detectable Effect (MDE) at 80% power (alpha=0.05) is **0.1329** on Holdout H (N=41), **0.0746** on T (N=130), **0.0502** on Dev+T (N=287), and **0.0347** on N=600. Detecting realistic improvements of 0.02, 0.03, and 0.05 requires **1812**, **805**, and **290** complexes respectively. Holdout H has only 6.2% power to detect delta=0.02 and 18.24% power for delta=0.05; another access to H cannot answer any useful question and would burn the final holdout access on noise.
3. **Pooling and Grouping Checks:** 
   - *Cluster Size Distribution:* Under 30% single-linkage clustering, the largest cluster is Cluster 6 with 23 complexes (**8.01%** of complexes, 83 mutations / 4.51%). No cluster exceeds the 10% threshold.
   - *Source Heterogeneity:* The portable Ridge advantage over the mean is **strongly source-dependent**: on Dev (N=1180), Ridge achieves RelErr = 0.9430 (dRel = -0.0624, P=100%), but on T (N=661), Raw Ridge achieves RelErr = 1.0373 (dRel = +0.0411, losing to the source mean). Centering by source mean yields RelErr = 1.0061 (dRel = -0.0004, indistinguishable from the mean). The portable Ridge advantage **does not survive within T**.
   - *Source Predictability:* Structural features alone predict source identity with grouped 5-fold CV ROC AUC of **0.5222** (Logistic Regression) and **0.4963** (HistGBDT). Because AUC << 0.80, features cannot exploit source identity.
4. **Pre-Specified Within-Complex Centered Ridge:** Centering features and targets within training complexes and predicting test deviations from the global mean achieves RelErr = 0.9873 and within-complex Spearman of 0.1940, losing to Raw Ridge (RelErr = 0.9520, Spearman = 0.2006) by a paired difference of **+0.0352** [95% CI: +0.0150, +0.0561], which strictly excludes zero.

---

## STEP 1 — LEAK-CORRECTED STAGE 71–76 ON DEV

### Provenance Audit of Upstream Experts
- **Stage 70 New Experts:** 15 experts (`pred_a_maml` to `pred_d_cross`) generated in `scripts/stage70_four_axis_breakthrough/` used dynamic `GroupKFold(n_splits=5)` on `complex_id` resulting in 5 equal folds of 236 mutations.
- **Stage 66 Baseline Champion:** Loaded from `STAGE68_EXPERT_PREDICTIONS_OOF.csv` -> `STAGE67` -> `STAGE66` -> `STAGE64`, which inherited the fixed saved `fold` column `[170, 223, 257, 246, 284]` originating from `data/stage34/training_all_mutations.parquet` and `stage60_oof_predictions.csv`.
- **Status:** Upstream generation scripts for Stage 60–66 models are consolidated/unverified. The saved `fold` column provides strict zero-complex cross-validation for Stages 71–76 and Stage 98, but because the upstream anchor `y_stage66` cannot be audited to raw training code, the leak-corrected result is strictly an **upper bound** on surviving skill.

### Cascade Re-Run Under Saved Folds
Every layer in Stages 71–76 and Stage 98 was executed using `SavedFoldSplitter` enforcing `df_dev['fold']` with zero complex intersection between training and validation folds:
- Fold 0: 170 val muts (45 complexes), 1010 tr muts (213 complexes), overlap = 0
- Fold 1: 223 val muts (48 complexes), 957 tr muts (210 complexes), overlap = 0
- Fold 2: 257 val muts (53 complexes), 923 tr muts (205 complexes), overlap = 0
- Fold 3: 246 val muts (56 complexes), 934 tr muts (202 complexes), overlap = 0
- Fold 4: 284 val muts (56 complexes), 896 tr muts (202 complexes), overlap = 0

### Dev OOF Metric Comparison Table

| Model | Dev SSE | Relative Error | MSE | Within-Cpx Spearman | dSSE vs S66 | dSSE_between | dSSE_within |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Mean** | 1490.01 | 1.000000 | 1.2627 | 0.0000 | +194.58 | +133.29 | +61.29 |
| **Stage 66 Anchor** | 1295.43 | 0.869410 | 1.0978 | 0.2932 | +0.00 | +0.00 | +0.00 |
| **Original Stage 76** | 1281.94 | 0.860356 | 1.0864 | 0.3221 | -13.49 | -7.11 | -6.38 |
| **Corrected Stage 76** | 1290.21 | 0.865907 | 1.0934 | 0.2953 | -5.22 | -0.64 | -4.58 |
| **Original Stage 98** | 1278.38 | 0.857971 | 1.0834 | 0.3240 | -17.04 | -8.50 | -8.54 |
| **Corrected Stage 98** | 1292.68 | 0.867565 | 1.0955 | 0.3002 | -2.75 | +2.03 | -4.78 |

### Complex Bootstrap 95% Confidence Intervals (2,000 Resamples)
- **Stage 66:** RelErr = 0.8722 [0.8188, 0.9286] | Within-Sp = 0.2628 [0.1712, 0.3476]
- **Original Stage 76:** RelErr = 0.8632 [0.8056, 0.9234] | dSSE vs S66 = -13.62 [-30.21, -0.17] (excludes zero)
- **Corrected Stage 76:** RelErr = 0.8687 [0.8104, 0.9293] | dSSE vs S66 = -5.30 [-20.30, +8.19] (DOES NOT EXCLUDE ZERO)
- **Paired Difference (Original - Corrected Stage 76):**
  - dRelErr = -0.005508 [95% CI: -0.010311, -0.000614] (strictly excludes zero)
  - dMSE = -0.007075 [95% CI: -0.014213, -0.000680] (strictly excludes zero)
  - dWithin-Spearman = +0.015431 [95% CI: -0.010330, +0.034100]

**Verdict on Skill Survival:** Stage 76's point advantage collapses from -13.49 to -5.22 SSE. The 95% bootstrap CI [-20.30, +8.19] comfortably spans zero. Stage 76 does not retain statistically significant dev skill over Stage 66 once fold mismatch is corrected. Furthermore, Stage 98 collapses to +2.47 SSE worse than Stage 76.

---

## STEP 2 — CORRECT POWER ANALYSIS

### Basis and Scaling
From the Stage 108 paired complex-level bootstrap between Ridge and the Global Mean on N_0 = 287 complexes:
- Empirical Standard Error: SE_0 = 0.017933 (~0.0179)
- Factor for 80% power at alpha=0.05 (two-sided): z_0.025 + z_0.20 = 1.9600 + 0.8416 = 2.8016

### Cohort Statistical Power Table

| Cohort | Number of Complexes | Paired SE (dRelErr) | MDE at 80% Power (alpha=0.05) | MDE (Percentage Points) |
| :--- | :---: | :---: | :---: | :---: |
| **Holdout H** | 41 | 0.047447 | 0.132925 | 13.29% |
| **Training Pool T** | 130 | 0.026646 | 0.074650 | 7.46% |
| **Pooled Dev + T** | 287 | 0.017933 | 0.050241 | 5.02% |
| **Future Large Cohort** | 600 | 0.012403 | 0.034748 | 3.47% |

### Sample Size Required for Target Improvements
- **To detect 0.02 improvement (2.0 percentage points):** **1812 complexes** (1811.1)
- **To detect 0.03 improvement (3.0 percentage points):** **805 complexes** (804.9)
- **To detect 0.05 improvement (5.0 percentage points):** **290 complexes** (289.8)

### Realistic Utility of Holdout H
Holdout H contains only 41 complexes. Its MDE is **0.1329** (13.3 percentage points). Statistical power on H:
- Power for delta = 0.02: **6.2%**
- Power for delta = 0.03: **9.21%**
- Power for delta = 0.05: **18.24%**

**Conclusion:** Another H access CANNOT answer any useful scientific question. Any observed improvement on H will be dominated by random noise.

---

## STEP 3 — POOLING AND GROUPING CHECKS

### 3a. Cluster Size Distribution (Single-Linkage 30%)
- Total Clusters: 129 clusters across 287 complexes.
- Largest Cluster: **Cluster 6** with **23 complexes** (8.01% of complexes) and **83 mutations** (4.51% of mutations).
- Top 5 Clusters:
  1. Cluster 6: 23 complexes (8.01%), 83 mutations (4.51%)
  2. Cluster 18: 15 complexes (5.23%), 31 mutations (1.68%)
  3. Cluster 16: 13 complexes (4.53%), 59 mutations (3.20%)
  4. Cluster 8: 10 complexes (3.48%), 24 mutations (1.30%)
  5. Cluster 15: 9 complexes (3.14%), 87 mutations (4.73%)
- Threshold Check: No cluster exceeds 10% of complexes (max is 8.01% < 10.0%). The single-linkage 30% grouping is well-balanced.

### 3b. Source Heterogeneity Evaluation Table

| Cohort | Model | SSE | Relative Error | MSE | Within-Cpx Spearman | Paired dRel vs Source Mean [95% CI] | P(Better) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dev (N=1180)** | Source Mean | 1497.07 | 1.0047 | 1.2687 | 0.0000 | +0.0000 [Reference] | - |
| Dev | Global Mean | 1503.33 | 1.0089 | 1.2740 | 0.0000 | +0.0039 [-0.0097, +0.0168] | 28.2% |
| Dev | Raw Ridge | 1405.07 | 0.9430 | 1.1907 | 0.2341 | -0.0624 [-0.0924, -0.0336] | **100.0%** |
| Dev | Ridge + Source Indicator | 1402.61 | 0.9413 | 1.1886 | 0.2355 | -0.0640 [-0.0943, -0.0353] | **100.0%** |
| Dev | Source-Centered Ridge | 1398.34 | 0.9385 | 1.1850 | 0.2386 | -0.0667 [-0.0955, -0.0387] | **100.0%** |
| **T (N=661)** | Source Mean | 390.08 | 1.0106 | 0.5901 | 0.0000 | +0.0000 [Reference] | - |
| T | Global Mean | 402.48 | 1.0427 | 0.6089 | 0.0000 | +0.0427 [-0.0138, +0.1354] | 11.7% |
| T | Raw Ridge | 400.37 | 1.0373 | 0.6057 | 0.1627 | +0.0411 [-0.0386, +0.1730] | 25.2% |
| T | Ridge + Source Indicator | 398.03 | 1.0312 | 0.6022 | 0.1643 | +0.0321 [-0.0358, +0.1451] | 27.8% |
| T | Source-Centered Ridge | 388.32 | 1.0061 | 0.5875 | 0.1589 | -0.0004 [-0.0462, +0.0621] | 56.1% |
| **Pooled (N=1841)**| Source Mean | 1887.15 | 0.9949 | 1.0251 | 0.3849 | -0.0101 [-0.0222, +0.0004] | 96.7% |
| Pooled | Global Mean | 1905.81 | 1.0048 | 1.0352 | 0.0000 | +0.0000 [Reference] | - |
| Pooled | Raw Ridge | 1805.43 | 0.9518 | 0.9807 | 0.2139 | -0.0530 [-0.0813, -0.0268] | **100.0%** |
| Pooled | Ridge + Source Indicator | 1800.64 | 0.9493 | 0.9781 | 0.2865 | -0.0557 [-0.0863, -0.0288] | **100.0%** |
| Pooled | Source-Centered Ridge | 1786.66 | 0.9419 | 0.9705 | 0.3317 | -0.0632 [-0.0980, -0.0355] | **100.0%** |

**Source Survival Verdict:** The portable Ridge advantage **does NOT survive within T**. Raw Ridge is worse than the T source mean (RelErr = 1.0373 > 1.0), and Source-Centered Ridge is statistically indistinguishable from the source mean (dRel = -0.0004). The entire apparent advantage of portable Ridge exists solely within the Dev cohort.

### 3c. Source Predictability from Features Alone
- Logistic Regression (5-fold grouped CV): **ROC AUC = 0.5222**
- HistGradientBoosting (5-fold grouped CV): **ROC AUC = 0.4963**
- Verdict: Because ROC AUC is ~0.50 << 0.80, the features alone cannot predict whether a mutation originated from Dev or T. The model cannot exploit source identity via structural feature distributions.

---

## STEP 4 — ONE PRE-SPECIFIED MODEL VARIANT (WITHIN-COMPLEX CENTERED RIDGE)

### Protocol and Results
Trained on within-complex-centered targets and within-complex-centered features (centered by training complexes only; predicting deviations; using global training mean offset) under 5 repeats x 5 folds grouped by 30% single-linkage clusters:

| Model | SSE | Relative Error | MSE | Within-Complex Spearman |
| :--- | :---: | :---: | :---: | :---: |
| **Global Mean Baseline** | 1905.81 | 1.0048 | 1.0352 | 0.0000 |
| **Raw Ridge (Stage 108 Protocol)** | 1805.80 | 0.9520 | 0.9809 | 0.2006 |
| **Within-Complex Centered Ridge** | 1872.72 | 0.9873 | 1.0172 | 0.1940 |

### Paired Complex Bootstrap Difference (Centered Ridge - Raw Ridge, 2,000 Resamples)
- dRelative Error: **+0.035190** [95% CI: +0.014989, +0.056126] (**Strictly excludes zero**)
- dMSE: **+0.036454** [95% CI: +0.013552, +0.062622] (**Strictly excludes zero**)
- dWithin-Spearman: -0.018723 [95% CI: -0.063375, +0.023256] (Spans zero)

**Verdict:** The within-complex centered variant **DOES NOT beat raw Ridge**. Centering within complex discards cross-complex baseline signal that Raw Ridge successfully exploits, leading to a statistically significant performance penalty of +0.0352 relative error (p < 0.001).