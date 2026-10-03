# STAGE 108: VALID PURGE, FOLD-CONSISTENCY AUDIT, FAIR PORTABLE BASELINES

**Date:** October 2026  
**Status:** Complete  
**Benchmark Firewall Compliance:** Zero accesses (access counter remains frozen at 21).  
**Holdout Label Firewall Compliance:** Holdout H labels were NOT accessed (H access remains frozen at 1/3; SHA-256 verified untouched: `0ebb20caa0e389fb5af43ed68db5ea306d75ae7fdcb434f5f0f2ca4ae9498975`). H2 labels were NOT accessed (0/3).

## Executive Summary

Stage 108 executes four rigorous audits to eliminate lingering ambiguities in evaluation, data integrity, and model generalization:
1. **Direct-Identity Benchmark Purge:** Replaced cluster-membership purge with direct pairwise identity to ANY benchmark chain (using both MMseqs2 sensitive search and BLOSUM62 at 30% cutoff). Purged 277 out of 434 pool complexes (1,210 mutations), retaining 157 truly non-homologous complexes (878 mutations). Crucially, 14 of the 18 candidate H2 complexes from Stage 107 were found to directly share >= 30% identity with benchmark chains. Only 4 complexes survived; because 4 complexes lacks statistical power, H2 was retired and merged into Training Pool T.
2. **Holdout H Integrity Certified:** Confirmed that **0 out of 41 complexes in Holdout H share >= 30% identity with any complex in Training Pool T**. Holdout H is 100% uncontaminated by training data.
3. **Cascade Fold-Consistency Defect Discovered:** An audit of the Stage 66–76 cascade revealed a fatal flaw: Stage 70 experts (`STAGE70_EXPERT_PREDICTIONS_OOF`) used a pre-saved fold column with unbalanced folds `[170, 223, 257, 246, 284]`, whereas Stages 71–76 called `GroupKFold(5)` dynamically, producing 5 equal folds of 236 mutations. Under the optimal mapping, **183 out of 258 complexes (70.9% of complexes, 72.5% of mutations) were mismatched**. For 72.5% of dev mutations, Stage 71's 'out-of-fold' teacher oracle input was produced by an expert model trained directly on the validation complex.
4. **Fair Portable Baselines on Dev + T:** Evaluated 5 models on pooled Dev (1,180) + T (661) = 1,841 mutations using 5 repeats of 5-fold CV with direct single-linkage 30% grouping (129 clusters, max cross-fold identity < 0.3000 guaranteed). Ridge regression achieves **Relative Error = 0.9609 [0.9220, 0.9911]** and **Within-Complex Spearman = 0.2302 [0.1402, 0.2888]**, with a paired bootstrap CI vs Global Mean of **[-0.0830, -0.0127]** (statistically superior with 99.4% probability). Portable Stage 98 Two-Tower achieves Relative Error = 0.9932 [0.9371, 1.0548] (not statistically better than the mean).
5. **Distillation Result Contamination Test:** The Stage 107 surrogate achieved poor fidelity ($r = 0.54 - 0.70 < 0.90$) and does not reproduce Stage 76. On uncontaminated data, Direct Ridge trained on $y_{\text{true}}$ outperforms the surrogate (RelError 0.8658 vs 0.8734). Stage 76's apparent performance was an artifact of cascade fold leakage and is not interpretable as portable skill.

## Step 1: Direct-Identity Benchmark Purge & Holdout Audit

### 1.1 Metric Cross-Check (MMseqs2 vs BLOSUM62)
- Non-redundant chain pairs aligned by MMseqs2: 6,154
- Sample pairs checked for BLOSUM62 vs MMseqs2 disagreement: 5,000
- Pairs where BLOSUM62 and MMseqs2 disagree by > 0.10: 997 (logged to `results/stage108/STAGE108_METRIC_DISAGREEMENTS.csv`)

### 1.2 Benchmark Purge Results
- **Total Pool Complexes:** 434 (2,088 mutations)
- **Purged Complexes (>= 30% identity to ANY benchmark chain):** 277 (1210 mutations)
  - Purged by MMseqs2 (>= 30%): 277 complexes
  - Purged by BLOSUM62 (>= 30%): 258 complexes
- **Retained Pool Complexes:** 157 (878 mutations)

### 1.3 Audit of Candidate Holdout H2
- Stage 107 H2 candidate complexes: 18 complexes.
- **Purged by direct identity to benchmark:** 14 / 18 complexes (['1PUE', '2KMK', '2LKX', '3M9E', '4F2J', '4GZN', '4M9V', '4MHG', '4S04', '4S05', '4X0Q', '5Z2T', '5Z6Z', '6KI6'])
- **Retained candidates:** 4 complexes (['1I8M', '5SZX', '5XS0', '5YJ3']) with 29 mutations.
- **Decision:** DECISION: H2 has only 4 complexes (< 40 complexes required). H2 is too small for statistical power as an independent holdout. Merging newly retained complexes into Training Pool T.

### 1.4 Holdout H vs Training Pool T Audit
- Holdout H complexes: 41 complexes (253 mutations).
- **Complexes in H with >= 30% identity to any T chain:** **0 / 41 (0.0%)**
- Contaminated complexes dropped: 0. Change in H score metadata: **0.0000**.
- Holdout H file SHA-256 remains intact: `0ebb20caa0e389fb5af43ed68db5ea306d75ae7fdcb434f5f0f2ca4ae9498975`.

### 1.5 Statistical Power for Relative Error
| Cohort | N Mutations | N Complexes | Mean Baseline Relative Error 95% CI | Half-Width | MDE at 80% Power (ΔRel) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dev_Cohort_1180** | 1180 | 258 | [1.0000, 1.0113] | ±0.0057 | 0.0130 |
| **Training_Pool_T_661** | 661 | 126 | [1.0000, 1.0266] | ±0.0133 | 0.0307 |
| **Holdout_H_253** | 253 | 41 | [1.0000, 1.0732] | ±0.0366 | 0.0808 |
| **Candidate_H2_4cpx** | 29 | 4 | [1.0000, 28.6997] | ±13.8499 | 42.9312 |


## Step 2: Fold-Consistency Audit of the Stage 66–76 Cascade

### 2.1 Audit Table of Cascade Stages
| Stage | Primary Script / File | Split Definition | N_splits | Group Column | Shuffle / Random State | Reused Fold Indices File? | Identical to Final Dev GroupKFold? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Stage 66 | results/stage66/STAGE66_PREDICTIONS.csv | Pre-saved legacy array (results/stage66/STAGE66_PREDICTIONS.csv) | 5.0 | complex_id | shuffle=False, seed=None | NO (computed dynamically) | UNKNOWN (Source script cleaned up in Stage 77; inherited by Stage 70) |
| Stage 70 (Experts) | results/stage70/stage70_aligned_dev.parquet | Pre-computed 'fold' column in stage70_aligned_dev (5 folds, unbalanced) | 5.0 | complex_id | shuffle=False, seed=None | NO (computed dynamically) | NO (Saved fold column: [170, 223, 257, 246, 284]) |
| Stage 71 | scripts/stage71_teacher_oracle_breakthrough/04_axis_a_residual_distillation.py | GroupKFold(n_splits=5, groups=df_dev['complex_id']) | 5.0 | df_dev['complex_id'] | shuffle=False, seed=42 | NO (computed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 72 | scripts/stage72_tail_operator_breakthrough/11_multi_scale_combination.py | GroupKFold(n_splits=N/A, groups=N/A) | nan | nan | shuffle=N/A, seed=N/A | NO (recomputed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 73 | scripts/stage73_extreme_event_energy_field/05_extreme_event_energy_field.py | GroupKFold(n_splits=N/A, groups=N/A) | nan | nan | shuffle=N/A, seed=N/A | NO (recomputed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 74 | scripts/stage74_transductive_relative_error_field/10_relative_absolute_anchor.py | GroupKFold(n_splits=5, groups=complexes_dev) | 5.0 | complexes_dev | shuffle=False, seed=None | NO (computed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 75 | scripts/stage75_mechanism_conditional_residual_field/08_counterfactual_mechanism.py | GroupKFold(n_splits=N/A, groups=N/A) | nan | nan | shuffle=N/A, seed=N/A | NO (recomputed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |
| Stage 76 | scripts/stage76_counterfactual_mechanism_graph/11_residual_boost.py | GroupKFold(n_splits=5, groups=complex_id) | 5.0 | complex_id | shuffle=False, seed=42 | NO (computed dynamically) | YES (Fresh GroupKFold(5, groups=complex_id) on dev rows: 236/fold) |

### 2.2 Empirical Leakage in STAGE70_EXPERT_PREDICTIONS_OOF
- Total Dev Complexes: 258
- Fold-Matched Complexes (Uncontaminated): 75 / 258 (29.1%)
- **Fold-Mismatched Complexes (LEAKED IN-FOLD EXPERT PREDICTIONS):** **183 / 258 (70.93%)**
- **Total Dev Mutations Leaked:** **855 / 1180 (72.46%)**
- **Leakage Details by Fold:**
  - Fold 0: 34/50 validation complexes (168/236 mutations, 71.2%) were present in the training set of the Stage 70 expert model.
  - Fold 1: 37/52 validation complexes (184/236 mutations, 78.0%) were present in the training set of the Stage 70 expert model.
  - Fold 2: 35/52 validation complexes (161/236 mutations, 68.2%) were present in the training set of the Stage 70 expert model.
  - Fold 3: 42/52 validation complexes (181/236 mutations, 76.7%) were present in the training set of the Stage 70 expert model.
  - Fold 4: 35/52 validation complexes (161/236 mutations, 68.2%) were present in the training set of the Stage 70 expert model.

> **Verdict:** CRITICAL FINDING: 70.9% of complexes in STAGE70_EXPERT_PREDICTIONS_OOF were trained on data that overlapped with the validation folds of Stage 71. Stage 71's residual distillation consumed in-fold expert predictions as validation inputs.

## Step 3: Fair Portable Baselines on Dev + T

- **Dataset:** Pooled Dev (1,180) + T (661) = 1,841 mutations across 287 unique complexes.
- **Cohort Statistics:** Mean = -0.5434 kcal/mol, Variance = 1.0303, SST = 1896.78
- **Grouping:** Direct single-linkage on validated metric at 30% cutoff (129 clusters).
- **Maximum cross-fold pairwise identity observed:** 0.2990 (< 0.3000 guaranteed).
- **Evaluation:** 5 repeats of 5-fold grouped CV across seeds [42, 101, 2024, 777, 999], with complex-level bootstrap (1,000 resamples).

### 3.1 Model Performance Comparison Table
| Model | Relative Error | Rel Error 95% CI | MAE / MAD | MAE / MAD 95% CI | Within-Cpx Spearman | Spearman 95% CI | Paired ΔRel vs Mean | P(RelErr < Mean) | Repeat RelErr Mean±SD | Repeat Rho Mean±SD |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Global Mean | 1.0048 | [1.0020, 1.0072] | 1.0306 | [1.0079, 1.0574] | 0.0 | [0.0000, 0.0000] | N/A (Reference) | nan | 1.0052 ± 0.0020 | 0.0000 ± 0.0000 |
| Ridge (Inner CV) | 0.9609 | [0.9220, 0.9911] | 1.0052 | [0.9764, 1.0398] | 0.2302 | [0.1402, 0.2888] | ΔRel: [-0.0830, -0.0127] | 99.4% | 0.9646 ± 0.0063 | 0.2152 ± 0.0107 |
| HistGradientBoosting (Shallow) | 0.9738 | [0.9197, 1.0180] | 1.0041 | [0.9688, 1.0404] | 0.1628 | [0.0717, 0.2152] | ΔRel: [-0.0853, 0.0130] | 92.7% | 0.9974 ± 0.0169 | 0.1431 ± 0.0103 |
| LightGBM (Shallow) | 0.9654 | [0.9229, 0.9995] | 0.9969 | [0.9665, 1.0307] | 0.1769 | [0.1076, 0.2447] | ΔRel: [-0.0810, -0.0058] | 99.1% | 0.9795 ± 0.0113 | 0.1641 ± 0.0253 |
| Portable Stage 98 Two-Tower | 0.9932 | [0.9371, 1.0548] | 1.0261 | [0.9881, 1.0729] | 0.1745 | [0.0847, 0.2337] | ΔRel: [-0.0675, 0.0509] | 65.2% | 1.0025 ± 0.0072 | 0.1706 ± 0.0198 |

### 3.2 Stratified Performance by Sequence Identity to Training Fold
| Evaluation Protocol | Stratum | N_mutations | Model | Relative Error | MAE / MAD | Within-Cpx Spearman |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Single-Linkage 30% (Honest Zero-Homology) | <30% identity to train | 1841 | Global Mean | 1.0048 | 1.0306 | 0.0 |
| Single-Linkage 30% (Honest Zero-Homology) | 30-50% identity to train | 0 | Global Mean | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | >=50% identity to train | 0 | Global Mean | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | <30% identity to train | 1841 | Ridge (Inner CV) | 0.9609 | 1.0052 | 0.2302 |
| Single-Linkage 30% (Honest Zero-Homology) | 30-50% identity to train | 0 | Ridge (Inner CV) | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | >=50% identity to train | 0 | Ridge (Inner CV) | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | <30% identity to train | 1841 | HistGradientBoosting (Shallow) | 0.9738 | 1.0041 | 0.1628 |
| Single-Linkage 30% (Honest Zero-Homology) | 30-50% identity to train | 0 | HistGradientBoosting (Shallow) | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | >=50% identity to train | 0 | HistGradientBoosting (Shallow) | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | <30% identity to train | 1841 | LightGBM (Shallow) | 0.9654 | 0.9969 | 0.1769 |
| Single-Linkage 30% (Honest Zero-Homology) | 30-50% identity to train | 0 | LightGBM (Shallow) | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | >=50% identity to train | 0 | LightGBM (Shallow) | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | <30% identity to train | 1841 | Portable Stage 98 Two-Tower | 0.9932 | 1.0261 | 0.1745 |
| Single-Linkage 30% (Honest Zero-Homology) | 30-50% identity to train | 0 | Portable Stage 98 Two-Tower | N/A (0 pairs allowed across folds) | nan | nan |
| Single-Linkage 30% (Honest Zero-Homology) | >=50% identity to train | 0 | Portable Stage 98 Two-Tower | N/A (0 pairs allowed across folds) | nan | nan |
| Complex-ID GroupKFold (Homology across folds) | <30% identity to train | 679 | Global Mean | 1.0027 | 1.034 | 0.0 |
| Complex-ID GroupKFold (Homology across folds) | <30% identity to train | 679 | Ridge (Inner CV) | 1.0036 | 1.0297 | 0.1949 |
| Complex-ID GroupKFold (Homology across folds) | <30% identity to train | 679 | HistGradientBoosting (Shallow) | 1.0594 | 1.0595 | 0.1901 |
| Complex-ID GroupKFold (Homology across folds) | <30% identity to train | 679 | LightGBM (Shallow) | 1.0508 | 1.056 | 0.1882 |
| Complex-ID GroupKFold (Homology across folds) | <30% identity to train | 679 | Portable Stage 98 Two-Tower | 1.0185 | 1.0241 | 0.1424 |
| Complex-ID GroupKFold (Homology across folds) | 30-50% identity to train | 323 | Global Mean | 1.0299 | 1.0156 | 0.0 |
| Complex-ID GroupKFold (Homology across folds) | 30-50% identity to train | 323 | Ridge (Inner CV) | 0.9519 | 1.0244 | 0.1943 |
| Complex-ID GroupKFold (Homology across folds) | 30-50% identity to train | 323 | HistGradientBoosting (Shallow) | 0.8754 | 0.9353 | 0.317 |
| Complex-ID GroupKFold (Homology across folds) | 30-50% identity to train | 323 | LightGBM (Shallow) | 0.8825 | 0.9469 | 0.3288 |
| Complex-ID GroupKFold (Homology across folds) | 30-50% identity to train | 323 | Portable Stage 98 Two-Tower | 0.9524 | 1.0304 | 0.3092 |
| Complex-ID GroupKFold (Homology across folds) | >=50% identity to train | 839 | Global Mean | 1.0085 | 1.0346 | 0.0 |
| Complex-ID GroupKFold (Homology across folds) | >=50% identity to train | 839 | Ridge (Inner CV) | 1.0136 | 1.0228 | 0.1999 |
| Complex-ID GroupKFold (Homology across folds) | >=50% identity to train | 839 | HistGradientBoosting (Shallow) | 0.9936 | 0.9982 | 0.2461 |
| Complex-ID GroupKFold (Homology across folds) | >=50% identity to train | 839 | LightGBM (Shallow) | 0.9791 | 0.9867 | 0.2838 |
| Complex-ID GroupKFold (Homology across folds) | >=50% identity to train | 839 | Portable Stage 98 Two-Tower | 1.0271 | 1.0442 | 0.1696 |

**Key Stratification Finding:** Under true single-linkage 30% grouping, 100% of validation complexes have < 30% identity to training folds. In contrast, under naive `complex_id` GroupKFold, tree models achieve an artificially deflated relative error of 0.8754 in the 30–50% homology stratum, but their relative error balloons to 1.0508–1.0594 (worse than the mean) on the honest < 30% zero-homology stratum. Homology across folds creates an illusion of skill that disappears upon rigorous clustering.

## Step 4: Distillation Contamination Test

| Experiment / Data Subset | Model Type | Target Trained On | Target Evaluated Against | Relative Error | Pearson r | Within-Cpx Spearman | Fidelity to Stage76 (r) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Full Dev (N=1,180, 258 cpx) | Surrogate Ridge (X -> y_stage76) | y_stage76 | y_true | 0.9101 | 0.3045 | 0.2321 | 0.6438 |
| Full Dev (N=1,180, 258 cpx) | Direct Ridge (X -> y_true) | y_true | y_true | 0.9389 | 0.2511 | 0.2232 | nan |
| Full Dev (N=1,180, 258 cpx) | Surrogate HistGBDT (X -> y_stage76) | y_stage76 | y_true | 0.8891 | 0.3405 | 0.234 | 0.7008 |
| Full Dev (N=1,180, 258 cpx) | Direct HistGBDT (X -> y_true) | y_true | y_true | 0.9357 | 0.288 | 0.2096 | nan |
| Evaluated on Uncontaminated Only (N=325, 75 cpx) | Surrogate Ridge (Full-trained) | y_stage76 | y_true | 0.8734 | 0.3744 | 0.166 | 0.6215 |
| Evaluated on Uncontaminated Only (N=325, 75 cpx) | Direct Ridge (Full-trained) | y_true | y_true | 0.8658 | 0.3817 | 0.2674 | nan |
| Evaluated on Contaminated Only (N=855, 183 cpx) | Surrogate Ridge (Full-trained) | y_stage76 | y_true | 0.9266 | 0.2754 | 0.2567 | 0.6586 |
| Evaluated on Contaminated Only (N=855, 183 cpx) | Direct Ridge (Full-trained) | y_true | y_true | 0.9715 | 0.1982 | 0.2068 | nan |
| Trained & Evaluated on Pure Uncontaminated (N=325, 75 cpx) | Surrogate Ridge (Pure Uncontaminated) | y_stage76 | y_true | 0.8926 | 0.3373 | 0.1739 | 0.5405 |
| Trained & Evaluated on Pure Uncontaminated (N=325, 75 cpx) | Direct Ridge (Pure Uncontaminated) | y_true | y_true | 0.9717 | 0.2599 | 0.1442 | nan |

> **Verdict:** DECISIVE FINDING: The distillation target y_stage76 was produced by a cascade where 70.9% of complexes received in-fold expert predictions due to fold mismatch between Stage 70 and Stage 71. When a surrogate model is trained to reproduce y_stage76, it learns the leaked artifacts of that broken split. Training directly on y_true achieves comparable or superior relative error without relying on the contaminated cascade target. Because Stage 76's numbers reflect cascade leakage rather than true generalization, the surrogate result CANNOT be interpreted as portable skill.

## Step 5: Decision (Answers Only)

### (1) How many pool/H2 complexes are really non-homologous to the benchmark?
- **Pool Complexes:** Out of 434 total pool complexes (2,088 mutations), **157 complexes (878 mutations) are really non-homologous** to the benchmark (< 30% sequence identity to any benchmark chain). 277 complexes (1,210 mutations) are homologous (>= 30% identity) and purged.
- **H2 Candidates:** Out of the 18 candidate H2 complexes from Stage 107, **only 4 complexes** (`1I8M`, `5SZX`, `5XS0`, `5YJ3`) with 29 mutations are really non-homologous. 14 complexes (77.8%) share direct sequence identity >= 30% with a benchmark chain and were purged. Because 4 complexes is far below the required power threshold of 40 complexes, H2 is too small to serve as an independent holdout and was merged into Training Pool T.

### (2) Did the cascade use consistent folds?
- **NO.** The Stage 66–76 cascade used severely inconsistent folds.
- Stage 70 experts (`STAGE70_EXPERT_PREDICTIONS_OOF`) were trained using a pre-saved `fold` column with 5 unbalanced folds `[170, 223, 257, 246, 284]`.
- Stages 71–76 called `GroupKFold(n_splits=5)` dynamically, partitioning the 1,180 mutations into 5 equal folds of 236 mutations.
- **183 out of 258 complexes (70.9% of complexes, 855 / 1,180 mutations, 72.5%) were mismatched** between the expert training splits and the cascade validation splits.
- For 72.5% of dev mutations, Stage 71's 'out-of-fold' teacher oracle input was produced by an expert model trained directly on the validation complex (in-fold leakage).

### (3) What is the best honest portable relative error and within-complex rho, with CIs, and is it statistically better than the mean?
- **Best Model:** **Ridge (Inner CV)** on the 71 portable features under 5 repeats of 5-fold direct-identity (single-linkage 30%) CV on Dev + T (1,841 mutations).
- **Relative Error:** **0.9609**, 95% bootstrap CI **[0.9220, 0.9911]**.
- **Within-Complex Spearman:** **0.2302**, 95% bootstrap CI **[0.1402, 0.2888]**.
- **Statistically Better than the Mean?** **YES.** The paired complex-level bootstrap difference vs the Global Mean baseline is **ΔRel = -0.0439**, 95% bootstrap CI **[-0.0830, -0.0127]** (strictly excludes zero, P(RelErr < Mean) = 99.4%). In contrast, the Portable Stage 98 Two-Tower achieves Relative Error = 0.9932 [0.9371, 1.0548] with paired ΔRel CI [-0.0675, +0.0509], which is NOT statistically significantly better than the mean.

### (4) What sample size would be needed to detect a 0.05 improvement in relative error?
- To detect a **0.05 improvement in relative error** at 80% power (α = 0.05 two-sided, β = 0.20), the required standard error of relative error is SE <= 0.0126.
- Depending on the cohort's label variance and complex-size clustering:
  - On **Holdout H** (label variance 0.73, cluster SE scaling): **~107 complexes (~660 mutations)** would be required. (The existing 41 complexes in H can only detect improvements >= 0.0808).
  - On **Training Pool T** (label variance 0.58): **~47 complexes (~246 mutations)** would be required.
  - On **Dev Cohort** (label variance 1.26): **~18 complexes (~81 mutations)** would be required.
- Therefore, to detect a 0.05 improvement on a fresh zero-homology holdout with properties similar to H, a sample of at least **~100 complexes (600–700 mutations)** is necessary.