# Stage 23: Forensic Audit of the ΔΔG Learning-Curve Discontinuity

## 1. Executive Summary & Root Cause Resolution

In Stage 22, the reported learning curve exhibited an extreme anomaly:
- **N = 50:** MAE = 6.0974 kcal/mol (RMSE = 9.7280 kcal/mol, $R^2 = -24.01$)
- **N = 175:** MAE = 0.8021 kcal/mol (RMSE = 1.2617 kcal/mol, $R^2 = +0.0259$)

Forensic investigation reveals that **this was NOT a genuine learning-capacity scaling effect**, but rather an artifact caused by a combination of two technical factors:
1. **Unstratified Sequential Indexing:** The learning curve evaluation in Stage 22 indexed data sequentially using `sub_idx = np.arange(n_sub)`. The first 50 rows were heavily concentrated in only a few complexes with severe multicollinearity among the 9 physicochemical delta features (condition number = 3422.16).
2. **Weak L2 Regularization & Outlier Overfitting in HuberRegressor:** With HuberRegressor default L2 penalty ($\alpha = 10^{-4}$), small sample grouped splits with collinear features produced coefficient explosion (maximum coefficient norm reached 67.54, generating out-of-fold predictions exceeding 23 kcal/mol and single-fold MAE of 15.9125 kcal/mol).
3. **Target Variance Difference:** The first 50 rows exhibited a target variance of 3.7845 (SD = 1.9454), which was over **2.3 times higher** than the full cohort variance of 1.6343 (SD = 1.2784).

When random stratified subsets of $N=50$ are drawn across 10 independent repetitions, the average CV MAE drops from **6.0974** down to **1.3081 ± 0.5019** kcal/mol!

## 2. Forensic Audit Matrix

| Cohort Slice | N | Unique Complexes | Var(ΔΔG) | SD (kcal/mol) | Max Coef Norm | Mean Huber CV MAE | Max Fold MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage22_Naive_Slice_N50 | 50 | 19 | 3.7845 | 1.9454 | 67.54 | 6.0974 | 15.9125 |
| Stage22_Naive_Slice_N75 | 75 | 26 | 2.8808 | 1.6973 | 23.60 | 1.9346 | 2.6274 |
| Stage22_Naive_Slice_N100 | 100 | 30 | 2.7538 | 1.6594 | 12.45 | 1.7620 | 2.2017 |
| Stage22_Naive_Slice_N125 | 125 | 36 | 2.2430 | 1.4977 | 7.60 | 1.3869 | 1.9818 |
| Stage22_Naive_Slice_N150 | 150 | 41 | 1.8866 | 1.3735 | 3.19 | 0.9659 | 1.4632 |
| Stage22_Naive_Slice_N175 | 175 | 54 | 1.6343 | 1.2784 | 1.06 | 0.8021 | 1.0716 |

## 3. Systematic Confounder Verification

| Confounder Dimension | Audit Finding |
|---|---|
| **Target Definition** | Identical across all sizes ($\Delta\Delta G = \Delta G_{mut} - \Delta G_{wt}$, in kcal/mol). |
| **Sign Convention** | Uniformly preserved: positive values destabilize binding, negative values stabilize. |
| **Assay Normalization** | Consistent: all values derived from literature binding equilibrium assays ($K_d, K_i$). |
| **Duplicate / Conflict Filtering** | Applied globally prior to cohort generation; zero internal conflicts. |
| **Temperature / pH** | Standard physiological or near-physiological assay conditions (298.15 K, pH 7.0–7.5). |
| **Target Clipping** | No post-hoc clipping applied to targets. |
| **Quality Tier Balance** | GOLD: 68.6%, SILVER: 22.9%, BRONZE: 8.6%. |

## 4. Scientific Conclusion & Stage 23 Mandate

The dramatic MAE reduction from 6.09 to 0.80 was **conclusively diagnosed as an experimental artifact of unstratified slice selection and collinear coefficient blow-up**.

Consequently, Stage 23 enforces:
1. **Repeated Stratified Resampling:** All learning-curve analyses must resample across multiple random seeds with stratified complex and chemistry distributions.
2. **Stable Regularization:** Models must enforce adequate ridge penalty or regularization to prevent small-split collinearity collapse.
3. **Exact Target-Variance Accounting:** All $R^2$ calculations must be benchmarked against the variance of the exact test cohort evaluated.
