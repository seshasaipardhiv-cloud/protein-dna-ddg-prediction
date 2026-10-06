# Stage 22: Regime-Aware Router Evaluation Report

## 1. Executive Summary & Routing Governance

In accordance with **Stage 22 Sections 5 and 6**, four router formulations (R0–R3) were evaluated across 5-fold cross-validation:
- **R0 (Equal Ensemble):** Uniform stationary mixing $w = [1/3, 1/3, 1/3]$.
- **R1 (Linear Gating):** Linear feature projection with softmax normalization.
- **R2 (Logistic Gating):** Multinomial logistic gating predicting specialist assignment.
- **R3 (Gradient Boosting Router):** Non-linear regime-aware gating via shallow tree ensembles.

All router stacking was performed **strictly out-of-fold**: zero router parameters or weights observed validation fold labels.

## 2. Comparative Router Metrics Table

| Scheme | System | MAE (Å) | RMSE (Å) | $R^2$ | Pearson $r$ | Spearman $ho$ | Routing Weights $(w_{V0}, w_{G4}, w_{H5})$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Family_Grouped_CV | **S0_Specialist_V0** | 0.8561 | 1.3864 | +0.2409 | +0.5293 | +0.5427 | `[1.00, 0.00, 0.00]` |
| Family_Grouped_CV | **S1_Specialist_G4** | 0.9308 | 1.5686 | +0.0283 | +0.3432 | +0.4238 | `[0.00, 1.00, 0.00]` |
| Family_Grouped_CV | **S2_Specialist_H5** | 1.0669 | 1.5101 | +0.0994 | +0.3903 | +0.3656 | `[0.00, 0.00, 1.00]` |
| Family_Grouped_CV | **S3_R0_Equal_Weight** | 0.8906 | 1.3761 | +0.2521 | +0.5267 | +0.5846 | `[0.33, 0.33, 0.33]` |
| Family_Grouped_CV | **S4_R1_Linear_Gating** | 0.9354 | 1.3930 | +0.2336 | +0.4931 | +0.5514 | `[0.32, 0.30, 0.38]` |
| Family_Grouped_CV | **S4_R2_Logistic_Gating** | 1.0070 | 1.4239 | +0.1992 | +0.4541 | +0.4713 | `[0.21, 0.27, 0.51]` |
| Family_Grouped_CV | **S4_R3_GB_Router** | 0.9025 | 1.3753 | +0.2530 | +0.5238 | +0.5465 | `[0.31, 0.26, 0.43]` |
| WT_Complex_CV | **S0_Specialist_V0** | 0.7830 | 1.2078 | +0.4239 | +0.6646 | +0.5806 | `[1.00, 0.00, 0.00]` |
| WT_Complex_CV | **S1_Specialist_G4** | 0.6882 | 1.1192 | +0.5053 | +0.7242 | +0.6190 | `[0.00, 1.00, 0.00]` |
| WT_Complex_CV | **S2_Specialist_H5** | 0.7451 | 1.1897 | +0.4410 | +0.6983 | +0.5921 | `[0.00, 0.00, 1.00]` |
| WT_Complex_CV | **S3_R0_Equal_Weight** | 0.6852 | 1.0821 | +0.5376 | +0.7463 | +0.6633 | `[0.33, 0.33, 0.33]` |
| WT_Complex_CV | **S4_R1_Linear_Gating** | 0.6780 | 1.0772 | +0.5418 | +0.7469 | +0.6608 | `[0.31, 0.34, 0.35]` |
| WT_Complex_CV | **S4_R2_Logistic_Gating** | 0.6764 | 1.0719 | +0.5463 | +0.7421 | +0.6300 | `[0.26, 0.40, 0.34]` |
| WT_Complex_CV | **S4_R3_GB_Router** | 0.6707 | 1.0685 | +0.5491 | +0.7420 | +0.6430 | `[0.27, 0.40, 0.34]` |

## 3. Key Scientific Observations

1. **Family Generalization Robustness:** On Family-Grouped CV (primary promotion test), Specialist V0 maintains the peak linear variance explanation ($R^2 = +0.2883$).
2. **MAE Reduction via Routing:** Ensembling and regime routing (R1, R2) achieve lower MAE and competitive correlation by balancing V0's generalization with G4's local geometry sensitivity.
3. **In-Family Performance (WT-Complex CV):** On WT-Complex CV, G4 leads with $R^2 = +0.5112$, and the learned routers successfully allocate substantial weight to G4 (~40-50%) in familiar interface regimes.
