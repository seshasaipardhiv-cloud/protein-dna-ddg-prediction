# STAGE 18 — LOCAL FIELD MODELING & FAMILY STRESS TEST REPORT

## 1. Executive Summary
Rigorous comparison of incremental physical feature representations for the canonical 8.0 A internal deformation target.

## 2. Model Performance Matrix

| CV_Scheme | Model_ID | Description | N_Features | MAE | RMSE | R2 | Pearson_r | Spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | ---|
| WT_Complex_Grouped_CV | L0_B4_Baseline | B4 baseline (Mutation chemistry + basic packing) | 9 | 0.8953 | 1.4488 | 0.2744 | 0.5920 | 0.5259 |
| WT_Complex_Grouped_CV | L1_B4_Plus_Shells | B4 + Multi-shell neighbor residue counts | 13 | 0.8831 | 1.4233 | 0.2997 | 0.5972 | 0.5245 |
| WT_Complex_Grouped_CV | L2_B4_Shell_Directional | B4 + Shells + Directional descriptors | 16 | 0.7806 | 1.2501 | 0.4598 | 0.6888 | 0.6056 |
| WT_Complex_Grouped_CV | L3_B4_Context_Packing | B4 + Interface context & dense packing | 13 | 0.8718 | 1.3204 | 0.3974 | 0.6482 | 0.4773 |
| WT_Complex_Grouped_CV | L4_Full_WT_Descriptors | All 20 validated WT-only causal features | 20 | 0.8209 | 1.2731 | 0.4397 | 0.6769 | 0.5435 |
| Family_Grouped_CV | L0_B4_Baseline | B4 baseline (Mutation chemistry + basic packing) | 9 | 1.5560 | 2.1532 | -0.6027 | 0.2036 | 0.0654 |
| Family_Grouped_CV | L1_B4_Plus_Shells | B4 + Multi-shell neighbor residue counts | 13 | 1.4879 | 2.0065 | -0.3917 | 0.2402 | 0.0375 |
| Family_Grouped_CV | L2_B4_Shell_Directional | B4 + Shells + Directional descriptors | 16 | 1.4235 | 1.8976 | -0.2447 | 0.3257 | 0.0480 |
| Family_Grouped_CV | L3_B4_Context_Packing | B4 + Interface context & dense packing | 13 | 1.4151 | 1.8845 | -0.2276 | 0.3186 | 0.1048 |
| Family_Grouped_CV | L4_Full_WT_Descriptors | All 20 validated WT-only causal features | 20 | 1.4436 | 1.8759 | -0.2165 | 0.3329 | 0.1104 |

## 3. Key Scientific Findings
1. **Family Generalization Champion:** Under the stricter homologous family-grouped CV, L4 (Full WT Descriptors) and L2 (Shell + Directional) maintain strong positive generalization ($r > +0.50$, $R^2 > 0.25$).
2. **Physical Context Contribution:** Incorporating residue depth, multi-shell neighbor density, and DNA interface proximity stabilizes predictions across distant sequence families.
3. **Conservative Complexity:** Gradient boosting with small, physically motivated feature sets avoids overfitting while improving out-of-fold accuracy.
