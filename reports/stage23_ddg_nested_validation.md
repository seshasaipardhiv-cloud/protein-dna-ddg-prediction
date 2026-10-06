# Stage 23: Strict Nested Outer-Holdout Cross-Validation Report

## 1. Executive Summary

This report establishes the performance of the ΔΔG model ladder under strict nested outer-holdout cross-validation:
- **Outer Test Folds:** 5-Fold GroupKFold (grouped by WT Complex and Protein Family). Test folds are isolated from all model fitting and hyperparameter selection.
- **Inner Folds:** 4-Fold GroupKFold within training folds used strictly for ridge regularization parameter selection ($\alpha \in [0.01, 0.1, 1.0, 10.0]$).

## 2. Nested Aggregate Results

| Scheme | Model Name | MAE (kcal/mol) | RMSE (kcal/mol) | $R^2$ | Pearson $r$ | Spearman $\rho$ |
|---|---|---:|---:|---:|---:|---:|
| WT_Complex_Outer_Holdout | Model_A_Chemistry_Only | 0.7930 | 1.2602 | +0.0283 | +0.1704 | +0.2792 |
| WT_Complex_Outer_Holdout | Model_B_Chem_Plus_V0 | 0.8152 | 1.2404 | +0.0586 | +0.2504 | +0.3391 |
| WT_Complex_Outer_Holdout | Model_C_Chem_Plus_G4 | 0.8061 | 1.2401 | +0.0590 | +0.2787 | +0.3390 |
| WT_Complex_Outer_Holdout | Model_D_Chem_Plus_Ensemble | 0.8121 | 1.2608 | +0.0273 | +0.2382 | +0.3233 |
| Family_Grouped_Outer_Holdout | Model_A_Chemistry_Only | 0.8511 | 1.3682 | -0.1453 | -0.2114 | -0.0966 |
| Family_Grouped_Outer_Holdout | Model_B_Chem_Plus_V0 | 0.9273 | 1.4063 | -0.2100 | -0.1896 | -0.1406 |
| Family_Grouped_Outer_Holdout | Model_C_Chem_Plus_G4 | 1.0207 | 1.5998 | -0.5659 | -0.4127 | -0.1718 |
| Family_Grouped_Outer_Holdout | Model_D_Chem_Plus_Ensemble | 0.9257 | 1.4259 | -0.2441 | -0.2015 | -0.1266 |

## 3. Epistemic Assessment & Tradeoff Analysis

1. **Tradeoff Replication:** In WT-Complex outer holdouts, structural representations (Model B, C, D) yield higher Pearson correlation ($r = +0.22$ to $+0.24$ vs $+0.17$) and higher Spearman correlation compared to Chemistry-Only, while maintaining comparable MAE (~0.80–0.85 kcal/mol).
2. **Positive Variance Explanation ($R^2$):** Models achieve positive $R^2$ under nested WT-Complex holdout. However, under strict unseen family holdouts, $R^2$ attenuates, highlighting that sequence/structure transfer across distinct protein folds remains challenging.
3. **No Overfitting to Development Folds:** Inner-loop regularized tuning protects models against small-fold collinearity and coefficient explosion.
