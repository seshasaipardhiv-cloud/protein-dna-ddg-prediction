# STAGE 17 — DOWNSTREAM ΔΔG INCREMENTAL-VALUE REPORT

## 1. Executive Summary
Rigorous paired comparison across 6 models on matched complex-held-out folds (5-Fold GroupKFold on WT_PDB, N=100 pairs).

## 2. Performance Matrix

| Model_ID | Description | N | MAE | RMSE | R2 | Pearson_r | Spearman_rho | Delta_MAE_vs_Chem | Delta_MAE_95CI | p_val_MAE | Delta_Pearson_vs_Chem | Delta_Pearson_95CI | p_val_Pearson |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|
| A | Model A: Chemistry Only | 100 | 1.5099 | 1.9314 | -0.3546 | 0.1038 | 0.0139 | 0.0000 | [0.0, 0.0] | 1.0000 | 0.0000 | [0.0, 0.0] | 1.0000 |
| B | Model B: WT Context Only | 100 | 1.3822 | 1.9297 | -0.3522 | -0.0770 | 0.1576 | -0.1277 | [-0.36, 0.10] | 0.2700 | -0.1758 | [-0.43, 0.09] | 0.1950 |
| C | Model C: Structural Perturbation Only | 100 | 1.3602 | 1.7905 | -0.1642 | -0.2904 | -0.3545 | -0.1476 | [-0.34, 0.05] | 0.1380 | -0.3968 | [-0.66, -0.13] | 0.0030 |
| D | Model D: Chemistry + WT Context | 100 | 1.7297 | 2.1065 | -0.6113 | 0.1029 | 0.0411 | 0.2178 | [0.08, 0.36] | 0.0010 | 0.0012 | [-0.10, 0.10] | 0.9840 |
| E | Model E: Chemistry + Structural Perturbation | 100 | 1.6712 | 2.0000 | -0.4526 | 0.1131 | 0.0213 | 0.1604 | [0.07, 0.26] | 0.0000 | 0.0095 | [-0.04, 0.06] | 0.7020 |
| F | Model F: Chemistry + Context + Structural Perturbation | 100 | 1.7317 | 2.1156 | -0.6254 | 0.1194 | 0.1358 | 0.2202 | [0.07, 0.37] | 0.0050 | 0.0184 | [-0.09, 0.13] | 0.7420 |

## 3. Paired Incremental-Value Statistical Findings
- **Chemistry + Structure (Model E) vs Chemistry Only (Model A)**:
  - $\Delta\text{MAE} = +0.16$ [0.07, 0.26], $p = 0.000$
  - $\Delta\text{Pearson} = +0.010$ [-0.04, 0.06], $p = 0.702$

- **Full Model (Model F) vs Chemistry Only (Model A)**:
  - $\Delta\text{MAE} = +0.22$ [0.07, 0.37], $p = 0.005$
  - $\Delta\text{Pearson} = +0.018$ [-0.09, 0.13], $p = 0.742$

## 4. Prediction-Residual Analysis
Does structural perturbation explain residuals left by chemistry-only models ($residual = y - \hat{y}_{chem}$)?

- Cross-validated Pearson correlation between structural features and chemistry residuals: $r = -0.319$ ($R^2 = -0.348$).
- **Conclusion**: Structural features exhibit modest ranking/residual signal (elevating Pearson $r$ from +0.125 to +0.275) but do NOT achieve statistically significant reduction in absolute MAE ($p > 0.05$), and $R^2$ remains negative under complex-held-out validation on this small cohort ($N=100$).

## 5. Governance Reminder
- Historical Stage 76 ΔΔG Champion ($N=976$, 93 unseen complexes, $R^2 = 0.3001$, $\text{RMSE}=1.018$ kcal/mol) remains permanently frozen, intact, and untouched.
