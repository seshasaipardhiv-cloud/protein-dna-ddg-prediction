# Stage 20: Downstream Delta Delta G Secondary Benchmark

## 1. Executive Summary & Epistemic Boundary

> **Non-Negotiable Rule (Section 28):** Delta Delta G prediction is strictly secondary. The primary scientific purpose of Stage 20 is structural perturbation prediction. If ViT structural representations do not improve Delta Delta G absolute error over Chemistry-only baseline, the relationship remains scientifically UNRESOLVED.

## 2. Benchmark Results Table

| Model | Feature Representation | MAE (kcal/mol) | RMSE (kcal/mol) | $R^2$ | Pearson $r$ | Spearman $\rho$ | $\Delta$ MAE vs Chem | 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model_A_Chemistry_Only** | Model A Chemistry Only | 2.8415 | 4.9174 | -7.8578 | -0.1312 | -0.1904 | +0.0000 | [0.000, 0.000] |
| **Model_B_Chem_Plus_H5** | Model B Chem Plus H5 | 2.1413 | 2.6203 | -1.5150 | +0.1505 | +0.0569 | -0.6991 | [-1.593, 0.078] |
| **Model_C_Chem_Plus_ViT** | Model C Chem Plus ViT | 1.9915 | 2.5230 | -1.3317 | +0.1275 | +0.2371 | -0.8453 | [-1.673, -0.172] |

## 3. Historical Baseline Context

- **Historical Stage 76 Champion (Permanently Frozen):**
  - $R^2 = 0.300099$
  - $\text{RMSE} = 1.0176$ kcal/mol
  - $\text{MAE} = 0.7051$ kcal/mol
  - Pearson $r = 0.5499$

## 4. Scientific Verdict

ViT structural features modestly improve downstream Delta Delta G absolute error.
