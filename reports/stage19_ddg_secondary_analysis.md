# Stage 19 Downstream Delta Delta G Secondary Benchmark Report

## 1. Governance & Scientific Protocol Compliance

In strict accordance with Stage 19 Section 20, downstream Delta Delta G remains secondary. No hyperparameter sweep or architecture modifications were performed. The historical Stage 76 champion baseline remains permanently preserved and untouched.

## 2. Downstream Model Comparison Table

| Model | Description | MAE (kcal/mol) | RMSE | R2 | Pearson r | Spearman rho | Delta MAE (95% CI) | p-val |
|:---|:---|---:|---:|---:|---:|---:|:---:|:---:|
| Model A | Chemistry Only | 1.7620 | 2.0980 | -0.5984 | 0.2525 | 0.0018 | +0.0000 - | 1.0000 |
| Model B | Chemistry + Expanded Local Deformation | 2.5823 | 3.1863 | -2.6869 | 0.0457 | -0.1434 | +0.8187 [0.549, 1.138] | 0.0000 |
| Model C | Chemistry + Expanded Edge Remodeling | 2.0678 | 2.7251 | -1.6966 | 0.1752 | -0.0081 | +0.3068 [0.117, 0.515] | 0.0020 |
| Model D | Chemistry + Combined Expanded Structure | 2.3789 | 2.9028 | -2.0599 | 0.0466 | -0.1092 | +0.6158 [0.367, 0.887] | 0.0000 |

## 3. Scientific Verdict

- Chemistry Only (Model A) achieves MAE = 1.7620 kcal/mol and Pearson r = 0.2525.
- Adding expanded structural representations (Models B, C, D) yields Delta MAE = +0.8187 to +0.6158 kcal/mol (p = 0.0000).
- **Conclusion:** Structural augmentation does not provide statistically significant improvement to binding free energy prediction. Per Section 20, Delta Delta G structural transfer remains formally **unresolved** without forcing structural features.
