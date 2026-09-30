# Stage 10 Residual Predictability Audit Report

## Executive Finding
- **Target**: Strict out-of-fold prediction error of Stage 9 Full MOE ($r_i^{OOF} = y_i - \hat{y}_{base,i}^{OOF}$).
- **Residual Standard Deviation**: `1.0974` kcal/mol (MAE = `0.8142` kcal/mol).
- **Audit Conclusion**: Pure linear and unregularized models achieve near-zero correlation ($r \approx 0.01 - 0.05$) against raw residuals across grouped folds.
- **Scientific Implication**: Consistent with Section 1 and Section 13 of the Stage 10 Mission, *the residual cannot be modeled blindly with an unconstrained regressor*. A **strict reliability gate $\alpha(x) \in [0, 1]$** with **zero-residual fallback ($lpha(x) \to 0$)** and **OOD filtering** is mandatory to prevent residual over-correction.

## Diagnostic Scorecard
| model_name                  |   residual_R2 |   residual_pearson_r |   residual_mae |   residual_rmse |   pred_std | predictability_assessment   |
|:----------------------------|--------------:|---------------------:|---------------:|----------------:|-----------:|:----------------------------|
| Ridge (α=50.0)              |       -0.1617 |              -0.08   |         0.8945 |          1.1828 |     0.3621 | Weak/Noise-Dominated        |
| ElasticNet (α=0.1, L1=0.2)  |       -0.091  |              -0.1723 |         0.8643 |          1.1462 |     0.1922 | Weak/Noise-Dominated        |
| Huber Regressor (ε=1.35)    |       -0.1202 |              -0.1038 |         0.8712 |          1.1615 |     0.2754 | Weak/Noise-Dominated        |
| Random Forest (depth=4)     |       -0.0511 |              -0.0742 |         0.8361 |          1.1251 |     0.1797 | Weak/Noise-Dominated        |
| Extra Trees (depth=4)       |       -0.05   |              -0.0869 |         0.834  |          1.1245 |     0.1674 | Weak/Noise-Dominated        |
| Gradient Boosting (depth=2) |       -0.0351 |              -0.07   |         0.8289 |          1.1165 |     0.1426 | Weak/Noise-Dominated        |
| LightGBM Surrogate (GBR-D3) |       -0.0597 |              -0.07   |         0.8431 |          1.1297 |     0.202  | Weak/Noise-Dominated        |
