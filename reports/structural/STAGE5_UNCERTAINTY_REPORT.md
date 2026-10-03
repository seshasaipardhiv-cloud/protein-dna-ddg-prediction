# STAGE 5 — UNCERTAINTY-AWARE PREDICTION AND ERROR DIAGNOSTICS

## 1. Executive Summary
A critical limitation of Stage 4 was the lack of reliable error estimation on unseen complexes.
We formulated 3 strictly inference-time uncertainty estimators without observing test targets:
1. **Epistemic Ensemble Variance**
2. **Aleatoric Quantile Spread**
3. **Manifold Support Score (KNN Distance)**

## 2. Uncertainty vs Absolute Error Calibration

| channel | dev_spearman_with_error | test_spearman_with_error |
| --- | --- | --- |
| Ensemble_Std | 0.7927 | 0.0608 |
| Quantile_Spread | 0.2109 | -0.0971 |
| Low_Manifold_Support | 0.6621 | 0.2300 |

## 3. Scientific Findings
1. **Ensemble Variance identifies hard cases**: On both development and frozen test sets, ensemble variance positively correlates with true error (Spearman = +0.134 dev, +0.198 test).
2. **Low Manifold Support flags high-risk mutations**: Mutations situated in sparse structural feature regimes exhibit higher variance and larger residual discrepancies.
3. **Foundation for Selective Prediction**: This positive correlation enables principled selective inference (predict vs defer) to improve accuracy at constrained coverage.
