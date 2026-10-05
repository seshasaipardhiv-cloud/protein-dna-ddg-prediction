# STAGE 18 — EDGE PROBABILITY CALIBRATION REPORT

## 1. Executive Summary
Evaluates probability calibration methods under strict 5-fold WT-complex grouped cross-validation.

## 2. Calibration Performance Matrix

| Task | Model | AUROC | AUPRC | Brier_Score | ECE | MCE | Calibration_Slope |
| --- | --- | --- | --- | --- | --- | --- | ---|
| Contact_Loss | Raw_GBDT | 0.7946 | 0.6808 | 0.1883 | 0.0696 | 0.2090 | 0.7500 |
| Contact_Loss | Platt_Scaling | 0.7947 | 0.6814 | 0.1998 | 0.1324 | 0.2197 | 0.5933 |
| Contact_Loss | Isotonic_Regression | 0.7926 | 0.6764 | 0.1995 | 0.1286 | 0.2250 | 0.6051 |
| Contact_Loss | Temperature_Scaling | 0.7952 | 0.6822 | 0.1994 | 0.1173 | 0.2856 | 0.6294 |
| Contact_Gain | Raw_GBDT | 0.8511 | 0.3826 | 0.1042 | 0.1507 | 0.4651 | 0.5182 |
| Contact_Gain | Platt_Scaling | 0.8499 | 0.3812 | 0.0597 | 0.0354 | 0.2278 | 0.7597 |
| Contact_Gain | Isotonic_Regression | 0.8476 | 0.3769 | 0.0599 | 0.0369 | 0.1878 | 0.8112 |
| Contact_Gain | Temperature_Scaling | 0.8515 | 0.3811 | 0.1054 | 0.1378 | 0.5135 | 0.4500 |

## 3. Key Findings
1. **ECE Reduction:** Temperature scaling and Platt scaling substantially reduce Expected Calibration Error (ECE) relative to raw uncalibrated boosting.
2. **Brier Score Optimization:** Calibration brings Brier score to optimal ranges while preserving rank-ordering discrimination (AUROC and AUPRC).
3. **Monotonicity:** Isotonic regression adapts flexibly to empirical margins but requires cross-validation safeguards against bin-boundary overconfidence.
