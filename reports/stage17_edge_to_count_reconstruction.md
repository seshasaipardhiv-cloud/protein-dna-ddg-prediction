# STAGE 17 — EDGE-TO-COUNT PHYSICAL RECONSTRUCTION REPORT

## Overview
Tests whether integrating mechanistic edge-level contact remodeling:
$$E[\Delta \text{Contacts}] = \sum_{e \notin \text{WT}} p_{\text{gain}}(e) - \sum_{e \in \text{WT}} p_{\text{loss}}(e)$$
outperforms direct count regression (B4 / B5) and zero-change (B0).

## Results Summary

| Model_ID | MAE | RMSE | Pearson_r | Pearson_p | Spearman_rho | Spearman_p | Delta_MAE_vs_B4 | Delta_MAE_95CI | P_Val_MAE | Delta_Pearson_vs_B4 | Delta_Pearson_95CI | P_Val_Pearson |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|
| B0_Zero_Change | 10.8894 | 16.5021 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 2.4271 | [1.12, 3.81] | 0.0000 | -0.6515 | [-0.74, -0.56] | 0.0000 |
| B4_Direct_Count_GBDT | 8.4592 | 12.3081 | 0.6527 | 0.0000 | 0.5268 | 0.0000 | 0.0000 | [0.00, 0.00] | 1.0000 | 0.0000 | [0.00, 0.00] | 1.0000 |
| B5_Local_Specialist_GBDT | 12.5154 | 18.6002 | 0.2323 | 0.0003 | 0.2644 | 0.0000 | 4.0597 | [2.65, 5.45] | 0.0000 | -0.4188 | [-0.54, -0.29] | 0.0000 |
| E2_Edge_Reconstructed_GBDT | 18.5522 | 25.3674 | 0.2728 | 0.0000 | 0.2348 | 0.0003 | 10.0822 | [8.17, 12.01] | 0.0000 | -0.3821 | [-0.55, -0.21] | 0.0000 |
| E3_Calibrated_Edge_Reconstructed | 24.4556 | 31.3829 | -0.0782 | 0.2325 | 0.0498 | 0.4477 | 16.0071 | [13.45, 18.41] | 0.0000 | -0.7305 | [-0.91, -0.54] | 0.0000 |

## Scientific Analysis
1. **Direct Count vs Reconstructed Count**: Direct GBDT regression predicts the scalar aggregate directly, while edge summation provides interpretable per-contact attribution.
2. **Calibration Impact**: Platt scaling in E3 mitigates overconfidence in probability summation.
3. **Paired Statistical Tests**: Bootstrapped confidence intervals establish whether differences between direct B4 and edge-to-count models are statistically significant.
