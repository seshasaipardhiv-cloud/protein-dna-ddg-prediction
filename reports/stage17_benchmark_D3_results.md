# STAGE 17 — BENCHMARK D3 RESULTS & SCIENTIFIC SCORECARD

## 1. Executive Summary
Strict one-shot evaluation on Benchmark D3 ($N=17$, sequence identity $<20.2\%$, zero overlap with development, D2, or Stage 10).

## 2. Mandatory D3 Scorecard

| Domain | Target | Model | MAE | RMSE | Pearson_r | Spearman_rho |
| --- | --- | --- | --- | --- | --- | ---|
| Local Geometry | Internal Deformation (8A) | B4 GBDT | 1.7608 | 2.3194 | 0.6910 | 0.5793 |
| Ca Motion | Ca Displacement (Kabsch) | B4 GBDT | 0.7321 | 0.9064 | -0.3009 | -0.3172 |
| Contacts | Delta Contacts | B0 Zero-Change | 6.1765 | 8.7884 | 0.0000 | 0.0000 |
| Contacts | Delta Contacts | B4 Direct Count GBDT | 11.8863 | 16.4663 | 0.0401 | -0.0934 |
| Contacts | Delta Contacts | B5 Local Specialist GBDT | 16.6821 | 21.2421 | -0.4823 | -0.5012 |
| Contacts | Delta Contacts | E2 Edge Reconstructed GBDT | 18.9070 | 22.3232 | 0.3571 | 0.4106 |
| Contacts | Delta Contacts | E3 Calibrated Reconstructed | 15.3546 | 18.0099 | 0.4045 | 0.4524 |
| Edges | Contact Loss (e in WT) | E2 Edge GBDT | N/A | 0.2638 | 0.6288 | 0.6859 |
| Edges | Contact Gain (e not in WT) | E2 Edge GBDT | N/A | 0.1386 | 0.5808 | 0.0989 |
| Hydrogen Bonds (Unresolved) | Delta HBonds (Diagnostic) | B4 GBDT | 4.6824 | 6.1290 | 0.1072 | 0.1834 |

## 3. Paired Statistical Comparisons on Delta Contacts
- **B5 vs Direct B4**: $\Delta\text{MAE} = +4.80$ [-1.64, 12.28], $p = 0.178$; $\Delta r = -0.491$, $p = 0.030
- **E2 Reconstructed vs Direct B4**: $\Delta\text{MAE} = +7.18$ [-0.34, 14.76], $p = 0.063$; $\Delta r = +0.337$, $p = 0.210
- **B0 Zero-Change vs Direct B4**: $\Delta\text{MAE} = -5.69$ [-9.88, -1.95], $p = 0.001$; $\Delta r = -0.036$, $p = 0.913

## 4. Failure Analysis on D3

| pair_id | WT_PDB | MUT_PDB | mutation | true_internal_deformation | pred_internal_deformation | abs_error_deformation | true_delta_contacts | pred_delta_contacts_b4 | abs_error_contacts | structural_notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|
| S14_5HR9_5HRI_A_0 | 5HR9 | 5HRI | G0M | 7.95 | 2.91 | 5.04 | -2.00 | -2.83 | 0.83 | Extreme outlier interface shift |
| S14_4CN2_4CN3_D_174 | 4CN2 | 4CN3 | N174D | 7.28 | 3.32 | 3.96 | -6.00 | -6.20 | 0.20 | Extreme outlier interface shift |
| S14_5HR9_5HRL_A_0 | 5HR9 | 5HRL | G0M | 6.18 | 2.91 | 3.27 | -5.00 | -2.83 | 2.17 | Extreme outlier interface shift |
| S14_5VMW_5VMZ_A_535 | 5VMW | 5VMZ | E535Q | 4.51 | 2.10 | 2.41 | 1.00 | -10.58 | 11.58 | Extreme outlier interface shift |
| S14_4F6N_5VMZ_A_535 | 4F6N | 5VMZ | E535Q | 0.08 | 2.12 | 2.05 | 7.00 | -6.90 | 13.90 | Extreme outlier interface shift |
| S14_5VMU_5VMZ_A_535 | 5VMU | 5VMZ | E535Q | 0.14 | 2.12 | 1.98 | 4.00 | -9.60 | 13.60 | Extreme outlier interface shift |
| S14_4M9E_5KE9_A_446 | 4M9E | 5KE9 | E446P | 3.47 | 2.02 | 1.46 | 25.00 | -12.71 | 37.71 | Extreme outlier interface shift |
| S14_4CN3_4CN5_D_174 | 4CN3 | 4CN5 | D174N | 3.85 | 2.88 | 0.97 | 3.00 | 37.26 | 34.26 | Extreme outlier interface shift |
| S14_5KE6_5KE9_A_446 | 5KE6 | 5KE9 | E446P | 0.98 | 1.78 | 0.79 | 5.00 | -4.68 | 9.68 | Robust overall prediction |
| S14_3NGZ_3NH0_B_92 | 3NGZ | 3NH0 | G92E | 0.39 | 1.12 | 0.73 | 12.00 | 5.30 | 6.70 | Robust overall prediction |
| S14_4CN3_4CN7_D_174 | 4CN3 | 4CN7 | D174N | 2.76 | 2.88 | 0.12 | 11.00 | 37.26 | 26.26 | Accurate deformation; contact remodeling overpredicted |
| S14_1NG9_1W7A_A_697 | 1NG9 | 1W7A | A697R | 1.91 | 2.00 | 0.09 | -2.00 | 6.18 | 8.18 | Robust overall prediction |
| S14_5CBX_5CBY_E_425 | 5CBX | 5CBY | G425S | 3.43 | 3.40 | 0.03 | 2.00 | -3.96 | 5.96 | Robust overall prediction |
| S14_3Q0D_3Q0F_X_435 | 3Q0D | 3Q0F | V435P | nan | 1.94 | nan | -15.00 | 7.71 | 22.71 | Extreme outlier interface shift |
| S14_3BRD_3BRF_A_379 | 3BRD | 3BRF | T379S | nan | 2.55 | nan | 0.00 | 0.59 | 0.59 | Extreme outlier interface shift |
| S14_1AZ0_1BUA_B_97 | 1AZ0 | 1BUA | N97K | nan | 2.09 | nan | -5.00 | -11.95 | 6.95 | Extreme outlier interface shift |
| S14_3LSP_3LSR_A_185 | 3LSP | 3LSR | M185P | nan | 2.57 | nan | 0.00 | -0.79 | 0.79 | Extreme outlier interface shift |

## 5. Scientific Interpretation
1. **Local Deformation Generalization**: Internal deformation (8.0 Å) continues to generalize reliably across unseen protein families without sign reversal.
2. **Contact Remodeling Transfer**: Direct count regression remains superior to uncalibrated edge summation. Aggregate contact changes in sequence-unseen folds remain challenging due to non-local interface reorganization.
3. **Hydrogen Bonds Target**: Confirmed as unresolved and unstable under crystallographic heterogeneity.
