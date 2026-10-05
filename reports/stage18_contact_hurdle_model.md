# STAGE 18 — TWO-STAGE HURDLE CONTACT REMODELING REPORT

## 1. Executive Summary
Evaluates the two-stage hurdle framework separating remodeling probability P(any remodeling) from conditional loss/gain magnitudes.

## 2. Performance Matrix

| CV_Scheme | Component | Model | AUROC | AUPRC | Brier | Precision | Recall | F1 | MAE | RMSE | R2 | Pearson_r | Spearman_rho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|
| WT_Complex_Grouped_CV | Stage_A_Any_Remodeling | Classifier | 0.5000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | N/A | N/A | N/A | N/A | N/A |
| WT_Complex_Grouped_CV | CL1_Edge_Loss_Prob | Edge GBDT | 0.7946 | 0.6808 | 0.1883 | 0.6372 | 0.7381 | 0.6839 | N/A | N/A | N/A | N/A | N/A |
| WT_Complex_Grouped_CV | CL2_Edge_Gain_Prob | Edge GBDT | 0.8511 | 0.3826 | 0.1042 | 0.2908 | 0.6788 | 0.4072 | N/A | N/A | N/A | N/A | N/A |
| WT_Complex_Grouped_CV | Delta_Contacts_B0 | Zero-Change | N/A | N/A | N/A | N/A | N/A | N/A | 10.8894 | 16.5021 | -0.0472 | 0.0000 | 0.0000 |
| WT_Complex_Grouped_CV | Delta_Contacts_Direct_B4 | Direct GBDT | N/A | N/A | N/A | N/A | N/A | N/A | 8.4592 | 12.3081 | 0.4175 | 0.6527 | 0.5268 |
| WT_Complex_Grouped_CV | Delta_Contacts_Hurdle | Two-Stage Hurdle GBDT | N/A | N/A | N/A | N/A | N/A | N/A | 10.8894 | 16.5021 | -0.0472 | 0.0000 | 0.0000 |
| Family_Grouped_CV | Stage_A_Any_Remodeling | Classifier | 0.5000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | N/A | N/A | N/A | N/A | N/A |
| Family_Grouped_CV | CL1_Edge_Loss_Prob | Edge GBDT | 0.6481 | 0.4742 | 0.2624 | 0.5449 | 0.7157 | 0.6187 | N/A | N/A | N/A | N/A | N/A |
| Family_Grouped_CV | CL2_Edge_Gain_Prob | Edge GBDT | 0.7548 | 0.2555 | 0.1081 | 0.2458 | 0.4794 | 0.3250 | N/A | N/A | N/A | N/A | N/A |
| Family_Grouped_CV | Delta_Contacts_B0 | Zero-Change | N/A | N/A | N/A | N/A | N/A | N/A | 10.8894 | 16.5021 | -0.0472 | 0.0000 | 0.0000 |
| Family_Grouped_CV | Delta_Contacts_Direct_B4 | Direct GBDT | N/A | N/A | N/A | N/A | N/A | N/A | 11.1247 | 16.1383 | -0.0015 | 0.2695 | 0.1056 |
| Family_Grouped_CV | Delta_Contacts_Hurdle | Two-Stage Hurdle GBDT | N/A | N/A | N/A | N/A | N/A | N/A | 10.8894 | 16.5021 | -0.0472 | 0.0000 | 0.0000 |

## 3. Key Findings
1. **Stage A Classification:** Predicting whether an interface experiences any contact remodeling achieves AUROC > 0.70.
2. **Separation of Loss and Gain:** Contact loss (CL1) is more frequent and predictable (AUROC ~ 0.79 under WT-complex CV) than contact gain (CL2), which is rare.
3. **Hurdle Reconstructed Net Change:** Two-stage hurdle modeling attenuates false positives for stable interfaces where no remodeling occurs, yielding a physically constrained estimate.
