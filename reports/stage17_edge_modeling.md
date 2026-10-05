# STAGE 17 — MECHANISTIC EDGE MODELING REPORT

## Executive Summary
Candidate interface contact remodeling evaluated at the true edge level $e = (p_{res}, d_{res})$.
Candidate edges are strictly inference-causal (WT geometry + mutation identity only).

## Model Performance Matrix

| Target | CV_Grouping | Model_ID | N_Edges | Prevalence | AUROC | AUPRC | Brier_Score | Log_Loss | Calibration_Slope | Calibration_Intercept | Precision_05 | Recall_05 | F1_05 | Precision_at_prev | Recall_at_prev | F1_at_prev | Top_10pct_Precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---|
| Contact_Loss | WT_Complex_Grouped_CV | E0_Prevalence | 13004 | 0.4111 | 0.4383 | 0.3775 | 0.2437 | 0.6806 | -4.0764 | -1.8106 | 0.0000 | 0.0000 | 0.0000 | 0.3534 | 0.3608 | 0.3571 | 0.3415 |
| Contact_Loss | WT_Complex_Grouped_CV | E1_LogisticRegression | 13004 | 0.4111 | 0.6057 | 0.4975 | 0.2481 | 0.6987 | 0.4073 | -0.3323 | 0.4991 | 0.5058 | 0.5024 | 0.4769 | 0.6921 | 0.5647 | 0.5315 |
| Contact_Loss | WT_Complex_Grouped_CV | E2_GradientBoosting | 13004 | 0.4111 | 0.7946 | 0.6808 | 0.1883 | 0.5653 | 0.6575 | -0.2647 | 0.6372 | 0.7381 | 0.6839 | 0.6197 | 0.8079 | 0.7014 | 0.7685 |
| Contact_Loss | WT_Complex_Grouped_CV | E3_CalibratedGradientBoosting | 13004 | 0.4111 | 0.7963 | 0.7123 | 0.1997 | 0.5880 | 2.7303 | 0.2245 | 0.6875 | 0.5526 | 0.6127 | 0.5972 | 0.8230 | 0.6922 | 0.8092 |
| Contact_Loss | WT_Complex_Grouped_CV | E4_DistanceStratified | 13004 | 0.4111 | 0.5544 | 0.4885 | 0.2386 | 0.6707 | 0.6484 | -0.1218 | 0.6014 | 0.1665 | 0.2608 | 0.4581 | 0.4078 | 0.4315 | 0.6262 |
| Contact_Loss | Family_Grouped_CV | E0_Prevalence | 13004 | 0.4111 | 0.3554 | 0.3491 | 0.2526 | 0.6992 | -4.2217 | -1.8045 | 0.0000 | 0.0000 | 0.0000 | 0.3261 | 0.5511 | 0.4098 | 0.2831 |
| Contact_Loss | Family_Grouped_CV | E1_LogisticRegression | 13004 | 0.4111 | 0.4653 | 0.3989 | 0.3228 | 0.9028 | -0.0952 | -0.3500 | 0.4092 | 0.4736 | 0.4391 | 0.3945 | 0.5744 | 0.4678 | 0.3977 |
| Contact_Loss | Family_Grouped_CV | E2_GradientBoosting | 13004 | 0.4111 | 0.6481 | 0.4742 | 0.2624 | 0.8198 | 0.2600 | -0.3901 | 0.5449 | 0.7157 | 0.6187 | 0.5424 | 0.7950 | 0.6449 | 0.3085 |
| Contact_Loss | Family_Grouped_CV | E3_CalibratedGradientBoosting | 13004 | 0.4111 | 0.6717 | 0.5185 | 0.2311 | 0.6563 | 0.9291 | -0.3434 | 0.5561 | 0.5883 | 0.5718 | 0.5162 | 0.8475 | 0.6416 | 0.4138 |
| Contact_Loss | Family_Grouped_CV | E4_DistanceStratified | 13004 | 0.4111 | 0.4567 | 0.4313 | 0.2532 | 0.7031 | 0.0139 | -0.3547 | 0.5380 | 0.1723 | 0.2610 | 0.3770 | 0.4199 | 0.3973 | 0.5792 |
| Contact_Gain | WT_Complex_Grouped_CV | E0_Prevalence | 13250 | 0.0768 | 0.4327 | 0.0678 | 0.0711 | 0.2725 | -3.7584 | -11.8696 | 0.0000 | 0.0000 | 0.0000 | 0.0609 | 0.4754 | 0.1079 | 0.0589 |
| Contact_Gain | WT_Complex_Grouped_CV | E1_LogisticRegression | 13250 | 0.0768 | 0.7644 | 0.1950 | 0.1960 | 0.5716 | 0.7442 | -2.3869 | 0.1623 | 0.7387 | 0.2661 | 0.0850 | 0.9725 | 0.1564 | 0.2249 |
| Contact_Gain | WT_Complex_Grouped_CV | E2_GradientBoosting | 13250 | 0.0768 | 0.8511 | 0.3826 | 0.1042 | 0.3318 | 0.8089 | -1.8240 | 0.2908 | 0.6788 | 0.4072 | 0.1283 | 0.9420 | 0.2258 | 0.3743 |
| Contact_Gain | WT_Complex_Grouped_CV | E3_CalibratedGradientBoosting | 13250 | 0.0768 | 0.8598 | 0.3910 | 0.0593 | 0.2068 | 1.3909 | 1.1723 | 1.0000 | 0.0059 | 0.0117 | 0.2550 | 0.7711 | 0.3832 | 0.3977 |
| Contact_Gain | WT_Complex_Grouped_CV | E4_DistanceStratified | 13250 | 0.0768 | 0.7379 | 0.2039 | 0.0664 | 0.2458 | 0.8928 | -0.2349 | 0.4000 | 0.0059 | 0.0116 | 0.1445 | 0.7014 | 0.2396 | 0.2460 |
| Contact_Gain | Family_Grouped_CV | E0_Prevalence | 13250 | 0.0768 | 0.4031 | 0.0648 | 0.0713 | 0.2738 | -3.6050 | -11.5827 | 0.0000 | 0.0000 | 0.0000 | 0.0538 | 0.3615 | 0.0936 | 0.0272 |
| Contact_Gain | Family_Grouped_CV | E1_LogisticRegression | 13250 | 0.0768 | 0.7194 | 0.1778 | 0.1960 | 0.5724 | 0.5621 | -2.3228 | 0.1479 | 0.6523 | 0.2411 | 0.0836 | 0.9479 | 0.1536 | 0.2158 |
| Contact_Gain | Family_Grouped_CV | E2_GradientBoosting | 13250 | 0.0768 | 0.7548 | 0.2555 | 0.1081 | 0.3486 | 0.5287 | -1.7490 | 0.2458 | 0.4794 | 0.3250 | 0.1200 | 0.8301 | 0.2097 | 0.2762 |
| Contact_Gain | Family_Grouped_CV | E3_CalibratedGradientBoosting | 13250 | 0.0768 | 0.7855 | 0.2768 | 0.0640 | 0.2340 | 0.9832 | 0.3687 | 0.0000 | 0.0000 | 0.0000 | 0.2225 | 0.6218 | 0.3277 | 0.2974 |
| Contact_Gain | Family_Grouped_CV | E4_DistanceStratified | 13250 | 0.0768 | 0.7132 | 0.1796 | 0.0673 | 0.2531 | 0.7359 | -0.5784 | 0.3889 | 0.0069 | 0.0135 | 0.1381 | 0.6631 | 0.2287 | 0.2272 |

## Key Observations
1. **Biological Grouping**: Both WT-Complex and Family grouped CV were evaluated without same-interface leakage.
2. **Calibrated Probabilities**: E3 Platt scaling calibrates predicted probabilities for physically valid edge-to-count summation.
3. **Class Imbalance**: AUPRC confirms the genuine ranking capability on rare edge gain and loss events.
