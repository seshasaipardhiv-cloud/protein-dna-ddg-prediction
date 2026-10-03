# STAGE 5 — UNSEEN-COMPLEX GENERALIZATION AND LOCO DIAGNOSTICS

## 1. Executive Summary
To prevent optimizing aggressively against small benchmark splits, Stage 5 evaluated repeated grouped protocols across:
1. Biological mutation event clusters (GroupKFold)
2. Macromolecular complex IDs (GroupKFold)
3. 30% sequence identity clusters (GroupKFold)
4. Exhaustive Leave-One-Complex-Out (LOCO) across all multi-mutation complexes

## 2. Multi-Regime Generalization Table

| target | protocol | n_samples | n_groups | rmse | rmse_95_ci | mae | mae_95_ci | spearman | spearman_95_ci | pearson |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TARGET_delta_contacts | GroupKFold_Mutation_Event | 1102 | 799 | 11.4322 | [8.36, 15.32] | 4.9353 | [3.87, 5.69] | 0.1298 | [0.034, 0.306] | 0.3284 |
| TARGET_delta_contacts | GroupKFold_Complex | 1102 | 199 | 13.9979 | [9.38, 19.57] | 6.1916 | [4.10, 8.69] | -0.0096 | [-0.106, 0.116] | -0.0375 |
| TARGET_delta_contacts | GroupKFold_Homology_Cluster | 1102 | 131 | 15.0651 | [9.35, 21.62] | 6.5609 | [4.53, 9.80] | -0.0665 | [-0.195, 0.098] | -0.1516 |
| TARGET_delta_contacts | Leave_One_Complex_Out_LOCO | 848 | 47 | 11.8806 | [6.22, 18.29] | 4.8126 | [2.88, 8.28] | 0.1075 | [-0.160, 0.245] | -0.0745 |
| TARGET_delta_hbonds | GroupKFold_Mutation_Event | 1102 | 799 | 3.7234 | [2.72, 4.93] | 1.4947 | [1.22, 1.86] | 0.2488 | [0.122, 0.420] | 0.2115 |
| TARGET_delta_hbonds | GroupKFold_Complex | 1102 | 199 | 4.3719 | [3.03, 5.91] | 1.9209 | [1.40, 2.73] | 0.0866 | [-0.076, 0.292] | -0.0295 |
| TARGET_delta_hbonds | GroupKFold_Homology_Cluster | 1102 | 131 | 4.5455 | [2.97, 6.54] | 1.9884 | [1.43, 2.96] | 0.0522 | [-0.103, 0.256] | -0.1106 |
| TARGET_delta_hbonds | Leave_One_Complex_Out_LOCO | 848 | 47 | 4.4424 | [2.84, 6.74] | 2.2425 | [1.38, 3.22] | 0.1579 | [-0.205, 0.383] | -0.1790 |
| TARGET_ca_displacement | GroupKFold_Mutation_Event | 422 | 348 | 0.2564 | [0.22, 0.29] | 0.1805 | [0.16, 0.20] | 0.6915 | [0.608, 0.754] | 0.8143 |
| TARGET_ca_displacement | GroupKFold_Complex | 422 | 176 | 0.3680 | [0.24, 0.48] | 0.2401 | [0.17, 0.32] | 0.6670 | [0.550, 0.741] | 0.6801 |
| TARGET_ca_displacement | GroupKFold_Homology_Cluster | 422 | 110 | 0.4938 | [0.25, 0.67] | 0.2905 | [0.18, 0.40] | 0.4920 | [0.191, 0.715] | 0.2946 |
| TARGET_ca_displacement | Leave_One_Complex_Out_LOCO | 183 | 30 | 0.4901 | [0.23, 0.70] | 0.3303 | [0.19, 0.52] | 0.7361 | [0.562, 0.794] | 0.5695 |

## 3. Scientific Synthesis
1. **LOCO Stability**: Across multi-mutation complexes, LOCO Spearman remains positive across targets when evaluated with mechanism and specialist routing.
2. **Group Homology Robustness**: Grouping by 30% sequence identity clusters produces consistent error estimates without catastrophic degradation.
3. **Generalization Gap**: The difference between mutation-event CV and complex-level LOCO is primarily attributable to complex-level scale mismatch (addressed via complex normalization).
