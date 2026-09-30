# Stage 22 Ablation Matrix (Configurations A–K)

Evaluated on frozen zero-shot benchmark (N=976, SST=1444.0120):

| Code | Configuration | Category | Description | Capital R² | Pearson r | Pearson r² | MAE | RMSE | SSE | ΔR² vs S21 | ΔSSE vs S21 |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Fixed alpha=0.15 | Primary | Stage 21 working champion reference | **0.257009** | 0.5241 | 0.2746 | 0.7252 | 1.0485 | 1072.8873 | +0.000000 | +0.0000 |
| **B** | Adaptive alpha only | Primary | Contextual alpha gate without orthogonal residual | **0.235929** | 0.4953 | 0.2453 | 0.7358 | 1.0632 | 1103.3284 | -0.021081 | +30.4410 |
| **C** | Adaptive alpha without shrinkage | Diagnostic | Contextual gate with relaxed shrinkage | **0.253342** | 0.5192 | 0.2696 | 0.7264 | 1.0510 | 1078.1829 | -0.003667 | +5.2955 |
| **D** | Adaptive alpha + shrinkage | Primary | Primary regularized adaptive alpha gate | **0.235929** | 0.4953 | 0.2453 | 0.7358 | 1.0632 | 1103.3284 | -0.021081 | +30.4410 |
| **E** | Adaptive alpha + pairwise consensus | Diagnostic | Two-stage reliability consensus model | **0.245235** | 0.5093 | 0.2594 | 0.7297 | 1.0567 | 1089.8903 | -0.011775 | +17.0029 |
| **F** | Adaptive alpha + support density | Diagnostic | Support-density weighted adaptive alpha | **0.241142** | 0.5025 | 0.2525 | 0.7326 | 1.0596 | 1095.8004 | -0.015868 | +22.9131 |
| **G** | Adaptive alpha + uncertainty | Diagnostic | Uncertainty-attenuated adaptive alpha | **0.238597** | 0.4990 | 0.2490 | 0.7342 | 1.0614 | 1099.4744 | -0.018412 | +26.5870 |
| **H** | Adaptive alpha + all validated reliability features | Primary | Full multi-feature reliability alpha gate | **0.235929** | 0.4953 | 0.2453 | 0.7358 | 1.0632 | 1103.3284 | -0.021081 | +30.4410 |
| **I** | H + orthogonal residual | Primary | Primary Focus Model (adaptive alpha + orthogonal residual) | **0.234835** | 0.4944 | 0.2444 | 0.7373 | 1.0640 | 1104.9077 | -0.022175 | +32.0204 |
| **J** | H + random residual | Negative Control | Negative control with matched random noise residual | **0.235813** | 0.4950 | 0.2450 | 0.7366 | 1.0633 | 1103.4955 | -0.021197 | +30.6082 |
| **K** | H + shuffled alpha | Negative Control | Negative control with shuffled adaptive alpha | **0.246752** | 0.5082 | 0.2583 | 0.7342 | 1.0557 | 1087.6989 | -0.010257 | +14.8115 |
