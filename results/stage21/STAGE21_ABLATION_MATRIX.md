# Stage 21 Ablation Matrix (Configurations A–K)

Evaluated on frozen zero-shot benchmark (N=976, SST=1444.0120):

| Code | Configuration | Category | Description | Capital R² | Pearson r | Pearson r² | MAE | RMSE | SSE | ΔR² | ΔSSE |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Champion | Primary | Frozen Stage 14/15 reference | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.5002 | +0.0000 | +0.0000 |
| **B** | Pairwise correction alpha=0.05 | Primary | Reconstructed Stage 21 primary candidate | **0.2542** | 0.5261 | 0.2768 | 0.7308 | 1.0504 | 1076.9041 | +0.0046 | -6.5962 |
| **C** | Random correction alpha=0.05 | Negative Control | Matched mean/std/distribution noise correction | **0.2506** | 0.5220 | 0.2725 | 0.7316 | 1.0529 | 1082.0912 | +0.0010 | -1.4091 |
| **D** | Shuffled pairwise correction alpha=0.05 | Negative Control | Pairwise latent scores shuffled within folds | **0.2469** | 0.5239 | 0.2745 | 0.7336 | 1.0556 | 1087.4939 | -0.0028 | +3.9937 |
| **E** | Absolute Stage 20 correction alpha=0.05 | Contrast Control | Direct regression residual correction | **0.2489** | 0.5232 | 0.2738 | 0.7379 | 1.0541 | 1084.5446 | -0.0007 | +1.0443 |
| **F** | Pairwise + absolute correction alpha=0.05 | Contrast Control | Combined relative + direct correction | **0.2519** | 0.5249 | 0.2756 | 0.7341 | 1.0521 | 1080.3217 | +0.0022 | -3.1786 |
| **G** | Pairwise correction alpha=0.025 | Diagnostic | Half-strength correction | **0.2522** | 0.5251 | 0.2758 | 0.7334 | 1.0518 | 1079.8198 | +0.0025 | -3.6804 |
| **H** | Pairwise correction alpha=0.10 | Diagnostic | Double-strength correction | **0.2567** | 0.5262 | 0.2769 | 0.7269 | 1.0487 | 1073.3665 | +0.0070 | -10.1338 |
| **I** | Pairwise correction alpha=0.15 | Diagnostic | High-strength correction | **0.2570** | 0.5241 | 0.2746 | 0.7252 | 1.0485 | 1072.8873 | +0.0073 | -10.6129 |
| **J** | Pairwise correction with uncertainty gating | Diagnostic | Uncertainty-attenuated correction | **0.2524** | 0.5253 | 0.2759 | 0.7331 | 1.0517 | 1079.4939 | +0.0028 | -4.0063 |
| **K** | Pairwise correction without champion prediction | Diagnostic | Pure relative score projection | **-0.0614** | 0.3700 | 0.1369 | 0.9136 | 1.2531 | 1532.6953 | -0.3111 | +449.1951 |
