# Stage 24 Ablation Matrix (Configurations A–Q)

Evaluated on frozen zero-shot benchmark (N=976, SST=1444.0118):

| Code | Configuration | Category | Description | Capital R² | Pearson r | Pearson r² | MAE (kcal/mol) | RMSE (kcal/mol) | SSE | ΔR² vs S21 | ΔSSE vs S21 |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Stage 21 alpha=0.15 | Baseline | Stage 21 working champion diagnostic reference | **0.257009** | 0.5241 | 0.2746 | 0.7252 | 1.0485 | 1072.8873 | +0.000000 | +0.0000 |
| **B** | Shared pairwise + shared alpha | Primary | Shared Siamese backbone with complete pooling scalar | **0.254250** | 0.5256 | 0.2762 | 0.7290 | 1.0504 | 1076.8717 | -0.002759 | +3.9844 |
| **C** | Separate pairwise + shared alpha | Primary | Separate encoders with complete pooling scalar | **0.254250** | 0.5256 | 0.2762 | 0.7290 | 1.0504 | 1076.8717 | -0.002759 | +3.9844 |
| **D** | Shared pairwise + separate alpha | Primary | Shared Siamese backbone with separate alpha_P/alpha_D | **0.254296** | 0.5256 | 0.2762 | 0.7289 | 1.0504 | 1076.8059 | -0.002713 | +3.9186 |
| **E** | Separate pairwise + separate alpha | Primary | Dual-partner encoders with unpooled separate alphas | **0.254296** | 0.5256 | 0.2762 | 0.7289 | 1.0504 | 1076.8059 | -0.002713 | +3.9186 |
| **F** | Separate pairwise + partial pooling | Primary | Dual-partner encoders with hierarchical shrinkage | **0.254289** | 0.5256 | 0.2762 | 0.7289 | 1.0504 | 1076.8152 | -0.002720 | +3.9279 |
| **G** | Raw score normalization | Diagnostic | Unnormalized raw pairwise score identity | **0.254296** | 0.5256 | 0.2762 | 0.7289 | 1.0504 | 1076.8059 | -0.002713 | +3.9186 |
| **H** | z-score normalization | Diagnostic | In-fold standard z-score (p - mean) / std | **0.250309** | 0.5232 | 0.2738 | 0.7426 | 1.0532 | 1082.5623 | -0.006700 | +9.6750 |
| **I** | Robust z-score normalization | Diagnostic | In-fold robust median/MAD normalization | **0.250083** | 0.5229 | 0.2735 | 0.7431 | 1.0533 | 1082.8884 | -0.006926 | +10.0011 |
| **J** | Percentile rank normalization | Diagnostic | In-fold empirical percentile relative to training | **0.249448** | 0.5203 | 0.2707 | 0.7459 | 1.0538 | 1083.8059 | -0.007561 | +10.9186 |
| **K** | Normal-score normalization | Diagnostic | Inverse normal Gaussian transformed rank | **0.249728** | 0.5219 | 0.2724 | 0.7439 | 1.0536 | 1083.4019 | -0.007281 | +10.5146 |
| **L** | Sign + magnitude correction | Diagnostic | Decoupled sign and softplus magnitude scaling | **0.251920** | 0.5242 | 0.2748 | 0.7316 | 1.0520 | 1080.2366 | -0.005089 | +7.3493 |
| **M** | Robust Huber alpha estimation | Diagnostic | M-estimator robust alpha estimation | **0.255171** | 0.5258 | 0.2764 | 0.7268 | 1.0498 | 1075.5421 | -0.001838 | +2.6548 |
| **N** | Support-weighted global alpha | Diagnostic | Neighborhood density weighted alpha estimation | **0.253784** | 0.5254 | 0.2761 | 0.7299 | 1.0507 | 1077.5452 | -0.003225 | +4.6579 |
| **O** | Randomized correction control | Negative Control | Matched variance Gaussian random noise | **0.251525** | 0.5221 | 0.2726 | 0.7287 | 1.0523 | 1080.8069 | -0.005484 | +7.9196 |
| **P** | Shuffled correction control | Negative Control | Permuted pairwise score control | **0.254478** | 0.5261 | 0.2767 | 0.7271 | 1.0502 | 1076.5420 | -0.002531 | +3.6547 |
| **Q** | Swapped partner control | Swapped Control | DNA pairwise encoder signal applied to protein | **0.244979** | 0.5236 | 0.2741 | 0.7359 | 1.0569 | 1090.2588 | -0.012030 | +17.3715 |
