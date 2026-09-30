# Stage 23 Ablation Matrix (Configurations A–N)

Evaluated on frozen zero-shot benchmark (N=976, SST=1444.0118):

| Code | Configuration | Category | Description | Capital R² | Pearson r | Pearson r² | MAE (kcal/mol) | RMSE (kcal/mol) | SSE | ΔR² vs S21 | ΔSSE vs S21 |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Stage 14/15 Champion | Baseline | Official pre-pairwise champion reference | **0.249660** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.5003 | -0.007350 | +10.6130 |
| **B** | Stage 21 alpha=0.05 | Baseline | Stage 21 primary frozen baseline | **0.254228** | 0.5261 | 0.2768 | 0.7308 | 1.0504 | 1076.9041 | -0.002782 | +4.0168 |
| **C** | Stage 21 alpha=0.15 diagnostic | Historical | Stage 21 historical diagnostic reference | **0.257009** | 0.5241 | 0.2746 | 0.7252 | 1.0485 | 1072.8873 | +0.000000 | +0.0000 |
| **D** | OOF-optimal scalar alpha* | Primary | Continuous least-squares alpha on training OOF | **0.255910** | 0.5264 | 0.2771 | 0.7283 | 1.0492 | 1074.4744 | -0.001099 | +1.5871 |
| **E** | Foldwise-shrunk scalar alpha | Primary | Foldwise-regularized shrinkage scalar alpha | **0.256750** | 0.5261 | 0.2768 | 0.7267 | 1.0486 | 1073.2617 | -0.000259 | +0.3745 |
| **F** | Global monotonic spline | Nonlinear | Zero-anchored monotonic cubic spline g(p) | **0.252093** | 0.5245 | 0.2751 | 0.7341 | 1.0519 | 1079.9861 | -0.004916 | +7.0988 |
| **G** | Global isotonic correction | Nonlinear | Zero-anchored non-parametric isotonic step function | **0.251191** | 0.5213 | 0.2718 | 0.7350 | 1.0526 | 1081.2895 | -0.005819 | +8.4023 |
| **H** | Global piecewise linear correction | Nonlinear | Constrained piecewise linear with saturation bounds | **0.255910** | 0.5264 | 0.2771 | 0.7283 | 1.0492 | 1074.4744 | -0.001099 | +1.5871 |
| **I** | Global low-degree GAM | Nonlinear | Natural spline GAM with Ridge regularization | **0.251451** | 0.5207 | 0.2711 | 0.7350 | 1.0524 | 1080.9139 | -0.005559 | +8.0266 |
| **J** | 2D correction: pairwise + champion | Nonlinear | Bilinear 2D surface g(p, y_champ) | **0.232368** | 0.5131 | 0.2633 | 0.7455 | 1.0657 | 1108.4694 | -0.024641 | +35.5821 |
| **K** | Piecewise linear + orthogonal feature | Secondary | Best 1D nonlinear + orthogonal structural novelty | **0.254783** | 0.5174 | 0.2677 | 0.7327 | 1.0500 | 1076.1016 | -0.002226 | +3.2144 |
| **L** | Random correction control | Negative Control | Matched mean, variance, and range random noise | **0.250272** | 0.5201 | 0.2705 | 0.7293 | 1.0532 | 1082.6159 | -0.006737 | +9.7286 |
| **M** | Shuffled correction control | Negative Control | Decoupled permutation of piecewise correction | **0.250552** | 0.5199 | 0.2703 | 0.7298 | 1.0530 | 1082.2117 | -0.006457 | +9.3245 |
| **N** | Permuted pairwise signal control | Negative Control | Shuffled input pairwise signal p | **0.250552** | 0.5199 | 0.2703 | 0.7298 | 1.0530 | 1082.2117 | -0.006457 | +9.3245 |
