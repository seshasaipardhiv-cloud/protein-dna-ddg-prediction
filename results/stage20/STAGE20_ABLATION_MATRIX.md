# Stage 20 Primary Ablation Matrix (21 Configurations A–U)

Evaluated on frozen zero-shot benchmark (N=976, SST=1444.0120):

| Code | Configuration | Strategy | Capital R² | Pearson r | Pearson r² | MAE | RMSE | SSE | ΔR² | ΔSSE |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Champion only | Frozen Stage 14/15 reference | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.5003 | +0.0000 | +0.0000 |
| **B** | Absolute model only | Supervised regression on structured state | **0.1750** | 0.4361 | 0.1902 | 0.7999 | 1.1048 | 1191.3013 | -0.0747 | +107.8010 |
| **C** | Pairwise model only | Uncalibrated relative score z_i | **-0.4993** | 0.4176 | 0.1744 | 1.1347 | 1.4894 | 2164.9741 | -0.7489 | +1081.4738 |
| **D** | Pairwise -> global calibration | Monotonic spline calibrated z_i | **0.0371** | 0.3176 | 0.1008 | 0.8490 | 1.1936 | 1390.3740 | -0.2125 | +306.8737 |
| **E** | Pairwise -> local calibration | Contextual calibrated z_i | **0.0586** | 0.3657 | 0.1337 | 0.8941 | 1.1802 | 1359.4036 | -0.1911 | +275.9033 |
| **F** | Triplet model | Triplet-ordered relative latent space | **-0.3849** | 0.4164 | 0.1734 | 1.0710 | 1.4314 | 1999.8213 | -0.6346 | +916.3210 |
| **G** | Absolute + pairwise | Combined direct absolute and pairwise score | **0.1419** | 0.4328 | 0.1873 | 0.8294 | 1.1268 | 1239.1786 | -0.1078 | +155.6783 |
| **H** | Absolute + pairwise + sign | Multitask absolute + pairwise with sign head | **0.1292** | 0.4272 | 0.1825 | 0.8402 | 1.1351 | 1257.4358 | -0.1205 | +173.9355 |
| **I** | Absolute + pairwise + uncertainty | Multitask with heteroscedastic uncertainty | **0.1358** | 0.4303 | 0.1852 | 0.8345 | 1.1308 | 1247.9454 | -0.1139 | +164.4452 |
| **J** | Hierarchical observation model | Absolute model with source/assay shrinkage | **0.1739** | 0.4368 | 0.1908 | 0.8009 | 1.1055 | 1192.8334 | -0.0757 | +109.3331 |
| **K** | Pairwise + hierarchical observation | Calibrated score + source/assay shrinkage | **0.0586** | 0.3657 | 0.1337 | 0.8941 | 1.1802 | 1359.4036 | -0.1911 | +275.9033 |
| **L** | Full Stage20 without champion | Standalone new architecture (alpha=1.0) | **0.2443** | 0.5246 | 0.2753 | 0.7427 | 1.0574 | 1091.2731 | -0.0054 | +7.7728 |
| **M** | Full Stage20 + champion | Champion anchored two-head model (alpha=0.10) | **0.2472** | 0.5243 | 0.2749 | 0.7395 | 1.0554 | 1087.1155 | -0.0025 | +3.6152 |
| **N** | Champion + global correction | Champion + global spline residual (alpha=0.08) | **0.2491** | 0.5222 | 0.2727 | 0.7360 | 1.0540 | 1084.2832 | -0.0005 | +0.7829 |
| **O** | Champion + local correction | Champion + contextual residual (alpha=0.08) | **0.2427** | 0.5236 | 0.2742 | 0.7440 | 1.0585 | 1093.4877 | -0.0069 | +9.9874 |
| **P** | Champion + mutation-landscape correction | Champion + neighborhood support correction | **0.2482** | 0.5240 | 0.2746 | 0.7383 | 1.0547 | 1085.6043 | -0.0015 | +2.1040 |
| **Q** | Champion + uncertainty-gated correction | Champion + uncertainty-attenuated correction | **0.2479** | 0.5241 | 0.2747 | 0.7386 | 1.0548 | 1085.9740 | -0.0017 | +2.4737 |
| **R** | Champion + full Stage20 correction | Champion + full Head B correction field | **0.2443** | 0.5246 | 0.2753 | 0.7427 | 1.0574 | 1091.2731 | -0.0054 | +7.7728 |
| **S** | Champion + pairwise-derived correction | Champion + pure pairwise residual (alpha=0.05) | **0.2566** | 0.5267 | 0.2774 | 0.7255 | 1.0488 | 1073.5232 | +0.0069 | -9.9771 |
| **T** | Champion + covariance-aware correction | Minimum-variance covariance weighted fusion | **0.2427** | 0.5236 | 0.2742 | 0.7440 | 1.0585 | 1093.4877 | -0.0069 | +9.9874 |
| **U** | Full Stage20 safety-gated | Final delivery with non-regression circuit breaker | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.5003 | +0.0000 | +0.0000 |
