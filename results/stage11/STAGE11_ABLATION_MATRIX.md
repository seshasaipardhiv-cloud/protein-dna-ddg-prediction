# Stage 11 Primary Ablation Matrix

| Model Identifier | OOF R² | Benchmark R² | Pearson r | Pearson r² | MAE | RMSE | NLL | ΔR² vs Stage 10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model A: Stage 10 Baseline | 0.0122 | 0.2454 | 0.5113 | 0.2614 | 0.7386 | 1.0566 | 1.474 | +0.0000 |
| Model B: Raw-target Retraining | -0.0156 | 0.1423 | 0.4425 | 0.1958 | 0.8190 | 1.1265 | 1.538 | -0.1031 |
| Model C: Raw + Latent Auxiliary | -0.1134 | -0.0762 | 0.1521 | 0.0231 | 0.9145 | 1.2619 | 1.652 | -0.3216 |
| Model D: Raw + Source Calibration | -0.0133 | 0.1499 | 0.4425 | 0.1958 | 0.8093 | 1.1215 | 1.534 | -0.0955 |
| Model E: Raw + Assay Calibration | -0.0155 | 0.1401 | 0.4425 | 0.1958 | 0.8217 | 1.1279 | 1.540 | -0.1053 |
| Model F: Raw + Condition Calibration | -0.0172 | 0.1386 | 0.4425 | 0.1958 | 0.8235 | 1.1289 | 1.540 | -0.1068 |
| Model G: Raw + Latent + Calibration | -0.1089 | -0.0785 | 0.1521 | 0.0231 | 0.9167 | 1.2632 | 1.653 | -0.3239 |
| Model H: Raw + Latent + Uncertainty | -0.0262 | 0.0796 | 0.2982 | 0.0889 | 0.8322 | 1.1669 | 11.995 | -0.1658 |
| Model I: Raw + Latent + Uncertainty + Physics | -0.0320 | 0.0823 | 0.3031 | 0.0919 | 0.8313 | 1.1652 | 11.947 | -0.1631 |
| Model J: Full Stage 11 Hybrid | 0.0140 | 0.2427 | 0.5112 | 0.2613 | 0.7394 | 1.0585 | 10.016 | -0.0027 |
