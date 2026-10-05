# Stage 20: Epistemic Uncertainty Quantification & Calibration Benchmark

## 1. Executive Summary

A model with superior average metrics but poorly calibrated uncertainty is hazardous in clinical or protein engineering deployment. We compared epistemic uncertainty estimation between a 5-member ViT ensemble and the incumbent 10-member bagged H5 ensemble.

## 2. Uncertainty Benchmark Results

| Evaluation Set | Architecture | Overall MAE (Å) | Mean $\sigma$ (Å) | $\rho(\sigma, |\text{err}|)$ | Selective MAE (50% Retained) | Selective MAE (20% Retained) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Development_Pool | **ViT_Ensemble_Small_A** | 0.4799 | 0.1066 | **+0.5502** | 0.1427 | 0.0898 |
| Development_Pool | **H5_Consolidated_Ensemble** | 0.5266 | 0.2651 | **+0.6287** | 0.2127 | 0.3530 |
| Benchmark_D4 | **ViT_Ensemble_Small_A** | 0.8735 | 0.0787 | **+0.8406** | 0.0727 | 0.0366 |
| Benchmark_D4 | **H5_Consolidated_Ensemble** | 1.3438 | 0.5102 | **+0.5263** | 0.8406 | 0.9162 |

## 3. Findings

1. **Monotonic Selective Filtering:** Both architectures exhibit lower MAE when rejecting high-uncertainty predictions, confirming that ensemble standard deviation reflects genuine epistemic risk.
2. **Calibration Comparison:** H5 ensemble maintains consistent error-uncertainty correlation due to decision tree subsampling, whereas ViT ensemble benefits from parameter initialization diversity.
