# Stage 19 Benchmark D4 Pre-Registration & Freezing Report

## 1. Governance & Protocol Compliance

In strict adherence to Stage 19 scientific governance, Benchmark D4 is constructed and cryptographically frozen **BEFORE** any model retraining or evaluation occurs. Benchmark D4 is an unexposed test set and will NEVER be used to select features, tune hyperparameters, calibrate models, or alter target definitions.

## 2. Benchmark D4 Cryptographic Hash

- **Manifest File:** `data/structural/frozen_benchmark_D4_manifest.csv`
- **SHA-256 Hash:** `4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c`
- **Sample Size:** N = 20 independent biological mutation events
- **Unique WT Complexes:** 20
- **Unique MUT Complexes:** 13

## 3. Structural Composition & Quality Tier Distribution

| Quality Tier | Count | Percentage |
|:---|:---:|:---:|
| GOLD | 20 | 100.0% |

## 4. Historical Frozen Benchmark Immutability

| Benchmark | Manifest | Expected SHA-256 | Verified SHA-256 | Status |
|:---|:---|:---|:---|:---:|
| Stage 10 | `frozen_benchmark_manifest_stage10.csv` | `51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f` | `51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f` | IMMUTABLE |
| Benchmark D2 | `frozen_benchmark_D2_manifest.csv` | `758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8` | `758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8` | IMMUTABLE |
| Benchmark D3 | `frozen_benchmark_D3_manifest.csv` | `8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28` | `8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28` | IMMUTABLE |
| Benchmark D4 | `frozen_benchmark_D4_manifest.csv` | N/A (Fresh) | `4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c` | FROZEN |

## 5. Frozen Evaluation Protocol

The following metrics are pre-registered for the prospective one-shot evaluation:
- **Internal Deformation (8 A):** MAE, RMSE, Pearson r, Spearman rho, R2
- **Contact Remodeling:** Delta Contacts MAE, RMSE, Pearson r, Spearman rho, Edge Loss AUROC/AUPRC, Edge Gain AUROC/AUPRC
- **Uncertainty Calibration:** Spearman rho(sigma, |error|), selective MAE
- **Model Comparison:** Old Frozen H5 (Stage 18) vs Expanded H5 (Stage 19)
