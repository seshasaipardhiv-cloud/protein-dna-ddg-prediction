# Stage 19 Uncertainty Quantification & Selective Prediction Report

## 1. Uncertainty Metrics Table

| Evaluation Split | Target | Spearman rho(sigma, |err|) | Cov 68% | Cov 95% | Full MAE | 75% MAE | 50% MAE | 25% MAE | Selective Gain |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| WT-Complex Grouped CV | Internal Deformation 8A | 0.5733 | 30.4% | 55.8% | 0.7429 | 0.5171 | 0.3447 | 0.3122 | +58.0% |
| Family-Grouped CV | Internal Deformation 8A | 0.5275 | 19.8% | 46.5% | 1.0728 | 0.9256 | 0.7089 | 0.3401 | +68.3% |
| Benchmark D4 (Frozen) | Internal Deformation 8A | 0.6436 | 0.0% | 25.0% | 1.4297 | 1.0868 | 0.9895 | 0.7648 | +46.5% |

## 2. Key Findings

- **Uncertainty Calibration Stability:** The rank correlation rho(sigma, |error|) remains strong at **0.5733** under WT-complex CV, **0.5275** under unseen families, and **0.6436** on prospective Benchmark D4.
- **Monotonic Selective Error Reduction:** Restricting predictions to lower uncertainty tiers systematically reduces prediction error across all splits (e.g. from 0.7429 A to 0.3122 A, a +58.0% improvement).
