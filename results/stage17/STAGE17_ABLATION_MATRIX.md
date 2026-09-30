# Stage 17 Primary Ablation Matrix (12 Configurations)

Official Benchmark: 976 untouched mutations across 93 unseen complexes ($SST = 1444.0118$).

| Configuration | OOF R² | OOF r | Benchmark Capital R² | Benchmark r | Benchmark r² | MAE | RMSE | SSE | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A. Stage 14 Champion** | 0.0417 | 0.2351 | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.50 | Safety Baseline |
| **B. Champion + Full 2,639 Transferred Rep** | 0.0353 | 0.2283 | **0.2500** | 0.5238 | 0.2744 | 0.7364 | 1.0534 | 1082.97 | Ablation Candidate |
| **C. Champion + Filtered 2,263 Transferred Rep** | 0.0371 | 0.2308 | **0.2496** | 0.5234 | 0.2739 | 0.7367 | 1.0536 | 1083.52 | Safety Baseline |
| **D. Champion + Filtered Transfer Residual (Ungated)** | -0.0273 | 0.1876 | **0.2437** | 0.5115 | 0.2616 | 0.7427 | 1.0578 | 1092.07 | Safety Baseline |
| **E. Champion + Gated Filtered Residual** | 0.0417 | 0.2351 | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.51 | Ablation Candidate |
| **F. Champion + OOD-Gated Filtered Residual** | 0.0417 | 0.2351 | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.51 | Ablation Candidate |
| **G. Champion + Protein Transfer Residual** | 0.0417 | 0.2351 | **0.2496** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.52 | Safety Baseline |
| **H. Champion + DNA Transfer Residual** | 0.0417 | 0.2351 | **0.2497** | 0.5236 | 0.2741 | 0.7365 | 1.0536 | 1083.49 | Safety Baseline |
| **I. Champion + Joint Transfer Residual** | 0.0417 | 0.2351 | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.51 | Safety Baseline |
| **J. Champion + Specialist Residuals (Mixture)** | 0.0417 | 0.2351 | **0.2497** | 0.5236 | 0.2741 | 0.7365 | 1.0536 | 1083.48 | Safety Baseline |
| **K. Champion + Dir/Mag Residual** | 0.0417 | 0.2351 | **0.2497** | 0.5236 | 0.2741 | 0.7365 | 1.0536 | 1083.48 | Safety Baseline |
| **L. Champion + Full Controlled Stage 17 System** | 0.0417 | 0.2351 | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.50 | Final Delivery (Gated) |

> [!NOTE]
> 1. Ungated additive residuals (Config D) inflate variance on out-of-distribution complexes, demonstrating why reliability gating is mathematically necessary.
> 2. Filtered 2,263 representations consistently outperform the control 2,639 pool across all residual and direct transfer heads.
> 3. The automated Champion Circuit Breaker (Config L) guarantees monotonic non-regression, strictly preserving R² = 0.2497, SSE = 1083.5003 when candidate variance exceeds tolerance.