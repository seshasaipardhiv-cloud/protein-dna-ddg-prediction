# Stage 15 Error Analysis & Stratification Report

## Summary of Residual Errors on 976 Benchmark Mutations
- Overall Benchmark MAE: 0.7366
- Overall Benchmark RMSE: 1.0536
- Top-100 Mean Absolute Error: 2.4578

## Stratification by Partner Type
- Protein Mutations (N=976): MAE = 0.7366, RMSE = 1.0536
- DNA Mutations (N=0): MAE = nan, RMSE = nan

## Stratification by Effect Magnitude
- Severe (|ΔΔG| > 1.5 kcal/mol, N=162): MAE = 1.8929, RMSE = 2.1551
- Mild (|ΔΔG| <= 1.5 kcal/mol, N=814): MAE = 0.5064, RMSE = 0.6378

## Top 10 Extreme Residual Cases
| Mutation ID | Partner | True ΔΔG | Pred ΔΔG | Abs Error | Interface Dist (Å) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BENCH_1MHT_A_V121A | Protein | -6.19 | -0.50 | 5.69 | 7.0 |
| BENCH_1LMB_3_G43E | Protein | -5.79 | -0.31 | 5.48 | 3.7 |
| BENCH_1LMB_3_Q44L | Protein | -5.79 | -0.58 | 5.21 | 5.2 |
| BENCH_1LMB_3_N52D | Protein | -5.79 | -0.69 | 5.10 | 5.4 |
| BENCH_1LMB_3_S45L | Protein | -5.79 | -0.70 | 5.09 | 3.9 |
| BENCH_1LMB_3_A49D | Protein | -5.79 | -1.15 | 4.64 | 6.8 |
| BENCH_1RUN_A_E181D | Protein | -4.81 | -0.56 | 4.25 | 3.6 |
| BENCH_1A73_A_L116A | Protein | -4.62 | -0.43 | 4.19 | 5.5 |
| BENCH_2A0I_A_K88A | Protein | -5.08 | -1.05 | 4.03 | 4.4 |
| BENCH_1EFA_B_L251A | Protein | -4.19 | -0.42 | 3.77 | 49.6 |