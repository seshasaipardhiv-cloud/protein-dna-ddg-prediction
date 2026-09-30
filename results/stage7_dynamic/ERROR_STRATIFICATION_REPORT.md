# Stage 7 Comprehensive Error Stratification Report (Section 36)

| Category | Stratum | N | **Zero-shot R²** | Pearson r | MAE | RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Magnitude | |ΔΔG| < 0.25 kcal/mol | 226 | **-10.5204** | 0.2136 | 0.3864 | 0.4611 |
| Magnitude | 0.25 <= |ΔΔG| < 0.5 kcal/mol | 204 | **-0.9426** | 0.4260 | 0.3965 | 0.4953 |
| Magnitude | 0.5 <= |ΔΔG| < 1.0 kcal/mol | 256 | **0.1262** | 0.5296 | 0.5568 | 0.7042 |
| Magnitude | 1.0 <= |ΔΔG| < 2.0 kcal/mol | 210 | **0.3049** | 0.6636 | 1.0860 | 1.2129 |
| Magnitude | |ΔΔG| >= 2.0 kcal/mol | 80 | **-1.0143** | 0.2205 | 2.4029 | 2.6771 |
| Biophysical | Charge Reversal | 22 | **0.0810** | 0.6028 | 0.9276 | 1.1165 |
| Biophysical | Non-Charge Reversal | 954 | **0.2358** | 0.5007 | 0.7449 | 1.0639 |
| Topology | Interface Residue | 679 | **0.2311** | 0.4974 | 0.7950 | 1.1414 |
| Topology | Non-Interface Residue | 297 | **0.2158** | 0.4814 | 0.6441 | 0.8661 |
| Epistemic | High Uncertainty | 488 | **0.2663** | 0.5591 | 0.7188 | 0.9732 |
| Epistemic | Low Uncertainty | 488 | **0.1492** | 0.3983 | 0.7793 | 1.1498 |
| Novelty | High Novelty | 488 | **0.2039** | 0.4606 | 0.7604 | 1.1402 |
| Novelty | Low Novelty | 488 | **0.2680** | 0.5436 | 0.7377 | 0.9844 |
| Flexibility | High Flexibility (RMSF >= med) | 490 | **0.3014** | 0.5783 | 0.7255 | 1.0523 |
| Flexibility | Low Flexibility (RMSF < med) | 486 | **0.1518** | 0.4094 | 0.7728 | 1.0780 |
