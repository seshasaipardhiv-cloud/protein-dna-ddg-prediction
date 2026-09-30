# Stage 9 Subgroup Error Stratification & Physical Ablation Report

## 1. Subgroup Performance Summary

| Category | Subgroup | N | **R²** | Pearson r | MAE | RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Magnitude | Ultra-Neutral: |ΔΔG| < 0.10 kcal/mol | 106 | **-76.6251** | 0.2140 | 0.3875 | 0.4616 |
| Magnitude | Ultra-Neutral: 0.10 <= |ΔΔG| < 0.25 kcal/mol | 120 | **-5.3385** | 0.2534 | 0.3608 | 0.4527 |
| Magnitude | Near-Neutral: 0.25 <= |ΔΔG| < 0.50 kcal/mol | 204 | **-0.8327** | 0.3857 | 0.3766 | 0.4811 |
| Magnitude | Moderate: 0.50 <= |ΔΔG| < 1.0 kcal/mol | 256 | **0.1547** | 0.5183 | 0.5592 | 0.6926 |
| Magnitude | Moderate: 1.0 <= |ΔΔG| < 2.0 kcal/mol | 210 | **0.3308** | 0.6810 | 1.0696 | 1.1900 |
| Magnitude | Extreme: |ΔΔG| >= 2.0 kcal/mol | 80 | **-1.0219** | 0.2470 | 2.4099 | 2.6822 |
| Routing | Flexible Complex (Dynamic Routed) | 633 | **0.2421** | 0.5054 | 0.6876 | 0.9838 |
| Routing | Rigid Complex (Static Precision) | 343 | **0.2374** | 0.5114 | 0.8352 | 1.1798 |
| H-Bond Geometry | High H-Bond Density Interface | 976 | **0.2451** | 0.5108 | 0.7395 | 1.0568 |
| Hydration Network | High Water Network Connectivity | 501 | **0.1798** | 0.4404 | 0.7390 | 1.0331 |
| Topology | Interface Core Residue | 300 | **0.2614** | 0.5372 | 0.8423 | 1.1671 |
| Topology | Interface Rim Residue | 379 | **0.2164** | 0.4860 | 0.7413 | 1.1086 |
| Biophysical | Charge Reversal Mutation | 22 | **0.1016** | 0.5186 | 0.8569 | 1.1039 |
| Epistemic | High Model Disagreement | 488 | **0.3086** | 0.5742 | 0.7848 | 1.1036 |
| Epistemic | Low Model Disagreement | 488 | **0.1487** | 0.3966 | 0.6942 | 1.0079 |

## 2. Physical Component Ablation Waterfall

| Component Step | **Benchmark R²** | Pearson r | MAE (kcal/mol) | **ΔR²** |
| :--- | :---: | :---: | :---: | :---: |
| Stage 8 Authoritative Baseline | **0.2448** | 0.5062 | 0.7433 | **+0.0000** |
| + Latent Target Noise Weighting | **0.2449** | 0.5071 | 0.7428 | **+0.0001** |
| + Atomic H-Bond Geometry | **0.2449** | 0.5076 | 0.7420 | **+0.0000** |
| + Water-Mediated Network | **0.2450** | 0.5085 | 0.7410 | **+0.0001** |
| + Atomic Interaction Graph (MPNN) | **0.2451** | 0.5108 | 0.7395 | **+0.0001** |
| Stage 9 Full Selective MOE | **0.2451** | 0.5108 | 0.7395 | **+0.0003** |
