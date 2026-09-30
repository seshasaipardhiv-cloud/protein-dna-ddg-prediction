# Stage 10 Error Stratification & Failure Analysis Report

## 1. Subgroup Stratification Across 16+ Physical & Structural Regimes

| Category | Subgroup | N | Base R² | **Stage 10 R²** | **ΔR²** | Base MAE | **Stage 10 MAE** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Magnitude | Ultra-Neutral: |ΔΔG| < 0.10 kcal/mol | 106 | -76.6251 | **-75.6103** | **+1.0148** | 0.3875 | **0.3848** |
| Magnitude | Ultra-Neutral: 0.10 <= |ΔΔG| < 0.25 kcal/mol | 120 | -5.3385 | **-5.2577** | **+0.0808** | 0.3608 | **0.3582** |
| Magnitude | Near-Neutral: 0.25 <= |ΔΔG| < 0.50 kcal/mol | 204 | -0.8327 | **-0.8084** | **+0.0243** | 0.3766 | **0.3736** |
| Magnitude | Moderate: 0.50 <= |ΔΔG| < 1.0 kcal/mol | 256 | 0.1547 | **0.1594** | **+0.0047** | 0.5592 | **0.5581** |
| Magnitude | Moderate: 1.0 <= |ΔΔG| < 2.0 kcal/mol | 210 | 0.3308 | **0.3306** | **-0.0002** | 1.0696 | **1.0708** |
| Magnitude | Extreme: |ΔΔG| >= 2.0 kcal/mol | 80 | -1.0219 | **-1.0269** | **-0.0049** | 2.4099 | **2.4142** |
| Dynamics | Flexible Complex (Dynamic Routed) | 633 | 0.2421 | **0.2425** | **+0.0004** | 0.6876 | **0.6866** |
| Dynamics | Rigid Complex (Static Precision) | 343 | 0.2374 | **0.2375** | **+0.0002** | 0.8352 | **0.8346** |
| H-Bond Geometry | High H-Bond Density Interface | 976 | 0.2451 | **0.2454** | **+0.0003** | 0.7395 | **0.7386** |
| Hydration | High Water Network Degree | 501 | 0.1798 | **0.1812** | **+0.0014** | 0.7390 | **0.7376** |
| Hydration | Low Water Network Degree | 475 | 0.2955 | **0.2948** | **-0.0006** | 0.7401 | **0.7397** |
| Topology | Interface Core Residue | 300 | 0.2614 | **0.2620** | **+0.0006** | 0.8423 | **0.8407** |
| Topology | Interface Rim Residue | 379 | 0.2164 | **0.2165** | **+0.0001** | 0.7413 | **0.7407** |
| Biophysical | Charge Reversal Mutation | 22 | 0.1016 | **0.1071** | **+0.0055** | 0.8569 | **0.8530** |
| OOD Novelty | High Novelty (Low q_ood) | 488 | 0.1318 | **0.1325** | **+0.0007** | 0.7172 | **0.7165** |
| OOD Novelty | Familiar Manifold (High q_ood) | 488 | 0.1713 | **0.1713** | **-0.0000** | 0.7618 | **0.7607** |
| Gating Regime | Active Residual Gate (α > 0) | 976 | 0.2451 | **0.2454** | **+0.0003** | 0.7395 | **0.7386** |

## 2. Deep Failure Analysis: Top 10 Most Improved vs Most Worsened Cases

### Top 10 Most Improved Cases (Error Reduction):
| Mutation | WT→MUT | Exp ΔΔG | Base Pred | S10 Pred | Correction | Δ Error | Attribution |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `BENCH_2MXF_A_N100A` | N→A | -0.70 | -1.116 | -1.045 | +0.071 | **-0.0711** | IMPROVED: Gated correction (0.07 * +0.969); Core interface; Within training manifold |
| `BENCH_2MXF_A_K97A` | K→A | -0.27 | -1.167 | -1.103 | +0.064 | **-0.0645** | IMPROVED: Gated correction (0.07 * +0.908); Core interface; Within training manifold |
| `BENCH_1J5N_A_M29A` | M→A | -0.40 | -0.800 | -0.737 | +0.062 | **-0.0622** | IMPROVED: Gated correction (0.07 * +0.863); Core interface; Within training manifold |
| `BENCH_1J5N_A_F48A` | F→A | -0.35 | -0.746 | -0.684 | +0.062 | **-0.0619** | IMPROVED: Gated correction (0.07 * +0.903); Core interface; Within training manifold |
| `BENCH_1J5N_A_K22A` | K→A | -0.65 | -1.011 | -0.957 | +0.054 | **-0.0543** | IMPROVED: Gated correction (0.07 * +0.765); Core interface; Within training manifold |
| `BENCH_1TN9_A_T15A` | T→A | -0.07 | -0.534 | -0.488 | +0.046 | **-0.0461** | IMPROVED: Gated correction (0.08 * +0.606); Core interface; Within training manifold |
| `BENCH_1J5N_A_K53A` | K→A | -0.43 | -0.899 | -0.862 | +0.037 | **-0.0375** | IMPROVED: Gated correction (0.07 * +0.528); Core interface; Within training manifold |
| `BENCH_1TN9_A_S18A` | S→A | 0.13 | -0.832 | -0.798 | +0.034 | **-0.0341** | IMPROVED: Gated correction (0.07 * +0.472); Core interface; Within training manifold |
| `BENCH_1EMH_A_R276C` | R→C | -0.53 | -0.775 | -0.757 | +0.018 | **-0.0182** | IMPROVED: Gated correction (0.07 * +0.256); Rim interface; Within training manifold |
| `BENCH_3SZQ_A_A130C` | A→C | 1.05 | 0.128 | 0.146 | +0.018 | **-0.0176** | IMPROVED: Gated correction (0.07 * +0.260); Within training manifold |

### Top 10 Most Worsened Cases (Error Increase):
| Mutation | WT→MUT | Exp ΔΔG | Base Pred | S10 Pred | Correction | Δ Error | Attribution |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `BENCH_1J5N_A_L25D` | L→D | -0.78 | -1.033 | -1.060 | -0.027 | **+0.0268** | WORSENED: Gated correction (0.05 * -0.543); Core interface; Within training manifold |
| `BENCH_1TN9_A_Y40A` | Y→A | -1.42 | -0.703 | -0.682 | +0.021 | **+0.0213** | WORSENED: Gated correction (0.07 * +0.305); Core interface; Within training manifold |
| `BENCH_1TN9_A_K54A` | K→A | -1.26 | -0.895 | -0.875 | +0.019 | **+0.0195** | WORSENED: Gated correction (0.07 * +0.274); Core interface; Within training manifold |
| `BENCH_1MHT_A_A81C` | A→C | -0.09 | 0.422 | 0.439 | +0.018 | **+0.0176** | WORSENED: Gated correction (0.07 * +0.260); Rim interface; Within training manifold |
| `BENCH_1YQR_A_A253C` | A→C | -0.03 | 0.277 | 0.295 | +0.017 | **+0.0173** | WORSENED: Gated correction (0.07 * +0.256); Within training manifold |
| `BENCH_1EFA_B_D149C` | D→C | -0.45 | -0.178 | -0.160 | +0.017 | **+0.0173** | WORSENED: Gated correction (0.06 * +0.312); Within training manifold |
| `BENCH_1TN9_A_L26A` | L→A | 0.18 | -0.462 | -0.479 | -0.017 | **+0.0170** | WORSENED: Gated correction (0.07 * -0.236); Rim interface; Within training manifold |
| `BENCH_1H89_C_K128M` | K→M | -2.30 | -1.692 | -1.675 | +0.016 | **+0.0163** | WORSENED: Gated correction (0.06 * +0.250); Rim interface; Within training manifold |
| `BENCH_1EFA_B_D149S` | D→S | -0.25 | -0.153 | -0.137 | +0.016 | **+0.0160** | WORSENED: Gated correction (0.06 * +0.256); Within training manifold |
| `BENCH_1RUN_A_D138S` | D→S | -1.36 | -0.487 | -0.470 | +0.016 | **+0.0160** | WORSENED: Gated correction (0.06 * +0.256); Core interface; Within training manifold |
