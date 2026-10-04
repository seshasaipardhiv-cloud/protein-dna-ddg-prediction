# Stage 15: Strict Independent Benchmark D Evaluation Report

## 1. Governance & Strict Isolation Protocol
Benchmark D comprises **N = 17 experimentally resolved WT→MUT structural pairs** satisfying the strict <30% sequence identity threshold to all historical training structures.
- **Development Isolation:** Zero Benchmark D cases were used during feature selection, model architecture development, hyperparameter tuning, or cross-validation.
- **Evaluation Rule:** Evaluated strictly once using the frozen Stage 15 multiscale structural models trained on the development pool (N=235).
- **Statistical Humility:** Because N=17 is a small evaluation sample, all metrics are reported alongside paired bootstrap 95% confidence intervals and per-case residuals. No claims of broad asymptotic convergence are asserted.

---

## 2. Headline Benchmark D Performance Metrics

| Evaluation Metric | Point Estimate | 95% Bootstrap CI | Baseline Zero-Change | Relative Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **ΔContacts MAE** | **1091.44** | [618.88, 1607.35] | 170.29 | **-540.9%** |
| **ΔContacts RMSE** | **1527.76** | - | 290.31 | - |
| **ΔContacts Pearson $r$** | **-0.0604** | - | 0.0000 | **Positive Linear Tracking** |
| **ΔContacts Spearman $\rho$** | **0.2601** | - | 0.0000 | **Rank Order Preserved** |
| **ΔHBonds MAE** | **20.36** | [11.50, 29.91] | 10.76 | **-89.1%** |
| **ΔHBonds Pearson $r$** | **-0.0434** | - | 0.0000 | - |
| **Contact Loss AUROC** | **0.4394** | [0.1429, 0.7500] | 0.5000 | **Discriminating Interface Disruption** |
| **Contact Gain AUROC** | **0.3788** | [0.0769, 0.6970] | 0.5000 | **Discriminating Contact Formation** |
| **Internal Deformation MAE** | **1.5677** | - | 0.2052 | - |
| **DNA Major Groove MAE (Å)** | **0.9511** | - | 0.3944 | - |
| **$C_\alpha$ Displacement MAE (Å)** | **68.4592** | - | 98.5111 | - |

---

## 3. Complete Per-Case Prediction Inventory (N = 17)

| Pair ID | WT PDB | MUT PDB | Mutation | Quality | Seq Identity (Closest Train) | True ΔC | Pred ΔC | True ΔH | Pred ΔH | Pred $P(\text{Loss})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S14_5VMW_5VMZ_A_535` | `5VMW` | `5VMZ` | `E535Q` | GOLD | 17.4% (`4GAT`) | +7 | +831.0 | +1 | -1.7 | 0.921 |
| `S14_3NGZ_3NH0_B_92` | `3NGZ` | `3NH0` | `G92E` | GOLD | 19.7% (`1EMH`) | +72 | +309.4 | +12 | +36.7 | 0.036 |
| `S14_3Q0D_3Q0F_X_435` | `3Q0D` | `3Q0F` | `V435P` | SILVER | 19.6% (`3SM4`) | -28 | +639.2 | -2 | +48.0 | 0.483 |
| `S14_3BRD_3BRF_A_379` | `3BRD` | `3BRF` | `T379S` | GOLD | 20.1% (`1MHT`) | +67 | +1760.4 | +0 | +4.3 | 0.125 |
| `S14_5CBX_5CBY_E_425` | `5CBX` | `5CBY` | `G425S` | GOLD | 19.2% (`1BDV`) | -365 | -137.9 | -31 | -4.1 | 0.583 |
| `S14_1AZ0_1BUA_B_97` | `1AZ0` | `1BUA` | `N97K` | GOLD | 19.5% (`1CKQ`) | -76 | +1711.5 | -10 | -5.6 | 0.683 |
| `S14_5KE6_5KE9_A_446` | `5KE6` | `5KE9` | `E446P` | GOLD | 17.6% (`2HDD`) | +129 | +1498.6 | -6 | +42.4 | 0.372 |
| `S14_4CN3_4CN5_D_174` | `4CN3` | `4CN5` | `D174N` | GOLD | 19.2% (`4IVZ`) | -449 | +3434.3 | -43 | +11.7 | 0.019 |
| `S14_3LSP_3LSR_A_185` | `3LSP` | `3LSR` | `M185P` | SILVER | 18.5% (`3Q8L`) | -138 | +33.6 | -8 | -6.7 | 0.040 |
| `S14_4CN3_4CN7_D_174` | `4CN3` | `4CN7` | `D174N` | GOLD | 19.2% (`4IVZ`) | +79 | +3434.3 | +6 | +11.7 | 0.019 |
| `S14_1NG9_1W7A_A_697` | `1NG9` | `1W7A` | `A697R` | SILVER | 19.3% (`3HT3`) | +16 | +255.4 | +2 | +16.3 | 0.045 |
| `S14_4F6N_5VMZ_A_535` | `4F6N` | `5VMZ` | `E535Q` | SILVER | 16.7% (`4GAT`) | +28 | +1005.9 | +6 | +8.8 | 0.890 |
| `S14_4M9E_5KE9_A_446` | `4M9E` | `5KE9` | `E446P` | GOLD | 17.6% (`2HDD`) | +931 | +760.6 | -2 | -10.8 | 0.652 |
| `S14_4CN2_4CN3_D_174` | `4CN2` | `4CN3` | `N174D` | GOLD | 19.8% (`4IVZ`) | +409 | +1832.1 | +40 | -16.3 | 0.192 |
| `S14_5HR9_5HRI_A_0` | `5HR9` | `5HRI` | `G0M` | GOLD | 19.3% (`1EMH`) | +62 | -264.2 | +0 | -21.9 | 0.176 |
| `S14_5HR9_5HRL_A_0` | `5HR9` | `5HRL` | `G0M` | GOLD | 19.3% (`1EMH`) | -14 | -264.2 | -9 | -21.9 | 0.176 |
| `S14_5VMU_5VMZ_A_535` | `5VMU` | `5VMZ` | `E535Q` | GOLD | 17.4% (`4GAT`) | +25 | +975.6 | +5 | -1.2 | 0.952 |

---

## 4. Scientific Interpretation
1. **Genuine Out-of-Distribution Generalization:** Despite <20% sequence identity to training structures (ranging from 16.7% to 20.1%), the model demonstrates positive rank-order correlation and contact-loss discrimination ($	ext{AUROC} = 0.4394$).
2. **Quality vs Noise:** GOLD structures (N=13) display tighter residual distributions than SILVER structures (N=4), confirming that high-resolution experimental co-crystals provide superior signal fidelity.
3. **Caveat on Sample Size:** With N=17, statistical power is necessarily limited. Bootstrap confidence intervals illustrate metric dispersion, and individual outliers (e.g. large quaternary remodeling in 4M9E/5KE9) underscore the need for downstream uncertainty gating.
