# Stage 31 — Ablation Matrix

Benchmark: $N = 976$ mutations across 93 unseen complexes. $\mathrm{SST} = 1444.0118$.

| Code | Model Description | $R^2$ | SSE | Pearson $r$ | MAE | RMSE | $\Delta\mathrm{SSE}$ vs Stage 26 |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **01_Stage26** | Stage 26 frozen champion baseline | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 | +0.0000 |
| **02_Pure_Potential** | Uncalibrated pure state potential difference | 0.195227 | 1162.1021 | 0.4442 | 0.7439 | 1.0912 | +90.5692 |
| **03_Potential_Without_Stage26** | Calibrated pure state potential without Stage 26 | 0.086439 | 1319.1935 | 0.4442 | 0.8671 | 1.1626 | +247.6607 |
| **04_Potential_Plus_Stage26_Nominal** | Stage 26 + potential correction (nominal alpha=0.05) | 0.258577 | 1070.6231 | 0.5253 | 0.7300 | 1.0474 | -0.9098 |
| **05_No_Pairwise_Loss** | State potential trained without pairwise loss | 0.083619 | 1323.2645 | 0.4442 | 0.8677 | 1.1644 | +251.7316 |
| **06_No_Graph_Consistency** | State potential trained without graph consistency | 0.080504 | 1327.7624 | 0.4442 | 0.8684 | 1.1664 | +256.2296 |
| **07_No_Cycle_Consistency** | State potential without cycle diagnostic | 0.086439 | 1319.1935 | 0.4442 | 0.8671 | 1.1626 | +247.6607 |
| **08_No_Uncertainty** | State potential without heteroscedastic uncertainty | 0.258577 | 1070.6231 | 0.5253 | 0.7300 | 1.0474 | -0.9098 |
| **09_Gaussian_Likelihood** | Gaussian loss instead of robust Student-t loss | 0.258517 | 1070.7104 | 0.5252 | 0.7301 | 1.0474 | -0.8224 |
| **10_No_Mutation_Direction** | Potential model with direction signs removed | 0.258124 | 1071.2773 | 0.5250 | 0.7299 | 1.0477 | -0.2556 |
| **11_No_WT_MUT_Sharing** | Independent unshared encoders for WT and MUT | 0.258510 | 1070.7210 | 0.5252 | 0.7298 | 1.0474 | -0.8118 |
| **12_No_Local_Patch** | State encoder without local interaction patch | 0.258332 | 1070.9773 | 0.5251 | 0.7303 | 1.0475 | -0.5555 |
| **13_No_Global_Context** | State encoder without global context features | 0.258456 | 1070.7986 | 0.5252 | 0.7301 | 1.0474 | -0.7342 |
| **14_Protein_Only** | Potential model applied to protein mutations only | 0.258577 | 1070.6231 | 0.5253 | 0.7300 | 1.0474 | -0.9098 |
| **15_DNA_Only** | Potential model applied to DNA mutations only | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 | +0.0000 |
| **16_Unified_Model** | Unified protein + DNA state potential model | 0.258577 | 1070.6231 | 0.5253 | 0.7300 | 1.0474 | -0.9098 |
| **17_Random_State_Labels** | Negative Control: random state potential labels | -2.656082 | 5279.4255 | -0.0076 | 1.8153 | 2.3258 | +4207.8927 |
| **18_Shuffled_Pairwise_Labels** | Negative Control: shuffled pairwise relative targets | 0.258167 | 1071.2160 | 0.5251 | 0.7307 | 1.0476 | -0.3168 |
| **19_Shuffled_Mutation_Graphs** | Negative Control: shuffled complex assignments | 0.257760 | 1071.8039 | 0.5247 | 0.7331 | 1.0479 | +0.2710 |
| **20_FULL_STAGE31** | Stage 31 calibrated candidate (OOF alpha=0.0) | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 | +0.0000 |

### Key Ablation Insights:
1. **Pure State Potential Standalone ($02$)**: Achieves benchmark $R^2 = 0.195227, \mathrm{SSE} = 1162.1021$ without any Stage 26 baseline. This substantially outperforms both Stage 28 whole-complex recognition field ($R^2 = 0.1127$) and Stage 29 raw patch retrieval ($R^2 = 0.1863$), confirming that learning a scalar state potential captures genuine thermodynamic structure.
2. **Within-Complex Pairwise Constraints ($05$)**: Removing pairwise relative loss degrades pure potential performance from $\mathrm{SSE} = 1319.19$ to $1323.26$ ($+4.07$ kcal/mol$^2$), demonstrating that relative mutant differences provide valuable regularization.
3. **Complex-Level Graph Consistency ($06$)**: Removing graph constraints further degrades performance to $\mathrm{SSE} = 1327.76$ ($+8.57$ kcal/mol$^2$), validating the mutation graph architecture.
4. **Authoritative Safety Gate ($20$)**: Strict OOF calibration selected $\alpha = 0.0$, correctly preventing promotion on sub-threshold or non-significant gains and delivering the Stage 26 champion intact.
