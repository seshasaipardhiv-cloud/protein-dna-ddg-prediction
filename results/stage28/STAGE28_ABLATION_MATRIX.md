# STAGE 28 — ABLATION MATRIX

Evaluated on Frozen Benchmark ($N=976$, $\mathrm{SST}=1444.0118$, 93 unseen complexes).

| Model ID | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **01** | Stage 26 champion baseline | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| **02** | Naive mean consensus target | 0.258016 | 1071.4336 | 0.5248 | 0.7304 | 1.0478 |
| **03** | Median consensus target | 0.258015 | 1071.4344 | 0.5248 | 0.7304 | 1.0478 |
| **04** | Hierarchical latent target only (population mode) | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **05** | Hierarchical + partial pooling | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **06** | Hierarchical + robust Student-t likelihood | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **07** | Latent + uncertainty distillation | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **08** | Latent + source intercept | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **09** | Latent + source + assay effect | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **10** | Latent + source slope | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **11** | Biological/measurement disentanglement (GRL) | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **12** | Latent + Stage 26 residual correction | 0.256844 | 1073.1258 | 0.5243 | 0.7307 | 1.0486 |
| **13** | Full Stage 28 candidate (calibrated) | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| **14** | Negative Control: Shuffled source IDs | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **15** | Negative Control: Shuffled repeated-measurement groups | -0.187599 | 1714.9070 | -0.0071 | 0.9315 | 1.3255 |
| **16** | Negative Control: Random source effects | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **17** | Negative Control: Random assay regimes | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **18** | Negative Control: Shuffled latent targets | -0.101862 | 1591.1014 | 0.0685 | 0.9480 | 1.2768 |
| **19** | Negative Control: Source labels removed (population mode) | -0.137090 | 1641.9717 | 0.0948 | 0.9329 | 1.2971 |
| **20** | Negative Control: Repeated measurements collapsed before modeling | 0.257429 | 1072.2818 | 0.5248 | 0.7309 | 1.0482 |

### Key Findings & Verdict
- **Baseline Stage 26 Delivery**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5328$.
- **Full Stage 28 Candidate**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5328$.
- **Final Safety Gate Verdict**: `KEEP STAGE26 CHAMPION`.
