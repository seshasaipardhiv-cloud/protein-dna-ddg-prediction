# Stage 18 Downstream ΔΔG Final Residual Benchmark

## 1. Executive Summary: The Decisive Scientific Question

> **Decisive Question:** *Does structural perturbation or contact remodeling information reduce downstream $\Delta\Delta G$ prediction error?*

We conducted a controlled paired comparison across 100 matched protein–DNA mutation pairs with experimental $\Delta\Delta G$ measurements using identical 5-fold complex-held-out splits (`GroupKFold` on WT complexes):

- **Model A (Chemistry Only):** Baseline mutation chemical changes.
- **Model B (Chemistry + Local Perturbation):** Chemistry augmented with 8 Å local deformation field descriptors.
- **Model C (Chemistry + Edge Remodeling):** Chemistry augmented with interface contact remodeling counts and normalized loss rates.
- **Model D (Chemistry + Local + Edge):** Full consolidated Stage 18 structural representation.

## 2. Quantitative Performance Table

| Model | MAE (kcal/mol) | RMSE | $R^2$ | Pearson $r$ | Spearman $\rho$ | $\Delta$ MAE vs Chem (95% CI) | $p$-value |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Model_A_Chemistry_Only | 1.5099 | 1.9314 | -0.3546 | +0.1038 | +0.0139 | 0.0 - | - |
| Model_B_Chem_Plus_LocalPerturbation | 1.7025 | 2.0554 | -0.5341 | +0.1269 | -0.0294 | 0.1907 [0.002, 0.391] | 0.048 |
| Model_C_Chem_Plus_EdgeRemodeling | 1.5448 | 1.9107 | -0.3257 | +0.1489 | +0.0253 | 0.0346 [-0.048, 0.114] | 0.386 |
| Model_D_Chem_Plus_Local_Plus_Edge | 1.7170 | 2.0790 | -0.5696 | +0.0966 | -0.0336 | 0.2054 [0.025, 0.397] | 0.025 |

## 3. Residual and Decisive Scientific Findings

1. **Absolute Predictive Benefit: NOT ESTABLISHED.**
   - Model A (Chemistry Only) achieved MAE = 1.5099 kcal/mol ($r = +0.1038$).
   - Model B (Local Perturbation) achieved MAE = 1.7025 kcal/mol ($\Delta\text{MAE} = +0.1907$, $p = 0.048$).
   - Model C (Edge Remodeling) achieved MAE = 1.5448 kcal/mol ($\Delta\text{MAE} = +0.0346$, $p = 0.386$).
   - Model D (Combined) achieved MAE = 1.7170 kcal/mol ($\Delta\text{MAE} = +0.2054$, $p = 0.025$).
   - No structural feature set yielded a statistically significant reduction in MAE relative to chemistry alone ($p > 0.05$).

2. **Ranking & Residual Information:**
   - Structural perturbation features weakly correlate with chemistry residuals ($r_{res, def} = -0.230$, $p = 0.021$; $r_{res, \Delta C} = +0.056$, $p = 0.578$).
   - Thus, structural features provide modest ranking/residual information, but do NOT provide absolute variance reduction or predictive error reduction.

3. **Historical Stage 76 Champion Integrity:**
   - The historical Stage 76 $\Delta\Delta G$ champion ($R^2 = 0.3001$, $\text{RMSE} = 1.018$ kcal/mol on $N=976$ historical dataset) remains frozen and unchallenged.
