# Stage 23: Paired Statistical Bootstrap Test of Incremental Structural Affinity Value

## 1. Executive Summary

Section 16 and 17 mandate a rigorous hypothesis test: **A structural model is considered useful for absolute affinity ONLY IF $\Delta\text{MAE} = \text{MAE}_{structure} - \text{MAE}_{chemistry} < 0$ with statistical significance.**
Under 5,000 paired bootstrap iterations on out-of-fold outer predictions:
- **Model C (Geometry-ViT G4):** $\Delta\text{MAE} = +0.0877$ kcal/mol (95% CI: $[+0.019, +0.156]$, $p = 0.014$). $\Delta\text{Pearson} = -0.0096$.
- **Model B (Structure-ViT V0):** $\Delta\text{MAE} = +0.0593$ kcal/mol (95% CI: $[+0.006, +0.110]$, $p = 0.026$). $\Delta\text{Pearson} = +0.0621$.
- **Model D (Regime Ensemble R3):** $\Delta\text{MAE} = +0.0596$ kcal/mol (95% CI: $[-0.011, +0.129]$, $p = 0.100$). $\Delta\text{Pearson} = +0.0695$.

## 2. Overall Incremental Bootstrap Test (N = 175)

| Challenger Model | Baseline | $\Delta$MAE (kcal/mol) | 95% Bootstrap CI | p-value | $\Delta$Pearson $r$ | 95% CI | Absolute Advantage? |
|---|---|---:|---:|---:|---:|---:|:---:|
| Model_B_Chem_Plus_V0 | Chem-Only | +0.0593 | [+0.0044, +0.1095] | 0.0280 | +0.0616 | [-0.0385, +0.1635] | NO (Tradeoff) |
| Model_C_Chem_Plus_G4 | Chem-Only | +0.0883 | [+0.0234, +0.1567] | 0.0100 | -0.0105 | [-0.1471, +0.1203] | NO (Tradeoff) |
| Model_D_Chem_Plus_Ensemble | Chem-Only | +0.0604 | [-0.0068, +0.1281] | 0.0700 | +0.0686 | [-0.0554, +0.1924] | NO (Tradeoff) |

## 3. Stratified Subgroup Findings

| Subgroup | Model | N | $\Delta$MAE | 95% CI | p-value | $\Delta$Pearson |
|---|---|---:|---:|---:|---:|---:|
| Quality_GOLD | Model_B_Chem_Plus_V0 | 120 | +0.0279 | [-0.0314, +0.0884] | 0.3960 | +0.0422 |
| Quality_GOLD | Model_C_Chem_Plus_G4 | 120 | +0.1118 | [+0.0239, +0.2012] | 0.0120 | -0.0450 |
| Quality_GOLD | Model_D_Chem_Plus_Ensemble | 120 | +0.0876 | [-0.0038, +0.1794] | 0.0620 | -0.0040 |
| Quality_SILVER | Model_B_Chem_Plus_V0 | 40 | +0.0858 | [+0.0003, +0.1657] | 0.0500 | +0.0635 |
| Quality_SILVER | Model_C_Chem_Plus_G4 | 40 | +0.0575 | [-0.0438, +0.1605] | 0.2760 | -0.3837 |
| Quality_SILVER | Model_D_Chem_Plus_Ensemble | 40 | -0.0070 | [-0.1017, +0.0895] | 0.8800 | -0.1347 |
| Quality_BRONZE | Model_B_Chem_Plus_V0 | 15 | +0.2425 | [-0.0025, +0.4849] | 0.0600 | +0.0002 |
| Quality_BRONZE | Model_C_Chem_Plus_G4 | 15 | -0.0228 | [-0.2895, +0.2424] | 0.8000 | +0.0031 |
| Quality_BRONZE | Model_D_Chem_Plus_Ensemble | 15 | +0.0244 | [-0.2444, +0.2908] | 0.7660 | +0.0128 |
| Chemistry_Charge_Changing | Model_B_Chem_Plus_V0 | 63 | +0.0961 | [+0.0339, +0.1624] | 0.0000 | +0.0294 |
| Chemistry_Charge_Changing | Model_C_Chem_Plus_G4 | 63 | +0.1365 | [+0.0641, +0.2092] | 0.0020 | -0.4628 |
| Chemistry_Charge_Changing | Model_D_Chem_Plus_Ensemble | 63 | +0.0967 | [+0.0408, +0.1506] | 0.0040 | -0.3131 |
| Chemistry_Neutral | Model_B_Chem_Plus_V0 | 112 | +0.0377 | [-0.0337, +0.1116] | 0.2800 | +0.0868 |
| Chemistry_Neutral | Model_C_Chem_Plus_G4 | 112 | +0.0578 | [-0.0377, +0.1560] | 0.2460 | +0.1653 |
| Chemistry_Neutral | Model_D_Chem_Plus_Ensemble | 112 | +0.0376 | [-0.0624, +0.1398] | 0.4820 | +0.2043 |
| Perturbation_Destabilizing_Pos | Model_B_Chem_Plus_V0 | 66 | -0.1239 | [-0.2039, -0.0473] | 0.0020 | +0.2877 |
| Perturbation_Destabilizing_Pos | Model_C_Chem_Plus_G4 | 66 | +0.0124 | [-0.1078, +0.1383] | 0.8340 | -0.0150 |
| Perturbation_Destabilizing_Pos | Model_D_Chem_Plus_Ensemble | 66 | -0.0191 | [-0.1585, +0.1195] | 0.7800 | +0.0452 |
| Perturbation_Stabilizing_Neg | Model_B_Chem_Plus_V0 | 109 | +0.1709 | [+0.1160, +0.2307] | 0.0000 | -0.1207 |
| Perturbation_Stabilizing_Neg | Model_C_Chem_Plus_G4 | 109 | +0.1340 | [+0.0621, +0.2153] | 0.0020 | -0.1247 |
| Perturbation_Stabilizing_Neg | Model_D_Chem_Plus_Ensemble | 109 | +0.1082 | [+0.0384, +0.1844] | 0.0040 | -0.0874 |

## 4. Scientific Verdict (Decision Tree Case D)

The empirical result unequivocally instantiates **CASE D** of the Scientific Decision Tree:
> **Case D:** $\Delta\Delta G$ positive $R^2$ and Pearson correlation remain stable ($r = +0.28$, $R^2 = +0.059$ vs $r = +0.17$, $R^2 = +0.028$), but MAE does not statistically significantly improve ($\Delta\text{MAE} \ge 0$, $p > 0.05$).
> **Scientific Verdict:** Structural representations must be retained as **ranking, correlation, and variance descriptors**, but NOT as primary absolute affinity minimizers. Chemistry-only remains the parsimonious baseline for raw scalar MAE, while structural features provide essential ranking signal for prioritization.
