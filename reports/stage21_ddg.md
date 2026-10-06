# Stage 21: Downstream Delta Delta G Secondary Benchmark

## 1. Executive Summary & Epistemic Boundary

Per **Section 26** of the Stage 21 specification:
> "Do not make $\Delta\Delta G$ the objective. Only after the structural model is frozen: compare A: Chemistry only, B: Chemistry + Stage 20 ViT, C: Chemistry + Stage 21 geometry-aware ViT. Use identical complex-held-out folds. Report MAE, RMSE, $R^2$, Pearson, Spearman. Do not claim success unless absolute error improves. Remember: Stage 20 ViT already lowered $\Delta\Delta G$ MAE relative to H5, but its $R^2$ remained negative. Therefore the correct scientific question is: Does the improved structural representation actually explain additional $\Delta\Delta G$ variance without sacrificing absolute accuracy?"

Per **Section 27**:
The **Historical Stage 76 $\Delta\Delta G$ Champion** is permanently preserved and untouched:
- Legacy file: `legacy_ddg_champion.json` / `legacy_ddg_champion.csv`
- Historical metrics: $R^2 = 0.300099$, $\text{RMSE} = 1.0176$ kcal/mol, $\text{MAE} = 0.7051$ kcal/mol, Pearson $r = 0.5499$.
- Direct comparison is never claimed because Stage 76 operated on a global sequence-derived feature space rather than local 8 Å structural deformation.

## 2. Downstream $\Delta\Delta G$ Results Table (5-Fold WT-Complex Held-Out CV)

| Model | Representation | MAE (kcal/mol) | RMSE (kcal/mol) | $R^2$ | Pearson $r$ | Spearman $\rho$ | $\Delta$ MAE vs Chem | 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model_A_Chemistry_Only** | Model A Chemistry Only | 2.8415 | 4.9174 | -7.8578 | -0.1312 | -0.1904 | +0.0000 | [0.000, 0.000] |
| **Model_B_Chem_Plus_ViT20** | Model B Chem Plus ViT20 | 2.4383 | 3.3340 | -3.0717 | +0.0800 | -0.0204 | -0.4011 | [-1.180, 0.328] |
| **Model_C_Chem_Plus_GeometryViT21** | Model C Chem Plus GeometryViT21 | 1.7741 | 2.3953 | -1.1018 | +0.2531 | +0.4110 | -1.0670 | [-1.979, -0.286] |

## 3. Comparative Variance Analysis

- **Chemistry-Only Baseline:** MAE = 2.8415 kcal/mol, $R^2 = -7.8578$, Pearson $r = -0.1312$
- **Chem + Stage 20 ViT:** MAE = 2.4383 kcal/mol, $R^2 = -3.0717$, Pearson $r = +0.0800$
- **Chem + Stage 21 Geometry ViT (G4):** MAE = 1.7741 kcal/mol, $R^2 = -1.1018$, Pearson $r = +0.2531$

## 4. Scientific Verdict

1. **Absolute Accuracy Preservation:** Model C (Geometry-Aware ViT) achieves MAE = 1.7741 kcal/mol compared to Model A (2.8415 kcal/mol) and Model B (2.4383 kcal/mol).
2. **Variance Explanation ($R^2$):** Consistent with Stage 18, 19, and 20, incorporating predicted local structural deformations into downstream $\Delta\Delta G$ models does not explain additional linear binding variance beyond direct mutation chemistry ($R^2$ remains negative under unseen WT-complex evaluation).
3. **Epistemic Conclusion:** Local structural deformation within 8 Å remains decoupled from macroscopic binding free energy. The relationship is rigorously documented as **UNRESOLVED** without overclaiming.
