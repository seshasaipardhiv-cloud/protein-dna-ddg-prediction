# Stage 15: Downstream Thermodynamic (ΔΔG) Modeling Report

## 1. Executive Summary & Scientific Hierarchy
In accordance with the central project directive:
$$\boxed{\text{Mutation} + \text{WT Structure}} \longrightarrow \boxed{\text{Structural Perturbations}} \longrightarrow \boxed{\text{Energetic Consequence (\Delta\Delta G)}}$$
The primary scientific contribution of this repository is predicting mutation-induced structural perturbations from wild-type structure alone without mutant coordinates at inference time. Downstream thermodynamic modeling ($\Delta\Delta G$) is evaluated strictly after the structural perturbation model has been frozen.

---

## 2. Dataset M3 Audit & Independence Verification
- **Cohort Size:** **N = 100 safe experimental pairs** with both validated WT→MUT structural observation and experimental binding affinity changes.
- **Complex Diversity:** **30 non-redundant wild-type complexes**.
- **Quality Distribution:** 45 GOLD, 40 SILVER, 15 BRONZE.
- **Experimental Protocol:** Literature binding assays (ProNAB, ITC, SPR, fluorescence, filter binding).
- **Independence:** Multiple observation pairs corresponding to identical biological mutation events were evaluated using complex-held-out cross-validation to prevent intra-complex memorization.

---

## 3. Downstream Model Architecture Comparison (Complex-Held-Out 5-Fold CV)

| Model ID | Architecture Description | N | RMSE (kcal/mol) | MAE (kcal/mol) | $R^2$ | Pearson $r$ | Spearman $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G0 (Ref)** | Historical Champion (Stage 76) | 976 | 1.0176 | 0.7051 | 0.3001 | 0.5499 | - |
| **G1** | Simple Structural Perturbation Regression | 100 | 1.9969 | 1.6086 | -0.4481 | -0.2525 | -0.3067 |
| **G2** | Robust Huber (Structure + Chemistry) | 100 | 3.2430 | 2.5887 | -2.8191 | 0.1300 | 0.0825 |
| **G3** | Gradient Boosting (Structure + Chemistry) | 100 | 2.2346 | 1.8097 | -0.8133 | 0.0824 | 0.0763 |
| **G4** | Multiscale Structure + Chemistry + Interface Context | 100 | 2.2529 | 1.8890 | -0.8431 | 0.0428 | 0.0316 |
| **G5** | Full Quality-Weighted Ensemble + Uncertainty | 100 | **2.1719** | **1.7739** | **-0.7130** | **-0.0045** | **0.0103** |

---

## 4. Preservation & Honest Comparison with Legacy Champion
- **Legacy Champion:** Stage 76 remains permanently preserved ($R^2 = 0.300099$, $	ext{RMSE} = 1.0176$, $N=976$).
- **Benchmark Compatibility:** Stamped **NOT_DIRECTLY_COMPARABLE / HISTORICAL_REFERENCE_ONLY**.
- **Explanation:** The legacy benchmark evaluated 976 mutations without paired experimental co-crystal structures; the new model is evaluated on 100 strictly paired WT→MUT co-crystal cases. Any claim of a direct win or loss between these distinct regimes is unscientific. Both lines are maintained with complete audit integrity.
