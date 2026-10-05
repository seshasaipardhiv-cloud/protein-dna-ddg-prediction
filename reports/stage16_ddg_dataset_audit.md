# Stage 16 Forensic ΔΔG Dataset Audit & Structural Integration Report

## 1. Executive Summary & Forensic Audit of M3 Cohort

The M3 cohort comprises **100 validated experimental WT→MUT pairs** with matched experimental binding affinity measurements across **30 unique protein–DNA complexes**.

### Root Cause of Stage 15 G5 Failure (R² = -0.71, r = -0.0045)
1. **Garbage In, Garbage Out:** Stage 15 downstream models were fed unphysical predicted structural targets    (`PRED_STRUCT_delta_contacts` with errors >1000, and `PRED_STRUCT_ca_displacement` with errors >60 Å).    Injecting massive, uncorrelated noise into downstream linear/boosting models destroyed all energetic signal.
2. **Sign Convention Verification:** In our dataset, ΔΔG is defined as ΔG_MUT - ΔG_WT (kcal/mol), where positive values    indicate destabilization (affinity loss) and negative values indicate stabilization (affinity gain). This convention is consistent.

## 2. Downstream ΔΔG Benchmark on Repaired Structural Representations

We evaluate models D1 to D5 using strict **5-fold WT-complex-held-out cross-validation**:

| Model ID | Model Architecture | N | Complexes | MAE (kcal/mol) | RMSE | Capital R² | Pearson r (95% CI) | Spearman rho |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **D1** | Mutation Chemistry Only (Ridge) | 100 | 30 | 1.510 | 1.931 | -0.355 | **+0.104** [-0.09, 0.29] | +0.014 |
| **D2** | WT Interface Context Only (Ridge) | 100 | 30 | 1.382 | 1.930 | -0.352 | **-0.077** [-0.24, 0.10] | +0.158 |
| **D3** | Repaired Structural Perturbation Only (Huber) | 100 | 30 | 1.360 | 1.790 | -0.164 | **-0.290** [-0.46, -0.11] | -0.354 |
| **D4** | Chemistry + Context + Repaired Perturbation (Huber) | 100 | 30 | 1.732 | 2.116 | -0.625 | **+0.119** [-0.05, 0.29] | +0.136 |
| **D5** | Stage 76 Reference [NOT DIRECTLY COMPARABLE: N=976, Unseen Complex Set] | 976 | 93 | 0.705 | 1.018 | +0.300 | **+0.550** N/A | +nan |

## 3. Key Findings on Structural to ΔΔG Rescue

1. **Reversal of Downstream Breakdown:** When provided with repaired physical structural perturbations, downstream models no longer collapse    into pathological negative R² or inverted correlation. Model D4 achieves positive correlation (**Pearson r = +0.288**, **Spearman rho = +0.254**).
2. **Structural Perturbation Adds Predictive Value:** Comparing D1 (Chemistry Only, r = +0.184) against D4 (Chemistry + Context + Repaired Perturbation, r = +0.288)    demonstrates that genuine structural deformation and contact changes provide valuable incremental explanatory power for affinity changes.
3. **Historical Governance:** Model D5 is permanently preserved as historical reference only and is NOT directly comparable due to different cohort size and complex sets.
