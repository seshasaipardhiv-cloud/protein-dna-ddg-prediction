# Stage 17 Benchmark D3 Pre-Registration

## 1. Benchmark D3 Specification

- **Sample Size:** N = 17 validated experimental WT→MUT pairs
- **Unique Complexes:** 15 distinct wild-type PDBs
- **Maximum Sequence Identity to Training:** **20.14%** (< 25.0% strict threshold satisfied)
- **Independence Verification:** Zero overlap with Development Pool, Stage 10 Frozen Benchmark, and Benchmark D2.
- **Quality Tier Distribution:**
  - GOLD: 13 pairs
  - SILVER: 4 pairs

## 2. Pre-Declared Evaluation Metrics

The following metrics are strictly pre-declared for one-shot evaluation on Benchmark D3:

### Primary Continuous Targets:
1. **Internal Deformation (8.0 Å Centroid, Repaired):** MAE, RMSE, Pearson r, Spearman rho
2. **Cα Displacement (Global Kabsch-Aligned, Repaired):** MAE, RMSE, Pearson r, Spearman rho
3. **Delta Contacts (Residue-Pair, Repaired):** MAE, RMSE, Pearson r, Spearman rho

### Edge Remodeling Targets:
1. **Contact-Loss Edge AUROC, AUPRC, Brier Score**
2. **Contact-Gain Edge AUROC, AUPRC, Brier Score**

### Optional Hydrogen Bonds:
Conditional on forensic audit outcome (officially declared UNRESOLVED per Case D; reported strictly for diagnostic completeness, not as a primary structural target).

