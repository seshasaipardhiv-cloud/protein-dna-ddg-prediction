# Stage 16 Benchmark D2 Pre-Registration

## 1. Benchmark D2 Specification

- **Sample Size:** N = 17 validated experimental WT→MUT pairs
- **Unique Complexes:** 10 distinct wild-type PDBs
- **Sequence Identity Threshold:** Maximum identity to training set = **25.00%** (< 30.0% criterion satisfied)
- **Quality Tier Distribution:**
  - SILVER: 9 pairs
  - GOLD: 4 pairs
  - BRONZE: 4 pairs

## 2. Pre-Declared Evaluation Metrics

The following metrics are strictly pre-declared for one-shot evaluation on Benchmark D2:

### Primary Continuous Targets:
1. **Delta Contacts (Residue-Pair, Repaired):** MAE, Spearman rho, Pearson r
2. **Delta HBonds (Interface Polar, Repaired):** MAE, Spearman rho
3. **Internal Deformation (8.0 Å Centroid, Repaired):** MAE, Pearson r
4. **Cα Displacement (Global Kabsch-Aligned, Repaired):** MAE, Pearson r

### Edge Remodeling Targets:
1. **Contact-Loss Edge AUROC & AUPRC** (evaluated on true (p_res, d_res) candidate interface edges)
2. **Contact-Gain Edge AUROC & AUPRC**
3. **Brier Score Calibration**

> [!IMPORTANT]
> One-shot evaluation contract: The model evaluated on Benchmark D2 is the frozen Gradient Boosting / Physics baseline (B4/B5) > trained exclusively on the 218 remaining development observations, with zero post-hoc tuning on D2.
