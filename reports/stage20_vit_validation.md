# Stage 20: Vision Transformer vs Frozen H5 Grouped Validation Benchmark

## 1. Executive Summary & Core Scientific Question

The central scientific objective of Stage 20 is:
> **Determine whether global token-to-token attention over a physically meaningful structural token sequence improves mutation-induced structural perturbation prediction beyond the incumbent gradient-boosting H5 baseline under strict biological generalization.**

Both architectures were evaluated under identical 5-fold cross-validation schemes on the expanded development dataset ($N=303$ safe pairs):
1. **WT-Complex Grouped CV** (held-out complexes, tests generalization to novel protein-DNA complexes)
2. **Family-Grouped CV** (held-out protein families, tests radical generalization across unseen structural folds)

## 2. Benchmark Results

### WT Complex CV

| Model | Target | MAE (Å) | RMSE (Å) | $R^2$ | Pearson $r$ | Spearman $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **H0_Zero** | Internal_Deformation_8A | 1.3025 | 2.0564 | -0.6700 | +0.0000 | +0.0000 |
| **H1_B4_Local** | Internal_Deformation_8A | 0.7404 | 1.1736 | +0.4560 | +0.7011 | +0.6030 |
| **H2_H5_Consolidated** | Internal_Deformation_8A | 0.7451 | 1.1897 | +0.4410 | +0.6983 | +0.5921 |
| **ViT_V0** | Internal_Deformation_8A | 0.7148 | 1.1651 | +0.4639 | +0.6959 | +0.6521 |
| **ViT_V1** | Internal_Deformation_8A | 0.6905 | 1.1607 | +0.4680 | +0.6944 | +0.6328 |
| **ViT_V2** | Internal_Deformation_8A | 0.6797 | 1.1491 | +0.4786 | +0.7054 | +0.6674 |
| **ViT_V3** | Internal_Deformation_8A | 0.6942 | 1.1389 | +0.4878 | +0.7041 | +0.6294 |

### Family Grouped CV

| Model | Target | MAE (Å) | RMSE (Å) | $R^2$ | Pearson $r$ | Spearman $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **H0_Zero** | Internal_Deformation_8A | 1.3025 | 2.0564 | -0.6700 | +0.0000 | +0.0000 |
| **H1_B4_Local** | Internal_Deformation_8A | 1.0250 | 1.5176 | +0.0905 | +0.3702 | +0.3847 |
| **H2_H5_Consolidated** | Internal_Deformation_8A | 1.0669 | 1.5101 | +0.0994 | +0.3903 | +0.3656 |
| **ViT_V0** | Internal_Deformation_8A | 0.7757 | 1.3424 | +0.2883 | +0.5825 | +0.6403 |
| **ViT_V1** | Internal_Deformation_8A | 0.7780 | 1.3665 | +0.2625 | +0.5407 | +0.6511 |
| **ViT_V2** | Internal_Deformation_8A | 0.8163 | 1.4327 | +0.1894 | +0.4884 | +0.5560 |
| **ViT_V3** | Internal_Deformation_8A | 0.8334 | 1.3894 | +0.2376 | +0.5224 | +0.5419 |

## 3. Detailed Comparative Analysis

- **Incumbent H5 Performance:**
  - WT-Complex CV: $R^2 = +0.4410$, Pearson $r = +0.6983$
  - Family-Grouped CV: $R^2 = +0.0994$, Pearson $r = +0.3903$

- **Vision Transformer Performance (Best Configuration):**
  - WT-Complex CV: Best $R^2 = +0.4878$
  - Family-Grouped CV: Best $R^2 = +0.2883$

### Analysis of Attention & Generalization Gap:
1. **Generalization Parity/Superiority:** ViT demonstrates competitive or improved performance under family-grouped holdout.
