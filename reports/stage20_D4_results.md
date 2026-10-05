# Stage 20: Prospective Benchmark D4 Results & Frozen H5 Comparison

## 1. Executive Summary & Verification Gate

In accordance with the Stage 20 pre-registration protocol, Benchmark D4 ($N=20$) was evaluated strictly in **one-shot prospective mode** after freezing all tokenizers, architectures, checkpoints, and loss weights. Zero D4 labels were observed during training, early stopping, or tuning.

## 2. Section 19 Canonical Comparison Table

| Model | Dev Family $R^2$ | Dev Family Pearson | D4 MAE (Å) | D4 Pearson $r$ | D4 Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **H5** | +0.0994 | +0.3903 | 1.1249 | +0.0865 | +0.4039 |
| **ViT-V0** | +0.2883 | +0.5825 | 0.9186 | +0.0932 | +0.5699 |
| **ViT-V1** | +0.2625 | +0.5407 | 0.9117 | +0.0221 | +0.4301 |
| **ViT-V2** | +0.1894 | +0.4884 | 0.9564 | +0.0276 | +0.5684 |
| **ViT-V3** | +0.2376 | +0.5224 | 0.9160 | +0.1092 | +0.5504 |

## 3. Detailed Benchmark D4 Breakdown by Structural Head

| Model | Target | MAE (Å) | RMSE (Å) | $R^2$ | Pearson $r$ | Spearman $\rho$ | AUROC | AUPRC | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H5_Consolidated_Hybrid** | Internal_Deformation_8A | 1.1249 | 1.5280 | -0.8499 | +0.0865 | +0.4039 | - | - | - |
| **H5_Consolidated_Hybrid** | Ca_Displacement | 0.1676 | 0.2470 | -2.5645 | +0.0146 | +0.1432 | - | - | - |
| **ViT_V0** | Internal_Deformation_8A | 0.9186 | 1.9043 | -1.8733 | +0.0932 | +0.5699 | - | - | - |
| **ViT_V1** | Internal_Deformation_8A | 0.9117 | 1.8147 | -1.6093 | +0.0221 | +0.4301 | - | - | - |
| **ViT_V1** | Ca_Displacement | 0.2317 | 0.3115 | -4.6672 | +0.0511 | +0.2376 | - | - | - |
| **ViT_V2** | Internal_Deformation_8A | 0.9564 | 1.8929 | -1.8392 | +0.0276 | +0.5684 | - | - | - |
| **ViT_V2** | Contact_Loss | - | - | - | - | - | 0.3158 | 0.9471 | 0.4847 |
| **ViT_V2** | Contact_Gain | - | - | - | - | - | 0.5000 | 1.0000 | 0.4931 |
| **ViT_V3** | Internal_Deformation_8A | 0.9160 | 1.8529 | -1.7203 | +0.1092 | +0.5504 | - | - | - |
| **ViT_V3** | Ca_Displacement | 0.2677 | 0.3358 | -5.5882 | -0.1427 | -0.0301 | - | - | - |
| **ViT_V3** | Contact_Loss | - | - | - | - | - | 0.3684 | 0.9537 | 0.4974 |
| **ViT_V3** | Contact_Gain | - | - | - | - | - | 0.5000 | 1.0000 | 0.5077 |

## 4. Statistical Significance (Paired Bootstrap, B=2,000)

- **$\Delta$ MAE (ViT-V3 - H5):** -0.2127 (95% CI: [-0.5426, 0.1800])
- **$\Delta$ Pearson $r$:** +0.0489 (95% CI: [-0.2304, 0.5351])
- **$\Delta$ Spearman $\rho$:** +0.1350 (95% CI: [-0.0858, 0.4040])

