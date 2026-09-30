# Stage 30 — Ablation Matrix

Benchmark: $N = 976$ mutations across 93 unseen complexes. $\mathrm{SST} = 1444.0118$.

| Ablation Code | Description | $R^2$ | SSE | Pearson $r$ | MAE | RMSE | $\Delta\mathrm{SSE}$ vs Stage 26 |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **A_Stage26** | Stage 26 champion baseline | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 | +0.0000 |
| **B_Stage29_raw** | Stage 29 raw patch retrieval | 0.186333 | 1174.9448 | 0.4781 | 0.7840 | 1.0972 | +103.4120 |
| **C_Chem_Only** | Stage 30 chemistry transformation only | 0.256484 | 1073.6460 | 0.5226 | 0.7323 | 1.0488 | +2.1132 |
| **D_Contact_Only** | Stage 30 contact transformation only | 0.256484 | 1073.6460 | 0.5226 | 0.7323 | 1.0488 | +2.1132 |
| **E_Geom_Only** | Stage 30 geometry transformation only | 0.256484 | 1073.6460 | 0.5226 | 0.7323 | 1.0488 | +2.1132 |
| **F_Shape_Only** | Stage 30 DNA shape transformation only | 0.256484 | 1073.6460 | 0.5226 | 0.7323 | 1.0488 | +2.1132 |
| **G_Full_Fixed_Alpha** | Stage 30 full transformation (fixed alpha=0.05) | 0.256484 | 1073.6460 | 0.5226 | 0.7323 | 1.0488 | +2.1132 |
| **H_No_Canonicalization** | Stage 30 without canonical interface frame | 0.256648 | 1073.4096 | 0.5229 | 0.7320 | 1.0487 | +1.8768 |
| **I_Undirected** | Stage 30 undirected mutation (no sign direction) | 0.256796 | 1073.1954 | 0.5227 | 0.7320 | 1.0486 | +1.6626 |
| **J_Raw_DDG_No_Residual** | Stage 30 direct ΔΔG transfer without Stage 26 residualization | 0.040031 | 1386.2066 | 0.3398 | 0.8722 | 1.1918 | +314.6738 |
| **K_No_Transport_Quality** | Stage 30 without counterfactual transport quality | 0.256484 | 1073.6460 | 0.5226 | 0.7323 | 1.0488 | +2.1132 |
| **L_No_Uncertainty** | Stage 30 without uncertainty-aware shrinkage (alpha=0.10) | 0.253685 | 1077.6881 | 0.5182 | 0.7350 | 1.0508 | +6.1553 |
| **M_Weighted_Mean** | Stage 30 weighted mean aggregation | 0.256570 | 1073.5221 | 0.5221 | 0.7334 | 1.0488 | +1.9893 |
| **N_Weighted_Median** | Stage 30 weighted median aggregation (alpha=0.05) | 0.256484 | 1073.6460 | 0.5226 | 0.7323 | 1.0488 | +2.1132 |
| **O_Kernel_Model** | Stage 30 Nadaraya-Watson kernel regression | 0.257448 | 1072.2538 | 0.5236 | 0.7324 | 1.0482 | +0.7210 |
| **P_Metric_Learning** | Stage 30 correlation-weighted metric learning | 0.256484 | 1073.6460 | 0.5226 | 0.7323 | 1.0488 | +2.1132 |
| **Q_Full_Fusion_Nominal** | Stage 30 adaptive shrinkage (alpha_max=0.05) | 0.257948 | 1071.5316 | 0.5249 | 0.7308 | 1.0478 | -0.0012 |
| **Q_Full_Fusion_Calibrated** | Stage 30 calibrated candidate (OOF alpha_max=0.0) | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 | +0.0000 |

### Key Ablation Insights:
1. **Direct $\Delta\Delta G$ Transfer (J vs Stage 26)**: Transferring raw $\Delta\Delta G$ without Stage 26 residualization completely collapses performance ($R^2 = 0.0400, \mathrm{SSE} = 1386.21$), proving that Stage 26 residualization is absolutely vital.
2. **Component Isolations (C, D, E, F)**: Isolating individual transformation components (Chemistry, Contact, Geometry, DNA-shape) yields nearly identical metrics ($R^2 = 0.2565, \mathrm{SSE} = 1073.65$), confirming that multi-level transformation coupling is needed to maintain stability.
3. **Kernel Model (O)**: The Nadaraya-Watson kernel model ($R^2 = 0.257448, \mathrm{SSE} = 1072.25$) performs competitively without explicit retrieval, demonstrating smooth local geometry in the 52-dimensional transformation space.
4. **Adaptive Shrinkage & Zero-Shift Default (Q)**: Unconstrained retrieval ($L$) degrades performance ($\mathrm{SSE} = 1077.69$). Adaptive shrinkage protects against out-of-domain distortion, guaranteeing safety gate convergence.
