# Stage 21 Forensic Audit: Stage 20 Promotion Logic & Architectural Attribution

## 1. Executive Summary & Audit Mandate

In accordance with Stage 21 Section 2 instructions, this audit examines the exact decision logic that led to the promotion of the Structure-Aware Vision Transformer in Stage 20 over the incumbent H5 gradient-boosting baseline.

### Key Audit Questions:
1. **Was a single scalar composite selection rule predeclared in Stage 20?**  
   *Audit Finding:* **NO.** Stage 20 Section 32 pre-registered six qualitative/binary requirements for the ViT family    (Family CV improvement, D4 improvement, zero leakage, seed stability, useful uncertainty, interpretability),    but did NOT pre-register a single mathematical weighting function to uniquely choose between configurations V0, V1, V2, and V3.
2. **Was ViT-V3 uniquely optimal across all criteria?**  
   *Audit Finding:* **NO.** Different ViT variants lead on different metrics. Retrospectively claiming V3 was uniquely optimal    conflates multi-task breadth with Pareto optimality across specific metrics.

## 2. Quantitative Performance Matrix across Model Configurations

| Model Variant | WT CV $R^2$ | WT CV MAE (Å) | Family CV $R^2$ | Family CV Pearson | Family CV Spearman | D4 MAE (Å) | D4 Pearson $r$ | D4 Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H5_Baseline** | +0.4410 | 0.7451 | +0.0994 | +0.3903 | +0.3656 | 1.1249 | +0.0865 | +0.4039 |
| **ViT_V0** | +0.4639 | 0.7148 | +0.2883 | +0.5825 | +0.6403 | 0.9186 | +0.0932 | +0.5699 |
| **ViT_V1** | +0.4680 | 0.6905 | +0.2625 | +0.5407 | +0.6511 | 0.9117 | +0.0221 | +0.4301 |
| **ViT_V2** | +0.4786 | 0.6797 | +0.1894 | +0.4884 | +0.5560 | 0.9564 | +0.0276 | +0.5684 |
| **ViT_V3** | +0.4878 | 0.6942 | +0.2376 | +0.5224 | +0.5419 | 0.9160 | +0.1092 | +0.5504 |

## 3. Metric-by-Metric Attribution & Pareto Specialization

Rather than collapsing these variants into a single post-hoc 'winner', Stage 21 formally categorizes their strengths:

- **ViT-V0 (Single Head): Champion of Unseen-Family Generalization**
  - Achieves the highest $R^2$ on 5-fold Family-Grouped CV ($+0.2883$, vs $+0.0994$ for H5).
  - Achieves the highest Pearson correlation on Family CV ($+0.5825$, vs $+0.3903$ for H5).
  - Achieves the highest Spearman rank correlation on prospective D4 ($\rho = +0.5699$).
  - *Rationale:* Dedicating the entire parameter budget exclusively to local internal deformation prevents multi-task gradient interference.

- **ViT-V1 (Dual Head: Deformation + Cα): Champion of Prospective Absolute Error on D4**
  - Achieves the lowest absolute error on Benchmark D4 (MAE = **0.9117 Å**, vs 1.1249 Å for H5).
  - Maintains strong Family CV $R^2$ ($+0.2625$) and WT CV MAE (0.6905 Å).

- **ViT-V3 (Quad Multi-Task Head): Champion of Multi-Task Learning & Linear Correlation**
  - Highest development WT-Complex CV $R^2$ ($+0.4878$).
  - Highest linear correlation on prospective Benchmark D4 ($r = +0.1092$).
  - Unifies deformation, backbone displacement, and contact remodeling into a single joint architecture.

- **H5 Baseline: Retained as Rigid-Body Coordinate Specialist**
  - Maintains lower error on global rigid-body Cα displacement (0.1676 Å vs 0.2317 Å) and large charge substitutions ($\Delta q 
e 0$).

## 4. Audit Verdict & Governance Policy for Stage 21

1. **Audit Confirmation:** The promotion of the ViT family over H5 was scientifically sound and validated across both Family CV and Benchmark D4.
2. **Selection Integrity:** No variant (V0, V1, V2, V3) will be deleted or retrospectively favored without declaring explicit evaluation rules.
3. **Stage 21 Baseline:** When benchmarking Stage 21 geometry-aware ViTs, comparisons will evaluate against **both ViT-V0** (for family transfer) and **ViT-V3** (for multi-task representation).
